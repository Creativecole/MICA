# Binary Rewriting and Optimization

`crates/mica-passes/src/rewrite/` optimizes single-kernel AMDGPU `.co` binaries in place while keeping ELF file size fixed via `s_code_end` tail padding. Rewrites are checked by an independent CFG/DAG equivalence verifier and CPU `check_async=True` replay. GPU timing and stall reduction remain unverified until MI300X measurement.

## CLI and Python API

```sh
mica optimize original.co -o optimized.co [--waits-only] [--json]
mica verify --equivalence original.co optimized.co [--case CASE] [--seed SEED] [--json]
mica benchmark original.co optimized.co [--case gemm_v2] [--aiter-case CASE --aiter-cache target/aiter] [--gpu] [--json]
uv run python -m tools.compact_aiter --cache target/aiter -o target/emu-reports/compact.json
uv run python -m tools.optimize_waits_eval --aiter-cache target/aiter -o target/emu-reports/optimize-waits.json
uv run python -m tools.optimize_waits_eval --binary --aiter-cache target/aiter -o target/emu-reports/optimize-binary.json
```

Python entry points: `mica.compact_waits(image)`, `mica.optimize_waits(image)`, `mica.optimize_binary(image)`, `mica.analyze_binary(image)`, `mica.simulate_perf(image, *, loop_iters=8, waves=None)`, `mica.verify_equivalence(original, candidate)`, and opt-in `mica.repair_waits(image)` (strengthens explicit `vmcnt`/`lgkmcnt` counters or `s_nop 0` slots at fixed offsets on rejected baselines; separate from equivalence-preserving optimization and makes no equivalence claim about racy original inputs).

## Pipeline and Invariants

`compact_waits` folds consecutive explicit wait regions. `optimize_waits` runs fixed-point CFG-aware wait elimination, wait-count relaxation, intra-block wait sinking, and adjacent wait merging gated by `verify_flow_waits` and `audit_flow_hazards` on a zero-reparse `Flow` IR. `optimize_binary` adds:

- **Dependency tracking (`dep.rs`):** explicit and implicit register dependencies (`SCC`, `VCC`, `EXEC`, `M0`) plus control/sync fences.
- **Alias analysis (`alias.rs`):** `Kernarg`, `Global`, `Lds`, `Scratch`, and `Unknown` address spaces; intra-block value-versioned base and constant-offset interval checks (with `o >= xor_mask` wraparound guards); cross-lane SIMT `NoAlias` rules for wave-uniform addresses and power-of-2 stride-aligned residue intervals on `Lds` and same-`saddr` `global_*` (disabled under narrowed `EXEC` or lane-varying `buffer_*` descriptors); per-lane `Scratch` base checks; and `v_xor_b32` constant-mask separation.
- **Target latency model (`latency.rs`):** CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) issue-pipe (`Valu`, `Trans`, `Salu`, `Mfma`, `Vmem`, `Lds`, `Smem`, `Branch`) and latency profiles feeding the DAG scheduler and stall-cycle proxy.
- **Static LDS bank-conflict analyzer (`lds.rs`):** forward abstract-interpretation pass over Wave64 lane IDs (`v0 = [0..63]`) and wave-uniform SGPRs resolving `ds_read*`/`ds_write*` per-lane addresses to exact 32-bank (`gfx942`) / 64-bank (`gfx950`) phase conflict reports.
- **DAG list scheduling (`schedule.rs`):** latency-aware, pressure-guarded hoisting of loads preserving same-queue FIFO issue order, avoiding peak live VGPR/SGPR regressions, and keeping `s_clause` atomic bundles intact while optimizing surrounding ops.
- **Cross-block scheduling (`crossblock.rs`):** loop-invariant code motion (LICM) hoisting pure VALU/SALU ops from single-entry loop headers into unique preheaders, linear superblock DAG scheduling across single-predecessor fallthrough labels, and pure-op sinking into single-predecessor conditional branch arms when dead on the sibling arm.
- **Wait, hazard-slot, and NOP passes (`waits.rs`, `schedule.rs`, `binary.rs`):** redundant wait elimination, intra-block wait sinking, adjacent wait merging, `fill_nop_slots`, cross-basic-block wait motion across single-predecessor unconditional and asymmetric conditional branches, and `s_nop` removal and binary-search wait-state shrinking checked against a local 16-state `HazardModel`.
- **Pressure and metrics (`pressure.rs`, `metrics.rs`):** CFG backward liveness peak register pressure and occupancy estimation enriched with ELF kernel descriptor allocations and LDS size, plus static stall-cycle proxy metrics.
- **Multi-wavefront performance simulator (`perf.rs`):** uncalibrated CPU scoreboard simulator modeling resident waves per SIMD, round-robin issue across execution pipes, RAW/WAW register scoreboards, `s_waitcnt` queue retirement, L2/HBM VMEM latency tiers, barriers, `s_nop` wait states, and per-op LDS bank-conflict penalties. Exposed as `mica.simulate_perf(...)` and embedded under `perf_sim` in `mica benchmark` reports. Always sets `calibrated_on_silicon: false` until calibrated on physical MI300X/MI350X counters.

Preconditions: one full-text kernel without relocations or indirect control flow. Raw wait immediates and `expcnt` stay strict fences.

## Independent Equivalence Verifier

`mica.verify_equivalence` ([`crates/mica-passes/src/rewrite/equiv.rs`](../crates/mica-passes/src/rewrite/equiv.rs)) checks:

1. Byte identity of all non-`.text` ELF sections and metadata.
2. CFG basic-block, edge, and terminator equality.
3. FIFO non-sync instruction multiset matching within each block.
4. Preservation of register, special-register, fence, and alias dependency edges.
5. Zero errors from wait and hazard audits.

Boundaries: `equiv.rs` derives register and memory dependencies independently via `equiv_indep.rs` (backed by embedded AMD XML ISA operand directions), `equiv_alias.rs` (independent cross-lane SIMT, wave-uniform, stride-aligned, `EXEC`-narrowing, `Smem`, and per-lane `Scratch` checks), and `equiv_cross.rs` (independent fixpoint validation of linear superblock scheduling, LICM preheader hoists, and single-predecessor branch sinks), without sharing `dep.rs`/`alias.rs`/`crossblock.rs` code. Its alias-blind `PendingMemBits` dataflow tracks `ds_read`/`ds_write`, `vmem_load`/`vmem_store`, `scratch_load`/`scratch_store`, `smem_read`/`smem_store`, `s_scratch_*`, VMEM-to-LDS DMA, `flat_*` dual-queue accesses, barriers, and cache/GWS fences (`buffer_inv`, `buffer_wbl2`, `s_dcache_*`, `s_icache_inv`, `s_atc_probe*`, `ds_gws_*`). It does not prove cross-block memory-op motion, software pipelining across backedges, dead-code elimination, or silicon timing.

## Fuzzing and Negative Mutations

[`tests/test_binary_rewrite_fuzz.py`](../tests/test_binary_rewrite_fuzz.py) covers:

- 48 deterministic fuzz kernels (24 seeds each on `gfx942` and `gfx950` across 8 kernel families: over-strong waits, DPP/`readfirstlane` hazards, SCC carry chains, conditional branches, cross-lane LDS shuffles, stride-aligned LDS, counted loops, and DMA+barrier double buffers) verified through `optimize_binary`, `roundtrip_co`, `audit_code_object`, `verify_equivalence`, and dual-schedule `emulate_co(..., check_async=True)`.
- 26 negative mutation cases rejected by `verify_equivalence`, including cross-lane LDS/global swaps, insufficient-stride and wraparound swaps, `EXEC`-narrowed aligned swaps, `ds_sub_u32` before barrier, SMEM store/load global WAR/RAW, `flat_store`/`flat_load` dual-queue drains, cache fences (`buffer_wbl2`, `s_dcache_wb`), and `expcnt` edits.

## Evaluation Results (Seed 7, CPU)

`tools.optimize_waits_eval --binary --aiter-cache target/aiter` passed **47/47** runs (16 native MICA launches and 31 AITER runs across 27 unique `.co` files) with bit-identical dual-wave-order `check_async=True` replay, passing NumPy references, and zero audit errors:

| Binary / Set | Static Instrs | Waits | Notable Rewrite Counts | Time (`opt` / `eq`) |
| --- | --- | --- | --- | --- |
| 27 cached AITER `.co` | `22,220 -> 22,003` (-217) | `516 -> 499` (16 elim, 1 merged, 107 sunk) | 55 hazard slots filled, 5,320 load slots hoisted, 3,691 ops moved, 41,011/41,043 `NoAlias`, 200 `s_nop` removed, 87 shrunk, 417 wait states saved | — |
| `pa_bf16_pertokenFp8_gqa8_2tg_4w.co` (`gfx942`) | `2,787 -> 2,750` | `80 -> 80` (1 sunk) | 523 load slots hoisted, 669 ops moved, 13 hazard slots filled, 13,414/13,422 `NoAlias`, 37 `s_nop` removed, 17 shrunk, 71 wait states saved | `0.122 s` / `0.025 s` |
| `pa_bf16_pertokenFp8_gqa8_2tg_4w.co` (`gfx950`) | `2,547 -> 2,510` | `80 -> 80` (21 sunk) | 159 load slots hoisted, 621 ops moved, 13 hazard slots filled, 4,030/4,038 `NoAlias`, 37 `s_nop` removed, 17 shrunk, 69 wait states saved | `0.109 s` / `0.023 s` |
| `a16w8gemm_bf16_fp8_n8192_k2048_m1.co` (`gfx950`) | `171 -> 168` | `8 -> 7` (1 elim, 3 sunk) | 34 load slots hoisted, 25 ops moved, 36/36 `NoAlias`, 2 `s_nop` removed, 1 shrunk, 7 wait states saved | `0.004 s` / `0.002 s` |
| `mhc_seam_gates_b40.co` (`gfx942`) | `266 -> 258` | `3 -> 3` | 14 load slots hoisted, 47 ops moved, 3 hazard slots filled, 1,640/1,640 `NoAlias`, 8 `s_nop` removed, 3 shrunk, 13 wait states saved | `0.006 s` / `0.002 s` |

`tools.bench_rewrite --aiter-cache target/aiter --repeat 1` verified 35/80 cached binaries (`hardware=NOT_RUN`).

## Limits and Caveats

- `mica benchmark --gpu` timings and actual GPU stall reductions are unverified until MI300X runs.
- Large kernels (`pa_bf16` at 2,547–2,787 instructions) run in `0.109–0.122 s` for `optimize_binary` and `0.023–0.025 s` for `verify_equivalence` on CPU.
- Cross-block motion covers single-entry LICM (pure VALU/SALU), linear fallthrough superblock scheduling, single-predecessor wait motion, and single-predecessor conditional branch sinking; software pipelining across loop backedges and cross-block memory-op motion are not implemented.
- Relocations, indirect jumps, and rejected baseline binaries are skipped conservatively (opt-in `repair_waits` handles fixed-offset counter/NOP repairs separately).
