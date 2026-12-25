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

Python entry points: `mica.compact_waits(image)`, `mica.optimize_waits(image)`, `mica.optimize_binary(image)`, `mica.analyze_binary(image)`, `mica.verify_equivalence(original, candidate)`, and opt-in `mica.repair_waits(image)` (strengthens explicit `vmcnt`/`lgkmcnt` counters or `s_nop 0` slots at fixed offsets on rejected baselines; separate from equivalence-preserving optimization and makes no equivalence claim about racy original inputs).

## Pipeline and Invariants

`compact_waits` folds consecutive explicit wait regions. `optimize_waits` runs fixed-point CFG-aware wait elimination, wait-count relaxation, intra-block wait sinking, and adjacent wait merging gated by `verify_flow_waits` and `audit_flow_hazards` on a zero-reparse `Flow` IR. `optimize_binary` adds:

- **Dependency tracking (`dep.rs`):** explicit and implicit register dependencies (`SCC`, `VCC`, `EXEC`, `M0`) plus control/sync fences.
- **Alias analysis (`alias.rs`):** `Kernarg`, `Global`, `Lds`, `Scratch`, and `Unknown` address spaces, intra-block value-versioned base and constant-offset interval checks, and `v_xor_b32` constant-mask separation for XOR-swizzled double buffers.
- **Target latency model (`latency.rs`):** CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) issue-pipe (`Valu`, `Trans`, `Salu`, `Mfma`, `Vmem`, `Lds`, `Smem`, `Branch`) and latency profiles feeding the DAG scheduler and stall-cycle proxy.
- **Static LDS bank-conflict analyzer (`lds.rs`):** forward abstract-interpretation pass over Wave64 lane IDs (`v0 = [0..63]`) and wave-uniform SGPRs resolving `ds_read*`/`ds_write*` per-lane addresses to exact 32-bank (`gfx942`) / 64-bank (`gfx950`) phase conflict reports.
- **DAG list scheduling (`schedule.rs`):** latency-aware, pressure-guarded hoisting of loads preserving same-queue FIFO issue order, avoiding peak live VGPR/SGPR regressions, and keeping `s_clause` atomic bundles intact while optimizing surrounding ops.
- **Wait, hazard-slot, and NOP passes (`waits.rs`, `schedule.rs`, `binary.rs`):** redundant wait elimination, intra-block wait sinking, adjacent wait merging, `fill_nop_slots`, cross-basic-block wait motion across single-predecessor unconditional and asymmetric conditional branches, and `s_nop` removal and binary-search wait-state shrinking checked against a local 16-state `HazardModel`.
- **Pressure and metrics (`pressure.rs`, `metrics.rs`):** CFG backward liveness peak register pressure and occupancy estimation enriched with ELF kernel descriptor allocations and LDS size, plus static stall-cycle proxy metrics.

Preconditions: one full-text kernel without relocations or indirect control flow. Raw wait immediates and `expcnt` stay strict fences.

## Independent Equivalence Verifier

`mica.verify_equivalence` ([`crates/mica-passes/src/rewrite/equiv.rs`](../crates/mica-passes/src/rewrite/equiv.rs)) checks:

1. Byte identity of all non-`.text` ELF sections and metadata.
2. CFG basic-block, edge, and terminator equality.
3. FIFO non-sync instruction multiset matching within each block.
4. Preservation of register, special-register, fence, and alias dependency edges.
5. Zero errors from wait and hazard audits.

Boundaries: `equiv.rs` derives register and memory dependencies independently via `equiv_indep.rs` (backed by embedded AMD XML ISA operand directions) and `equiv_alias.rs`, without sharing `dep.rs`/`alias.rs` code. It checks basic-block multiset preservation and does not prove cross-block non-sync instruction motion, dead-code elimination, or silicon timing.

## Fuzzing and Negative Mutations

[`tests/test_binary_rewrite_fuzz.py`](../tests/test_binary_rewrite_fuzz.py) covers:

- 32 deterministic fuzz kernels (16 seeds each on `gfx942` and `gfx950`) verified through `optimize_binary`, `roundtrip_co`, `audit_code_object`, `verify_equivalence`, and dual-schedule `emulate_co(..., check_async=True)`.
- 10 negative mutation cases rejected by `verify_equivalence`.

## Evaluation Results (Seed 7, CPU)

`tools.optimize_waits_eval --binary --aiter-cache target/aiter` passed **47/47** runs (16 native MICA launches and 31 AITER runs across 27 unique `.co` files) with bit-identical dual-wave-order `check_async=True` replay, passing NumPy references, and zero audit errors:

| Binary / Set | Static Instrs | Waits | Notable Rewrite Counts | Time (`opt` / `eq`) |
| --- | --- | --- | --- | --- |
| 27 cached AITER `.co` | `22,220 -> 22,044` (-176) | `516 -> 499` (16 elim, 1 merged, 4 relaxed, 157 sunk) | 3 hazard slots filled, 14,768 load slots hoisted, 5,911 ops moved, 1,122/1,138 `NoAlias`, 159 `s_nop` removed, 59 shrunk, 347 wait states saved | — |
| `pa_bf16_pertokenFp8_gqa8_2tg_4w.co` (`gfx942`) | `2,787 -> 2,760` | `80 -> 80` (1 relaxed) | 4,169 load slots hoisted, 1,242 ops moved, 436/440 `NoAlias`, 27 `s_nop` removed, 14 shrunk, 54 wait states saved; stall proxy `376 -> 160` (57.45% down); peak 198 live VGPRs (2 waves/SIMD, VGPR-limited); 42 blocks / 29,136 edges | `4.44 s` / `0.16 s` |
| `pa_bf16_pertokenFp8_gqa8_2tg_4w.co` (`gfx950`) | `2,547 -> 2,520` | `80 -> 80` (1 relaxed) | 1,221 load slots hoisted, 1,070 ops moved, 124/128 `NoAlias`, 27 `s_nop` removed, 14 shrunk, 52 wait states saved | `8.04 s` / `0.12 s` |
| `a16w8gemm_bf16_fp8_n8192_k2048_m1.co` | `171 -> 168` | `8 -> 7` | 34 load slots hoisted, 25 ops moved, 2 `s_nop` removed (7 wait states saved) | `0.02 s` / `0.003 s` |
| `mhc_seam_gates_b40.co` | `266 -> 259` | `3 -> 3` | 14 load slots hoisted, 35 ops moved, 3 hazard slots filled, 7 `s_nop` removed, 3 shrunk (11 wait states saved) | `0.10 s` / `0.006 s` |

`tools.mi300x --preflight --binary --aiter-cache target/aiter` passed 23 native and 14 AITER CPU checks (`hardware=NOT_RUN`).

## Limits and Caveats

- `mica benchmark --gpu` timings and actual GPU stall reductions are unverified until MI300X runs.
- Large kernels (`pa_bf16` at 2,547–2,787 instructions) take 4.4–8.0 s per `optimize_binary` call on CPU.
- Cross-block motion is limited to single-predecessor unconditional and asymmetric conditional branches; loop-carried scheduling across backedges is not implemented.
- Multi-kernel ELF files, relocations, and indirect jumps are skipped conservatively.
