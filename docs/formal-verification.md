# Formal verification

Run `mica verify --all` from a source checkout to check layout theorems,
address safety and register allocation. The default report has 72 results.

| Check | Input and scope | Successful result |
| --- | --- | --- |
| Lean 4 | Required [theorems](../formal/specs/required_theorems.json), locked definitions and permitted axioms | 1 `PROVED` |
| Layout bridge | Concrete Python layout fixtures checked by Lean | 1 `CHECKED` |
| Z3 | Compiled physical IR for 17 launch contracts (16 dual-target plus `gemm_mxfp4` on `gfx950`) | 33 `PROVED` |
| Rust register validator and Z3 | Virtual IR, physical IR, assignments and resource reports for 19 kernels (18 dual-target plus `gemm_mxfp4` on `gfx950`) | 37 `CHECKED` |

A successful address proof covers active accesses under the recorded
preconditions. It says nothing about numerical accuracy, timing or the
intent of the Python source. For a rewritten ELF, use the separate
[binary equivalence checks](binary-rewrite.md).

## Launch contracts

The [contract registry](../python/mica/address/contracts/__init__.py) lists
accepted overrides. The [coverage manifest](../formal/specs/coverage_manifest.json)
defines the required kernels and targets. Each certificate records the
compiler options, input bindings, preconditions, obligations and coverage.

| Contract keys | Scope |
| --- | --- |
| `vadd`, `gemm_v1`, `decode_gemv` | Default launches. The extended run also checks workgroup sizes 192, 192 and 64 respectively. Pytest checks the BF16 decode address and allocation certificates against the same code object on both targets. |
| `gemm_v2`, `gemm_v3`, `gemm_v4`, `gemm_v5`, `gemm_mxfp4` | Default tiled kernels (`gemm_mxfp4` targets `gfx950`). The v5 proof covers a 128 × 128 × 64 tile, a 2 × 2 wave grid and double buffering. Other presets require separate proofs. |
| `splitk_reduce`, `gemm_v5_splitk_reduce` | Split-K reduction kernels for `gemm_v4` and `gemm_v5` on `gfx942` and `gfx950`. |
| `flash_attention`, `flash_attention_mfma`, `paged_attention` | Default attention shapes (FP32 Wave64, MFMA-tiled BF16 FlashAttention-2, and PagedAttention) with the host constraints below. |
| `rmsnorm`, `rope`, `swiglu`, `moe_topk_router` | The registered launch and buffer contract for each operator. |

All buffers must fit in the 64-bit address space and satisfy their declared
capacities. For paged attention the caller must also ensure
`1 <= context_lens[seq] <= max_blocks * 16` and
`0 <= block_tables[seq, b] < num_blocks` for each accessed entry.
The [operator contracts](../python/mica/address/contracts/operators.py) and
[GEMM contracts](../python/mica/address/contracts/gemm.py) give the exact
dimensions, strides and grids.

The extended run calls `verify_all_kernels(include_variants=True)` and checks
all default contracts plus registered workgroup-size variants. A parameter
outside a kernel's contract is rejected so a default certificate cannot stand
in for a variant.

## Formal Specifications

### 1. Affine Layout and XOR Swizzle

For rank `r`, shape `S = (s_0, ..., s_{r-1})` with `s_d > 0`, and stride `D = (d_0, ..., d_{r-1})`:

- Valid coordinates satisfy `0 <= i_d < s_d` for all `0 <= d < r`.
- Linear element offset: `offset(i) = sum_{d=0}^{r-1} i_d * d_d`.
- Logical element count: `size = prod_{d=0}^{r-1} s_d`.
- Linear span (for non-negative strides `d_d >= 0`): `cosize = 1 + sum_{d=0}^{r-1} (s_d - 1) * d_d`.
- Byte offset for power-of-two `elem_bytes = 2^k`: `byte_offset(i) = offset(i) * elem_bytes`.
- Non-injective layouts (e.g., zero stride on an axis with `s_d > 1`, or overlapping strides) represent broadcast/aliased views and are explicitly distinguished from injective writable tensor layouts; `SwizzledLayout` rejects any aliased underlying layout and any negative stride.

For `Swizzle(bits, base, shift)` with `bits, base, shift >= 0`:

- Transform: `S(x) = x` if `bits = 0`, else `x ^ (((x >> shift) & ((1 << bits) - 1)) << base)`.
- Validity precondition: `bits = 0 ∨ base != shift`. When `bits > 0 ∧ base = shift`, bits `[base, base + bits)` are zeroed (`b ^ b = 0`), causing aliasing.
- Disjoint bit windows (`bits = 0 ∨ base + bits <= shift ∨ shift + bits <= base`): `S` is an involution (`S(S(x)) = x`).
- Overlapping bit windows (`0 < |base - shift| < bits`): `S` is still bijective over `Nat` (an upper- or lower-triangular invertible linear map over `GF(2)` with unit diagonal), but applying it twice need not restore the input. Its exact two-sided inverse `S^{-1}` recovers bits iteratively from the unperturbed side in at most `bits` steps.
- Alignment preservation: if `elem_bytes = 2^k` and `k <= base` (or `bits = 0`), then `elem_bytes | x` implies `elem_bytes | S(x)`.
- Capacity bound: `bytes_required >= max_{i valid} (S(byte_offset(i)) + elem_bytes)`. Note that `S` can set bits above `cosize * elem_bytes` (e.g., `Layout.row_major(2)`, `Swizzle(1, 3, 1)`, `elem_bytes = 2` maps offsets to `{0, 10}` requiring `12` bytes, not `4`).

### 2. LDS Bank Conflict Model (gfx942 vs gfx950)

- Bank width: 4 bytes (1 dword).
- Bank count: `B = 32` on `gfx942` (CDNA 3); `B = 64` on `gfx950` (CDNA 4).
- Access width: `W = 4 * dwords_per_lane` bytes (`W > 0`, `4 | W`), with `byte_addr >= 0` and `4 | byte_addr`.
- Phase grouping: `effective_phase = max(1, phase_lanes // dwords_per_lane)` contiguous lanes per cycle (`phase_lanes = 32` on `gfx942`, `64` on `gfx950`; e.g., 16 lanes/phase on `gfx942` and 32 lanes/phase on `gfx950` for `ds_read_b64`).
- Broadcast deduplication: within a phase, multiple lanes accessing the same 32-bit dword address `dw = byte_addr // 4 + k` collapse to one request to bank `dw % B`.
- Worst conflict factor: `max_{phase, bank} |distinct dwords in bank|`. Conflict-free iff worst conflict factor is `1`.
- **Hardware caveat**: This model assumes contiguous lane phase partitioning, 4-byte bank striping, exact dword broadcast deduplication, and zero cross-wave bank arbitration interference. Real silicon bank conflicts require `rocprofv3` hardware counter measurements.

### 3. Bit-Vector Address Arithmetic and Memory Bounds

- Registers are modeled as exact `BitVec(32)` values; 64-bit pointers as `BitVec(64) = concat(hi32, lo32)`.
- Unsigned 32-bit addition `s_add_u32`: result `(a + b) mod 2^32`, `SCC = 1` iff `zext33(a) + zext33(b) >= 2^32`.
- Signed 32-bit addition `s_add_i32`: result `(a + b) mod 2^32`, `SCC = 1` iff signed overflow (`sign(a) == sign(b) ∧ sign(a+b) != sign(a)`). Using `s_add_i32` as carry producer for `s_addc_u32` is unsound and rejected.
- `s_addc_u32`: result `(a + b + zext32(SCC)) mod 2^32`, `SCC = 1` iff unsigned sum `>= 2^32`.
- `s_mul_i32`: low 32 bits of `a * b`; `s_mul_hi_u32`: high 32 bits of `zext64(a) * zext64(b)`; `s_mul_hi_i32`: high 32 bits of `sext64(a) * sext64(b)`.
- `v_mul_i32_i24`: `sext32(extract(23, 0, a)) * sext32(extract(23, 0, b))` mod `2^32`; exact iff both operands lie in `[-2^23, 2^23 - 1]`.
- `v_mul_u32_u24`: `zext32(extract(23, 0, a)) * zext32(extract(23, 0, b))` mod `2^32`; exact iff both operands lie in `[0, 2^24 - 1]`.
- MUBUF descriptor `(base64, num_records, rsrc3)` with required `offen`, forbidden `idxen`/`addr64`, `0 <= inst_offset < 4096`, `rsrc3 == 0x00020000`, and `access_bytes`:
  - Both 32-bit halves `(srsrc[0], srsrc[1])` of every buffer descriptor are verified end-to-end in `BitVec(64)` against the symbolic 64-bit base plus exact row/tile byte offset (including strict `s_addc_u32` low-word carry provenance).
  - Effective 32-bit offset `eff_off = voffset + soffset + inst_offset` must not wrap modulo `2^32` on any lane reaching the access.
  - Access is active iff `exec_lane_active ∧ eff_off < num_records`; suppressed otherwise (hardware returns 0 on load, drops store).
  - For every active access: `eff_off + access_bytes <= num_records`, `access_align | eff_off`, and `base64 + zext64(eff_off) + access_bytes <= base64 + zext64(num_records) <= 2^64`.
- LDS access (`ds_read_*`, `ds_write_*`, `buffer_load_* lds` via `m0 + 4 * lane_in_wave`):
  - For every active lane: `lds_addr + access_bytes <= prog.lds_bytes` and `align | lds_addr`.

### 4. Register Allocation Translation Validation

For every virtual value `v` with `(file, dwords, align, pinned, entry_live)` and assignment `A(v)`:

- Half-open physical range: `Range(v) = [A(v), A(v) + v.dwords)`.
- Completeness & bounds: `v.dwords > 0`, `A(v) + v.dwords <= limit(target, v.file)`, unified `round_up(vgprs, 4) + agprs <= 512`.
- Alignment & pinning: `A(v) % max(v.align, hw_align(v.file, v.dwords)) == 0` (`S` pairs even, `S` 3+/4+ quad-aligned, `V`/`A` multi-dword even); if `v.pinned = Some(p)` then `A(v) = p`.
- Non-interference & matrix operands: for every reachable or declared CFG node `i`, any two distinct same-file values `a != b` that are simultaneously in `live_in[i]`, simultaneously in `live_out[i]`, simultaneously in `defs[i]`, or satisfy `a ∈ defs[i] ∧ b ∈ live_out[i]`, or where `a` is written while `b` has an in-flight unwaited async load (including `glc`/`sc0` returning atomics, `s_sendmsg`, unordered `FLAT` apertures, and non-returning stores), must satisfy `Range(a) ∩ Range(b) = ∅`. Matrix destinations must be disjoint from all non-accumulator inputs and cannot partially overlap accumulator `C`.
- Explicit physical register disjointness: any `Operand::Phys` at instruction `i` (or in flight on an async queue) must be disjoint from `Range(v)` for all same-file `v ∈ live_in[i] ∪ live_out[i] ∪ defs[i]`.
- Rewrite preservation: every virtual instruction rewrites 1-to-1 (or up to hazard `s_nop` insertions, including label transfer onto the leading `s_nop`, when validating post-hazard IR) to physical IR with exact operand mapping and no remaining virtual operands.
- Resource consistency: reported `allocated_dwords` and `peak_live_dwords` match independently recomputed maxima.

## Proof Obligations

| ID | Module | Property | Backend | Artifact / Entry |
| --- | --- | --- | --- | --- |
| `LAYOUT-01` | Layout | Affine offset non-negativity and strict `< cosize` upper bound | Lean 4 | `Mica.Layout.offset_lt_cosize` |
| `LAYOUT-02` | Layout | Row-major and column-major injectivity and bijectivity onto `[0, size)` | Lean 4 | `Mica.Layout.rowMajor_injective`, `colMajor_injective`, `rowMajor_bijective`, `colMajor_bijective` |
| `LAYOUT-03` | Layout | Padded 2D layout injectivity and bounds (`pad >= 0`) | Lean 4 | `Mica.Layout.padded2D_injective`, `padded2D_range` |
| `LAYOUT-04` | Layout | 2D tile decomposition exact address equivalence | Lean 4 | `Mica.Layout.tile2D_equiv` |
| `LAYOUT-05` | Layout | Greedy sorted-stride span-dominance injectivity and boolean predicate equivalence (`SwizzledLayout` fast path) | Lean 4 | `Mica.Layout.radix_sorted_injective`, `radixSortedOkBool_eq_true_iff` |
| `LAYOUT-06` | Layout | Byte offset alignment and capacity bound; zero/negative stride witnesses | Lean 4 | `Mica.Layout.byteOffset_aligned`, `zeroStride_aliases`, `negativeStride_not_nonneg` |
| `SWIZZLE-01` | Swizzle | Universal injectivity and exact two-sided invertibility for all `base != shift` | Lean 4 | `Mica.Swizzle.swizzle_injective_of_ne`, `swizzle_left_inv`, `swizzle_right_inv` |
| `SWIZZLE-02` | Swizzle | Exact involution when bit windows disjoint; counterexample when overlapping | Lean 4 | `Mica.Swizzle.swizzle_involution_of_disjoint`, `swizzle_not_involution_when_overlapping` |
| `SWIZZLE-03` | Swizzle | Alignment preservation (`2^k \| x -> 2^k \| swizzle(x)` for `k <= base`) | Lean 4 | `Mica.Swizzle.swizzle_preserves_alignment` |
| `SWIZZLE-04` | Swizzle | Historical counterexamples (`Swizzle(1,3,1)` span 12; `Swizzle(1,1,1)` bit erasure) | Lean 4 | `Mica.Swizzle.swizzle_counterexample_span_12`, `swizzle_erases_bits_when_eq` |
| `SWIZZLE-05` | Swizzle | Composed `SwizzledLayout` injectivity and `bytes_required` coverage | Lean 4 | `Mica.Swizzle.swizzledLayout_injective`, `swizzledLayout_bytesRequired_covers` |
| `LDS-01` | LDS Banks | `gemm_v3` `Swizzle(4,3,7)` conflict-free under `gfx942` (32-bank) and `gfx950` (64-bank) phase models | Lean 4 + Python | `Mica.Swizzle.gemm_v3_gfx942_conflict_free`, `gemm_v3_gfx950_conflict_free` |
| `ADDR-00` | Address | BitVec arithmetic soundness lemmas (`mul64`, `addc64`, `mul24`, `mubuf`, `s_add_i32` counterexample) | Lean 4 | `Mica.Address.*` |
| `ADDR-01..17` | Address | Compiled physical IR bounds, alignment, no-wrap, and inductive loop proofs for the 17 default contracts (33 kernel/target pairs) | Z3 BitVec | [Address verifier](../python/mica/verify_address.py) |
| `ADDR-NEG` | Address | 13 negative address cases (`SAT` + pure-Python replay) plus 25 live-IR adversarial controls | Z3 BitVec | `tests/test_formal_address.py`, `tests/test_formal_negative.py` |
| `REG-01` | RegAlloc | Soundness of half-open interval, bounds, alignment, pinning, and rewrite checker | Lean 4 | `Mica.RegAlloc.checkAllocation_sound_*`, `intervalsDisjoint_iff`, `checkRewrite_sound` |
| `REG-02` | RegAlloc | Independent Rust translation validation of 19 kernels (37 kernel/target pairs) + Z3 cross-check | Rust (`mica-verify`) + Z3 | `crates/mica-verify/src/regalloc.rs` |
| `REG-MUT` | RegAlloc | Rejection of 24 allocation, rewrite, loop, async-load (incl. returning atomics and saturation), explicit-phys, RMW, swap, EXEC, and MFMA overlap mutations | Rust + Python | `tools/run_formal_mutants.py`, `tests/test_formal_regalloc.py` |

## Reading a report

The [verifier](../python/mica/verify_address.py) checks that the input domain
is nonempty, [executes](../python/mica/address/control_flow.py) the physical
instructions symbolically and [builds obligations](../python/mica/address/obligations.py)
for each access. A satisfiable violation produces a counterexample. An
unsupported control-flow shape or opcode leaves the proof incomplete.

| Exit | Meaning for formal verification |
| --- | --- |
| 0 | Every result is `PROVED` or `CHECKED`. |
| 1 | At least one result is `FAILED`, including a contradictory launch contract. |
| 2 | No results, or an incomplete run such as `UNKNOWN`, `TIMEOUT`, `UNSUPPORTED` or `UNAVAILABLE` with no failure. |

Inspect the [artifact schema](../formal/specs/proof_artifact_schema.json)
and [trust boundaries](verification-threat-model.md) before reusing a
certificate. Rebuild after changing a bound source, the spec or the input
program. `--check-cert` compares a certificate with live inputs.

## Reproduction

Use the [pinned Lean toolchain](../formal/lean/lean-toolchain) and a Rust
toolchain that can build the workspace. Run from the repository root.

```sh
uv sync --locked --extra dev --extra verify
env -u CONDA_PREFIX uv run --no-sync maturin develop --locked --release
(cd formal/lean && lake build && .lake/build/bin/mica-layout-check --self-test)
mkdir -p target/formal
uv run --no-sync mica verify --all --json -o target/formal/report.json
uv run --no-sync python -m tools.check_proof_policy --report target/formal/report.json
uv run --no-sync python -m tools.run_formal_mutants -o target/formal/mutants.json
MICA_REQUIRE_FORMAL=1 uv run --no-sync pytest tests/test_formal_*.py -ra
```

To reproduce and check one certificate, use the same kernel and target
for both commands.

```sh
uv run --no-sync mica verify --kernel vadd --address --target gfx942 --json -o target/vadd.json
uv run --no-sync mica verify --check-cert target/vadd.json --kernel vadd --target gfx942
```
