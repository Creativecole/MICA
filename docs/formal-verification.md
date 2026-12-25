# Formal Verification in MICA

MICA adds an independent verification layer over three core subsystems: tensor layout and XOR swizzle algebra (`python/mica/layout.py`), GPU address arithmetic and bounds safety (five CDNA kernels and `crates/mica-passes/src/checks.rs`), and register allocation translation validation (`crates/mica-passes/src/regalloc.rs` checked independently by `crates/mica-verify`).

This infrastructure is designed so that future code edits must satisfy explicit, independently checked mathematical specifications rather than relying solely on unit tests or self-reported compiler pass status.

## Verification Taxonomy

MICA separates six distinct levels of assurance and forbids treating a weaker level as a stronger one:

| Level | Meaning in MICA | Examples |
| --- | --- | --- |
| **Testing** | Concrete execution on selected inputs. Falsifies bugs; never establishes universal truth. | `tests/test_vadd.py`, `tests/test_gemm_v1.py`, CPU simulators. |
| **Static Analysis** | Heuristic or abstract-interpretation checks over IR/ASM/ELF. May over-approximate or miss unmodeled patterns. | `mica-passes/src/checks.rs`, `mica-audit`. |
| **Bounded Model Checking** | Exhaustive exploration up to an explicit bound (finite sizes or unroll depth). | Exhaustive finite-domain layout/swizzle checks and LDS phase bank checks. |
| **SMT Verification** | Bit-vector constraint solving (`Preconditions ∧ ¬SafetyProperty` UNSAT) over all inputs in a modeled domain. | Z3 BitVec address arithmetic and buffer bounds verification over compiled physical IR. |
| **Machine-Checked Theorem** | Proof verified by a proof-assistant kernel (Lean 4) with audited axiom dependencies. | Lean 4 theorems in `formal/lean/Mica/` over arbitrary shapes, strides, bit positions, and allocations. |
| **Hardware Validation** | Execution and counter measurement on physical AMD Instinct CDNA 3 (`gfx942`) / CDNA 4 (`gfx950`) silicon. | Opt-in ROCm GPU tests (`MICA_GPU=gfx942`), `rocprofv3` hardware bank-conflict counters. |

Key non-equivalences:

- Unit tests passing is not a formal proof.
- Finite enumeration is not a proof for arbitrary inputs.
- SMT `UNKNOWN`, `TIMEOUT`, or solver errors are never treated as passing.
- Proving a mathematical model correct does not prove the Python or Rust implementation matches the model without an explicit bridge.
- Proving memory/address safety or register non-interference does not prove floating-point numerical accuracy.
- Proving an IR-level property does not prove the final ELF64 machine code unless lowering and encoding are also verified.

## Verification Goals

1. **Module 1 — Layout and XOR Swizzle (`formal/lean/Mica/Layout.lean`, `formal/lean/Mica/Swizzle.lean`, `python/mica/layout.py`)**
   - Prove universal properties of affine layouts, row-major and column-major bijectivity, padded 2D layouts, 2D tiling equivalence, greedy radix injectivity, element byte alignment, and invalid layout rejection.
   - Prove universal properties of bitwise XOR swizzles: injectivity and exact invertibility for all `base != shift` (both disjoint and overlapping bit windows), exact involution iff bit windows are disjoint (`bits = 0` or `|base - shift| >= bits`), alignment preservation, non-injectivity when `bits > 0 ∧ base = shift`, and `bytes_required` upper-bound coverage.
   - Formally verify the CDNA 3 (`gfx942`, 32 banks) and CDNA 4 (`gfx950`, 64 banks) LDS bank-conflict models for `gemm_v3` `Swizzle(4, 3, 7)` while explicitly bounding the claim to the phase/bank model.
   - Connect `python/mica/layout.py` to Lean 4 via a compiled Lean certificate checker (`lake exe mica-layout-check`) and systematic differential verification.

2. **Module 2 — Address Arithmetic and Overflow Safety (`formal/lean/Mica/Address.lean`, `python/mica/verify_address.py`)**
   - Model AMDGPU CDNA 32-bit unsigned/signed, 24-bit signed/unsigned multiply, 64-bit pointer + carry, shift, mask, XOR, EXEC mask, and MUBUF descriptor suppression semantics in Z3 `BitVec`.
   - Prove `Preconditions` are satisfiable (vacuity check) before proving `Preconditions ∧ ¬SafetyProperty` is `UNSAT`.
   - Verify actual compiled physical IR emitted by MICA for all 13 kernels (`vadd_f32`, `gemm_v1_naive`, `gemm_v2_lds_mfma`, `gemm_v3_swizzle_db`, `decode_gemv_stream`, `swiglu_f32`, `moe_topk_router_f32`, `gemm_fp8_splitk`, `flash_attn_f32`, `rope_f32`, `rmsnorm_f32`, `paged_attn_f32`, `gemm_v5_128x128x64_w2x2`) on both `gfx942` and `gfx950`, including disjoint sequential loops (`rmsnorm_f32`), zero-trip double-buffered loops with drain reconvergence (`gemm_v5`), and non-kernarg scalar loads (`paged_attn_f32`, conditional on host invariants `1 <= context_lens[seq] <= max_blocks * 16` and `0 <= block_tables[seq, b] < num_blocks`).
   - Reject all negative address patterns (4 GiB wrap, mismatched `s_mul_hi_u32`, overwritten high half, wrong carry from `s_add_i32`, 24-bit multiply truncation, extreme strides, partial workgroups, illegal dimensions, zero-length buffers, end-of-access overflow, bypassed bounds branch) with replayable concrete counterexamples.

3. **Module 3 — Register Allocation Translation Validation (`crates/mica-verify/`, `formal/lean/Mica/RegAlloc.lean`)**
   - Independently validate every compiled `(virtual_ir, physical_ir, allocation_report)` triple without depending on `crates/mica-passes`.
   - Independently reconstruct CFG, backward liveness (including branch joins, loop backedges, partial slice writes, multi-dst, and read-modify-write ops), and forward in-flight async load tracking.
   - Verify all 17 allocation invariants: completeness, register file match, hardware bounds (including unified VGPR+AGPR limit), tuple contiguity, alignment (including pinned values), pinned preservation, entry-live protection, explicit physical register disjointness, half-open interval non-overlap, special register preservation, async load in-flight protection, exact IR rewrite correspondence, and resource report consistency.
   - Prove in Lean 4 (`Mica/RegAlloc.lean`) that the core checker predicates imply half-open interval non-interference, bounds/alignment/pinned preservation, and operand rewrite soundness.
   - Reject all injected register allocation mutations (14 mutation classes, including 16-unwaited async saturation, explicit physical register clobber, and RMW bitset clobber) with pinpoint diagnostics.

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
- Overlapping bit windows (`0 < |base - shift| < bits`): `S` is still bijective over `Nat` (an upper- or lower-triangular invertible linear map over `GF(2)` with unit diagonal), NOT an involution. Its exact two-sided inverse `S^{-1}` recovers bits iteratively from the unperturbed side in at most `bits` steps.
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
- Alignment & pinning: `A(v) % max(1, v.align) == 0`; if `v.pinned = Some(p)` then `A(v) = p`.
- Non-interference: for every reachable or declared CFG node `i`, any two distinct same-file values `a != b` that are simultaneously in `live_in[i]`, simultaneously in `live_out[i]`, simultaneously in `defs[i]`, or satisfy `a ∈ defs[i] ∧ b ∈ live_out[i]`, or where `a` is written while `b` has an in-flight unwaited async load, must satisfy `Range(a) ∩ Range(b) = ∅`.
- Explicit physical register disjointness: any `Operand::Phys` at instruction `i` must be disjoint from `Range(v)` for all same-file `v ∈ live_in[i] ∪ live_out[i] ∪ defs[i]`.
- Rewrite preservation: every virtual instruction rewrites 1-to-1 (or up to hazard `s_nop` insertions when validating post-hazard IR) to physical IR with exact operand mapping and no remaining virtual operands.
- Resource consistency: reported `allocated_dwords` and `peak_live_dwords` match independently recomputed maxima.

## Trusted Computing Base

See [verification-threat-model.md](verification-threat-model.md) for the complete TCB enumeration, known holes, and reward-hacking defenses. Summary:

1. **Lean 4 kernel (`v4.37.1`)** and its standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
2. **Z3 SMT solver (`z3-solver==4.16.0.0`)** for BitVec unsatisfiability queries.
3. **Independent Rust validator (`crates/mica-verify`)** and Rust toolchain (`rustc`, `cargo`, `sha2`).
4. **Shared data structures (`crates/mica-ir`, `crates/mica-isa`)**: IR serialization schema and ISA op classification tables (`OP_TABLE`, `Target::spec`).
5. **Formal specifications and locked theorem signatures (`formal/specs/`, `formal/lean/Mica/SpecLock.lean`, `formal/lean/Mica/AuditAxioms.lean`)**.
6. **Hardware semantic assumptions** (CDNA MUBUF bounds suppression, LDS bank striping, 24-bit multiply semantics, AMDHSA ABI register conventions).

Untrusted components checked by the TCB:

- `crates/mica-passes/src/regalloc.rs` (checked by `crates/mica-verify`)
- `crates/mica-passes/src/checks.rs` (superseded for formal claims by Z3 IR verification)
- `python/mica/layout.py` (checked against Lean 4 checker and differential oracle)
- Kernel builders in `kernels/*.py` (compiled IR verified by Z3 and `mica-verify`)

## Proof Obligations

| ID | Module | Property | Backend | Artifact / Entry |
| --- | --- | --- | --- | --- |
| `LAYOUT-01` | Layout | Affine offset non-negativity and strict `< cosize` upper bound | Lean 4 | `Mica.Layout.offset_lt_cosize` |
| `LAYOUT-02` | Layout | Row-major and column-major injectivity and bijectivity onto `[0, size)` | Lean 4 | `Mica.Layout.rowMajor_injective`, `colMajor_injective`, `rowMajor_bijective`, `colMajor_bijective` |
| `LAYOUT-03` | Layout | Padded 2D layout injectivity and bounds (`pad >= 0`) | Lean 4 | `Mica.Layout.padded2D_injective`, `padded2D_range` |
| `LAYOUT-04` | Layout | 2D tile decomposition exact address equivalence | Lean 4 | `Mica.Layout.tile2D_equiv` |
| `LAYOUT-05` | Layout | Greedy sorted-stride span-dominance injectivity and boolean predicate equivalence (`SwizzledLayout` fast path) | Lean 4 | `Mica.Layout.radix_sorted_injective`, `radixSortedOkBool_eq_true_iff` |
| `LAYOUT-06` | Layout | Byte offset alignment and capacity bound; zero/negative stride witnesses | Lean 4 | `Mica.Layout.byteOffset_aligned`, `zeroStride_aliases`, `negativeStride_not_nonneg` |
| `SWIZZLE-01` | Swizzle | Universal injectivity and exact two-sided invertibility for ALL `base != shift` | Lean 4 | `Mica.Swizzle.swizzle_injective_of_ne`, `swizzle_left_inv`, `swizzle_right_inv` |
| `SWIZZLE-02` | Swizzle | Exact involution when bit windows disjoint; counterexample when overlapping | Lean 4 | `Mica.Swizzle.swizzle_involution_of_disjoint`, `swizzle_not_involution_when_overlapping` |
| `SWIZZLE-03` | Swizzle | Alignment preservation (`2^k \| x -> 2^k \| swizzle(x)` for `k <= base`) | Lean 4 | `Mica.Swizzle.swizzle_preserves_alignment` |
| `SWIZZLE-04` | Swizzle | Historical counterexamples (`Swizzle(1,3,1)` span 12; `Swizzle(1,1,1)` bit erasure) | Lean 4 | `Mica.Swizzle.swizzle_counterexample_span_12`, `swizzle_erases_bits_when_eq` |
| `SWIZZLE-05` | Swizzle | Composed `SwizzledLayout` injectivity and `bytes_required` coverage | Lean 4 | `Mica.Swizzle.swizzledLayout_injective`, `swizzledLayout_bytesRequired_covers` |
| `LDS-01` | LDS Banks | `gemm_v3` `Swizzle(4,3,7)` conflict-free under `gfx942` (32-bank) and `gfx950` (64-bank) phase models | Lean 4 + Python | `Mica.Swizzle.gemm_v3_gfx942_conflict_free`, `gemm_v3_gfx950_conflict_free` |
| `ADDR-00` | Address | BitVec arithmetic soundness lemmas (`mul64`, `addc64`, `mul24`, `mubuf`, `s_add_i32` counterexample) | Lean 4 | `Mica.Address.*` |
| `ADDR-01..13` | Address | Compiled physical IR bounds, alignment, no-wrap, and inductive loop proofs for all 13 kernels × `{gfx942, gfx950}` | Z3 BitVec | `python/mica/verify_address.py`, `python/mica/verify_address_kernels.py`, `python/mica/verify_address_extra.py` |
| `ADDR-NEG` | Address | 13 negative address cases (`SAT` + pure-Python replay) plus 11 live IR adversarial exploit controls | Z3 BitVec | `tests/test_formal_address.py`, `tests/test_formal_negative.py` |
| `REG-01` | RegAlloc | Soundness of half-open interval, bounds, alignment, pinning, and rewrite checker | Lean 4 | `Mica.RegAlloc.checkAllocation_sound_*` |
| `REG-02` | RegAlloc | Independent Rust translation validation of all 13 kernels × `{gfx942, gfx950}` + Z3 cross-check | Rust (`mica-verify`) + Z3 | `crates/mica-verify/src/regalloc.rs` |
| `REG-MUT` | RegAlloc | Rejection of 14 allocation, rewrite, loop, async-load (incl. saturation), explicit-phys, RMW, and resource-report mutations | Rust + Python | `tools/run_formal_mutants.py`, `tests/test_formal_regalloc.py` |

## Supported Domains and Unsupported Cases

### Supported
- Affine layouts of arbitrary finite rank with positive integer shapes.
- Bitwise XOR swizzles over arbitrary non-negative `(bits, base, shift)` parameters.
- Z3 BitVec address verification for all 13 kernels (`vadd_f32`, `gemm_v1_naive`, `gemm_v2_lds_mfma`, `gemm_v3_swizzle_db`, `decode_gemv_stream`, `swiglu_f32`, `moe_topk_router_f32`, `gemm_fp8_splitk`, `flash_attn_f32`, `rope_f32`, `rmsnorm_f32`, `paged_attn_f32`, `gemm_v5_128x128x64_w2x2`) on `gfx942` and `gfx950`, including global MUBUF, LDS, and non-kernarg SMEM loads.
- Independent register allocation translation validation (`mica-verify` + Z3 cross-check) for all 13 kernels on `gfx942` and `gfx950`.
- `paged_attn_f32` address safety is proved conditional on host table invariants `1 <= context_lens[seq] <= max_blocks * 16` and `0 <= block_tables[seq, b] < num_blocks`.
- Arbitrary MICA IR programs with structured labels/branches, `Virt`/`VirtSlice`/`Phys`/`Named` operands, V/S/A register files, pinned values, and async queues (`vmcnt`, `lgkmcnt`).

### Unsupported / Explicitly Out of Scope (Phase 1)
- Arbitrary unstructured / data-dependent dynamic loops in the Z3 IR symbolic executor (returns `UNSUPPORTED` rather than passing).
- Floating-point numerical accuracy and rounding semantics (`v_mfma_*`, `v_add_f32`, `v_mul_f32`).
- Formal equivalence between MICA physical IR and emitted ELF64 binary bytes (covered by bit-for-bit roundtrip testing and LLVM 22 differential testing, not formal proof).
- Formal verification of the Python DSL frontend lowering (`python/mica/dsl.py` -> IR JSON).
- Real silicon memory-model / LDS arbitration / cache-coherence behavior (requires hardware validation).

## Verification Pipeline and Proof-Carrying Artifacts

Every formal verification run emits a machine-readable JSON certificate conforming to [proof_artifact_schema.json](../formal/specs/proof_artifact_schema.json) (`schema_version = "mica.proof.v1"`).

Allowed statuses:

- `PROVED`: Formally discharged by Lean 4 kernel or Z3 `UNSAT` (with `preconditions_satisfiable = true`).
- `CHECKED`: Accepted by an executable independent validator (`mica-verify` or Lean certificate checker).
- `CONDITIONAL`: Valid only under explicitly enumerated unverified external preconditions (e.g., host launch contract or hardware model assumptions). Never accepted by `--check-cert` or required verification policy gates.
- `FAILED`: Counterexample found (`SAT`) or invariant violated.
- `UNKNOWN`: Solver returned `unknown`. Never treated as pass.
- `UNSUPPORTED`: Encountered unmodeled instruction, control flow, or target feature. Never treated as pass.
- `TIMEOUT`: Solver exceeded its configured time limit. Never treated as pass.
- `UNAVAILABLE`: Required backend tool (Lean 4 or Z3) is missing. Required CI/CLI checks fail with exit code 2.

Artifact binding:

- SHA-256 digests bind the certificate to canonicalized IR JSON, rendered `.s` assembly, ELF64 `.co` bytes (when emitted), kernel ABI arguments, target architecture, compilation options, specification manifest, preconditions, and verifier code hash.
- Any modification to those inputs invalidates an existing certificate.
- Certificate verification (`mica verify --check-cert`) recomputes every digest against live artifacts and never accepts an arbitrary static JSON file as proof on its own.

## Known Limitations and Initial Trust Baseline

- **Initial Trust Baseline**: This branch introduces the initial formal specifications, locked theorem statements, proof policy, and CI workflows. An automated agent cannot self-certify that its own initial specifications match human engineering intent; **human maintainer review of `formal/specs/`, `formal/lean/Mica/SpecLock.lean`, `crates/mica-verify/`, `tools/check_proof_policy.py`, and `.github/workflows/formal-verification.yml` is mandatory before merging and before enabling required status checks**.
- **Repository Configuration Needed**: GitHub branch protection rules, required status checks, and `CODEOWNERS` enforcement cannot be configured from inside a pull request. Maintainers must configure those settings on GitHub (see [verification-threat-model.md](verification-threat-model.md#required-manual-github-configuration)).
- **Host vs Device Contract Split**: Kernel SMT proofs prove memory safety *conditional on* the launch contract enforced by the host grid helpers (`vadd_grid`, `gemm_grid`, `gemm_v2_grid`, `gemm_v3_grid`, `decode_grid`) plus the 64-bit allocator non-wraparound precondition (`base + byte_capacity <= 2^64`). Calling a raw kernel with unchecked arguments bypasses those preconditions.

## Reproduction Commands

### Standard MICA Workflow (no Lean or Z3 required)

```sh
cargo fmt --all -- --check
cargo clippy --workspace --exclude mica-py --all-targets -- -D warnings
cargo test --locked --workspace --exclude mica-py
uv sync --locked --extra dev
uv run python -m tools.check_binding
uv run maturin develop --release
MICA_REQUIRE_LLVM=1 uv run pytest -ra
uv run python -m inference_bench.bench_mi300x --target gfx942 --dry-run
uv run python -m inference_bench.bench_mi300x --target gfx950 --dry-run
```

### Full Formal Verification Workflow (with Lean 4 `v4.37.1` and `z3-solver`)

```sh
uv sync --locked --extra dev --extra verify
uv run maturin develop --release

# 1. Lean 4 build, theorem lock, axiom audit, and concrete layout checker
(cd formal/lean && lake build && lake env lean Mica/AuditAxioms.lean)

# 2. Full formal verification CLI (Lean + Z3 Address + Rust RegAlloc + Certificates)
uv run mica verify --all --json -o formal/artifacts/verification_report.json

# 3. Anti-reward-hacking proof policy audit
uv run python -m tools.check_proof_policy --report formal/artifacts/verification_report.json

# 4. Negative mutation and counterexample suite
uv run python -m tools.run_formal_mutants

# 5. Formal pytest suites
uv run pytest tests/test_formal_layout.py tests/test_formal_address.py tests/test_formal_regalloc.py tests/test_formal_negative.py -ra
```
