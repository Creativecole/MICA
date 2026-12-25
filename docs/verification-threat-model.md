# Verification Threat Model and Trusted Computing Base

This document defines the threat model for MICA's formal verification infrastructure, enumerates every component in the Trusted Computing Base (TCB), lists known holes and unproved boundaries, and specifies the repository controls needed to prevent reward hacking and specification gaming.

## Threat Model

We consider two primary classes of failure when code is authored or edited (including by automated agents):

1. **Accidental Compiler or Kernel Bugs**: off-by-one address overflows, 32-bit multiply wraparound past 4 GiB, signed 24-bit multiply truncation, wrong carry flag sources (`s_add_i32` + `s_addc_u32`), aliased XOR swizzles, underestimated LDS buffer sizes, overlapping register intervals across loop backedges, partial-write clobbering, and early reuse of in-flight async load destinations.
2. **Specification Gaming / Reward Hacking**:
   - Weakening theorem statements, adding vacuous/contradictory preconditions, or converting obligations into axioms (`sorry`, `admit`, `axiom`, `native_decide` / `Lean.ofReduceBool`).
   - Treating SMT `UNKNOWN`, `TIMEOUT`, `UNSUPPORTED`, or missing solver tools as passing.
   - Silently shrinking legal input domains or adding kernel allowlists/exceptions to hide failures.
   - Having a compiler pass declare itself valid (e.g., `regalloc.rs` checking its own liveness sets or peak report).
   - Verifying a toy mathematical model disconnected from the actual compiled IR or `python/mica/layout.py`.
   - Accepting forged or stale JSON proof certificates without recomputing cryptographic bindings against live artifacts.
   - Editing tests, specifications, checkers, or CI workflow files in the same pull request to make a broken implementation pass.

We do **not** defend against a compromised build host, malicious Rust/Python/Lean/Z3 binaries, or an attacker with repository administrator privileges who disables branch protection.

## Trusted Computing Base (TCB)

If every component below is sound, then a passing verification run guarantees the stated properties within their documented domains:

| Component | Role in TCB | Exposure / Mitigation |
| --- | --- | --- |
| **Lean 4 kernel (`v4.37.1`)** | Type-checks every theorem in `formal/lean/Mica/` and audits transitive axioms. | Upstream proof-assistant kernel; pinned via `formal/lean/lean-toolchain`. Only `{propext, Classical.choice, Quot.sound}` permitted; `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, and custom axioms are rejected. |
| **`Mica/SpecLock.lean` & `Mica/AuditAxioms.lean`** | Locks all 48 required theorem types AND 14 core specification definition bodies via kernel definitional equality (`isDefEq`) and verifies axiom sets. | Small, human-readable files in the protected surface. |
| **Z3 (`z3-solver==4.16.0.0`)** | Discharges BitVec SMT safety queries (`Pre ∧ ¬Safe == UNSAT`) and checks precondition satisfiability (`Pre == SAT`). | Pinned in `pyproject.toml` and `uv.lock`; solver errors/timeouts/unknowns fail closed. |
| **`crates/mica-verify`** | Independently validates register allocation `(virtual_ir, physical_ir, report)` with zero dependency on `crates/mica-passes`. | Core soundness invariants mirrored and proved in `Mica/RegAlloc.lean`; continuously attacked by 14 mutation classes in CI. |
| **`python/mica/verify_address.py`** | Lifts compiled physical IR to Z3 BitVec constraints and verifies inductive loop invariants. | Small, explicit instruction semantics table; unknown instructions or unmodeled control flow return `UNSUPPORTED` (fail-closed); validated by 13+ negative counterexample tests with concrete replay. |
| **`crates/mica-ir` & `crates/mica-isa` op tables** | Defines IR schema, target register limits (`gfx942`/`gfx950`), and canonical op classes/queues. | Shared read-only schema; ISA tables generated from AMD machine-readable XML specs and cross-checked with LLVM 22 tests. |
| **SHA-256 (`sha2` / `hashlib`)** | Binds Proof-Carrying Artifacts to exact canonical inputs. | Standard cryptographic hash; prevents stale certificate reuse, never substitutes for live checking. |
| **CDNA Hardware Model** | Models MUBUF bounds suppression, LDS bank striping, 24-bit multiply semantics, and AMDHSA ABI registers. | Documented assumption; confirmed by LLVM 22 tests and opt-in ROCm GPU tests, not formally proved against silicon microarchitecture. |
| **`crates/mica-passes/src/rewrite/equiv.rs`** | Independently verifies binary rewrites (`mica verify --equivalence`) over ELF non-kernel byte equality, CFG blocks/edges/terminators, FIFO non-sync instruction multisets, register/special/fence/alias dependency edges via `equiv_indep.rs` and `equiv_alias.rs`, and wait/hazard audits. | Uses XML ISA operand directions (`equiv_indep.rs`) and a separate conservative alias checker (`equiv_alias.rs`) with zero shared dependency/alias code from the optimizer. Checks basic-block multiset preservation only; does not prove cross-block non-sync instruction motion, dead-code elimination, or silicon timing. |

## Untrusted Components (Explicitly Checked)

- `crates/mica-passes/src/regalloc.rs`: allocation heuristic, liveness sets, interference graph, and pressure reports are untrusted and independently re-derived by `crates/mica-verify`.
- `crates/mica-passes/src/checks.rs`: heuristic lint pass; never accepted as a formal memory-safety proof.
- `python/mica/layout.py`: runtime layout/swizzle implementation; cross-checked against the Lean-verified certificate checker (`lake exe mica-layout-check`) and differential test suites.
- `kernels/*.py`: kernel builders; compiled physical IR is checked directly by Z3 and `mica-verify`.

## Protected Verification Surface

Changes to any file below can weaken verification guarantees and must require human maintainer review:

- `formal/specs/`
- `formal/lean/Mica/`
- `formal/lean/lean-toolchain`
- `crates/mica-verify/`
- `crates/mica-audit/src/elf.rs`
- `crates/mica-audit/src/bundle.rs`
- `crates/mica-isa/src/table.rs`
- `crates/mica-passes/src/flow.rs`
- `crates/mica-passes/src/rewrite/equiv.rs`
- `crates/mica-passes/src/rewrite/equiv_cross.rs`
- `crates/mica-passes/src/rewrite/equiv_indep.rs`
- `crates/mica-passes/src/rewrite/equiv_alias.rs`
- `crates/mica-passes/src/rewrite/repair.rs`
- `crates/mica-passes/src/rewrite/dep.rs`
- `crates/mica-passes/src/rewrite/alias.rs`
- `crates/mica-passes/src/waitcnt.rs`
- `crates/mica-passes/src/waitcnt/fast.rs`
- `crates/mica-passes/src/hazards.rs`
- `crates/mica-passes/src/hazards/incremental.rs`
- `crates/mica-codegen/src/roundtrip.rs`
- `crates/mica-py/src/verifier.rs`
- `python/mica/verify_address.py`
- `python/mica/verify_address_extra.py`
- `python/mica/verify_address_kernels.py`
- `python/mica/verify_artifact.py`
- `python/mica/verify_regalloc.py`
- `python/mica/verify_cli.py`
- `tools/check_proof_policy.py`
- `tools/verify_formal.py`
- `tools/run_formal_mutants.py`
- `tests/test_formal_layout.py`
- `tests/test_formal_address.py`
- `tests/test_formal_regalloc.py`
- `tests/test_formal_negative.py`
- `.github/workflows/formal-verification.yml`
- `.github/workflows/ci.yml`

## What Repository Code Can and Cannot Guarantee

### Enforced by Repository Code and CI
- Lean kernel rejects `sorry`, `admit`, custom axioms, `native_decide` (`Lean.ofReduceBool`/`Lean.trustCompiler`), and weakened theorem types relative to `SpecLock.lean`.
- `tools/check_proof_policy.py` fails closed on missing theorems, unapproved axioms, vacuous SMT preconditions, `UNKNOWN`/`TIMEOUT`/`UNAVAILABLE`/`UNSUPPORTED` statuses, or missing kernel/target coverage.
- `tools/run_formal_mutants.py` confirms that negative controls (regalloc mutants, SMT counterexamples, certificate tampering, solver unavailable/timeout paths) actually fail.
- `tools/check_proof_policy.py --diff-base <base-ref>` flags any PR modifying protected verification files.

### Cannot Be Enforced by a PR Against Itself
- A pull request that modifies both an implementation and the policy scripts / workflow files in the same branch can bypass checks run from the PR head.
- Therefore, repository scripts are only effective against specification gaming when combined with GitHub repository controls that a PR cannot alter.

### Required Manual GitHub Configuration

Maintainers should configure the following settings directly in GitHub after reviewing and merging this initial trust baseline:

1. **Protected `main` branch**: disallow force pushes, require pull requests before merging, and require at least one approving review from a code owner.
2. **Required Status Checks** on `main`: require all PR jobs in `.github/workflows/ci.yml` and `.github/workflows/formal-verification.yml`:
   - `spec-and-policy-check`
   - `lean-build-and-axiom-audit`
   - `smt-address-verification`
   - `regalloc-translation-validation`
   - `negative-mutation-tests`
   - `proof-artifact-consistency`
   - `existing-regression-tests`
3. **`CODEOWNERS`**: add a `.github/CODEOWNERS` file mapping the protected verification surface above to trusted human maintainers and enable "Require review from Code Owners".
4. **Trusted Baseline Policy Check (Optional Hardening)**: for PRs touching protected files, run `check_proof_policy.py` from the trusted `main` commit in a separate workflow or require explicit maintainer sign-off via GitHub environment rules.

## Known Holes and Unverified Boundaries

1. **Initial Trust Baseline**: This branch creates the first version of all formal specifications, locked theorem statements, and policy checkers. Human reviewers must audit `SpecLock.lean`, `AuditAxioms.lean`, `verify_address.py`, and `crates/mica-verify` line by line before trusting future automated edits against them.
2. **Python DSL Frontend Lowering**: Proofs operate on the compiled IR JSON / physical IR, not Python AST semantics. A bug in `python/mica/dsl.py` that emits different IR than a developer intended is checked at the IR level, not against Python source intent.
3. **Host Launcher Preconditions**: Kernel address safety proofs assume the host invokes each kernel with arguments satisfying the declared launch contract (`vadd_grid`, `gemm_grid`, `gemm_v2_grid`, `gemm_v3_grid`, `decode_grid`) and valid non-wrapping 64-bit GPU pointers (`base + byte_capacity <= 2^64`).
4. **LDS Bank Model vs Silicon**: Lean proofs establish zero bank conflicts under the documented phase/bank model (`4B` bank width, contiguous lane phases, exact dword broadcast deduplication). Real CU bank-conflict counts require `rocprofv3` hardware counters.
5. **ELF64 Machine Code Equivalence**: Native encoding/decoding is checked by bit-for-bit roundtrip tests and LLVM 22 differential tests, not a machine-checked compiler backend theorem.
6. **Floating-Point Semantics**: Functional numerical equivalence of FP32/BF16 arithmetic and MFMA accumulation is outside Phase 1 formal verification and remains covered by CPU reference tests and ROCm GPU tests.
