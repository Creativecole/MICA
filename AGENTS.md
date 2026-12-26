# Working on MICA

For people and agents changing MICA. User-facing installation and CLI usage are in [README.md](README.md).

```text
Python DSL (python/mica, kernels/)
  -> mica-ir -> mica-passes (waits, regalloc, hazards, audit)
  -> mica-codegen (native ELF64 .co or LLVM 22/24)
  -> mica-audit | mica-emu (Wave64 CPU) | mica-passes/rewrite (+ equiv.rs)
```

Python authors kernels and orchestrates tools. Rust implements IR snapshots, ISA tables, passes, codegen, binary auditing, Wave64 emulation, and independent register-allocation validation.

## Layout

| Path | What |
| --- | --- |
| `crates/mica-isa` | AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) ISA tables, decoder, native encoder, and target specs. |
| `crates/mica-ir` | Immutable IR schema and `Snapshot` CFG builder. |
| `crates/mica-passes` | Wait lowering/verification, regalloc, hazard padding, static checks, compiler schedule, and `rewrite/` binary optimizer + `equiv.rs`. |
| `crates/mica-codegen` | AMDHSA assembly/metadata rendering, native ELF64 emitter, roundtrip verifier, and optional LLVM driver. |
| `crates/mica-audit` | ELF64 and uncompressed Clang offload bundle parser plus static `.co` / `.s` auditor. |
| `crates/mica-emu` | CPU Wave64 interpreter with reverse and seeded replay, FP32 rounding/denorm modes, MFMA/MX models, and tracing. |
| `crates/mica-verify` | Independent register-allocation translation validator (zero dependency on `mica-passes`). |
| `crates/mica-py` | PyO3 binding layer only; no compiler logic or business branching. |
| `python/mica` | DSL (`dsl.py`, `_control_flow.py`, `ops.py`), layouts, 2D tiles & lazy offsets (`tile.py`), CDNA MFMA/copy atoms (`atoms.py`), primitives (`primitives.py`), autotuner (`autotune.py`), compiler API, HIP runtime, `mica` CLI (`audit.py`, `binary.py`, `verify_cli.py`) and Z3 address verification (`verify_address.py` and `address/`). |
| `kernels/` | 13 native CDNA kernels: `vadd`, `gemm_v1..v5`, `decode_gemv`, `flash_attention`, `paged_attention`, `rmsnorm`, `rope`, `swiglu`, `moe_topk_router`. |
| `inference_bench/` | Optional PyTorch linear op (`linear.py`), MI300X dry-run sweep, and `rocblas.cpp` / `hipblaslt.cpp` harnesses. |
| `formal/` | Lean 4 layout/swizzle/regalloc proofs (`formal/lean`), spec locks (`formal/specs`), and negative fixtures. |
| `tests/` | Unit, LLVM 22/24, property, mutation, formal, emulation, AITER regression, and binary rewrite fuzz suites. |
| `tools/` | `check_binding`, `check_proof_policy`, `check_co_compat`, `run_emu_diff`, `run_aiter_*`, `optimize_waits_eval`, `bench_rewrite`, `bench_compile`, `mi300x`. |

## Docs

| Doc | What |
| --- | --- |
| `docs/README.md` | Documentation index and reading guide. |
| `docs/architecture.md` | Core compiler invariants, compilation pipeline, crate layering, and executable laws. |
| `docs/kernels.md` | Native compilation, all 13 kernel specs/contracts, roundtrip/audit CLI, optional PyTorch/hipBLASLt harnesses, and ROCm GPU tests. |
| `docs/emulation.md` | Wave64 CPU execution model, `check_async` replay, arithmetic models, tracing, 80-binary compatibility, and AITER regressions. |
| `docs/binary-rewrite.md` | Binary rewrite pipeline, alias/DAG/NOP passes, equivalence verifier, fuzzing, and CPU evaluation commands. |
| `docs/formal-verification.md` | Verification taxonomy, Lean 4 / Z3 / `mica-verify` specs, and exit codes. |
| `docs/verification-threat-model.md` | Threat model, TCB components, untrusted passes, and protected verification surface. |
| `docs/roofline-guide.md` | MI300X preflight, validation, timing protocol, `rocprofv3` counters, and roofline inputs. |

## Build and Test

```sh
cargo fmt --all -- --check
cargo clippy --workspace --exclude mica-py --all-targets -- -D warnings
cargo test --locked --workspace --exclude mica-py
env -u CONDA_PREFIX uv run --no-sync maturin develop --locked --release
uv run --no-sync python -m tools.check_binding
uv run --no-sync python -m tools.check_proof_policy --skip-lean-kernel
uv run --no-sync python -m tools.bench_compile --check --target gfx942
uv run --no-sync pytest -ra
```

- Unset `CONDA_PREFIX` when running `maturin develop` inside an environment where Conda is active.
- Run `uv run --no-sync python -m tools.check_proof_policy` (without `--skip-lean-kernel`) when Lean 4 is installed.
- CI uses LLVM 22 for the full suite and LLVM 24 for differential tests. Set `MICA_LLVM_BIN` to the directory containing `llvm-mc`, `llvm-objdump` and `ld.lld` to select one installation. An explicit directory or `MICA_REQUIRE_LLVM=1` makes missing tools fail the relevant tests.
- Optional suites: `MICA_AITER_CACHE=<dir> uv run --no-sync pytest tests/test_aiter_regression.py tests/test_mi300x_validation.py -ra` and `uv run --with torch python -m pytest tests/test_linear.py -ra`.

## Invariants

- `crates/mica-py` must pass `tools.check_binding` (`tools/binding-check`): flat layout, no business loops/branches, max 40 lines per function and 400 per file.
- `crates/mica-verify` must keep zero dependency on `crates/mica-passes` (checked in CI via `cargo tree --locked -p mica-verify`).
- Structural laws (exact crate DAG, minimal third-party dep allowlist, zero `unsafe`, zero `todo!`/`unimplemented!`/`dbg!`/`println!` in library crates, `mod.rs`-free layout, stdlib-only Python core, import latency/purity, shrink-only file-size ratchets in `tests/budgets.toml`) and executable docs (including bidirectional kernel/doc inventory checks) are enforced by `tests/test_architecture.py` and `tests/test_docs.py`.
- Keep lasting constraints here, external requirements beside code, and executable invariants in tests. Get explicit user approval before creating new freeform Markdown docs.
- Library crates return typed `Result` / `Diag` errors on untrusted inputs (never panic on malformed ELF, assembly, or IR). Diagnostics use concise, lowercase, actionable text with no host paths.
- Keep private host paths, session labels, and internal notes out of code, docs, fixtures, and commits.
- The default compiler path never reorders, fuses, or silently spills instructions; binary reordering lives exclusively under `crates/mica-passes/src/rewrite/` and is gated by `equiv.rs` and wait/hazard checks.
- Changes under `protected_paths` in `formal/specs/coverage_manifest.json` require human maintainer review. The manifest also defines both proof digests. Run `tools.check_proof_policy --diff-base origin/main` to flag committed changes.
- Keep CPU validation distinct from hardware validation. MI300X GPU correctness, `mica benchmark --gpu` timings, and hardware stall counts remain `NOT_RUN` / unverified until executed on physical hardware.
