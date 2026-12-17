# cdna-kit

**An instruction-level Python DSL, deterministic Rust compiler, static Layout/Swizzle algebra, and pure-Rust ELF64 `.co` binary auditor for AMD CDNA 3 (`gfx942` / MI300X) and CDNA 4 (`gfx950` / MI350X & MI355X) GPUs.**

`cdna-kit` separates scheduling control from mechanical error-prone compiler bookkeeping:

- **What you write is what executes**: instructions remain in the exact order emitted. The compiler never reorders, fuses, silently spills to scratch, or alters user schedules.
- **Deterministic Rust backend (`#![forbid(unsafe_code)]`)**: handles aligned physical register allocation (`v`/`s`/`a`), CFG-accurate `s_waitcnt` lowering, minimal CDNA manual wait-state (`s_nop`) insertion, static LDS race proofs, and native ELF64 `.co` emission.
- **Independent verification & mutation testing**: a completely separate assembly wait verifier parses rendered `.s` output from scratch without sharing compiler lowering state, cross-checked by automated negative-control mutants.
- **Standalone ELF64 `.co` binary auditor**: parses external AMDGPU code objects (including `__CLANG_OFFLOAD_BUNDLE__` archives), 64-byte AMDHSA kernel descriptors, and MessagePack `NT_AMDGPU_METADATA` without external tools to flag uncovered `vmcnt`/`lgkmcnt` waits, WAW late-return overwrites, missing `m0 -> LDS DMA` wait states, >4 GiB 32-bit address wraparound, truncating conversions, and VGPR spills.

## Architecture

| Crate / Module | Responsibility |
|---|---|
| `crates/cdna-isa` | `gfx942` & `gfx950` hardware specs, unified VGPR+AGPR occupancy equations, canonical instruction table, `.s` / `llvm-objdump` parser, reversible machine-code codec |
| `crates/cdna-ir` | Immutable instruction IR, CFG `Snapshot`, structured diagnostics (`Diag`) |
| `crates/cdna-passes` | Interference-graph aligned regalloc, CFG `s_waitcnt` lowering + independent assembly verifier, CDNA Section 4.5 hazard insertion/auditing, static LDS race / 4 GiB / truncation checks |
| `crates/cdna-codegen` | Deterministic compilation pipeline, AMDHSA `.s` renderer, native ELF64 `.co` emitter, external `clang`/`llvm-mc` + `ld.lld` driver |
| `crates/cdna-audit` | Pure-Rust ELF64 `.co` reader, zero-dependency MessagePack parser, static instruction-mix & bug auditor |
| `crates/cdna-py` | Conversion-only PyO3 extension (mechanically enforced by `tools/check_binding.py`) |
| `python/cdna_kit` | Python DSL (`Builder`, `KernelDef`, `Args`), static `Layout` & XOR `Swizzle` LDS bank-conflict prover, HIP ctypes runtime, `rocprofv3` Roofline analyzer, auditor CLI |
| `kernels/` | Optimization ladder: `vadd` → `gemm_v1_naive` → `gemm_v2_lds_mfma` → `gemm_v3_swizzle_db` (0-bank-conflict ping-pong double-buffered MFMA) + `decode_gemv` |
| `inference_bench/` | Batch-aware LLM Prefill/Decode dispatcher (`LinearDispatcher`, supporting deterministic batch-invariant mode) and MI300X benchmark runner |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROOFLINE_GUIDE.md](docs/ROOFLINE_GUIDE.md) for detailed design invariants and MI300X measurement methodology.

## Quickstart

### Build & Verify (CPU-only host supported)

```bash
# Rust workspace checks and unit tests
cargo fmt --all -- --check
cargo clippy --workspace --exclude cdna-py --all-targets -- -D warnings
cargo test --workspace --exclude cdna-py

# Build Python native extension and run full test + mutation suite
uv sync --extra dev
uv run python -m tools.check_binding
uv run maturin develop --release
uv run pytest
```

### Offline Compile, Emit `.co`, Audit & Batch Dispatch Sweep

```bash
uv run python -m inference_bench.bench_mi300x --target gfx942 --dry-run
```

### Audit Any External `.co` Binary or `llvm-objdump` Listing

```bash
uv run python -m cdna_kit.audit path/to/kernel.co --target gfx942
uv run python -m cdna_kit.audit path/to/disasm.s  --target gfx950
```

## License

Apache License, Version 2.0.
