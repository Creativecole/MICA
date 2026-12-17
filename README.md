# cdna-kit

**An instruction-level Python DSL, deterministic Rust compiler, static Layout/Swizzle algebra, and pure-Rust ELF64 `.co` binary auditor for AMD CDNA 3 (`gfx942` / MI300X) and CDNA 4 (`gfx950` / MI350X & MI355X) GPUs.**

`cdna-kit` separates scheduling control from mechanical error-prone compiler bookkeeping:

- **What you write is what executes**: instructions remain in the exact order emitted. The compiler never reorders, fuses, silently spills to scratch, or alters user schedules.
- **Deterministic Rust backend (`#![forbid(unsafe_code)]`)**: handles aligned physical register allocation (`v`/`s`/`a`), CFG-accurate `s_waitcnt` lowering, minimal CDNA manual wait-state (`s_nop`) insertion, static LDS race proofs, and native ELF64 `.co` emission.
- **Independent verification & mutation testing**: a completely separate assembly wait verifier parses rendered `.s` output from scratch without sharing compiler lowering state, cross-checked by automated negative-control mutants.
- **Standalone ELF64 `.co` binary & FlyDSL inline-asm auditor**: embeds table-driven CDNA 3 (`gfx942`, 1,487 entries) and CDNA 4 (`gfx950`, 1,586 entries) decoders generated from AMD's official MIT-licensed Machine-Readable GPU ISA XML covering all 20 CDNA encoding families (`SOP*`, `SMEM`, `VOP1/2/C/3/3SD/3P/3PX2`, `DPP16`, `SDWA`, `DS`, `MUBUF`, `MTBUF`, `FLAT`/`GLOBAL`/`SCRATCH`) without requiring external `llvm-objdump`. Parses external `.co` binaries, `__CLANG_OFFLOAD_BUNDLE__` archives, 64-byte AMDHSA descriptors, MessagePack `NT_AMDGPU_METADATA`, entire `.co` directories, and FlyDSL/MLIR inline-asm sources (`.py`/`.json`) to catch uncovered `vmcnt`/`lgkmcnt` waits, WAW late-return overwrites, missing `m0 -> LDS DMA` wait states, >4 GiB 32-bit address wraparound, truncating conversions, and VGPR spills.

## Architecture

| Crate / Module | Responsibility |
|---|---|
| `crates/cdna-isa` | `gfx942` & `gfx950` hardware specs, unified VGPR+AGPR occupancy equations, full XML-driven CDNA 3/4 table decoder (all 20 encoding families), `.s` / `llvm-objdump` parser, reversible core encoder |
| `crates/cdna-ir` | Immutable instruction IR, CFG `Snapshot`, structured diagnostics (`Diag`) |
| `crates/cdna-passes` | Interference-graph aligned regalloc, CFG `s_waitcnt` lowering + independent assembly verifier, CDNA Section 4.5 hazard insertion/auditing, static LDS race / 4 GiB / truncation checks |
| `crates/cdna-codegen` | Deterministic compilation pipeline, AMDHSA `.s` renderer, native ELF64 `.co` emitter, external `clang`/`llvm-mc` + `ld.lld` driver |
| `crates/cdna-audit` | Pure-Rust ELF64 `.co` reader, zero-dependency MessagePack parser, static instruction-mix & bug auditor |
| `crates/cdna-py` | Conversion-only PyO3 extension (mechanically enforced by `tools/check_binding.py`) |
| `python/cdna_kit` | Python DSL (`Builder`, `KernelDef`, `Args`), static `Layout` & XOR `Swizzle` LDS bank-conflict prover, HIP ctypes runtime, `rocprofv3` Roofline analyzer, auditor CLI |
| `kernels/` | Optimization ladder: `vadd` → `gemm_v1_naive` → `gemm_v2_lds_mfma` → `gemm_v3_swizzle_db` (0-bank-conflict ping-pong double-buffered MFMA) + `decode_gemv` |
| `inference_bench/` | Batch-aware LLM Prefill/Decode dispatcher (`LinearDispatcher`, supporting deterministic batch-invariant mode) and MI300X benchmark runner |
| `tools/` | `isagen.py` (regenerates `crates/cdna-isa/data/{gfx942,gfx950}/isa_table.json` from AMD ISA XML), `check_binding.py` (mechanical PyO3 boundary gate) |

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

### Audit External `.co` Binaries, Directories, Disassembly, or FlyDSL Inline-ASM

```bash
# Single .co binary (native XML-driven CDNA3/CDNA4 binary decoder, no llvm-objdump required)
uv run python -m cdna_kit.audit path/to/kernel.co

# Batch-scan an entire directory of .co / .s files (CI mode with --fail-on-error)
uv run python -m cdna_kit.audit path/to/co_dir/ --fail-on-error

# Scan FlyDSL / MLIR inline-asm .py or .json kernel packages for m0/waitcnt/hazard bugs
uv run python -m cdna_kit.audit path/to/flydsl_kernels/ --scan-flydsl

# Regenerate embedded CDNA 3/4 decode tables from AMD's official GPUOpen ISA XML archive
uv run python -m tools.isagen path/to/AMD_GPU_MR_ISA_XML_2025_09_05.zip
```

## License

Apache License, Version 2.0. See [NOTICE](NOTICE) for third-party MIT-licensed AMD GPU ISA XML data attribution.
