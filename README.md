# MICA

**Machine Instruction Compiler & Analyzer for AMD CDNA GPUs**

MICA compiles an instruction-level Python DSL to AMDGPU assembly and inspects compiled kernels for missing waits, instruction hazards, and selected address and resource issues. The Rust backend targets CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`). Compilation and static analysis run on a CPU.

**Status** — Experimental. The test suite compares five examples on both architectures against LLVM. GPU execution and numerical accuracy require separate hardware tests. GEMM v1 is an FP32 baseline with CPU reference checks and an opt-in ROCm test. GEMM v2 and v3 have CPU coverage for full BF16 tiles. FP32 decode GEMV has CPU checks for batched output indexing, tail loads and wave reductions. GPU correctness and throughput remain unverified.

## Quickstart

From the repository root, install [uv](https://docs.astral.sh/uv/) and a [Rust toolchain](https://rustup.rs/) with Cargo and a native linker. The workspace requires Rust 1.86+ and Python 3.12+.

```sh
uv sync --locked --extra dev
uv run maturin develop --release
uv run python -c "from mica import compile; from kernels.vadd import build_vadd; compile(build_vadd()).save_co('vadd.co')"
uv run mica vadd.co --strict
```

The last command should report `vadd_f32` on `Gfx942` with status `PASS`. This checks the binary with MICA's static rules. It does not execute the kernel. The example builders in `kernels/` are part of the source checkout.

## Verify a bit-for-bit round trip

Start with `vadd.co` from the quickstart or a supported AMDGPU ELF. These commands use the native Rust decoder and encoder. LLVM and GPU hardware are optional for this workflow.

```sh
uv run mica disasm vadd.co -o vadd.disasm.s
uv run mica reencode vadd.disasm.s -o vadd.text.bin
uv run mica roundtrip vadd.co --json -o vadd.rebuilt.co
```

- `disasm` prints a verified listing to stdout unless you supply `-o`. It reconstructs branch labels and keeps explicit `s_code_end` padding.
- `reencode` reads just that listing, including its target header, and writes raw machine code. It accepts canonical MICA listings. It rejects unsupported directives and noncanonical instructions.
- `roundtrip` compares every byte of the entire executable `.text` section after native reassembly. With `-o`, it inserts the reassembled bytes into the original ELF layout, preserving all other bytes, including descriptors, symbols and metadata. The resulting file must match the input. This verifies the code bytes independently. It does not recover the original Python DSL or regenerate ELF metadata.

The ELF commands read the architecture from `e_flags`. Use `--target gfx942` or `--target gfx950` to require a match. The input must contain a single nonempty, uncompressed executable section named `.text`. Use a standalone ELF, outside any offload bundle. Unsupported encodings, invalid direct branch destinations, byte mismatches and existing output paths return exit code 2. There is no raw-byte fallback. The decoder covers more instructions than the native encoder, so an audit can succeed while strict reassembly refuses the same file.

```python
from pathlib import Path
from mica import reencode_text, roundtrip_co

original = Path("vadd.co").read_bytes()
result = roundtrip_co(original)
assert reencode_text(result.assembly) == result.text
assert result.rebuilt == original
```

[Native tests](tests/test_roundtrip.py) exercise all five examples on both targets with an empty tool search path. [LLVM tests](tests/test_code_objects.py) also assemble the exported listings independently and exercise the CLI on externally linked files.

## Audit kernels

```sh
uv run mica path/to/kernel.co --json
uv run mica path/to/kernel.s --target gfx950
uv run mica path/to/bundle.co --target gfx942 --strict
uv run mica path/to/directory --strict
uv run mica path/to/flydsl --scan-flydsl
```

The CLI also runs as `python -m mica.audit`. For uncompressed Clang offload bundles, specify `--target` to select the first matching architecture. Feature suffixes do not affect selection. Directory scans include `.co`, `.s` and `.asm`. Add `--scan-flydsl` for inline assembly in Python and JSON. The scanner uses static extraction and cannot resolve every dynamically generated string.

| Mode | Exit behavior |
| --- | --- |
| Default | Print findings. Input errors return 2. |
| `--fail-on-error` | Return 1 for error findings and 2 for incomplete decoding. |
| `--strict` | Also return 2 for an empty scan or a report with no instructions. Recommended for CI. |

Unknown mnemonics, unresolved branch targets and nonconvergent wait analysis make the report incomplete. Use labels for DSL branches because inserting waits changes byte distances. Assembly audits also accept numeric SOPP displacements when instruction boundaries are known. Warnings remain visible without failing CI. An unsupported encoding can produce an `INCOMPLETE` report with zero findings. Review decode coverage alongside findings.

## Compile and inspect

```python
from kernels.vadd import build_vadd
from mica import compile

kernel = compile(build_vadd(target="gfx942", wgsize=256))
print(kernel.summary)
kernel.save_asm("vadd.s")
kernel.save_co("vadd.co")
print(kernel.audit()["findings"])
```

- `emit_co()` uses the native Rust encoder and ELF writer. It supports a subset of the instructions the auditor can decode.
- `emit_llvm()` uses AMDGPU-enabled Clang or `llvm-mc`, then `ld.lld`. Put the toolchain on `PATH`. This is the default path for `HipModule.from_compiled()`. Use `native=True` to test native loading explicitly.
- `vadd_grid(n, wgsize)` in [kernels/vadd.py](kernels/vadd.py) checks the 32-bit buffer limits, including lanes in the final workgroup.

## FP32 GEMM baseline

[The v1 kernel](kernels/gemm_v1_naive.py) computes row-major C[M,N] = A[M,K] × B[K,N]. Each lane accumulates one output using separate FP32 multiply and add instructions. The Y workgroup selects the row. The X workgroup and lane select the column. A bounded C descriptor suppresses stores past N.

```python
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from mica import compile

m, n, k = 5, 259, 9
grid = gemm_grid(m, n, k)  # (2, 5, 1)
kernel = compile(build_gemm_v1_naive(target="gfx942"))
print(kernel.summary)
```

Use positive dimensions with M ≤ 65,535. A and B accept padded rows. Pass the same byte strides to `gemm_grid` and the kernel arguments (`lda_bytes=4*k` and `ldb_bytes=4*n` for contiguous inputs). C must be contiguous. Use the same workgroup size for the grid and builder. The helper checks that the B span and padded lane offsets fit 32 bits. A and C use 64-bit row addresses.

[The CPU test](tests/test_gemm_v1.py) interprets the emitted assembly for small, exactly representable inputs and compares each store with NumPy. It exercises K tails, partial workgroups and addresses crossing 4 GiB. It does not model hardware scheduling or floating-point edge cases. Run the ROCm tests below before benchmarking.

## BF16 GEMM with LDS and MFMA

[Version 2](kernels/gemm_v2_lds_mfma.py) computes `A @ B.T` with contiguous BF16 inputs shaped `[M,K]` and `[N,K]` and contiguous FP32 output `[M,N]`. Each 256-thread workgroup stages 8 KiB in LDS per K iteration. Four wave64s each produce 16 rows and 64 columns.

```python
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from mica import compile

m, n, k = 128, 192, 96
grid = gemm_v2_grid(m, n, k)  # (3, 2, 1)
kernel = compile(build_gemm_v2_lds_mfma(target="gfx942"))
```

Call `gemm_v2_grid` before launching. Pass the same M and N with `k_iters=k//32` and `stride_bytes=2*k`. M and N must be positive multiples of 64 and K a positive multiple of 32. Pad inputs and crop the output for other shapes. The helper checks the grid, signed 24-bit multiply operands and the 32-bit buffer limit (each tensor must be smaller than 4 GiB). The raw kernel assumes these conditions. Binary audits report `AddrOverflow32` because the host checks are outside the code object.

[The workgroup tests](tests/test_gemm_v2.py) simulate the emitted instructions on small integer inputs, check LDS coverage and unique output stores, and compare against NumPy. GPU tests are required to verify instruction timing and device behavior.

## Double-buffered BF16 GEMM

[Version 3](kernels/gemm_v3_swizzle_db.py) uses the same contiguous BF16 `A[M,K]` and `B[N,K]` layout and FP32 output as v2. Call `gemm_v3_grid(m, n, k)` with positive multiples of 128. Pass `k_pairs=k//128` and `stride_bytes=2*k`. Each pair covers two 64-element K stages. The grid orders N before M. The offline dispatcher reports the required padded shape. Callers must zero-pad inputs and crop outputs themselves. Always validate the padded dimensions before launch because each buffer must fit a 32-bit descriptor.

Four waves compute a 128×128 tile. The prologue fills the first 32 KiB buffer. In steady state, the kernel issues 32 DMA instructions to the other buffer and executes 64 MFMA instructions before waiting for DMA completion and synchronizing the workgroup. The final stage uses the last prefetched tile without reading beyond K. [The tests](tests/test_gemm_v3.py) check this ordering and simulate the emitted instructions for one and three K pairs.

For each 128-byte LDS row, the kernel XORs the 8-byte chunk index with the low four row bits. It permutes the global source for the fixed DMA destinations and applies the same mapping on reads. The dry run models `ds_read_b64` with contiguous groups of 16 lanes for 32 banks and 32 lanes for 64 banks. Under those assumptions, the worst conflict factor falls from 16 to 1 on gfx942 and from 8 to 1 on gfx950.

The two buffers consume 64 KiB of LDS per workgroup. The occupancy model estimates one resident workgroup per CU on gfx942 and two on gfx950. Instruction order permits overlap, while real bank conflicts, latency hiding and speedup require [hardware profiling](docs/ROOFLINE_GUIDE.md).

## FP32 decode GEMV

[The decode kernel](kernels/decode_gemv.py) computes `Y = X @ W.T` for contiguous FP32 tensors shaped `X[M,K]`, `W[N,K]` and `Y[M,N]`. Use one workgroup per output element. Grid X selects the weight row and grid Y selects the batch row.

```python
from kernels.decode_gemv import build_decode_gemv, decode_grid
from mica import compile

m, n, k = 4, 19, 259
grid = decode_grid(m, n, k)  # (19, 4, 1)
kernel = compile(build_decode_gemv(target="gfx942"))
```

The kernel argument order is now `x, w, y, n, row_bytes`. Replace the old `k_chunks` argument with the output column count N and set `row_bytes=4*K`. Rebuild saved code objects and update launchers together. Pass the same `wgsize` and `unroll` to the grid helper and builder. The helper validates complete wave64s, grid limits and padded 32-bit byte offsets. Individual row starts use 64-bit pointer arithmetic.

Each iteration issues coalesced FP32 loads with row bounds for zero-filled tails. Six XOR gather steps reduce each wave. Multi-wave groups synchronize through LDS and combine the wave sums in a fixed order. A four-byte output descriptor limits the store to thread zero. [The CPU tests](tests/test_decode_gemv.py) check load coverage, address carry and the unique output store. The decode and BF16 prefill kernels have different input types. The offline dispatcher only plans the grid and does not convert tensors.

## Validation

```sh
cargo fmt --all -- --check
cargo clippy --workspace --exclude mica-py --all-targets -- -D warnings
cargo test --workspace --exclude mica-py
uv run python -m tools.check_binding
uv run pytest -ra
```

Rebuild with `uv run maturin develop --release` after Rust changes.

The binding checker uses Rust syntax trees and Cargo metadata. Run `cargo run --locked -p mica-binding-check` directly or use the Python entry point above. The first run builds the checker. It does not expand macros.

| Test layer | What it checks |
| --- | --- |
| CPU | Compiler passes, invalid operands, ELF structure, mutation tests, CLI exit codes and VADD and GEMM argument packing |
| LLVM | Machine code bytes, descriptor fields, disassembly boundaries and auditing of linked code objects |
| ROCm | FP32 VADD, GEMM v1, decode GEMV and BF16 GEMM v2 and v3 against PyTorch with output guards |

The [LLVM tests](tests/test_code_objects.py) use AMDGPU-enabled `llvm-mc`, `llvm-objdump` and `ld.lld`. LLVM 22 is the reference assembler. Set `MICA_REQUIRE_LLVM=1` to fail if these tools are missing. Otherwise the comparisons skip when the tools are unavailable.

Use the argument specs returned by `KernelDef.build_ir()["args"]` for `pack_kernargs`. Scalar specs must include their declared `dtype`. Integer arguments reject floats and out-of-range values. Synchronize outstanding work before closing a `HipModule` or leaving its context manager.

For [hardware tests](tests/test_vadd.py), use a ROCm host with a matching PyTorch ROCm build installed in the active environment. Run from the checkout with the MICA extension installed. These examples use a POSIX shell.

```sh
MICA_GPU=gfx942 python -m pytest tests/test_vadd.py tests/test_gemm_v1.py tests/test_gemm_v2.py tests/test_gemm_v3.py tests/test_decode_gemv.py -k gpu -ra
MICA_GPU=gfx942 MICA_NATIVE=1 python -m pytest tests/test_vadd.py tests/test_gemm_v1.py tests/test_gemm_v2.py tests/test_gemm_v3.py tests/test_decode_gemv.py -k gpu -ra
```

Use `gfx950` on a matching device. The tests check the architecture of device 0. All GPU cases skip when `MICA_GPU` is unset.

## Formal verification

Optional formal verification checks layout and XOR swizzle properties in Lean 4, compiled kernel address arithmetic in Z3 BitVec, and physical register assignments in the independent Rust crate `mica-verify`. Standard compilation and auditing do not require Lean or Z3.

```sh
uv sync --locked --extra dev --extra verify
(cd formal/lean && lake build)
uv run mica verify --all --json -o formal/artifacts/full_report.json
uv run python -m tools.check_proof_policy --report formal/artifacts/full_report.json
uv run python -m tools.run_formal_mutants
```

Exit code `0` indicates all requested obligations returned `PROVED` or `CHECKED`; `1` indicates a counterexample, violation, or tampered certificate; `2` indicates unavailable tools, solver timeout/unknown, or unsupported constructs. See [docs/FORMAL_VERIFICATION.md](docs/FORMAL_VERIFICATION.md) for scope, trusted assumptions, and caveats.

## Explore the examples

```sh
uv run python -m inference_bench.bench_mi300x --target gfx942 --dry-run
uv run python -m inference_bench.bench_mi300x --target gfx950 --dry-run
```

The sweep prints static instruction counts, estimated occupancy, modeled LDS reads and dispatch decisions. The model shares the kernel's address parameters and assumes contiguous lane phases. Hardware counters are needed to confirm the result. No GPU timing or throughput measurements are produced.

## Project map

| Path | Responsibility |
| --- | --- |
| [python/mica](python/mica) | DSL, layouts, compiler API, HIP runtime and audit CLI |
| [mica-isa](crates/mica-isa) | AMD ISA tables, decoder, selected native encodings and target specifications |
| [mica-ir](crates/mica-ir) and [mica-passes](crates/mica-passes) | Control flow, register allocation, wait lowering and hazard checks |
| [mica-codegen](crates/mica-codegen) | Assembly, AMDHSA metadata, ELF emission and LLVM driver |
| [mica-audit](crates/mica-audit), [mica-verify](crates/mica-verify) and [mica-py](crates/mica-py) | Binary analysis, independent register allocation validation and PyO3 bindings |
| [formal](formal) | Lean 4 theorems, specification lock, axiom audit and negative counterexample corpus |

See the [architecture](docs/ARCHITECTURE.md), [formal verification](docs/FORMAL_VERIFICATION.md), [verification threat model](docs/VERIFICATION_THREAT_MODEL.md) and [profiling plan](docs/ROOFLINE_GUIDE.md).

## Acknowledgments

Inspired by [rumisle/thin](https://github.com/rumisle/thin).

## License

MICA is licensed under [Apache-2.0](LICENSE). The decoder tables are generated from AMD's MIT-licensed [GPU ISA specifications](https://gpuopen.com/machine-readable-isa/). See [NOTICE](NOTICE) for attribution and license terms.
