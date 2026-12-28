# Kernels, Roundtrip, and Audit

Covers compiling the 13 native CDNA kernels, verifying bit-for-bit ELF `.text` round trips, auditing `.co` / `.s` inputs, running the optional PyTorch operator and hipBLASLt/rocBLAS harnesses, and invoking ROCm hardware tests.

## Compile and Emit

```python
from kernels.vadd import build_vadd
from mica import compile

kernel = compile(build_vadd(target="gfx942", wgsize=256))
print(kernel.summary)
kernel.save_asm("vadd.s")
kernel.save_co("vadd.co")
print(kernel.audit()["findings"])
```

- `emit_co()` uses the native table-driven Rust encoder and `ET_DYN` ELF64 writer across all 20 CDNA 3/4 encoding families (emitting `.dynsym`, `.dynstr`, `.hash`, `.dynamic`, and AMDHSA note/descriptor sections without external `llvm-mc` or `ld.lld`).
- `HipModule.from_compiled(kernel)` now loads the output of `emit_co()` by default. To keep the previous behavior, use `HipModule.from_compiled(kernel, native=False)`. This calls `emit_llvm()` to assemble and link with external LLVM tools. Both paths require the HIP runtime to load the image.
- Use the argument specs from `KernelDef.build_ir()["args"]` with `pack_kernargs`. Scalar specs require their declared `dtype`; integer arguments reject floats and out-of-range values. Synchronize outstanding work before closing a `HipModule` or leaving its context manager.

### Select an LLVM toolchain

CI runs the full suite with LLVM 22 and the AMDGPU differential tests with LLVM 24. To select a version for a single command, point `MICA_LLVM_BIN` at its executable directory. For example, on a Linux installation with versioned LLVM directories, run

```sh
MICA_LLVM_BIN=/usr/lib/llvm-24/bin uv run --no-sync pytest -ra tests/test_code_objects.py
```

With this setting, `emit_llvm()` uses `llvm-mc` and `ld.lld` from that directory. The differential tests also use its `llvm-objdump`. A missing tool fails the operation. With the variable unset, `emit_llvm()` tries Clang first, then `llvm-mc`, and finds the linker on `PATH`. Set `MICA_REQUIRE_LLVM=1` to fail tests when tools are missing from `PATH`.

LLVM 22 uses `amdgcn-amd-amdhsa` for assembly. MICA selects `amdgpu9.42-amd-amdhsa` or `amdgpu9.50-amd-amdhsa` for LLVM 24's `llvm-mc`. The AMDHSA target IDs in assembly and code objects stay the same.

## Typed DSL, Primitives, and Autotuning

Alongside string-based `b.emit("mnemonic", ...)`, the DSL exposes typed constructors and structured control flow that lower directly to CDNA instructions without reordering:

- **Typed ops ([`python/mica/ops.py`](../python/mica/ops.py)):** `O.buffer_load`, `O.buffer_store`, `O.ds_read2`, `O.ds_write2`, `O.v_*`, `O.s_*`, and `O.mfma_*` validate register files and widths before IR serialization.
- **Operators, control flow, and LDS scopes ([`python/mica/dsl.py`](../python/mica/dsl.py), [`python/mica/_control_flow.py`](../python/mica/_control_flow.py)):** `b.V`/`b.S` typed factories, `b.load_args()`, `Val` arithmetic/shift/bitwise and in-place operators (picking `v_subrev_*` when needed), `with b.lanes(cond, skip_if_empty=...)`, `with b.when(cond)` / `b.elif_(cond)` / `b.otherwise()`, `with b.for_range(count)` (yielding `LoopHandle` with `i`, `remaining`, `break_when`, `continue_when`), `b.exit_when(cond, label)`, `with b.if_scc(cond)`, `with b.loop(count)`, `b.select(cond, t, f)`, `with b.priority(level)`, `b.ds_read2` / `b.ds_write2`, and scoped `with b.lds_union()` / `with b.lds_struct()` allocators checked statically by physical byte range (`LdsRace`). `Val` keeps dataclass equality and hashability; use `.eq()` / `.ne()` for comparison conditions.
- **2D tiles, lazy offsets, and atoms ([`python/mica/tile.py`](../python/mica/tile.py), [`python/mica/atoms.py`](../python/mica/atoms.py)):** `BufferView` + `AddrExpr` (`view.addr_expr(...)`) fold `[0, 4095]` byte deltas into MUBUF `offset:`; `LdsTile` + `LdsPointer` (`tile.pointer(...).at(dr, dc_bytes)`) fold `[0, 65535]` deltas into DS `offset:` while rejecting deltas that break an active XOR `Swizzle`. `MFMAAtom` validates target compatibility and fragment widths (`for_target`, `lane_coords`, `alloc_acc`, `emit`), and `CooperativeCopy2D` validates exact chunk divisibility at construction and annotates disjoint chunk `byte_range`s on LDS writes.
- **Primitives ([`python/mica/primitives.py`](../python/mica/primitives.py)):** `xcd_swizzle_2d` (bijective XCD round-robin + group-M tile remapping matching `xcd_swizzle_coords` for arbitrary positive grids via exact `s_mul_hi_u32` division), `DoubleBufferPipeline` (explicit multi-stage LDS allocator and unrolled ping-pong helper), and `interleave(primary, secondary)` for alternating instruction-emitter thunks.
- **Autotuner ([`python/mica/autotune.py`](../python/mica/autotune.py)):** `autotune_kernel` compiles configs, records rejected configurations (`CompileError`/`ValueError`), optionally runs `optimize_binary` + `verify_equivalence` and CPU validation, and extracts the Pareto frontier (`hardware="NOT_RUN"` unless `gpu=True` with a ROCm timing callback).

```sh
uv run --no-sync python -m mica.autotune --target gfx942 --optimize-binary [--validate] [--json]
```

## Kernel Specifications

### `vadd_f32` ([`kernels/vadd.py`](../kernels/vadd.py))

Call `vadd_grid(n, wgsize)` to validate 32-bit buffer limits, including lanes in the final workgroup.

### `gemm_v1_naive` ([`kernels/gemm_v1_naive.py`](../kernels/gemm_v1_naive.py))

Computes row-major `C[M,N] = A[M,K] × B[K,N]`. Each lane accumulates one output using separate FP32 multiply and add instructions. Grid Y selects the row; grid X and lane select the column. A bounded C descriptor suppresses stores past N.

```python
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from mica import compile

m, n, k = 5, 259, 9
grid = gemm_grid(m, n, k)  # (2, 5, 1)
kernel = compile(build_gemm_v1_naive(target="gfx942"))
```

Constraints: positive dimensions with `M <= 65,535`. A and B accept padded rows; pass the same byte strides to `gemm_grid` and kernel args (`lda_bytes=4*k`, `ldb_bytes=4*n` for contiguous inputs). C must be contiguous. Use the same workgroup size for the grid helper and builder. The helper checks that the B span and padded lane offsets fit 32 bits; A and C use 64-bit row addresses.

[`tests/test_gemm_v1.py`](../tests/test_gemm_v1.py) checks small representable inputs, K tails, partial workgroups, and addresses crossing 4 GiB on CPU. It does not model hardware scheduling or FP32 edge cases.

### `gemm_v2_lds_mfma` ([`kernels/gemm_v2_lds_mfma.py`](../kernels/gemm_v2_lds_mfma.py))

Computes `A @ B.T` with contiguous inputs `[M,K]` and `[N,K]` and contiguous FP32 output `[M,N]`. Each 256-thread workgroup stages 8 KiB in LDS per K iteration; four wave64s each produce 16 rows and 64 columns.

```python
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from mica import compile

m, n, k = 128, 192, 96
grid = gemm_v2_grid(m, n, k)  # (3, 2, 1)
kernel = compile(build_gemm_v2_lds_mfma(target="gfx942"))
```

Call `gemm_v2_grid` before launch and pass `k_iters=k//32`, `stride_bytes=2*k` (for BF16/FP16). M and N must be positive multiples of 64, K a positive multiple of 32. The helper checks grid limits, signed 24-bit multiply operands, and 32-bit buffer limits (< 4 GiB per tensor). Binary audits still report `AddrOverflow32` because host checks live outside the `.co`.

Default `dtype` is BF16; pass the same `dtype` to builder and grid helper. Each K iteration reads 64 bytes per row:

| dtype | Input storage | `k_iters` | `stride_bytes` |
| --- | --- | --- | --- |
| `bf16` | `bf16_bits(x)` | `K / 32` | `2K` |
| `fp16` | contiguous NumPy `float16` | `K / 32` | `2K` |
| `fp8` | `fp8_bits(x, target)` | `K / 64` | `K` |

[`tests/test_gemm_v2.py`](../tests/test_gemm_v2.py) checks LDS coverage, unique output stores, and NumPy agreement on small integer inputs.

### `gemm_v3_swizzle_db` ([`kernels/gemm_v3_swizzle_db.py`](../kernels/gemm_v3_swizzle_db.py))

BF16 only. Computes `A @ B.T` with FP32 output over a 128×128 tile across four waves. Call `gemm_v3_grid(m, n, k)` with positive multiples of 128 and pass `k_pairs=k//128`, `stride_bytes=2*k`. Grid orders N before M. Zero-pad inputs and crop outputs outside the kernel, and validate padded dimensions before launch.

Prologue fills the first 32 KiB buffer. Steady state issues 32 DMA ops to the alternate buffer and runs 64 MFMA ops before waiting on DMA and synchronizing. The final stage drains the prefetched tile without reading past K. For each 128-byte LDS row, the kernel XORs the 8-byte chunk index with the low four row bits. Under contiguous `ds_read_b64` groups (16 lanes / 32 banks on `gfx942`, 32 lanes / 64 banks on `gfx950`), the worst conflict factor drops from 16 to 1 on `gfx942` and 8 to 1 on `gfx950`. Two buffers use 64 KiB LDS per workgroup (estimated 1 resident WG/CU on `gfx942`, 2 on `gfx950`). Real bank conflicts and speedup require [hardware profiling](roofline-guide.md).

[`tests/test_gemm_v3.py`](../tests/test_gemm_v3.py) checks ordering and simulates one and three K pairs.

### `decode_gemv_stream` ([`kernels/decode_gemv.py`](../kernels/decode_gemv.py))

Computes `Y = X @ W.T` for contiguous `X[M,K]` and `W[N,K]` with matching FP32 or BF16 inputs. Each workgroup accumulates one FP32 output. Grid X selects the weight row and grid Y selects the batch row.

```python
from kernels.decode_gemv import build_decode_gemv, decode_grid
from mica import compile

m, n, k = 4, 19, 259
grid = decode_grid(m, n, k, dtype="bf16")  # (19, 4, 1)
kernel = compile(build_decode_gemv(target="gfx942", dtype="bf16"))
assert kernel.name == "decode_gemv_stream_bf16"
```

Pass `x, w, y, n, row_bytes` in that order. Use `row_bytes=4*K` for the default FP32 kernel or `2*K` for BF16. Match `dtype`, `wgsize` and `unroll` between `decode_grid` and the builder. Each BF16 load reads one halfword and shifts its bits into an FP32 register. Odd K needs no padding in this mode.

Use `dtype="bf16x2"` for even K to load two BF16 values per lane with the same `2*K` row stride. This variant uses four DPP steps and two lane gathers. It uses BF16 dot2 on gfx950 and expands each pair on gfx942. The changed summation order can change low bits.

Row starts use 64-bit pointer arithmetic. In the scalar modes, six XOR gather steps reduce each wave, then multi-wave groups combine through LDS in a fixed order. A 4-byte descriptor restricts the store to thread zero. [`tests/test_decode_gemv.py`](../tests/test_decode_gemv.py) checks address carry, unique output stores and bitwise agreement with FP32 decode on promoted BF16 inputs.

### Additional GEMM & LLM Kernels

The address and allocation checks cover one registered launch contract per
generator on each target. [Formal verification](formal-verification.md)
lists the variants and assumptions. The CPU tests exercise additional
configurations, including fused epilogues and Stream-K.

| Kernel | File | Summary |
| --- | --- | --- |
| `gemm_v4_fp8_splitk` | [`kernels/gemm_v4_fp8_splitk.py`](../kernels/gemm_v4_fp8_splitk.py) | FP8 MFMA Split-K GEMM (`gfx942`/`gfx950`) with reduction kernel and CDNA 4 MXFP4 scaled MFMA GEMM (`gfx950`). |
| `gemm_v5_tiled` | [`kernels/gemm_v5_tiled.py`](../kernels/gemm_v5_tiled.py) | Parameterized BF16 GEMM generator: `b128` XOR-swizzled LDS, `ds_read` pipelining, 8-wave ping-pong, Split-K, Stream-K (`+ fixup`), XCD swizzle, and fused bias/activation/BF16 epilogues (paired with [`inference_bench/hipblaslt.cpp`](../inference_bench/hipblaslt.cpp)). |
| `flash_attention` | [`kernels/flash_attention.py`](../kernels/flash_attention.py) | Online-softmax FP32 FlashAttention (`build_flash_attention`) and MFMA-tiled BF16 FlashAttention-2 (`build_flash_attention_mfma`, `Br=64`, `Bc=16`, GQA, causal skip, double-buffered conflict-free LDS). |
| `paged_attention` | [`kernels/paged_attention.py`](../kernels/paged_attention.py) | PagedAttention decode kernel with GQA support and online softmax for Wave64. |
| `rmsnorm` | [`kernels/rmsnorm.py`](../kernels/rmsnorm.py) | Row-wise FP32 RMSNorm (`y = x * rsqrt(mean(x^2) + eps) * weight`). |
| `rope` | [`kernels/rope.py`](../kernels/rope.py) | Half-split NeoX/Llama rotary position embedding (RoPE) in FP32. |
| `swiglu` | [`kernels/swiglu.py`](../kernels/swiglu.py) | Fused FP32 SwiGLU activation (`out = (gate * sigmoid(gate)) * up`). |
| `moe_topk_router` | [`kernels/moe_topk_router.py`](../kernels/moe_topk_router.py) | Wave64 MoE softmax + deterministic top-k router (`num_experts <= 64`). |

### GEMM v5 load geometry

Each thread loads 16 bytes, or eight BF16 values. A workgroup consumes
`wgsize * 8 // tile_k` rows per load. Both `tile_m` and `tile_n` must be
multiples of this count. The tiled and Stream-K builders share the check.

With four waves and `tile_k=32`, a load spans 64 rows. A 32-row A tile cannot
fill the load. For a 32 × 128 tile, use the `skinny_32x128` preset with
`tile_k=64`. If `xcd_swizzle=(gx, gy)` is set, the runtime grid must match it.

```python
from kernels.gemm_v5_tiled import GEMM_V5_PRESETS, build_gemm_v5_tiled, gemm_v5_grid
from mica import compile, roundtrip_co

cfg = GEMM_V5_PRESETS["skinny_32x128"]
assert cfg.rows_per_chunk == 32
assert gemm_v5_grid(64, 256, 128, cfg) == (2, 2, 1)
image = compile(build_gemm_v5_tiled(cfg)).emit_co()
assert roundtrip_co(image).rebuilt == image
```

On `gfx950`, `GemmV5Dispatcher` uses `cdna4_32x128_k64` and `cdna4_64x128_k64` for prefill batches through 32 and 64 rows respectively. It pads to the selected tile and compiles each kernel on first use.

Run `uv run --no-sync python -m inference_bench.bench_mi300x --dry-run --target gfx950` to compare exact-tile candidates. The offline `build_gemm_dispatch_table` fits a fixed cost and a cost per K tile from two short simulations. It ranks candidates by `2*M*N*K / estimated_total_cycles`. The estimate includes batches of workgroups and the reduction grid for Split-K. The FP32 partials need `4*M*N*split_k` bytes when `split_k > 1`.

`sim_total_cycles` describes the first simulation only. The full-shape estimate assumes one workgroup per CU at a time and omits launch latency and memory contention. Confirm the ranking on hardware before deploying a table.

Repeated calls reuse up to 64 static GEMM profiles and 20 sets of reduction costs in the current process. The profile key includes the frozen kernel configuration and the binary optimization flag. Each call recomputes shape scores and applies the supplied calibration. After editing builders or the cost model in a live session, call `mica.autotune.clear_gemm_profile_cache()`. This leaves the optional PyTorch timing cache intact.

Run `uv run --no-sync python -m tools.bench_cpu --target gfx942 --check` to measure cold and warm table generation for 12 shapes. The same command accepts `gfx950` and measures 32 MiB of emulator input buffers with one workgroup.

## Bit-for-Bit Round Trip

```sh
uv run mica disasm vadd.co -o vadd.disasm.s
uv run mica reencode vadd.disasm.s -o vadd.text.bin
uv run mica roundtrip vadd.co --json -o vadd.rebuilt.co
```

- `disasm` writes a verified listing (stdout if `-o` is omitted) with reconstructed branch labels and explicit `s_code_end` padding.
- `reencode` accepts only canonical MICA listings (including the target header) and outputs raw machine code.
- `roundtrip` checks every byte of `.text` after native reassembly. With `-o`, it splices reassembled bytes back into the original ELF layout while preserving descriptors, symbols, and metadata verbatim.

Constraints: standalone ELF or uncompressed Clang offload bundle, single nonempty uncompressed executable `.text` section, target inferred from `e_flags` (enforce with `--target gfx942|gfx950`). `mica optimize`, `mica.repair_waits`, and `mica.verify_equivalence` support both standalone ELFs (single- or multi-kernel with isolated non-overlapping `.text` slices) and uncompressed Clang offload bundles; `mica.compact_waits` requires a standalone single-entry ELF. Unsupported encodings, invalid branch targets, byte mismatches, or existing output paths exit with code `2`. There is no raw-byte fallback.

```python
from pathlib import Path
from mica import reencode_text, roundtrip_co

original = Path("vadd.co").read_bytes()
result = roundtrip_co(original)
assert reencode_text(result.assembly) == result.text
assert result.rebuilt == original
```

[`tests/test_roundtrip.py`](../tests/test_roundtrip.py) tests all five examples on both targets with an empty tool search path. [`tests/test_code_objects.py`](../tests/test_code_objects.py) checks exported listings and externally linked code objects with LLVM 22 and 24.

## Static Kernel Auditing

```sh
uv run mica path/to/kernel.co --json
uv run mica path/to/kernel.s --target gfx950
uv run mica path/to/bundle.co --target gfx942 --strict
uv run mica path/to/directory --strict
uv run mica path/to/flydsl --scan-flydsl
```

Also runnable as `python -m mica.audit`. For uncompressed Clang offload bundles, `--target` selects the first matching architecture (feature suffixes ignored); single-target bundles auto-select their architecture when `--target` is omitted. Directory scans cover `.co`, `.s`, and `.asm`. `--scan-flydsl` extracts inline assembly from Python and JSON statically (cannot resolve arbitrary dynamic strings).

| Mode | Exit behavior |
| --- | --- |
| Default | Print findings. Input errors return `2`. |
| `--fail-on-error` | Return `1` for error findings and `2` for incomplete decoding. |
| `--strict` | Also return `2` for an empty scan or zero-instruction report. Recommended for CI. |

Unknown mnemonics, unresolved branch targets, and nonconvergent wait analysis mark the report incomplete. Use labels for DSL branches because inserted waits change byte distances. Always check decode coverage alongside findings: an unsupported encoding can yield `INCOMPLETE` with zero findings.

## Optional PyTorch Operator

```sh
uv run --with torch python -m pytest tests/test_linear.py -ra
```

```python
import torch
from inference_bench.linear import linear

x = torch.ones((19, 39), dtype=torch.bfloat16)
w = torch.ones((17, 39), dtype=torch.bfloat16)
y = linear(x, w)
```

Importing `inference_bench.linear` registers `torch.ops.mica.linear`, and importing `inference_bench.ops` also registers `torch.ops.mica.flash_attention`, `torch.ops.mica.rmsnorm`, and `torch.ops.mica.swiglu` with `register_fake` support for `torch.compile(..., fullgraph=True)`. All inputs must be inference tensors (`requires_grad=False`) on the same device with matching dtypes. CPU runs the `gfx942` emulator for FP32 and BF16. ROCm uses the current stream. Output is FP32.

For `M <= 16`, `linear` selects decode in the input dtype. Explicit `"decode"` uses the same rule at any M. Contiguous BF16 weights stay in their original storage. For larger batches, auto dispatch selects v1 for FP32, v2 for BF16 through 64 rows and v3 for BF16 above 64 rows. MFMA paths zero-pad inputs and crop outputs. These thresholds have no hardware timing data yet.

Use `linear(x, w, "decode_bf16x2")` to request packed decode. To tune auto dispatch, pass representative BF16 tensors on the deployment device. The following example runs on the CPU emulator.

```python
import torch
from inference_bench.linear import linear, use_gemm_dispatch
from inference_bench.tune_linear import tune_linear
from mica.autotune import build_gemm_dispatch_table

x = torch.ones(32, 64, dtype=torch.bfloat16)
w = torch.ones(128, 64, dtype=torch.bfloat16)
table = build_gemm_dispatch_table([(32, 128, 64)], target="gfx942")
tuned = tune_linear(table, [(x, w), (x[:1], w)])
with use_gemm_dispatch(tuned):
    assert linear(x, w).shape == (32, 128)
```

The tuner checks outputs against default auto dispatch and alternates warm calls for seven rounds. It keeps a candidate if its median time drops by at least 5%. CPU and ROCm timing results stay separate. Use one example per shape. Explicit kernel choices take priority. Unmatched shapes and Split-K workspaces above `max_workspace_bytes` (64 MiB by default) fall back to auto. Passing a static table directly skips the timing filter.

Pass `cache_dir="target/linear-cache"` to `tune_linear` to reuse per-shape timing medians across processes. Both accepted and rejected candidates are cached. The key includes the device, runtime, source and native build, tensor layouts, candidate, calibration, repeats and workspace budget. Each hit still compares outputs on your current inputs. No tensor data or compiled kernels are stored. Use `refresh=True` after a clock or power policy change. Delete the cache directory to reclaim old entries.

Run `uv run --with torch python -m tools.bench_linear --check` to compare repeated tuning against forced refresh on the CPU emulator. The benchmark warms compilation, then measures five pairs of calls. CI applies the wall-time multiplier in `tests/budgets.toml` and keeps the same hit-to-refresh ratio limit. The separate `tools.bench_cpu` gate checks packed decode on both CDNA targets.

On seed 7 (`gfx942` CPU model), `gemm_v3` plain and XOR at 128×128×256 matched NumPy with conflicted LDS phases dropping from 2,560/3,584 to 0/3,584.

## ROCm Hardware Tests

On a ROCm host with matching PyTorch ROCm installed, run the native backend first.
Set `MICA_NATIVE=0` for the LLVM comparison. This switch applies only to these tests.

```sh
MICA_GPU=gfx942 python -m pytest tests/test_vadd.py tests/test_gemm_v1.py tests/test_gemm_v2.py tests/test_gemm_v3.py tests/test_decode_gemv.py -k gpu -ra
MICA_GPU=gfx942 MICA_NATIVE=0 python -m pytest tests/test_vadd.py tests/test_gemm_v1.py tests/test_gemm_v2.py tests/test_gemm_v3.py tests/test_decode_gemv.py -k gpu -ra
```

Use `gfx950` on a matching device. All GPU tests skip when `MICA_GPU` is unset.
