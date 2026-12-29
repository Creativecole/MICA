# Wave64 CPU Emulation

`crates/mica-emu` decodes and executes emitted AMDGPU ELF64 code objects for `gfx942` and `gfx950` on the CPU without ROCm or a GPU. Agreement with this CPU model does not prove physical hardware rounding or timing.

## Python Usage

### VADD

```python
from array import array
from kernels.vadd import build_vadd, vadd_grid
from mica import compile

n = 257
x = array("f", range(n))
y = array("f", [2]) * n
z = array("f", [0]) * n
kernel = compile(build_vadd(target="gfx942"))
report = kernel.emulate(
    grid=vadd_grid(n), args=(x, y, z, n),
    check_async=True, async_schedules=4, async_seed=7,
)
assert z == array("f", range(2, n + 2))
assert report["waves"] == 8 and report["stores"] == n
```

For saved images, call `mica.emu.emulate_co(image_bytes, symbol="vadd_f32", grid=vadd_grid(n), args=(x, y, z, n))`. Pass writable, C-contiguous numeric buffers and 32-bit integer or floating-point scalars. Identical byte ranges share storage. Partial overlaps are rejected. Python copies the results back only after every requested execution succeeds.

### Decode GEMV

```python
import numpy as np
from kernels.decode_gemv import build_decode_gemv, decode_grid
from mica import compile

m, n, k = 2, 3, 4099
rng = np.random.default_rng(7)
x, w = [rng.integers(-4, 5, (rows, k)).astype(np.float32) for rows in (m, n)]
y = np.zeros((m, n), dtype=np.float32)
report = compile(build_decode_gemv(target="gfx942")).emulate(
    grid=decode_grid(m, n, k), args=(x, w, y, n, 4 * k)
)
np.testing.assert_array_equal(y, x @ w.T)
assert report["barriers"] == m * n and report["loads"] == 2 * m * n * k
```

### GEMM v2 and v3

```python
import numpy as np
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from mica import compile
from mica.emu import bf16_bits

m, n, k = 128, 128, 256
rng = np.random.default_rng(7)
a, b = [rng.integers(-8, 9, (rows, k)).astype(np.float32) / 4 for rows in (m, n)]
for build, grid, step in (
    (build_gemm_v2_lds_mfma, gemm_v2_grid, 32),
    (build_gemm_v3_swizzle_db, gemm_v3_grid, 128),
):
    out = np.full((m, n), np.nan, dtype=np.float32)
    report = compile(build()).emulate(
        grid=grid(m, n, k),
        args=(bf16_bits(a), bf16_bits(b), out, m, n, k // step, 2 * k),
    )
    np.testing.assert_array_equal(out, a @ b.T)
    assert report["stores"] == m * n
```

## Execution Model

- Supports MICA's fixed 1-D local size and X, XY, or XYZ workgroup IDs on `gfx942` and `gfx950`.
- Caps execution at one million instructions per wave (including scalar branches).
- VM waits retire accesses in issue order. By default global stores apply immediately. Zero LGKM waits complete scalar loads, lane gathers, and LDS operations; partial LGKM waits cover DS reads only.
- Completed LDS writes publish across waves in a workgroup when all waves reach a barrier. The report counts barrier generations per workgroup and instructions per wave.

### Asynchronous Replay (`check_async=True`)

Both `kernel.emulate` and `mica.emu.emulate_co` use the forward schedule as
the reference. The returned trace and counters describe this run.

| Option | Effect |
| --- | --- |
| `check_async=True` | Add a reverse workgroup and wave order. Global stores can remain pending until VM retirement or exit. |
| `async_schedules=N` | Add 0 to 64 seeded schedules with shuffled workgroups, wave interleaving and barrier publication. |
| `async_seed=S` | Set an unsigned 64-bit seed for reproducible randomized runs. |

These options compose. The example above requests six executions. The Rust runner
can overlap the first replay with the forward run. It compares every buffer
against the forward result and resets one scratch copy for each further replay.
A conflict or byte mismatch raises `ValueError` before caller memory changes.
Passing a finite set of schedules leaves other interleavings untested.

```sh
uv run python -m tools.run_emu_diff --target gfx942 --check-async -o replay.json
uv run python -m tools.run_aiter_kernels --cache-dir target/aiter --check-async --seed 29 -o aiter-replay.json
```

## Arithmetic Models

- **Kernel-descriptor FP32 modes:** independent input/output denormal controls and four rounding directions for FP32 add, sub, mul, FMA, and int-to-FP32 conversion. Default descriptor flushes subnormals to signed zero and rounds to nearest, ties to even. Half/double mode fields must keep default settings. Unsupported directed rounding on matrix or transcendental ops raises an error.
- **MFMA / MX:** full-wave model groups 8 FP16/BF16 products or 16 FP8/BF8 products. `gfx942` aligns subtotals with the accumulator; `gfx950` rounds each group with the accumulator at product scale. `gfx950` F8F6F4 forms add 8-product subtotals to FP32 accumulators. Scaled and unscaled 16×16×128 and 32×32×64 MX forms handle mixed FP8, BF8, FP6, and FP4 widths, selecting E8M0 bytes via `op_sel` and `op_sel_hi`.
- **FP8 packing:** `mica.emu.fp8_bits` emits E4M3 FNUZ on `gfx942` and E4M3 OCP on `gfx950` (round-to-nearest ties-to-even, saturating overflow/infinity, canonical NaN).
- **Transcendentals:** `v_exp_f32`, `v_rcp_f32`, `v_rsq_f32`, and `v_log_f32` use host arithmetic and do not validate hardware rounding on arbitrary inputs.

## Tracing and Backend Comparison

```sh
uv run python -m tools.run_emu_diff --target gfx942 --trace -o cpu.json
uv run python -m tools.run_emu_diff --target gfx950 --kernel gemm_v3 --trace --wave 2 --lane 9 -o trace.json
uv run python -m tools.trace_view cpu.json trace.json -o trace.html
uv run python -m tools.trace_view --pipeline orig.co opt.co -o pipeline.html
```

Pass `trace=True` for wave 0 or `TraceConfig(group=(0, 0), wave=2, lane=9, limit=4096)` (CLI `--group X Y`, `--wave`, `--lane`, `--limit` in `1..100000`). Truncation still runs the entire grid.

- `report["trace"]["events"]`: kernel-relative byte PCs, next PCs, decoded instructions, `EXEC`, `VCC`, `SCC`, outstanding VM ops, post-issue register changes, and global access buffer/offset/suppression status.
- `report["lds"]` aggregates waves by PC. `banks` is the physical count. Each event records `effective_banks`, `baseline_cycles`, `phase_ways` and lane byte addresses (null when masked). Dual requests include `second_offsets`.
- `ways` counts active phases by one plus the cycles above baseline. `excess_cycles` sums those extra cycles. Inactive phases appear as zero in traces and are omitted from the histogram.

On a ROCm host with PyTorch ROCm installed:

```sh
python -m tools.run_emu_diff --hardware --target gfx942 -o gpu.json
```

This checks device 0 architecture, launches the identical native image and input bytes, and compares GPU output against CPU results. Exits nonzero on mismatches, guard modifications, or missing hardware. CPU-only runs mark hardware `NOT_RUN`.

### LDS instruction model

Use `analyze_lds_instruction` with final byte addresses in lane order. Missing trailing lanes are inactive. The generic `analyze_lds_banks` layout helper and its Lean bridge use contiguous phases with caller-selected geometry.

```python
from mica import analyze_lds_instruction

report = analyze_lds_instruction("ds_write_b32", [16*i for i in range(16)], target="gfx950")
assert report.banks == 32 and report.phase_details == (2, 0)
assert report.excess_cycles == 1
```

| Request | gfx942 | gfx950 |
| --- | --- | --- |
| B8, B16, B32 | 32 banks, 32 lanes | 32 banks, 32 lanes |
| B64 read | 32 banks, 16 lanes | 64 banks, 32 lanes |
| B96 read | 32 banks, 8 lanes | 64 banks, 32 lanes, two baseline cycles |
| B128 read | 32 banks, 8 lanes paired by quad XOR 5 | 64 banks, 16 lanes grouped by quad parity |
| B64, B96, B128 write | 32 banks, 16/8/8 lanes | 32 banks, 16/8/8 lanes |

Both targets model read2/write2 as two separate 32-bank requests. Equal dwords count once per phase, including stores. This says nothing about race freedom. Static assembly estimates assume full EXEC. The emulator uses actual masks and retains a contiguous estimate for DMA and atomics.

Run `uv run --no-sync pytest tests/test_lds_model.py` offline to replay 17 MI300X and 21 MI350X [public counter records](https://github.com/djsaunde/tilecert/tree/6dfdb31d568b67de2cd09431b9422f47329ce31d/tests/gpu_validation). The JSON fixture stores addresses, masks and measured `SQ_LDS_BANK_CONFLICT` values. Repeated MI350X records count once.

Optionally compare these 38 requests and 4,096 generated cases with the compiled [Lean model](https://github.com/djsaunde/tilecert/blob/6dfdb31d568b67de2cd09431b9422f47329ce31d/TileCert/Hardware/AmdLdsModel.lean). The tool compares conflict freedom, maximum ways and excess cycles in memory. Agreement on generated cases does not establish hardware behavior.

```sh
git clone https://github.com/djsaunde/tilecert.git target/tilecert
git -C target/tilecert checkout --detach 6dfdb31d568b67de2cd09431b9422f47329ce31d
(cd target/tilecert && lake build tilecert-oracle)
uv run --no-sync python -m tools.check_tilecert_lds target/tilecert
```

Only use a trusted checkout. The tool runs the upstream address generator and the compiled oracle. Pass `--refresh` to regenerate the counter JSON.

## External Code-Object Compatibility

```sh
uv run python -m tools.check_co_compat *.co -o compatibility.json
uv run python -m tools.check_co_compat --manifest tools/aiter_samples.json --download --cache-dir target/aiter -o aiter_compat.json
uv run pytest tests/test_code_objects.py -k emulate_llvm
```

Measured across the 80 pinned ROCm/aiter code objects in [`tools/aiter_samples.json`](../tools/aiter_samples.json) (revision `04fea636`: 28 `gfx942`, 52 `gfx950`, including 2 Clang offload bundles):

| Metric | Before | After |
| --- | --- | --- |
| Exact `.text` round trip | 16 / 80 | 80 / 80 |
| Static instruction coverage | 94,411 / 146,585 (64.41%) | 152,034 / 152,034 (100.0%) |
| Unique mnemonics fully covered | 50 / 287 | 327 / 327 |
| Static audit `decoded_ok` | 76 / 80 | 80 / 80 |

Two reduce kernels branch outside the entry symbol. The audit resolves the PC-relative `add`/`addc` sequence inside the enclosing `.text`.

Two MLA kernels save the PC in `VCC` and add eight bytes to `vcc_lo` before branching to a shared sequence of `v_pk_mul_f32` instructions. The emulator preserves `vcc_hi` even when the low word wraps. The wait audit checks reads inside the leaf against all incoming paths. Since the multiplies leave the memory queues unchanged, each caller resumes with its own pending loads. Pipeline hazard analysis still traverses the physical instructions. Unknown indirect targets fail recovery.

## Schedule and Seam Diagnostics

```sh
uv run python -m tools.compare_schedule -o target/emu-reports/schedule.json
uv run python -m tools.aiter_seam --cache target/aiter -o target/emu-reports/seam-original.json
uv run python -m tools.aiter_seam --cache target/aiter --drain -o target/emu-reports/seam-drain.json
```

The opt-in compiler scheduler increased static overlap from 0 to 6 on GEMM v2 and 0 to 3 on Decode GEMV for both `gfx942` and `gfx950`, with bitwise-identical outputs and passing independent verification.

Original `gfx942` MHC Seam v4s fails strict emulation at `+0xa58` on a pending load because it issues 101 vector memory operations before the first raw `s_waitcnt 0xcf7f` wait (relying on 6-bit `VM_CNT=63` hardware saturation rather than explicit counter tracking). The `--drain` experiment replaces nine raw `0xcf7f` waits with `vmcnt(0)` in memory; seed 7 with two tokens matched NumPy for both BF16 outputs and FP32 statistics. That modified image is excluded from original-binary counts, and strict emulation intentionally keeps rejecting the original binary.

## AITER CPU Regressions

Single-kernel runner on [`a16w8gemm_bf16_fp8_n8192_k2048_m1.co`](https://github.com/ROCm/aiter/blob/04fea636d4b324b90309d156760992f7c2435a42/hsa/gfx950/a16w8gemm/a16w8gemm_bf16_fp8_n8192_k2048_m1.co) (pass `--co <path>` for offline runs):

```sh
uv run python -m tools.run_aiter_gemm --download --wave 0 -o wave0.json
uv run python -m tools.run_aiter_gemm --download --wave 1 --lane 63 -o wave1.json
uv run python -m tools.trace_view wave0.json wave1.json -o aiter.html
```

Multi-family suite (6 families, 27 `.co` files, 31 runs across `gfx942` and `gfx950`), checking NumPy references, trailing guards, and input SHA-256 hashes:

```sh
uv run python -m tools.run_aiter_kernels --case all --download --cache-dir target/aiter -o aiter_regression.json
MICA_AITER_CACHE=target/aiter uv run pytest tests/test_aiter_regression.py -v
```

| Family | Target | Binaries | Reference check |
| --- | --- | --- | --- |
| `a16w8gemm` | `gfx950` | 16 (`M1..M8`, `N4608_K8192`, `N8192_K2048`) | Bit-exact BF16 (`mismatches == 0`) |
| `mhc_seam_gates` | `gfx942` | 1 (`mhc_seam_gates_b40.co`) | FP64 ref, `atol=1e-5, rtol=1e-5` (max abs err `<= 3.02e-7`) |
| `fmha_bwd_odo` | `gfx950` | 1 (`bwd_hd256_odo_bf16_group.co`) | Bit-exact FP32 (`mismatches == 0`) |
| `fmha_bwd_dq_shuffle` | `gfx950` | 1 (`bwd_hd128_dq_shuffle.co`) | Bit-exact dword de-swizzle (`mismatches == 0`) |
| `topksoftmax` | `gfx942`, `gfx950` | 4 (`f32`/`bf16`, `renormalize=0/1`) | Exact top-4 indices; weights `atol=1e-5, rtol=1e-5` (max abs err `<= 3.06e-8`) |
| `pa_gqa8` | `gfx942`, `gfx950` | 4 (`pa_{bf16,fp16}_pertokenFp8_gqa8_2tg_4w.co`, `CL=19, 275`) | FP64 ref, `atol=0.05, rtol=0.05` (max abs err `<= 0.0295`) |

## Supported Extensions and Coverage

- **Semantic differential suite ([`tests/test_emu_semantics_diff.py`](../tests/test_emu_semantics_diff.py), [`tests/test_emu_isa_diff.py`](../tests/test_emu_isa_diff.py)):** covers FP32/FP16 boundaries (`+0/-0`, `Inf`, `NaN`, subnormals, `clamp`, `mul:2`, `abs`/`neg`), randomized Wave64 integer/carry/shift/bitfield/permute/align/SAD ops, scalar ALU/bit/select/`mul_hi`, FP64/packed-FP16/`dot2`/VOP3 `mul:4`/`div:2`/`clamp`, DPP16 and SDWA modifiers, CDNA 4 MXFP4 scaled MFMA, `EXEC`/`VCC`/`SCC` combinations, `ds_bpermute_b32`/`v_mov_b32_dpp` shuffles, multi-schedule replay on `vadd`/`gemm_v2`/`rmsnorm`/`flash_attention`, and an intentionally racy multi-wave negative control.
- **Static CDNA 3/4 dispatch coverage ([`tests/test_emu_tier_b.py`](../tests/test_emu_tier_b.py)):** verifies every non-privileged mnemonic in the embedded `gfx942` and `gfx950` AMD XML ISA tables has a dispatch entry in `crates/mica-emu/src/{lib,program,wave}.rs` and `wave/*.rs`. This check does not test every operand combination.
- **Tier A & Tier B LLVM 22/24 end-to-end suites ([`tests/test_emu_tier_a.py`](../tests/test_emu_tier_a.py), [`tests/test_emu_tier_b.py`](../tests/test_emu_tier_b.py)):** cover `SCRATCH` and `FLAT` memory apertures, `MTBUF`/format/DMA transfers, full `DS` and global/LDS atomics, generalized `DPP16`/`SDWA`, `VOP3SD`/FP64 arithmetic, `s_call_b64`/`s_setpc_b64`/`s_swappc_b64`/fork-join control flow, `SOPK`/SMEM ops, sparse `SMFMAC`, `MX` conversions, `HW_REG_MODE`, and full AMDHSA ABI register initialization.
- **Padded COV5 launches:** A zero descriptor kernarg size requires metadata covering the entire segment in 16-byte slots. Each slot starts with a global pointer or a 32-bit scalar and ends in explicit `pad` fields. A normal COV5 argument named `row_pad` remains an argument.
- **Ordered buffer loads:** Two full `buffer_load_dword` operations can write the same register. Each lane waits for its youngest writer. Earlier loads keep their VM counter positions. Partial-width and cross-queue overwrites still fail.
- **COV4/COV6 & legacy extensions:** single-target uncompressed Clang offload bundle auto-unbundling, padded kernargs (`by_value` `pad` / `*_pad` slots of 4, 8, or 12 bytes, zero-filled), SMEM global loads, `global_* ... off` 64-bit VGPR pointers, `buffer_load_short_d16`, `s_set_gpr_idx_on`/`off` (mode 8 on `v_writelane_b32`), FP32 `abs`/`neg` modifiers, and unpublished-LDS poison propagation.
- **Known limits:** `bwd_hd256_odo_bf16_group.co` bounds rows only against `total_q`, so tiles crossing a batch boundary redundantly write identical row values. Static ISA dispatch coverage does not substitute for numerical verification against physical MI300X/MI350X silicon on arbitrary edge inputs.
