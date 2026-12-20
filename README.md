# MICA

**Machine Instruction Compiler & Analyzer for AMD CDNA GPUs**

MICA compiles an instruction-level Python DSL to AMDGPU assembly, verifies layout, address, and register-allocation properties, emulates Wave64 code objects on the CPU, and rewrites compiled `.co` binaries with static and equivalence checks. The Rust backend targets CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`). Compilation, formal verification, CPU emulation, and binary rewriting run without a GPU.

**Status** — Experimental. On CPU, the test suite checks five native kernels on both architectures against LLVM 22, runs Lean 4 layout proofs (48 kernel-audited theorems), Z3 BitVec address proofs, and independent register-allocation validation, and exercises Wave64 dual-schedule (`check_async=True`) emulation and binary rewriting with equivalence verification across native kernels, 32 fuzz kernels, and 27 cached AITER `.co` binaries. MI300X preflight checks pass on CPU (`hardware=NOT_RUN`); GPU execution correctness, numerical accuracy on hardware, and real GPU timing/stall reductions remain unverified until MI300X measurement.

## Quickstart

From the repository root, install [uv](https://docs.astral.sh/uv/) and a [Rust toolchain](https://rustup.rs/) with Cargo and a native linker. The workspace requires Rust 1.86+ and Python 3.12+.

```sh
uv sync --locked --extra dev
uv run maturin develop --release
uv run python -c "from mica import compile; from kernels.vadd import build_vadd; compile(build_vadd()).save_co('vadd.co')"
uv run mica vadd.co --strict
```

The last command should report `vadd_f32` on `Gfx942` with status `PASS`. This checks the binary with MICA's static rules. It does not execute the kernel. The example builders in `kernels/` are part of the source checkout.

## Run VADD, Decode GEMV and GEMM on the CPU

The experimental [Wave64 interpreter](crates/mica-emu) decodes the emitted
machine code. This example runs two workgroups without ROCm or a GPU.

```python
from array import array
from kernels.vadd import build_vadd, vadd_grid
from mica import compile

n = 257
x = array("f", range(n))
y = array("f", [2]) * n
z = array("f", [0]) * n
kernel = compile(build_vadd(target="gfx942"))
report = kernel.emulate(grid=vadd_grid(n), args=(x, y, z, n))
assert z == array("f", range(2, n + 2))
assert report["waves"] == 8 and report["stores"] == n
```

For a saved native image, call `mica.emu.emulate_co(image_bytes, symbol="vadd_f32", grid=vadd_grid(n), args=(x, y, z, n))` after importing `mica.emu`.
Use writable, contiguous numeric buffers and raw 32-bit integer scalars.
Python copies buffers back on success. Repeated views of the same byte range
share storage. Partial overlaps are rejected.

Decode GEMV uses an XY grid with one workgroup per output. The last
argument is the row size in bytes. This example uses small integers so
FP32 products and sums are exact even with different reduction orders.

```python
import numpy as np
from kernels.decode_gemv import build_decode_gemv, decode_grid
from mica import compile

m, n, k = 2, 3, 4099
rng = np.random.default_rng(7)
x, w = [rng.integers(-4, 5, (rows, k)).astype(np.float32) for rows in (m, n)]
y = np.zeros((m, n), dtype=np.float32)
kernel = compile(build_decode_gemv(target="gfx942"))
report = kernel.emulate(grid=decode_grid(m, n, k), args=(x, w, y, n, 4*k))
np.testing.assert_array_equal(y, x @ w.T)
assert report["barriers"] == m*n and report["loads"] == 2*m*n*k
```

GEMM v2 and v3 read packed BF16 rows of A and B and write FP32 A @ B.T.
`bf16_bits` uses NumPy to round FP32 inputs to nearest BF16 with ties to even.
Use the kernel's grid helper to validate full tiles before launch. The sixth
argument counts 32-element steps for v2 and pairs of 64-element steps for v3.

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
        args=(bf16_bits(a), bf16_bits(b), out, m, n, k // step, 2*k),
    )
    np.testing.assert_array_equal(out, a @ b.T)
    assert report["stores"] == m*n
```

The interpreter uses MICA's fixed 1-D local size and X, XY or XYZ workgroup IDs
on gfx942 and gfx950. Each wave executes up to one million instructions,
including scalar branches. VM waits retire accesses in issue order.
By default global stores take effect immediately. A zero LGKM wait completes scalar
loads, lane gathers and LDS operations. Each workgroup publishes completed
LDS writes across waves when all waves reach a barrier. The report counts
barrier generations per workgroup and instructions per wave.

Pass `check_async=True` to `kernel.emulate` or `emulate_co` to run a second
schedule on private buffers. It reverses workgroup and wave order and holds
global stores until VM retirement or program exit. It also checks overlapping
DS and VM-to-LDS accesses and scalar reads against VM stores within a wave.
A conflict or different final buffer byte raises `ValueError` before Python
copies results back. Counters and traces describe the first run. The check
samples two schedules and cannot exclude all races. Partial LGKM waits
support DS reads only.

```sh
uv run python -m tools.run_emu_diff --target gfx942 --check-async -o replay.json
uv run python -m tools.run_aiter_kernels --cache-dir target/aiter --check-async --seed 29 -o aiter-replay.json
```

The kernel descriptor selects FP32 input and output denormal handling
independently. FP32 addition, subtraction, multiplication, FMA and integer
conversion to FP32 support the four rounding directions. The default
descriptor flushes FP32 subnormals to signed zero and rounds to nearest,
ties to even. Half and double mode fields must retain their default settings.
Unsupported directed rounding on matrix and transcendental ops raises an error.

The full-wave MFMA model groups eight FP16 or BF16 products or sixteen
FP8 or BF8 products. On gfx942 it aligns the subtotal with the accumulator.
On gfx950 it rounds each group with the accumulator at the product scale.
The gfx950 F8F6F4 forms add eight-product subtotals to FP32 accumulators.
The group models follow the descriptions in
[thin-target Summation](https://github.com/rumisle/thin/blob/ccfe796/crates/thin-target/src/matrix.rs).
An independent NumPy reference checks BF16 GEMM. Agreement with a CPU model
does not establish the rounding behavior of physical hardware.

GEMM v2 defaults to BF16. Pass the same `dtype` to `build_gemm_v2_lds_mfma`
and `gemm_v2_grid` for other formats. Each K iteration reads 64 bytes per row.

| dtype | Input storage | k_iters | stride_bytes |
|---|---|---|---|
| bf16 | `bf16_bits(x)` | K / 32 | 2K |
| fp16 | contiguous NumPy float16 | K / 32 | 2K |
| fp8 | `fp8_bits(x, target)` | K / 64 | K |

`mica.emu.fp8_bits` packs E4M3 FNUZ on gfx942 and E4M3 OCP on gfx950.
It rounds ties to even, saturates overflow and infinities to finite extrema,
and maps NaNs to a canonical code. GEMM v3 accepts BF16 only.

## Trace execution and compare backends

Run from the checkout with the dev extra. The CPU suite uses VADD, Decode
GEMV, GEMM v2 in all three formats and BF16 GEMM v3. Each case compares the
FP32 output to NumPy and checks the trailing 64 guard elements.

```sh
uv run python -m tools.run_emu_diff --target gfx942 --trace -o cpu.json
uv run python -m tools.run_emu_diff --target gfx950 --kernel gemm_v3 --trace --wave 2 --lane 9 -o trace.json
uv run python -m tools.trace_view cpu.json trace.json -o trace.html
```

Open `trace.html` locally. Select a capture, filter instructions by PC or
opcode, then step through register changes. The viewer shows registers
observed since the first event. The heatmap counts distinct dwords for
the selected LDS phase. Hover over a bank to inspect byte addresses.
Grid totals include waves outside the capture.

Pass `trace=True` to `kernel.emulate` or `emulate_co` to record the first
wave. For a specific lane, pass `trace=TraceConfig(group=(0, 0), wave=2,
lane=9, limit=4096)` from `mica.emu`. The CLI accepts `--group X Y`,
`--wave`, `--lane` and `--limit` with `--trace`. The limit caps events
(1 to 100000). A truncated trace still executes the entire grid.

- `report["trace"]["events"]` records kernel-relative byte PCs, next PCs,
  decoded instructions, EXEC, VCC, SCC and outstanding VM operations. Register changes
  give the state and raw 32-bit value after issue. Global accesses identify
  the buffer, byte offset and suppression status for the selected lane.
- `report["lds"]` aggregates all waves, with per-instruction counts under
  `by_pc`. An issue is a DS read, DS write or direct VM-to-LDS transfer.
  Lane shuffles do not touch LDS. Each phase contains up to 32 or 64 dwords
  on gfx942 or gfx950 respectively. The model counts distinct dwords per
  bank, deduplicating identical addresses. `ways` is a histogram of phase
  maxima. A maximum of zero means no accesses. These are model counts.
- Each traced LDS event includes the byte addresses of all active lanes,
  access width and phase maxima for comparison with `analyze_lds_banks`.
  Masked lanes have null offsets. Empty phases contribute no bank accesses.

On an AMD host with ROCm PyTorch installed in the active environment, run
`python -m tools.run_emu_diff --hardware --target gfx942 -o gpu.json`.
The runner checks the current device architecture, launches the same native
image with the same input bytes and compares GPU output to both CPU results.
The exact comparisons rely on the suite's small binary fractions. The
runner exits nonzero for mismatches, guard changes or unavailable requested
hardware. CPU-only results leave hardware marked `NOT_RUN`.

### External code objects

`uv run python -m tools.check_co_compat *.co -o compatibility.json` reports
per-kernel decoding, checks exact reconstruction of each code object's `.text`
section (including uncompressed `__CLANG_OFFLOAD_BUNDLE__` entries), and
aggregates instruction coverage and missing mnemonics. Any failure returns a
nonzero exit code after processing all files. The probe does not launch kernels
or infer argument layouts. For execution coverage,
`uv run pytest tests/test_code_objects.py -k emulate_llvm` runs the six MICA
cases through LLVM assembly, linking and CPU emulation on both targets. It
requires AMDGPU LLVM tools and LLD.

```sh
uv run python -m tools.check_co_compat --manifest tools/aiter_samples.json --download --cache-dir /tmp/mica_aiter_cache -o aiter_compat.json
```

Measured across the 80 pinned ROCm/aiter code objects in
[tools/aiter_samples.json](tools/aiter_samples.json) (revision `04fea636`,
28 `gfx942` and 52 `gfx950`, including 2 Clang offload bundles):

| Metric | Before | After |
|---|---|---|
| Exact `.text` round trip | 16 / 80 | 80 / 80 |
| Static instruction coverage | 94,411 / 146,585 (64.41%) | 152,034 / 152,034 (100.0%) |
| Unique mnemonics fully covered | 50 / 287 | 327 / 327 |
| Static audit `decoded_ok` | 76 / 80 | 80 / 80 |

Two reduce kernels branch outside the entry symbol. The audit uses the
enclosing text section and resolves the PC-relative add/addc sequence.
Two MLA kernels save a return address in VCC before a direct branch into
a packed VALU leaf. The CFG includes all matching return sites. Unknown
indirect targets still fail recovery. This count measures CFG recovery only.

### Schedule and wave diagnostics

```sh
uv run python -m tools.compare_schedule -o target/emu-reports/schedule.json
uv run python -m tools.aiter_seam --cache target/aiter -o target/emu-reports/seam-original.json
MICA_THIN_ORACLE=1 uv run python -m tools.aiter_seam --cache target/aiter --drain -o target/emu-reports/seam-drain.json
```

The opt-in scheduler increased the static overlap count from 0 to 6
for GEMM v2 and 0 to 3 for Decode GEMV on gfx942 and gfx950. The four
outputs matched bitwise and passed independent verification. No GPU timing
was measured.

The original gfx942 MHC Seam v4s fails strict emulation at +0xa58 on a
pending load. The second experiment replaces nine raw 0xcf7f waits with
vmcnt(0) in memory. Seed 7 with two tokens matched NumPy and the external
oracle for both BF16 outputs and the FP32 statistics. This modified image
is excluded from the original binary count. The gfx950 emulator accepts scaled and unscaled
16×16×128 and 32×32×64 MX forms, including mixed FP8, BF8, FP6 and FP4
widths. Scaled forms select the two E8M0 bytes independently with
`op_sel` and `op_sel_hi`. Hardware validation remains open.

### Optional black-box differential tests

Use an external Python interpreter with an installed thin emulator. The
default test suite never imports thin. Set `MICA_THIN_PYTHON` to the absolute
interpreter path and `MICA_AITER_CACHE` to the directory containing `hsa/`.

```sh
MICA_THIN_ORACLE=1 uv run python -m tools.diff_oracle --suite all --seed 7 --extra-random-seeds 29 103 -o target/emu-reports/oracle.json
MICA_THIN_ORACLE=1 uv run pytest tests/test_diff_oracle.py -ra
```

The worker runs in a separate process with the same image and NumPy buffers.
The full report covers 28 local MICA launches and 31 AITER launches, plus 18
random floating-point launches per seed, 42 edge, matrix, PA and missing-wait
probes, and 54 pipeline hazard probes. Use `--suite mica` for the local checks only. The
gated test includes AITER when `MICA_AITER_CACHE` is set. A failed external
launch makes the comparison incomplete and returns a nonzero exit code. Only
successful, untainted launches contribute to the element-level bit agreement
ratio. Finite errors use thin as the reference. Relative error excludes zero
denominators. ULP distance merges signed zeros, while bit comparisons
distinguish them. Packed shuffle words and integer indices are compared as raw
bits. Non-MFMA random float cases require bit-exact output; MFMA random float
cases require zero NaN/Inf mismatches, zero dynamic hazards, and
`max_abs <= 1e-4`.

The local suite passed against thin checkout `ccfe796` with seed 7.

- Exact local suite: 28/28 passed with 266,870/266,870 identical output elements
  and zero dynamic hazards (`vadd`, `gemm_v1`, `decode_gemv`, `gemm_v2`
  BF16/FP16/FP8, `gemm_v3` XOR/plain, `gfx950` wide variants, `schedule=True`
  and `optimize_waits`-rewritten builds of `gemm_v2` and `decode_gemv`, and
  `compact_waits`-rewritten `vadd` shrunk from 29 to 28 instructions and 4 to 3
  waits on both `gfx942` and `gfx950`).
- Random floating-point suite: 18/18 launches matched bitwise for each
  of seeds 7, 29 and 103, covering 600,732 output elements across the seeds.
- All 42 probes passed. They include packed BF8 conversion in both halves,
  mixed FP8/BF8 dot products, scaled and unscaled MX formats, FP32 special
  values, address carries, partial EXEC and missing VM and LGKM waits.
- Pipeline hazard probes: 54/54 agreed on hazard presence and exact missing
  wait states (`deltas == [0]` wherever thin reports a wait-state deficit)
  across `VALU_WRITE_VGPR_TO_DPP`, `VALU_WRITE_VGPR_TO_MFMA`,
  `VALU_WRITE_VGPR_TO_READLANE`, 4-pass and 8-pass `MFMA_RAW_TO_VALU`,
  `MFMA_RAW_TO_MFMA_AB`, and overlapped `MFMA_RAW_TO_MFMA_C` on both targets.

The full run exits nonzero. All 31 AITER launches passed their NumPy
references in MICA, but thin produced no comparable output for those launches.
It reported 16 BF16 dot-product mode errors, 13 DX10 clamp errors, one DPP
error and one LDS write error. The report separates incomplete comparisons
from mismatches in `mica_summary` and `aiter_summary`. Only the local
28 launches contribute to the main bit ratio. Hardware timing and numerical
validation remain open.

### Run AITER kernels on CPU

The single-kernel runner reads the original [gfx950 A16W8 GEMM code object](https://github.com/ROCm/aiter/blob/04fea636d4b324b90309d156760992f7c2435a42/hsa/gfx950/a16w8gemm/a16w8gemm_bf16_fp8_n8192_k2048_m1.co),
verifies the SHA-256 digest and all 171 instructions, and checks wave masks,
output bits, trailing guard elements, input hashes and workgroup counts. Use
`--co path/to/kernel.co` instead of `--download` for offline runs.

```sh
uv run python -m tools.run_aiter_gemm --download --wave 0 -o wave0.json
uv run python -m tools.run_aiter_gemm --download --wave 1 --lane 63 -o wave1.json
uv run python -m tools.trace_view wave0.json wave1.json -o aiter.html
```

The multi-family regression runner executes 6 pinned AITER kernel families
(27 `.co` files, 31 runs across `gfx942` and `gfx950`) on CPU against
independent NumPy references and checks trailing guard elements and input
SHA-256 hashes on every run:

```sh
uv run python -m tools.run_aiter_kernels --case all --download --cache-dir /tmp/mica_aiter_cache -o aiter_regression.json
MICA_AITER_CACHE=/tmp/mica_aiter_cache uv run pytest tests/test_aiter_regression.py -v
```

| Family | Target | Binaries | Reference check |
|---|---|---|---|
| `a16w8gemm` | `gfx950` | 16 (`M1..M8`, `N4608_K8192` and `N8192_K2048`) | Bit-exact BF16 (`mismatches == 0`) |
| `mhc_seam_gates` | `gfx942` | 1 (`mhc_seam_gates_b40.co`) | FP64 ref, `atol=1e-5, rtol=1e-5` (max abs err `<= 3.02e-7`) |
| `fmha_bwd_odo` | `gfx950` | 1 (`bwd_hd256_odo_bf16_group.co`) | Bit-exact FP32 (`mismatches == 0`) |
| `fmha_bwd_dq_shuffle` | `gfx950` | 1 (`bwd_hd128_dq_shuffle.co`) | Bit-exact dword de-swizzle (`mismatches == 0`) |
| `topksoftmax` | `gfx942`, `gfx950` | 4 (`f32` and `bf16`, `renormalize=0` and `1`) | Exact top-4 indices; weights `atol=1e-5, rtol=1e-5` (max abs err `<= 3.06e-8`) |
| `pa_gqa8` | `gfx942`, `gfx950` | 4 (`pa_{bf16,fp16}_pertokenFp8_gqa8_2tg_4w.co`, `CL=19` and `275`) | FP64 attention ref, `atol=0.05, rtol=0.05` (max abs err `<= 0.0295`, dynamic per-head FP8 Q and P quantization) |

The interpreter supports Wave64 kernels with X, XY or XYZ workgroup IDs and
ABI version 4 padded kernarg layouts (zero-filled `by_value` `pad` / `*_pad`
slots of 4, 8 or 12 bytes). When descriptor kernarg size is zero, the last
metadata entry must end at `.kernarg_segment_size`. Supported extensions
include SMEM global loads, `global_* ... off` 64-bit VGPR pointers,
`v_add_co_u32` / `v_addc_co_u32`, `v_cvt_pk_fp8_f32` with `op_sel`,
`v_cvt_f32_f16`, `buffer_load_short_d16`, `buffer_{load,store}_dword{,x2,x4}`,
`v_readlane_b32` / `v_writelane_b32`, `s_set_gpr_idx_on` / `s_set_gpr_idx_off`
(mode 8 on `v_writelane_b32`), general DPP16 row/quad/bank/broadcast controls
with `bound_ctrl`/`fi`, FP32 `abs`/`neg` source modifiers, and unpublished-LDS
poison propagation that still fails if poisoned values reach stores, addresses,
or comparisons. `bwd_hd256_odo_bf16_group.co` bounds rows only against
`total_q`, so tiles crossing a batch boundary redundantly write the same row
values. CPU FP32 transcendentals (`v_exp_f32`, `v_rcp_f32`, `v_rsq_f32`,
`v_log_f32`) use host arithmetic and do not validate hardware rounding on
arbitrary inputs. Larger AITER GEMM, FMHA, FMOE and MLA kernels still need
additional instruction and modifier coverage.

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

### Optional PyTorch inference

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

Importing the module registers `torch.ops.mica.linear`. Both inputs must
be inference tensors on the same device with the same dtype. CPU runs
the gfx942 emulator. ROCm uses the current stream. Output is FP32.
Auto dispatch selects FP32 decode for M up to 16, BF16 v2 through 64
and BF16 v3 above 64. These thresholds are unbenchmarked. Decode promotes
BF16 to FP32. Larger FP32 inputs require explicit `"decode"` or `"v1"`.
The MFMA paths zero-pad inputs and crop outputs.

For seed 7 on the gfx942 CPU model, v3 plain and XOR at 128×128×256
matched NumPy. Conflicted LDS phases were 2,560/3,584 and 0/3,584.
See the [MI300X runner](docs/ROOFLINE_GUIDE.md) for GPU measurements.

### Binary rewriting and optimization

```sh
mica optimize original.co -o optimized.co [--waits-only] [--json]
mica verify --equivalence original.co optimized.co [--case CASE] [--seed SEED] [--json]
mica benchmark original.co optimized.co [--case gemm_v2] [--aiter-case CASE --aiter-cache target/aiter] [--gpu] [--json]
uv run python -m tools.compact_aiter --cache target/aiter -o target/emu-reports/compact.json
uv run python -m tools.optimize_waits_eval --aiter-cache target/aiter -o target/emu-reports/optimize-waits.json
uv run python -m tools.optimize_waits_eval --binary --aiter-cache target/aiter -o target/emu-reports/optimize-binary.json
```

`mica.compact_waits(image)` folds consecutive explicit wait regions.
`mica.optimize_waits(image)` runs fixed-point CFG-aware wait elimination,
wait-count relaxation, intra-block wait sinking, and adjacent wait merging
gated by `verify_flow_waits` and `audit_flow_hazards` on a zero-reparse
`Flow` IR. `mica.optimize_binary(image)` layers the full rewrite pipeline on
top:

- Explicit and implicit register dependency model (`SCC`, `VCC`, `EXEC`, `M0`,
  and control/sync fences).
- Sound alias-aware memory analysis (`Kernarg`, `Global`, `Lds`, `Scratch`,
  and `Unknown` address spaces, intra-block value-versioned base and
  constant-offset interval checks, and `v_xor_b32` constant-mask separation
  for XOR-swizzled double buffers).
- Pressure-guarded dependency-DAG list scheduling that hoists loads while
  preserving same-queue FIFO issue order, avoiding peak live VGPR/SGPR
  regressions, and preserving `s_clause` atomic bundles while still optimizing
  surrounding instructions.
- Hazard-slot filling (`fill_nop_slots`), cross-basic-block wait motion across
  single-predecessor unconditional and asymmetric conditional branches, and
  `s_nop` removal and binary-search wait-state shrinking checked against a
  local 16-state `HazardModel`.
- CFG register-pressure and occupancy analysis (`mica.analyze_binary`),
  enriched with ELF kernel descriptor allocations and LDS size.
- Independent equivalence verification (`mica.verify_equivalence`) checking
  non-`.text` ELF byte identity, CFG block/edge/terminator equality, FIFO
  non-sync instruction multiset matching, all register/special/fence/alias
  dependency edges, and wait/hazard audits.

All rewrite passes require one full-text kernel without relocations or
indirect control flow and keep ELF file size fixed by padding the tail with
`s_code_end`. Raw wait immediates and `expcnt` remain strict fences.
`tests/test_binary_rewrite_fuzz.py` exercises 32 deterministic fuzz kernels
across `gfx942` and `gfx950` (with dual-schedule `check_async=True` replay)
plus 10 negative mutation cases rejected by `verify_equivalence`.

Seed 7 evaluation via `tools.optimize_waits_eval --binary` passed 47/47 runs
(16 MICA launches and 31 AITER runs across 27 unique `.co` files) with
bit-identical outputs under dual-wave-order `check_async=True` replay, passing
NumPy references, and zero audit errors:

- Across the 27 cached AITER binaries: 22,220 to 22,044 static instructions
  (-176), 516 to 499 waits (16 redundant waits eliminated, 1 merged, 4 relaxed,
  157 wait slots sunk), 3 hazard slots filled, 14,768 load slots hoisted,
  5,911 scheduled ops moved, 1,122 of 1,138 alias queries proven `NoAlias`,
  159 `s_nop`s removed, 59 `s_nop`s shrunk, and 347 NOP wait states saved.
- `pa_bf16_pertokenFp8_gqa8_2tg_4w.co` (`gfx942`): 2,787 to 2,760 instructions,
  4,169 load slots hoisted, 1,242 ops moved, 1 wait relaxed, 436/440 `NoAlias`,
  27 `s_nop`s removed, 14 shrunk, 54 wait states saved, static stall proxy
  376 to 160 (57.45% reduction), peak 198 live VGPRs (2 waves/SIMD,
  VGPR-limited), independently verified across 42 blocks and 29,136 dependency
  edges (`optimize_binary` 4.44 s, `verify_equivalence` 0.16 s).
- `pa_bf16_pertokenFp8_gqa8_2tg_4w.co` (`gfx950`): 2,547 to 2,520 instructions,
  1,221 load slots hoisted, 1,070 ops moved, 1 wait relaxed, 124/128 `NoAlias`,
  27 `s_nop`s removed, 14 shrunk, 52 wait states saved (`optimize_binary`
  8.04 s, `verify_equivalence` 0.12 s).
- `a16w8gemm_bf16_fp8_n8192_k2048_m1.co`: 171 to 168 instructions, 8 to 7
  waits, 34 load slots hoisted, 25 ops moved, 2 `s_nop`s removed (7 wait states
  saved; `optimize_binary` 0.02 s, `verify_equivalence` 0.003 s).
- `mhc_seam_gates_b40.co`: 266 to 259 instructions, 14 load slots hoisted, 35
  ops moved, 3 hazard slots filled, 7 `s_nop`s removed, 3 shrunk (11 wait
  states saved; `optimize_binary` 0.10 s, `verify_equivalence` 0.006 s).
- `tools.mi300x --preflight --binary --aiter-cache target/aiter` passed 23
  native and 14 AITER CPU checks (`hardware=NOT_RUN`).

GPU timing (`mica benchmark --gpu`) and stall reduction remain unverified
until MI300X measurement.
