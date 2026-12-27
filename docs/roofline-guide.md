# MI300X profiling

The runner validates gfx942 binaries before timing them on MI300X. CPU
preflight needs the MICA extension and NumPy. Hardware validation also
needs ROCm PyTorch. Timing and counter collection require hipcc, rocBLAS
development headers and libraries, rocprofv3 and performance counter access.
The hardware path remains unverified.

Run the following from the checkout. Omit `--aiter-cache target/aiter` to
run only native MICA cases. The optional cache must already contain the
pinned files under `hsa/gfx942`.

```sh
uv run --no-sync python -m tools.mi300x --preflight [--target gfx942|gfx950] [--binary] --aiter-cache target/aiter
uv run --no-sync python -m tools.mi300x --validate-only [--target gfx942|gfx950] [--binary] --aiter-cache target/aiter
uv run --no-sync python -m tools.mi300x --output target/mi300x [--target gfx942|gfx950] [--shapes default|llm|hipblaslt|all] [--binary] --aiter-cache target/aiter
uv run --no-sync mica benchmark original.co optimized.co --case gemm_v2 --gpu
```

Each invocation creates its own run directory. The first command runs
only the CPU checks. The second adds hardware validation. The third also
times each method and collects counters after validation succeeds.

- `preflight.json` records the CPU audit, image hashes, NumPy comparisons
  and output hashes for native kernels. It includes each scheduled variant
  whose bytes differ from the original. All CPU launches use asynchronous
  replay. The hardware status is `NOT_RUN`.
- `diff.json` records MI300X comparisons. Native outputs must match CPU
  bits including the guard region and inputs must stay unchanged. The five
  pinned AITER images cover seven MHC, TopK and PagedAttention cases.
  Each original and wait-optimized pair must produce identical buffers on
  the same backend. Each run checks the family-specific NumPy tolerances,
  inputs and guards. Cross-backend bit equality for AITER is recorded
  separately because floating-point approximations can vary. Only the
  pinned gfx942 images use this runner's 16-byte argument slots and
  256-thread launch configuration.
- `timing.json` records unprofiled GPU event medians for decode (1,4096,4096)
  and GEMM v1, v2, v3 plain and v3 XOR (1024,1024,1024) under `--shapes default`,
  or larger LLM and GEMM v5 vs hipBLASLt sweeps under `--shapes llm|hipblaslt|all`.
  The LLM sweep compares FP32, scalar BF16 and packed BF16 decode at (1,8192,8192) with the same integer inputs.
  Each shape runs MICA, rocBLAS GEMM Ex, hipBLASLt (with cached plans outside the
  timed loop when available), and PyTorch mm on the same small integer inputs.
  The timing excludes compilation, heuristic planning, packing and padding. It includes 20
  dispatches per sample, 11 alternating rounds after 25 warmups per method.
  PyTorch BF16 mm writes BF16. The other outputs are FP32.
- `roofline.csv` and `roofline.json` include one separate profiled dispatch per
  MICA (and `mica_opt` when `--binary` is set) launch. The default counter is
  `SQ_LDS_BANK_CONFLICT`. Set `--counter` to the corresponding supported name from
  `rocprofv3 --list-avail` if needed. Missing or mismatched dispatch counts fail the
  run. Raw profiler output is retained.

The MI300X roof uses `MI300X_CEILING` (5.3 TB/s HBM, 163.4 FP32 TFLOP/s and 1,307.44 dense BF16 TFLOP/s);
`--target gfx950` selects `MI355X_CEILING` modeling assumptions.
Effective bandwidth counts one read per input and one write per output.
Actual HBM traffic, clock stability and sustained ceilings require separate measurements.

## Calibrate GEMM dispatch

On a ROCm host, set `CLOCK_MHZ` to the sustained clock observed under load and run
`uv run --with torch python -m tools.calibrate_gemm --target gfx942 --clock-mhz "$CLOCK_MHZ" > rates.json`.
Use `gfx950` on CDNA 4. The probe checks FP32 vector addition, then times one workgroup and a 768 MiB stream. It uses the small launch as an overhead estimate and the difference to estimate effective bandwidth. Both include runtime effects.

Load the JSON object with `GemmCalibration(**rates)` from `mica.autotune` and pass it as `calibration=` to `build_gemm_dispatch_table`. Each stage adds launch overhead to the larger of simulated compute time and minimum traffic time. The model counts partial writes and reads separately. The table retains `hardware=NOT_RUN` until candidates are timed. Cache reuse, clock changes and contention can change the ranking.

## 1. Establish empirical ceilings

- Validate results against a reference implementation before timing.
- Measure sustained BF16 compute throughput with a compute microbenchmark and HBM bandwidth with a working set larger than the caches. Record hardware, clocks, software versions and shape.
- Compute the ridge point in FLOP/byte by dividing measured FLOP/s by bytes/s. Compare it with the arithmetic intensity of the actual kernel, including partial results and redundant reads.

## 2. Fair Timing Protocol

1. Warm up at least 25 launches to load `.co` modules and stabilize clocks.
2. Alternate candidate kernels across >= 11 rounds so thermal and clock drift affects candidates equally; report medians.
3. Sample `amd-smi` power and XCD clock in a separate untimed pass so telemetry subprocesses do not perturb GPU event intervals.

## 3. Hardware Counters with `rocprofv3`

Collect supported counters in separate passes. Check MFMA activity, cache hit rates and LDS bank conflicts against the measured access pattern. The offline model assumes contiguous lane phases and cannot replace hardware counters.

## Model inputs

`compute_roofline` defaults to 2-byte inputs and a 4-byte output. Use `elem_bytes=4` for FP32 inputs or `output_bytes=2` for BF16 output. The resulting traffic counts one read of each input and one write of the output. Pass padded dimensions to model the executed tile volume and logical dimensions to report useful work. Inspect `HardwareCeiling.provenance` before interpreting percentages. The bundled MI355X values are assumptions.
