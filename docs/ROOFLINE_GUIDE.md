# MI300X profiling plan

The offline sweep estimates resource usage. The following procedure requires a validated GPU kernel and a timing harness. MICA does not yet provide a GEMM or GEMV timing harness.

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
