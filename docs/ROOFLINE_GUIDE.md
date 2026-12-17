# MI300X (`gfx942`) Roofline & Profiling Guide

## 1. Establish Empirical Hardware Ceilings (Do Not Trust Datasheet Alone)

On a 750 W TDP AMD Instinct MI300X (SPX partition: 8 XCDs x 38 CUs = 304 CUs, 1,216 XDL pipes):

- **Compute ceiling**: Measure sustained back-to-back `v_mfma_f32_16x16x16_bf16` with zero memory traffic. TDP throttling typically places sustained BF16 MFMA ceiling near ~1,133 TFLOP/s (~1.87 GHz) versus the 1,307.4 TFLOP/s (2.10 GHz) datasheet number.
- **Bandwidth ceiling**: Measure large-tensor streaming copy (`> 1 GiB` to bypass the 256 MiB MALL / 4 MiB per-XCD L2) to obtain empirical HBM3 bandwidth (~3,855 GB/s).
- **Ridge point**: `AI_ridge = 1133.0 TFLOP/s / 3.855 TB/s ≈ 294 FLOP/B`.
  - **Prefill GEMM** (`M = 512..16384`): `AI >> 294 FLOP/B` → **Compute-bound** (`gemm_v3_swizzle_db`).
  - **Decode GEMV** (`M = 1..16`): `AI ≈ 1..16 FLOP/B` → **Memory-bound** (`decode_gemv`).

## 2. Fair Timing Protocol

1. Warm up at least 25 launches to load `.co` modules and stabilize clocks.
2. Alternate candidate kernels across >= 11 rounds (`alternating_median_ms`) so thermal and clock drift affects candidates equally; report medians.
3. Sample `amd-smi` power and XCD clock in a separate untimed pass so telemetry subprocesses do not perturb GPU event intervals.

## 3. Hardware Counters with `rocprofv3`

Collect non-multiplexed counter passes (`<= 6` counters per pass):

```bash
rocprofv3 --pmc SQ_WAVES GRBM_GUI_ACTIVE SQ_VALU_MFMA_BUSY_CYCLES SQ_LDS_BANK_CONFLICT \
  --output-format csv -- python -m inference_bench.bench_mi300x --target gfx942
```

Feed the resulting CSV directly into `cdna_kit.parse_rocprofv3_csv(...)` to compute:

- **Chip-wide XDL pipe duty**: `SQ_VALU_MFMA_BUSY_CYCLES / (152 * GRBM_GUI_ACTIVE)`
- **LDS bank conflicts**: `SQ_LDS_BANK_CONFLICT` (target: `0`, proven statically via `verify_gemm_lds_swizzle`)
- **L2 hit rate**: `TCC_HIT / (TCC_HIT + TCC_MISS)`
- **Stall / wait ratio**: `SQ_WAIT_ANY / SQ_BUSY_CYCLES`
