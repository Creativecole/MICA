"""MI300X / MI355X Roofline modeling and `rocprofv3` hardware counter analysis.

Follows empirical hardware validation methodology:
1. Measure actual pure-MFMA ceiling (power-wall adjusted) and HBM streaming bandwidth
   rather than relying solely on datasheet peaks.
2. Parse non-multiplexed `rocprofv3` counter passes (`SQ_VALU_MFMA_BUSY_CYCLES`,
   `GRBM_GUI_ACTIVE`, `SQ_LDS_BANK_CONFLICT`, `TCC_HIT`/`TCC_MISS`, `SQ_WAIT_ANY`).
3. Report alternating-round medians to cancel thermal/power clock drift.
"""

from __future__ import annotations

import csv
import io
import statistics
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class HardwareCeiling:
    """Empirically measured (or datasheet) ceilings for Roofline normalization."""

    target: str
    measured_mfma_tflops: float
    datasheet_bf16_tflops: float
    measured_hbm_gbs: float
    cus: int
    simds_per_cu: int = 4
    datasheet_fp32_tflops: float = 163.4
    measured_fp32_tflops: float | None = None
    provenance: str = "user supplied"

    @property
    def ridge_point_flop_per_byte(self) -> float:
        """Arithmetic intensity (FLOP/B) where memory roof meets BF16 compute roof."""
        return (self.measured_mfma_tflops * 1e12) / (self.measured_hbm_gbs * 1e9)

    def compute_peak_tflops(self, elem_bytes: int) -> tuple[float, float]:
        """Return `(measured_tflops, datasheet_tflops)` for the input element width."""
        if elem_bytes >= 4:
            measured = (
                self.measured_fp32_tflops
                if self.measured_fp32_tflops is not None
                else self.datasheet_fp32_tflops
            )
            return measured, self.datasheet_fp32_tflops
        return self.measured_mfma_tflops, self.datasheet_bf16_tflops


MI300X_CEILING = HardwareCeiling(
    target="gfx942",
    measured_mfma_tflops=1133.0,
    datasheet_bf16_tflops=1307.44,
    measured_hbm_gbs=3854.7,
    cus=304,
    datasheet_fp32_tflops=163.4,
    provenance="Reference values for MI300X VF with ROCm 6.x, not measured by MICA",
)

MI355X_CEILING = HardwareCeiling(
    target="gfx950",
    measured_mfma_tflops=2200.0,
    datasheet_bf16_tflops=2500.0,
    measured_hbm_gbs=7200.0,
    cus=256,
    datasheet_fp32_tflops=326.8,
    provenance="Unverified modeling assumptions, replace with measurements before reporting efficiency",
)


@dataclass(frozen=True)
class RooflinePoint:
    """Computed Roofline metrics for a single GEMM / GEMV problem shape."""

    label: str
    m: int
    n: int
    k: int
    elem_bytes: int
    output_bytes: int
    median_ms: float
    tflops: float
    effective_bw_gbs: float
    arithmetic_intensity: float
    regime: str  # "compute-bound" or "memory-bound"
    pct_measured_roofline: float
    pct_datasheet_peak: float


def compute_roofline(
    label: str,
    m: int,
    n: int,
    k: int,
    median_ms: float,
    *,
    elem_bytes: int = 2,
    output_bytes: int = 4,
    ceiling: HardwareCeiling = MI300X_CEILING,
) -> RooflinePoint:
    """Computes TFLOP/s, effective bandwidth, arithmetic intensity, and Roofline efficiency."""
    if median_ms <= 0:
        raise ValueError("median_ms must be positive")
    if min(m, n, k, elem_bytes, output_bytes) <= 0:
        raise ValueError("dimensions and element widths must be positive")
    flops = 2.0 * m * n * k
    bytes_moved = float(elem_bytes) * (m * k + k * n) + output_bytes * m * n
    sec = median_ms * 1e-3
    tflops = flops / sec / 1e12
    bw_gbs = bytes_moved / sec / 1e9
    ai = flops / bytes_moved
    measured_compute, datasheet_compute = ceiling.compute_peak_tflops(elem_bytes)
    ridge = (measured_compute * 1e12) / (ceiling.measured_hbm_gbs * 1e9)
    regime = "compute-bound" if ai >= ridge else "memory-bound"

    if regime == "compute-bound":
        pct_roof = 100.0 * tflops / measured_compute
    else:
        pct_roof = 100.0 * bw_gbs / ceiling.measured_hbm_gbs

    return RooflinePoint(
        label=label,
        m=m,
        n=n,
        k=k,
        elem_bytes=elem_bytes,
        output_bytes=output_bytes,
        median_ms=median_ms,
        tflops=tflops,
        effective_bw_gbs=bw_gbs,
        arithmetic_intensity=ai,
        regime=regime,
        pct_measured_roofline=pct_roof,
        pct_datasheet_peak=100.0 * tflops / datasheet_compute,
    )


@dataclass(frozen=True)
class RocprofSummary:
    """Key microarchitectural metrics extracted from a `rocprofv3` counter CSV."""

    kernel: str
    sq_waves: float
    grbm_gui_active: float
    xdl_pipe_busy_pct: float
    lds_bank_conflicts: float
    l2_hit_rate_pct: float
    wait_ratio_pct: float


def parse_rocprofv3_csv(csv_text: str, *, simds_per_xcd: int = 152) -> list[RocprofSummary]:
    """Parses `rocprofv3` CSV output into per-kernel XDL utilization, bank conflicts, and L2 hit rate.

    On SPX MI300X (8 XCDs x 38 CUs x 4 SIMDs = 1216 SIMDs; 152 SIMDs per XCD),
    `GRBM_GUI_ACTIVE` aggregates across the 8 XCD GRBM instances, so
    `SQ_VALU_MFMA_BUSY_CYCLES / (152 * GRBM_GUI_ACTIVE)` gives chip-wide XDL utilization.
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    by_kernel: dict[str, dict[str, float]] = {}
    for row in reader:
        kname = (row.get("Kernel_Name") or row.get("kernel") or "kernel").strip().strip('"').removesuffix(".kd")
        bucket = by_kernel.setdefault(kname, {})
        # Supports both wide CSV (counter columns) and long CSV (Counter_Name / Counter_Value).
        # Aggregate across multiple dispatches of the same kernel rather than overwriting.
        if "Counter_Name" in row and "Counter_Value" in row:
            cname = (row["Counter_Name"] or "").strip()
            raw = (row["Counter_Value"] or "").strip()
            if cname and raw:
                bucket[cname] = bucket.get(cname, 0.0) + float(raw)
        else:
            for k, v in row.items():
                if k in ("Kernel_Name", "kernel") or not v:
                    continue
                try:
                    ckey = k.strip()
                    bucket[ckey] = bucket.get(ckey, 0.0) + float(v)
                except ValueError:
                    pass

    out: list[RocprofSummary] = []
    for kname, c in by_kernel.items():
        grbm = c.get("GRBM_GUI_ACTIVE", 0.0)
        mfma_cyc = c.get("SQ_VALU_MFMA_BUSY_CYCLES", 0.0)
        xdl_pct = (100.0 * mfma_cyc / (simds_per_xcd * grbm)) if grbm > 0 else 0.0
        hit = c.get("TCC_HIT_sum", c.get("TCC_HIT", 0.0))
        miss = c.get("TCC_MISS_sum", c.get("TCC_MISS", 0.0))
        l2_pct = (100.0 * hit / (hit + miss)) if (hit + miss) > 0 else 0.0
        sq_busy = c.get("SQ_BUSY_CYCLES", c.get("SQ_BUSY", 0.0))
        sq_wait = c.get("SQ_WAIT_ANY", 0.0)
        wait_pct = (100.0 * sq_wait / sq_busy) if sq_busy > 0 else 0.0

        out.append(
            RocprofSummary(
                kernel=kname,
                sq_waves=c.get("SQ_WAVES", 0.0),
                grbm_gui_active=grbm,
                xdl_pipe_busy_pct=xdl_pct,
                lds_bank_conflicts=c.get("SQ_LDS_BANK_CONFLICT", 0.0),
                l2_hit_rate_pct=l2_pct,
                wait_ratio_pct=wait_pct,
            )
        )
    return out


def alternating_median_ms(
    candidates: dict[str, Callable[[], float]],
    *,
    rounds: int = 11,
) -> dict[str, float]:
    """Runs candidate timing functions in alternating rounds to cancel thermal clock drift."""
    samples: dict[str, list[float]] = {name: [] for name in candidates}
    names = list(candidates.keys())
    for r in range(rounds):
        order = names if r % 2 == 0 else list(reversed(names))
        for name in order:
            samples[name].append(candidates[name]())
    return {name: float(statistics.median(vals)) for name, vals in samples.items()}
