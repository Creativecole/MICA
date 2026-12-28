"""mica: Instruction-level DSL, deterministic compiler, layout algebra, and ELF64 auditor
for AMD CDNA 3 (gfx942) and CDNA 4 (gfx950) GPUs.
"""

from __future__ import annotations

from typing import Any

from mica.binary import benchmark_binary, verify_equivalence
from mica.compiler import CompileError, CompiledKernel, compile
from mica.dsl import Args, Builder, KernelDef, LaneCond, LdsRegion, LoopHandle, ScalarCond, Val, cdiv
from mica.layout import BankConflictReport, Layout, Swizzle, SwizzledLayout, analyze_lds_banks
from mica.lds import LdsInstructionReport, analyze_lds_instruction
from mica.ops import O, OpCall
from mica.primitives import (
    AddrExpr,
    BufferView,
    CooperativeCopy2D,
    CopyCoords,
    DoubleBufferPipeline,
    LdsPointer,
    LdsTile,
    MFMAAtom,
    MFMA_16X16X16_BF16,
    MFMA_16X16X32_BF16,
    MFMA_16X16X32_FP8,
    MFMA_16X16X128_FP4,
    MFMA_32X32X8_BF16,
    MFMA_32X32X16_BF16,
    MfmaCoords,
    interleave,
    wave_reduce_max,
    wave_reduce_max_dpp,
    wave_reduce_sum,
    wave_reduce_sum_dpp,
    wg_reduce_max,
    wg_reduce_sum,
    xcd_swizzle_2d,
    xcd_swizzle_coords,
)
from mica.roundtrip import (
    BinaryProfile,
    BinaryOptResult,
    RoundtripResult,
    WaitOptResult,
    analyze_binary,
    compact_waits,
    instruction_coverage,
    optimize_binary,
    repair_waits,
    optimize_waits,
    reencode_text,
    roundtrip_co,
    simulate_perf,
    simulate_perf_timeline,
)
from mica.roofline import RooflinePoint, compute_roofline, parse_rocprofv3_csv

_AUDIT_EXPORTS = frozenset(
    {
        "audit_asm",
        "audit_code_object",
        "audit_path",
        "format_audit_markdown",
        "scan_flydsl_file",
        "scan_flydsl_source",
    }
)

_AUTOTUNE_EXPORTS = frozenset(
    {
        "TuneCandidate",
        "TuneReport",
        "autotune_kernel",
        "gemm_config_space",
    }
)


def __getattr__(name: str) -> Any:
    # Lazily resolve `mica.audit` and `mica.autotune` exports so `python -m mica.audit`
    # and `python -m mica.autotune` run without `runpy` duplicate-import RuntimeWarnings.
    if name in _AUDIT_EXPORTS:
        from mica import audit as _audit

        return getattr(_audit, name)
    if name in _AUTOTUNE_EXPORTS:
        from mica import autotune as _autotune

        return getattr(_autotune, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AddrExpr",
    "Args",
    "BankConflictReport",
    "LdsInstructionReport",
    "BufferView",
    "Builder",
    "CompileError",
    "CompiledKernel",
    "CooperativeCopy2D",
    "CopyCoords",
    "DoubleBufferPipeline",
    "KernelDef",
    "LaneCond",
    "Layout",
    "LdsPointer",
    "LdsRegion",
    "LdsTile",
    "LoopHandle",
    "MFMAAtom",
    "MFMA_16X16X16_BF16",
    "MFMA_16X16X32_BF16",
    "MFMA_16X16X32_FP8",
    "MFMA_16X16X128_FP4",
    "MFMA_32X32X8_BF16",
    "MFMA_32X32X16_BF16",
    "MfmaCoords",
    "O",
    "OpCall",
    "RooflinePoint",
    "RoundtripResult",
    "ScalarCond",
    "TuneCandidate",
    "TuneReport",
    "WaitOptResult",
    "autotune_kernel",
    "gemm_config_space",
    "interleave",
    "wave_reduce_max",
    "wave_reduce_max_dpp",
    "wave_reduce_sum",
    "wave_reduce_sum_dpp",
    "wg_reduce_max",
    "wg_reduce_sum",
    "xcd_swizzle_2d",
    "xcd_swizzle_coords",
    "instruction_coverage",
    "compact_waits",
    "BinaryOptResult",
    "BinaryProfile",
    "analyze_binary",
    "benchmark_binary",
    "verify_equivalence",
    "optimize_binary",
    "repair_waits",
    "optimize_waits",
    "reencode_text",
    "roundtrip_co",
    "simulate_perf",
    "simulate_perf_timeline",
    "Swizzle",
    "SwizzledLayout",
    "Val",
    "analyze_lds_banks",
    "analyze_lds_instruction",
    "audit_asm",
    "audit_code_object",
    "audit_path",
    "cdiv",
    "compile",
    "compute_roofline",
    "format_audit_markdown",
    "parse_rocprofv3_csv",
    "scan_flydsl_file",
    "scan_flydsl_source",
]
