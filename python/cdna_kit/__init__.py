"""cdna-kit: Instruction-level DSL, deterministic compiler, layout algebra, and ELF64 auditor
for AMD CDNA 3 (gfx942) and CDNA 4 (gfx950) GPUs.
"""

from __future__ import annotations

from typing import Any

from cdna_kit.compiler import CompileError, CompiledKernel, compile
from cdna_kit.dsl import Args, Builder, KernelDef, LdsRegion, Val, cdiv
from cdna_kit.layout import BankConflictReport, Layout, Swizzle, SwizzledLayout, analyze_lds_banks
from cdna_kit.roofline import RooflinePoint, compute_roofline, parse_rocprofv3_csv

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


def __getattr__(name: str) -> Any:
    # Lazily resolve `cdna_kit.audit` exports so `python -m cdna_kit.audit` runs without
    # triggering Python's `runpy` duplicate-import RuntimeWarning.
    if name in _AUDIT_EXPORTS:
        from cdna_kit import audit as _audit

        return getattr(_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Args",
    "BankConflictReport",
    "Builder",
    "CompileError",
    "CompiledKernel",
    "KernelDef",
    "Layout",
    "LdsRegion",
    "RooflinePoint",
    "Swizzle",
    "SwizzledLayout",
    "Val",
    "analyze_lds_banks",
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
