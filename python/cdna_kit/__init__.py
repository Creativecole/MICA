"""cdna-kit: Instruction-level DSL, deterministic compiler, layout algebra, and ELF64 auditor
for AMD CDNA 3 (gfx942) and CDNA 4 (gfx950) GPUs.
"""

from __future__ import annotations

from cdna_kit.audit import audit_asm, audit_code_object, format_audit_markdown
from cdna_kit.compiler import CompileError, CompiledKernel, compile
from cdna_kit.dsl import Args, Builder, KernelDef, LdsRegion, Val, cdiv
from cdna_kit.layout import BankConflictReport, Layout, Swizzle, SwizzledLayout, analyze_lds_banks
from cdna_kit.roofline import RooflinePoint, compute_roofline, parse_rocprofv3_csv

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
    "cdiv",
    "compile",
    "compute_roofline",
    "format_audit_markdown",
    "parse_rocprofv3_csv",
]
