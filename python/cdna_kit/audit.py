"""Python API and CLI for static auditing of AMDGPU ELF64 `.co` binaries and `.s` assemblies.

Usage:
    python -m cdna_kit.audit path/to/kernel.co [--target gfx942] [--json]
    python -m cdna_kit.audit path/to/disasm.s  --target gfx942
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from cdna_kit import _native


def audit_asm(asm_text: str, *, target: str = "gfx942", name: str = "kernel") -> dict[str, Any]:
    """Audits AMDGCN `.s` assembly or `llvm-objdump -d` disassembly via the Rust core."""
    return json.loads(_native.audit_asm_json(asm_text, target, name))


def audit_code_object(
    source: bytes | str | Path,
    *,
    target_hint: str | None = None,
) -> list[dict[str, Any]]:
    """Audits every kernel inside an ELF64 `.co` code object (or clang offload bundle)."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    return json.loads(_native.audit_code_object_json(raw, target_hint))


def format_audit_markdown(reports: list[dict[str, Any]]) -> str:
    """Formats one or more Rust audit reports into a clean Markdown engineering table."""
    lines = [
        "| Kernel | Target | VGPR/AGPR/SGPR | LDS (B) | WG/CU (Occ%) | Instrs (MFMA/VMEM/DMA/DS/Spill) | Findings |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        desc = r.get("descriptor") or {}
        res = r.get("residency") or {}
        mix = r.get("mix") or {}
        regs = (
            f"{desc.get('vgpr_split', '-')}/{desc.get('agpr_count', '-')}/{desc.get('allocated_sgprs', '-')}"
            if desc
            else "-"
        )
        lds = str(desc.get("lds_bytes", "-")) if desc else "-"
        occ = (
            f"{res['wgs_per_cu']} ({res['occupancy_pct']:.1f}%)"
            if "wgs_per_cu" in res
            else "-"
        )
        mix_str = (
            f"{mix.get('total', 0)} ({mix.get('mfma', 0)}/{mix.get('vmem_load', 0) + mix.get('vmem_store', 0)}"
            f"/{mix.get('vmem_lds_dma', 0)}/{mix.get('ds_read', 0) + mix.get('ds_write', 0)}"
            f"/{mix.get('scratch', 0)})"
        )
        findings = r.get("findings") or []
        lines.append(
            f"| `{r['kernel']}` | `{r['target']}` | {regs} | {lds} | {occ} | {mix_str} | {len(findings)} |"
        )

    for r in reports:
        findings = r.get("findings") or []
        if r.get("decode_note"):
            lines.append(f"\n> Note (`{r['kernel']}`): {r['decode_note']}")
        if findings:
            lines.append(f"\n### Findings for `{r['kernel']}` ({len(findings)})")
            for f in findings:
                loc = (
                    f"+{f['byte_offset']:#x}"
                    if f.get("byte_offset") is not None
                    else f"line {f.get('line', '?')}"
                )
                lines.append(
                    f"- **[{f['severity']}:{f['kind']}]** ({loc}) `{f['instr_text']}`: {f['message']}"
                )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static auditor for CDNA3/CDNA4 .co and .s kernels")
    parser.add_argument("path", type=Path, help="Path to an ELF64 .co binary or .s/.asm disassembly")
    parser.add_argument("--target", default=None, help="Target arch hint (gfx942 or gfx950)")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON report")
    args = parser.parse_args(argv)

    p: Path = args.path
    if not p.exists():
        print(f"error: file not found: {p}", file=sys.stderr)
        return 2

    raw = p.read_bytes()
    is_elf = raw.startswith(b"\x7fELF") or raw.startswith(b"__CLANG_OFFLOAD_BUNDLE__")
    if is_elf:
        reports = audit_code_object(raw, target_hint=args.target)
    else:
        target = args.target or "gfx942"
        reports = [audit_asm(raw.decode("utf-8", errors="replace"), target=target, name=p.stem)]

    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        print(format_audit_markdown(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
