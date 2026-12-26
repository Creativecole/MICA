"""Python API and CLI for static auditing of AMDGPU ELF64 `.co` binaries, `.s` assemblies,
and FlyDSL/MLIR inline-assembly sources (`.py` and `.json` kernel packages).

Usage:
    python -m mica.audit path/to/kernel.co [--target gfx942] [--json]
    python -m mica.audit path/to/disasm.s  --target gfx942
    python -m mica.audit path/to/co_dir/   [--target gfx942] [--fail-on-error]
    python -m mica.audit path/to/flydsl/   --scan-flydsl [--target gfx942]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

from mica import _native

_AMDGCN_MNEM_RE = re.compile(
    r"\b(?:s_mov_b32|s_mov_b64|s_add_u32|s_nop|s_waitcnt|s_barrier|s_endpgm|"
    r"buffer_load_\w+|buffer_store_\w+|global_load_\w+|global_store_\w+|"
    r"ds_read\w*|ds_write\w*|v_mfma_\w+|v_mov_b32\w*|v_add_\w+|v_fma\w*)\b"
)
_DOLLAR_RE = re.compile(r"\$(\d+)")
_WAITCNT_EMPTY_RE = re.compile(r"\b(vmcnt|lgkmcnt|expcnt)\(\s*\)")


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


def _eval_string_template(node: ast.AST) -> str | None:
    """Evaluates Python string literals, f-strings, and `+` concatenations into an asm template."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            elif isinstance(val, ast.FormattedValue):
                # Preserve numeric-looking placeholders inside waitcnt(...) / offset:...
                prev = parts[-1] if parts else ""
                if prev.endswith(("(", "offset:", "offset0:", "offset1:")):
                    parts.append("0")
                else:
                    parts.append("")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_string_template(node.left)
        right = _eval_string_template(node.right)
        if left is None and right is None:
            return None
        return (left or "") + (right or "")
    return None


def _parse_constraint_classes(constraints: str | None) -> list[str]:
    """Parses LLVM inline-asm constraints (e.g. `'s,v,s'` or `'=v,s,v'`) into register classes."""
    if not constraints:
        return []
    out: list[str] = []
    for raw_tok in constraints.split(","):
        tok = raw_tok.strip()
        if not tok or tok.startswith("~"):
            continue
        cleaned = tok.lstrip("=&+").strip("{}")
        if cleaned.startswith(("a", "A")):
            out.append("a")
        elif cleaned.startswith(("s", "S")):
            out.append("s")
        elif cleaned.startswith(("v", "V")):
            out.append("v")
        else:
            out.append("v")
    return out


def _normalize_inline_asm(raw_asm: str, constraints: str | None) -> str:
    """Normalizes LLVM/FlyDSL `$0`/`$1` placeholders into concrete AMDGCN operands for auditing."""
    classes = _parse_constraint_classes(constraints)
    text = raw_asm.replace("\\n", "\n").replace("\\t", "\t")
    text = _WAITCNT_EMPTY_RE.sub(r"\1(0)", text)

    out_lines: list[str] = []
    for raw_line in text.splitlines():
        line = " ".join(raw_line.strip().split())
        if not line:
            continue
        # Handle `;`-separated multiple instructions on a single inline-asm line.
        for sub in line.split(";"):
            sub = sub.strip()
            if not sub:
                continue
            is_buffer_lds = sub.startswith("buffer_load_") and "lds" in sub.split()

            def _subst(match: re.Match[str]) -> str:
                idx = int(match.group(1))
                reg_cls = classes[idx] if idx < len(classes) else "v"
                # In `buffer_load_* vaddr, srsrc, soffset ... lds`, srsrc is a 4-SGPR descriptor.
                if is_buffer_lds and reg_cls == "s" and idx == 2:
                    base = (idx * 4) % 96
                    return f"s[{base}:{base + 3}]"
                if reg_cls == "s":
                    return f"s{idx}"
                if reg_cls == "a":
                    return f"a{idx}"
                return f"v{idx}"

            sub = _DOLLAR_RE.sub(_subst, sub)
            out_lines.append(sub)
    return "\n".join(out_lines)


def _extract_inline_asm_snippets(py_source: str) -> list[tuple[int, str, str | None]]:
    """Extracts `(line_no, asm_template, constraints)` tuples from Python/FlyDSL source."""
    try:
        tree = ast.parse(py_source)
    except SyntaxError:
        return []

    snippets: list[tuple[int, str, str | None]] = []
    visited_nodes: set[int] = set()

    # Pass 1: explicit `InlineAsmOp(...)` / `inline_asm(...)` calls (captures constraints accurately).
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = ""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id
        if func_name not in {"InlineAsmOp", "inline_asm", "asm"}:
            continue

        asm_str: str | None = None
        constraints: str | None = None
        asm_node: ast.AST | None = None

        # Check keyword arguments first (`asm_string=...`, `constraints=...`).
        for kw in node.keywords:
            if kw.arg in {"asm_string", "asm", "code"}:
                asm_str = _eval_string_template(kw.value)
                asm_node = kw.value
            elif kw.arg == "constraints":
                constraints = _eval_string_template(kw.value)

        # Otherwise scan positional arguments for the first AMDGCN-looking string template.
        if asm_str is None:
            for pos_idx, arg in enumerate(node.args):
                cand = _eval_string_template(arg)
                if cand and _AMDGCN_MNEM_RE.search(cand):
                    asm_str = cand
                    asm_node = arg
                    if pos_idx + 1 < len(node.args) and constraints is None:
                        constraints = _eval_string_template(node.args[pos_idx + 1])
                    break

        if asm_str and _AMDGCN_MNEM_RE.search(asm_str):
            if asm_node is not None:
                for sub in ast.walk(asm_node):
                    visited_nodes.add(id(sub))
            snippets.append((getattr(node, "lineno", 1), asm_str, constraints))

    # Pass 2: standalone multi-line AMDGCN strings not already captured inside InlineAsmOp calls.
    for node in ast.walk(tree):
        if id(node) in visited_nodes:
            continue
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            # Only inspect top-level expressions (avoid matching sub-parts of BinOp twice).
            if isinstance(node, ast.Constant) and not isinstance(node.value, str):
                continue
            cand = _eval_string_template(node)
            if not cand or "\n" not in cand:
                continue
            # Require at least 2 AMDGCN mnemonics to avoid prose docstrings.
            if len(_AMDGCN_MNEM_RE.findall(cand)) >= 2:
                lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
                if all(
                    _AMDGCN_MNEM_RE.match(ln) or ln.endswith(":") or ln.startswith(("//", ";", "."))
                    for ln in lines
                ):
                    for sub in ast.walk(node):
                        visited_nodes.add(id(sub))
                    snippets.append((getattr(node, "lineno", 1), cand, None))

    snippets.sort(key=lambda t: t[0])
    return snippets


def scan_flydsl_source(
    py_source: str,
    *,
    source_name: str,
    target: str = "gfx942",
) -> list[dict[str, Any]]:
    """Extracts and statically audits all inline-asm blocks in a Python/FlyDSL source string."""
    snippets = _extract_inline_asm_snippets(py_source)
    reports: list[dict[str, Any]] = []
    for idx, (lineno, raw_asm, constraints) in enumerate(snippets):
        normalized = _normalize_inline_asm(raw_asm, constraints)
        if not normalized.strip():
            continue
        kernel_label = f"{source_name}:L{lineno}" if len(snippets) > 1 else f"{source_name}:L{lineno}"
        rep = audit_asm(normalized, target=target, name=kernel_label)
        rep["source_file"] = source_name
        rep["source_line"] = lineno
        rep["snippet_index"] = idx
        # Shift snippet-relative line numbers into original source file line numbers.
        for finding in rep.get("findings") or []:
            if finding.get("line") is not None:
                finding["line"] = lineno + int(finding["line"]) - 1
        reports.append(rep)
    return reports


def _infer_target_from_json(doc: dict[str, Any], default: str = "gfx942") -> str:
    kernel = doc.get("kernel")
    if isinstance(kernel, dict):
        targets = kernel.get("targets")
        if isinstance(targets, list):
            for t in targets:
                if isinstance(t, str):
                    tl = t.lower()
                    if "gfx950" in tl:
                        return "gfx950"
                    if "gfx942" in tl:
                        return "gfx942"
    return default


def scan_flydsl_file(path: str | Path, *, target: str | None = None) -> list[dict[str, Any]]:
    """Audits inline-asm blocks inside a FlyDSL `.py` file or AKLR `.json` kernel package."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix.lower() == ".json":
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            return []
        if not isinstance(doc, dict):
            return []
        eff_target = target or _infer_target_from_json(doc)
        reports: list[dict[str, Any]] = []
        kernel = doc.get("kernel")
        if isinstance(kernel, dict) and isinstance(kernel.get("sources"), list):
            for sidx, src in enumerate(kernel["sources"]):
                if isinstance(src, dict) and isinstance(src.get("content"), str):
                    src_label = f"{p.name}#{src.get('path', f'src{sidx}')}"
                    reports.extend(
                        scan_flydsl_source(src["content"], source_name=src_label, target=eff_target)
                    )
        return reports

    eff_target = target or "gfx942"
    return scan_flydsl_source(text, source_name=p.name, target=eff_target)


def audit_path(
    path: str | Path,
    *,
    target: str | None = None,
    scan_flydsl: bool = False,
) -> list[dict[str, Any]]:
    """Audits a single file (`.co`, `.s`, `.json`, `.py`) or recursively scans a directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"path not found: {p}")

    if p.is_file():
        suffix = p.suffix.lower()
        if suffix in {".json", ".py"}:
            return scan_flydsl_file(p, target=target)
        raw = p.read_bytes()
        is_elf = raw.startswith(b"\x7fELF") or raw.startswith(b"__CLANG_OFFLOAD_BUNDLE__")
        if is_elf or suffix == ".co":
            reps = audit_code_object(raw, target_hint=target)
            for r in reps:
                r["source_file"] = p.name
            return reps
        eff_target = target or "gfx942"
        rep = audit_asm(raw.decode("utf-8", errors="replace"), target=eff_target, name=p.stem)
        rep["source_file"] = p.name
        return [rep]

    # Directory mode: recursively scan `.co` / `.s` (and `.json`/`.py` when requested).
    reports: list[dict[str, Any]] = []
    files = sorted(f for f in p.rglob("*") if f.is_file())
    for f in files:
        suf = f.suffix.lower()
        if suf == ".co":
            reps = audit_code_object(f, target_hint=target)
            for r in reps:
                r["source_file"] = str(f.relative_to(p))
            reports.extend(reps)
        elif suf in {".s", ".asm"}:
            eff_target = target or "gfx942"
            rep = audit_asm(f.read_text(encoding="utf-8", errors="replace"), target=eff_target, name=f.stem)
            rep["source_file"] = str(f.relative_to(p))
            reports.append(rep)
        elif scan_flydsl and suf in {".json", ".py"}:
            reps = scan_flydsl_file(f, target=target)
            for r in reps:
                r["source_file"] = str(f.relative_to(p))
            reports.extend(reps)
    return reports


def format_audit_markdown(
    reports: list[dict[str, Any]],
    *,
    max_findings_per_kernel: int | None = 20,
) -> str:
    """Formats one or more Rust audit reports into a clean Markdown engineering table."""
    lines = [
        "| Kernel | Target | VGPR/AGPR/SGPR | LDS (B) | WG/CU (Occ%) | Instrs (MFMA/VMEM/DMA/DS/Spill) | Findings | Status |",
        "|---|---|---|---|---|---|---|---|",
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
        status = "PASS"
        if not r.get("decoded_ok") or not mix.get("total"):
            status = "INCOMPLETE"
        elif any(f.get("severity") == "Error" for f in findings):
            status = "FAIL"
        lines.append(
            f"| `{r['kernel']}` | `{r['target']}` | {regs} | {lds} | {occ} | {mix_str} | {len(findings)} | {status} |"
        )

    for r in reports:
        findings = r.get("findings") or []
        if r.get("decode_note"):
            lines.append(f"\n> Note (`{r['kernel']}`): {r['decode_note']}")
        if findings:
            lines.append(f"\n### Findings for `{r['kernel']}` ({len(findings)})")
            shown = (
                findings
                if max_findings_per_kernel is None
                else findings[:max_findings_per_kernel]
            )
            for f in shown:
                loc = (
                    f"+{f['byte_offset']:#x}"
                    if f.get("byte_offset") is not None
                    else f"line {f.get('line', '?')}"
                )
                lines.append(
                    f"- **[{f['severity']}:{f['kind']}]** ({loc}) `{f['instr_text']}`: {f['message']}"
                )
            if max_findings_per_kernel is not None and len(findings) > max_findings_per_kernel:
                rem = len(findings) - max_findings_per_kernel
                lines.append(f"- *(... {rem} additional findings omitted; pass `--all-findings` to display all)*")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and (
        argv[0] in ("optimize", "benchmark")
        or (argv[0] == "verify" and "--equivalence" in argv)
    ):
        from mica.binary import main as run_binary

        return run_binary(argv)
    if argv and argv[0] in ("disasm", "roundtrip", "reencode"):
        from mica.roundtrip import main as run_roundtrip

        return run_roundtrip(argv)
    if argv and argv[0] == "verify":
        from mica.verify_cli import main as run_verify

        return run_verify(argv)
    if argv and argv[0] == "autotune":
        from mica.autotune import main as run_autotune

        return run_autotune(argv[1:])

    parser = argparse.ArgumentParser(
        epilog="Other commands: mica optimize FILE -o NEW.co, mica verify --equivalence FILE NEW.co, mica benchmark FILE NEW.co [--case NAME], mica autotune [--target gfx942|gfx950] [--optimize-binary] [--validate] [--json], mica verify [--all|--lean|--layout|--address|--regalloc|--kernel K|--check-cert F], mica disasm FILE [-o FILE.s], mica reencode FILE.s -o FILE.bin, mica roundtrip FILE [--json] [-o FILE.co]",
        description="Static auditor for CDNA3/CDNA4 .co binaries, .s assemblies, directories, and FlyDSL inline-asm"
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a .co binary, .s/.asm file, FlyDSL .json/.py file, or directory",
    )
    parser.add_argument("--target", default=None, help="Target arch hint (gfx942 or gfx950)")
    parser.add_argument(
        "--scan-flydsl",
        action="store_true",
        help="Scan .json / .py files for FlyDSL/MLIR inline-asm hazards",
    )
    parser.add_argument("--json", action="store_true", help="Emit raw JSON report")
    parser.add_argument(
        "--all-findings",
        action="store_true",
        help="Display every finding without per-kernel truncation",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with code 1 on Error findings, or 2 on incomplete decoding",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on errors, incomplete decoding, or no instructions",
    )
    args = parser.parse_args(argv)

    if not args.path.exists():
        print(f"error: path not found: {args.path}", file=sys.stderr)
        return 2

    try:
        reports = audit_path(args.path, target=args.target, scan_flydsl=args.scan_flydsl)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        cap = None if args.all_findings else 20
        print(format_audit_markdown(reports, max_findings_per_kernel=cap))

    if args.fail_on_error or args.strict:
        if any(not r.get("decoded_ok", False) for r in reports):
            print("error: incomplete decode", file=sys.stderr)
            return 2
        if args.strict and (not reports or any(not r["mix"]["total"] for r in reports)):
            print("error: no instructions to audit", file=sys.stderr)
            return 2
        has_err = any(
            f.get("severity") == "Error"
            for r in reports
            for f in (r.get("findings") or [])
        )
        if has_err:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
