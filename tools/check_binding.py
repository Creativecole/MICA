"""Mechanical boundary verifier for `crates/mica-py`.

Enforces that the Python extension crate contains strictly type conversion, error mapping,
and module registration—never domain compiler, verifier, or auditor logic:

1. Dependencies: only `pyo3`, `serde_json`, and workspace `cdna-*` crates.
2. Layout: `lib.rs` defines helpers and module init only (binds no `#[pyfunction]`/`#[pyclass]`);
   every binding belongs to one flat component module (`isa.rs`, `compiler.rs`, `verifier.rs`, `audit.rs`).
3. Size caps: <= 400 lines per file, <= 40 lines per function.
4. No domain loops: forbids `while`, `loop`, and `for` loops inside binding code.
5. No domain branching: forbids comparison operators (`==`, `!=`, `<=`, `>=`, `<`, `>`) and
   non-destructuring `if` statements (`if let` and `match` are allowed for conversion).

Run:
    python -m tools.check_binding
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "crates" / "mica-py"
ALLOWED_DEPS = re.compile(r"^(pyo3|serde|serde_json|cdna-[a-z0-9-]+)$")
COMPONENTS = frozenset({"isa", "compiler", "verifier", "audit"})
FILE_LINE_LIMIT = 400
FN_LINE_LIMIT = 40
FORBIDDEN_LOOP = re.compile(r"\b(while|loop|for)\b")
COMPARISON = re.compile(r"==|!=|<=|>=|\s<\s|\s>\s")
RAW_IF = re.compile(r"\bif\b(?!\s+let\b)")
PY_BIND_ATTR = re.compile(r"#\[(pyfunction|pyclass|pymethods)")


def strip_comments_and_strings(text: str) -> str:
    """Blanks string literals and line comments while preserving line count."""
    text = re.sub(r'"(\\.|[^"\\])*"', '""', text)
    return re.sub(r"//[^\n]*", "", text)


def function_lengths(text: str) -> list[tuple[str, int]]:
    """Measures `(fn_name, line_count)` for every Rust function via brace matching."""
    lines = text.splitlines()
    out: list[tuple[str, int]] = []
    for i, line in enumerate(lines):
        m = re.match(r"\s*(pub(\([^)]+\))?\s+)?fn\s+(\w+)", line)
        if not m:
            continue
        depth = 0
        j = i
        opened = False
        while j < len(lines):
            depth += lines[j].count("{") - lines[j].count("}")
            if "{" in lines[j]:
                opened = True
            if opened and depth == 0:
                break
            j += 1
        out.append((m.group(3), j - i + 1))
    return out


def check_dependencies() -> list[str]:
    """Checks `mica-py` Cargo dependencies via `cargo metadata` (falls back to Cargo.toml parse)."""
    errors: list[str] = []
    try:
        out = subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--no-deps"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        pkg = next(p for p in json.loads(out.stdout)["packages"] if p["name"] == "mica-py")
        for dep in pkg["dependencies"]:
            if dep["kind"] is None and not ALLOWED_DEPS.match(dep["name"]):
                errors.append(f"mica-py forbidden dependency: {dep['name']}")
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Fallback: parse [dependencies] in crates/mica-py/Cargo.toml directly.
        in_deps = False
        for line in (CRATE / "Cargo.toml").read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("["):
                in_deps = s == "[dependencies]"
                continue
            if in_deps and "=" in s and not s.startswith("#"):
                name = s.split("=", 1)[0].strip().split(".", 1)[0]
                if not ALLOWED_DEPS.match(name):
                    errors.append(f"mica-py forbidden dependency: {name}")
    return errors


def check_sources() -> list[str]:
    """Checks module layout, size limits, loops, and domain branching in `crates/mica-py/src`."""
    errors: list[str] = []
    src_dir = CRATE / "src"
    paths = sorted(src_dir.rglob("*.rs"))
    for path in paths:
        rel = path.relative_to(src_dir)
        raw = path.read_text(encoding="utf-8")
        cleaned = strip_comments_and_strings(raw)
        line_count = len(raw.splitlines())

        if rel == Path("lib.rs"):
            if PY_BIND_ATTR.search(cleaned):
                errors.append("lib.rs: must not bind #[pyfunction]/#[pyclass] directly")
        else:
            stem = rel.parts[0].removesuffix(".rs")
            if stem not in COMPONENTS or len(rel.parts) > 1:
                errors.append(f"{rel}: unexpected module (allowed: {sorted(COMPONENTS)})")

        if line_count > FILE_LINE_LIMIT:
            errors.append(f"{rel}: {line_count} lines exceeds limit {FILE_LINE_LIMIT}")

        for fn_name, fn_lines in function_lengths(cleaned):
            if fn_lines > FN_LINE_LIMIT:
                errors.append(f"{rel}::{fn_name}: {fn_lines} lines exceeds limit {FN_LINE_LIMIT}")

        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            if FORBIDDEN_LOOP.search(line):
                errors.append(f"{rel}:{lineno}: loop forbidden in binding layer (`{line.strip()}`)")
            if COMPARISON.search(line):
                errors.append(
                    f"{rel}:{lineno}: comparison operator forbidden in binding layer (`{line.strip()}`)"
                )
            if RAW_IF.search(line):
                errors.append(
                    f"{rel}:{lineno}: domain `if` branch forbidden in binding layer (`{line.strip()}`)"
                )
    return errors


def main() -> int:
    errors = check_dependencies() + check_sources()
    if errors:
        print("mica-py boundary check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("mica-py boundary check PASSED (zero domain logic in binding layer).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
