"""Executable architectural laws for MICA (rules as tests, never prose).

Enforces:
1. Exact workspace crate dependency DAG (including TCB isolation of `mica-verify` across all
   dependency tables and root `[workspace].members` parity).
2. Minimal external dependency allowlist across all crate manifest tables.
3. Zero stub/stdio macros (`todo!`, `unimplemented!`, `dbg!`, `print!`, `println!`,
   `eprint!`, `eprintln!`) in non-test library code, including after `#[cfg(test)]` items.
4. Workspace lint inheritance (`unsafe_code = "forbid"`, `missing_docs = "warn"`) and zero `unsafe`.
5. Rust 2018+ module layout (`foo.rs` + `foo/*.rs`, zero `mod.rs` files).
6. Target-agnostic purity of `mica-ir` (no hardcoded GPU architecture names in code or strings).
7. Zero mandatory third-party Python runtime dependencies in `pyproject.toml`.
8. Fast, stdlib-pure top-level `import mica` and warning-free `python -m` CLI entrypoints.
9. Shrink-only file-size ceilings locked in `tests/budgets.toml`.
10. Live `crates/mica-py` binding boundary (`tools/check_binding.py`).
11. Complete, deduplicated `mica.__all__` public surface and syntax-clean Python sources.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGETS_PATH = ROOT / "tests" / "budgets.toml"

# Exact allowed workspace-internal dependencies for every crate under `crates/`.
# Adding a crate or widening a dependency edge requires an explicit architectural decision here.
ALLOWED_CRATE_DEPS: dict[str, set[str]] = {
    "mica-isa": set(),
    "mica-ir": {"mica-isa"},
    "mica-verify": {"mica-isa", "mica-ir"},
    "mica-passes": {"mica-isa", "mica-ir"},
    "mica-audit": {"mica-isa", "mica-ir", "mica-passes"},
    "mica-emu": {"mica-isa", "mica-audit", "mica-passes"},
    "mica-codegen": {"mica-isa", "mica-ir", "mica-passes", "mica-audit", "mica-verify"},
    "mica-py": {
        "mica-isa",
        "mica-ir",
        "mica-passes",
        "mica-codegen",
        "mica-audit",
        "mica-emu",
        "mica-verify",
    },
}

ALLOWED_EXTERNAL_DEPS: dict[str, set[str]] = {
    "mica-isa": {"serde", "serde_json"},
    "mica-ir": {"serde"},
    "mica-verify": {"serde", "serde_json", "sha2"},
    "mica-passes": {"serde"},
    "mica-audit": {"serde"},
    "mica-emu": {"serde"},
    "mica-codegen": {"serde", "serde_json"},
    "mica-py": {"pyo3", "serde", "serde_json"},
}

_TARGET_NAMES_RE = re.compile(r"\b(gfx942|gfx950)\b", re.IGNORECASE)
_UNSAFE_TOKEN_RE = re.compile(r"\bunsafe\b")
_FORBIDDEN_LIB_MACRO_RE = re.compile(r"\b(todo|unimplemented|dbg|print|println|eprint|eprintln)\s*!")
_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")


def _load_toml(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _blank_preserving_newlines(out: list[str], text: str) -> None:
    out.extend("\n" if ch == "\n" else " " for ch in text)


def _consume_raw_string(source: str, i: int, hashes: int) -> int:
    """Returns index just past the closing quote + `#` * hashes (or len(source))."""
    n = len(source)
    closer = '"' + ("#" * hashes)
    end = source.find(closer, i)
    return n if end == -1 else end + len(closer)


def _strip_rust_source(source: str, *, strip_strings: bool = True) -> str:
    """Length-preserving Rust lexer that strips comments and optionally string/char contents.

    Handles `//`, nested `/* ... */`, char literals (`'"'`, `'\\''`, byte chars `b'x'`) without
    breaking lifetimes (`'a`), double-quoted strings (`"..."`, `b"..."`, `c"..."`), and multiline
    raw strings (`r#"..."#`, `br#"..."#`, `cr#"..."#`).
    """
    n = len(source)
    out: list[str] = []
    i = 0

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        # Line comment: // ... \n
        if ch == "/" and nxt == "/":
            end = source.find("\n", i)
            if end == -1:
                _blank_preserving_newlines(out, source[i:])
                break
            _blank_preserving_newlines(out, source[i:end])
            i = end
            continue

        # Nested block comment: /* ... */
        if ch == "/" and nxt == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if source[j] == "/" and j + 1 < n and source[j + 1] == "*":
                    depth += 1
                    j += 2
                elif source[j] == "*" and j + 1 < n and source[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            _blank_preserving_newlines(out, source[i:j])
            i = j
            continue

        prev_is_ident = i > 0 and _is_ident_char(source[i - 1])

        # Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
        if not prev_is_ident:
            prefix_len = 0
            if ch == "r":
                prefix_len = 1
            elif ch in ("b", "c") and nxt == "r":
                prefix_len = 2
            if prefix_len:
                j = i + prefix_len
                while j < n and source[j] == "#":
                    j += 1
                if j < n and source[j] == '"':
                    hashes = j - (i + prefix_len)
                    end = _consume_raw_string(source, j + 1, hashes)
                    if strip_strings:
                        out.extend(source[i : j + 1])
                        inner_end = max(j + 1, end - 1 - hashes)
                        _blank_preserving_newlines(out, source[j + 1 : inner_end])
                        out.extend(source[inner_end:end])
                    else:
                        out.extend(source[i:end])
                    i = end
                    continue

        # Byte char literal b'x' or normal char literal 'x' (avoiding lifetimes like 'a)
        is_byte_char = not prev_is_ident and ch == "b" and nxt == "'"
        if is_byte_char or ch == "'":
            quote_pos = i + 1 if is_byte_char else i
            j = quote_pos + 1
            if j < n:
                if source[j] == "\\":
                    k = j + 1
                    if k < n and source[k] == "u" and k + 1 < n and source[k + 1] == "{":
                        close = source.find("}", k + 2)
                        k = close + 1 if close != -1 else n
                    elif k < n and source[k] == "x":
                        k = min(k + 3, n)
                    else:
                        k = min(k + 1, n)
                    if k < n and source[k] == "'":
                        end = k + 1
                        if strip_strings:
                            out.extend(source[i : quote_pos + 1])
                            _blank_preserving_newlines(out, source[quote_pos + 1 : k])
                            out.append("'")
                        else:
                            out.extend(source[i:end])
                        i = end
                        continue
                elif source[j] != "\n" and j + 1 < n and source[j + 1] == "'":
                    end = j + 2
                    if strip_strings:
                        out.extend(source[i : quote_pos + 1])
                        out.append(" ")
                        out.append("'")
                    else:
                        out.extend(source[i:end])
                    i = end
                    continue

        # Normal double-quoted string: "...", b"...", c"..."
        is_prefixed_str = not prev_is_ident and ch in ("b", "c") and nxt == '"'
        if is_prefixed_str or ch == '"':
            quote_pos = i + 1 if is_prefixed_str else i
            j = quote_pos + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == '"':
                    j += 1
                    break
                j += 1
            if strip_strings:
                out.extend(source[i : quote_pos + 1])
                inner_end = max(quote_pos + 1, j - 1) if j <= n and source[j - 1] == '"' else j
                _blank_preserving_newlines(out, source[quote_pos + 1 : inner_end])
                out.extend(source[inner_end:j])
            else:
                out.extend(source[i:j])
            i = j
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _strip_cfg_test_items(source: str) -> str:
    """Masks out only `#[cfg(test)]` items/modules while keeping exact line numbers intact."""
    masked = _strip_rust_source(source, strip_strings=True)
    n = len(masked)
    chars = list(source)
    pos = 0

    while True:
        match = _CFG_TEST_RE.search(masked, pos)
        if match is None:
            break
        start = match.start()
        i = match.end()

        # Skip whitespace and any stacked outer attributes (#[allow(...)], #[doc = ...]).
        while i < n:
            while i < n and masked[i].isspace():
                i += 1
            if i < n and masked[i] == "#":
                j = i + 1
                while j < n and masked[j].isspace():
                    j += 1
                if j < n and masked[j] == "[":
                    depth = 1
                    j += 1
                    while j < n and depth > 0:
                        if masked[j] == "[":
                            depth += 1
                        elif masked[j] == "]":
                            depth -= 1
                        j += 1
                    i = j
                    continue
            break

        # Advance to item terminator `;` or opening `{` at paren/bracket depth 0.
        paren_depth = 0
        bracket_depth = 0
        brace_depth = 0
        end = n
        while i < n:
            c = masked[i]
            if c == "(":
                paren_depth += 1
            elif c == ")" and paren_depth > 0:
                paren_depth -= 1
            elif c == "[":
                bracket_depth += 1
            elif c == "]" and bracket_depth > 0:
                bracket_depth -= 1
            elif paren_depth == 0 and bracket_depth == 0:
                if c == ";" and brace_depth == 0:
                    end = i + 1
                    break
                if c == "{":
                    brace_depth += 1
                elif c == "}" and brace_depth > 0:
                    brace_depth -= 1
                    if brace_depth == 0:
                        end = i + 1
                        break
            i += 1

        for idx in range(start, end):
            if chars[idx] != "\n":
                chars[idx] = " "
        pos = end

    return "".join(chars)


def _resolved_dep_names(table: dict | None) -> set[str]:
    names: set[str] = set()
    for key, val in (table or {}).items():
        if isinstance(val, dict) and isinstance(val.get("package"), str):
            names.add(val["package"])
        else:
            names.add(key)
    return names


def _collect_manifest_deps(manifest: dict) -> list[tuple[str, str, set[str]]]:
    """Returns `(label, kind, resolved_dep_names)` across top-level and `target.<cfg>` tables."""
    sections: list[tuple[str, str, set[str]]] = []
    for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
        if kind in manifest:
            sections.append((f"[{kind}]", kind, _resolved_dep_names(manifest[kind])))
    for cfg, target_table in (manifest.get("target") or {}).items():
        if not isinstance(target_table, dict):
            continue
        for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
            if kind in target_table:
                sections.append(
                    (
                        f"[target.{cfg}.{kind}]",
                        kind,
                        _resolved_dep_names(target_table[kind]),
                    )
                )
    return sections


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_workspace_crate_dependency_dag() -> None:
    """Every crate under `crates/` matches workspace membership and the exact acyclic DAG."""
    crates_dir = ROOT / "crates"
    found = sorted(p.name for p in crates_dir.iterdir() if p.is_dir() and (p / "Cargo.toml").exists())
    assert set(found) == set(ALLOWED_CRATE_DEPS), (
        f"crate set drifted: found={found}, expected={sorted(ALLOWED_CRATE_DEPS)}"
    )

    root_manifest = _load_toml(ROOT / "Cargo.toml")
    members = set(root_manifest.get("workspace", {}).get("members", []))
    missing_members = [f"crates/{name}" for name in found if f"crates/{name}" not in members]
    assert missing_members == [], f"crates missing from root [workspace].members: {missing_members}"

    workspace_names = set(found)
    violations: list[str] = []
    for name in found:
        manifest = _load_toml(crates_dir / name / "Cargo.toml")
        allowed = ALLOWED_CRATE_DEPS[name]
        normal_ws = _resolved_dep_names(manifest.get("dependencies")) & workspace_names
        if normal_ws != allowed:
            violations.append(
                f"{name} [dependencies]: got {sorted(normal_ws)}, expected {sorted(allowed)}"
            )
        for label, kind, names in _collect_manifest_deps(manifest):
            ws = names & workspace_names
            if name == "mica-verify" and "mica-passes" in ws:
                violations.append(
                    f"mica-verify must never depend on mica-passes in {label}"
                )
            elif kind == "dependencies" and label != "[dependencies]":
                extra = ws - allowed
                if extra:
                    violations.append(f"{name} {label} exceeds layer: {sorted(extra)}")
            elif kind == "build-dependencies":
                extra = ws - allowed
                if extra:
                    violations.append(f"{name} {label} exceeds layer: {sorted(extra)}")
            elif kind == "dev-dependencies":
                extra = ws - allowed - {name}
                if extra:
                    violations.append(f"{name} {label} exceeds layer: {sorted(extra)}")

    assert violations == [], "\n".join(violations)


def test_workspace_external_dependencies_are_minimal() -> None:
    """Core crates stay minimal; third-party deps are locked across all manifest tables."""
    assert set(ALLOWED_EXTERNAL_DEPS) == set(ALLOWED_CRATE_DEPS), (
        "ALLOWED_EXTERNAL_DEPS keys must match ALLOWED_CRATE_DEPS keys"
    )
    crates_dir = ROOT / "crates"
    ws_names = set(ALLOWED_CRATE_DEPS)
    violations: list[str] = []
    for name, allowed in sorted(ALLOWED_EXTERNAL_DEPS.items()):
        manifest = _load_toml(crates_dir / name / "Cargo.toml")
        normal_ext = _resolved_dep_names(manifest.get("dependencies")) - ws_names
        if normal_ext != allowed:
            violations.append(
                f"{name} [dependencies] external deps: got {sorted(normal_ext)}, expected {sorted(allowed)}"
            )
        for label, _kind, names in _collect_manifest_deps(manifest):
            if label == "[dependencies]":
                continue
            extra = (names - ws_names) - allowed
            if extra:
                violations.append(
                    f"{name} {label} adds unapproved external deps: {sorted(extra)}"
                )
    assert violations == [], "\n".join(violations)


def test_library_crates_have_no_stub_or_stdio_macros() -> None:
    """Non-test library code never contains stub or stdio macros, even after `#[cfg(test)]`."""
    hits: list[str] = []
    for rs_file in sorted((ROOT / "crates").rglob("*.rs")):
        rel_parts = rs_file.relative_to(ROOT).parts
        if "tests" in rel_parts or rs_file.name == "tests.rs":
            continue
        body = _strip_cfg_test_items(rs_file.read_text(encoding="utf-8"))
        cleaned = _strip_rust_source(body, strip_strings=True)
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if _FORBIDDEN_LIB_MACRO_RE.search(line):
                hits.append(f"{_rel(rs_file)}:{lineno}: {line.strip()}")
    assert hits == [], "forbidden macro in library crate:\n" + "\n".join(hits)


def test_all_crates_inherit_workspace_lints_and_forbid_unsafe() -> None:
    """Workspace forbids unsafe_code and every crate inherits workspace lints."""
    root_manifest = _load_toml(ROOT / "Cargo.toml")
    rust_lints = root_manifest.get("workspace", {}).get("lints", {}).get("rust", {})
    assert rust_lints.get("unsafe_code") == "forbid"
    assert rust_lints.get("missing_docs") == "warn"

    missing_lints: list[str] = []
    for cargo_toml in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        data = _load_toml(cargo_toml)
        if data.get("lints", {}).get("workspace") is not True:
            missing_lints.append(_rel(cargo_toml))
    assert missing_lints == [], f"crates missing `[lints] workspace = true`: {missing_lints}"

    unsafe_hits: list[str] = []
    for rs_file in sorted((ROOT / "crates").rglob("*.rs")):
        cleaned = _strip_rust_source(rs_file.read_text(encoding="utf-8"), strip_strings=True)
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if _UNSAFE_TOKEN_RE.search(line):
                unsafe_hits.append(f"{_rel(rs_file)}:{lineno}: {line.strip()}")
    assert unsafe_hits == [], "forbidden `unsafe` token found:\n" + "\n".join(unsafe_hits)


def test_rust_2018_module_layout_has_no_mod_rs() -> None:
    """MICA consistently uses Rust 2018+ `foo.rs` + `foo/*.rs` rather than legacy `mod.rs`."""
    mod_rs_files = sorted(_rel(p) for p in (ROOT / "crates").rglob("mod.rs"))
    assert mod_rs_files == [], f"use Rust 2018+ sibling module files instead of mod.rs: {mod_rs_files}"


def test_generic_ir_crate_names_no_specific_gpu_target() -> None:
    """`mica-ir` is target-agnostic in both code and string literals outside `#[cfg(test)]`."""
    hits: list[str] = []
    for rs_file in sorted((ROOT / "crates" / "mica-ir" / "src").rglob("*.rs")):
        body = _strip_cfg_test_items(rs_file.read_text(encoding="utf-8"))
        cleaned = _strip_rust_source(body, strip_strings=False)
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if _TARGET_NAMES_RE.search(line):
                hits.append(f"{_rel(rs_file)}:{lineno}: {line.strip()}")
    assert hits == [], "target name leaked into generic `mica-ir`:\n" + "\n".join(hits)


def test_rust_strippers_handle_edge_cases() -> None:
    """Self-test for Rust comment/string/cfg(test) strippers used by architectural gates."""
    sample = (
        'let url = "https://example.com"; // todo!()\n'
        "/* outer /* inner */ still comment unsafe */\n"
        "fn f<'a>(c: char) -> bool { c == '\"' || c == '\\'' }\n"
        'let raw = r#"line1 "gfx942"\nline2 /* unsafe */"#;\n'
        'let braw = br#"bytes "todo!()""#;\n'
        "let target = \"gfx942\";\n"
    )
    no_str = _strip_rust_source(sample, strip_strings=True)
    assert len(no_str.splitlines()) == len(sample.splitlines())
    assert 'let url = "' in no_str.splitlines()[0]
    assert '";' in no_str.splitlines()[0]
    assert "todo!" not in no_str
    assert "unsafe" not in no_str
    assert "gfx942" not in no_str
    assert "fn f<'a>" in no_str

    keep_str = _strip_rust_source(sample, strip_strings=False)
    keep_lines = keep_str.splitlines()
    assert len(keep_lines) == len(sample.splitlines())
    assert '"https://example.com";' in keep_lines[0]
    assert "todo!" not in keep_lines[0]
    assert "unsafe" not in keep_lines[1]
    assert 'br#"bytes "todo!()""#' in keep_lines[5]
    assert '"gfx942"' in keep_lines[6]

    cfg_sample = (
        "#[cfg(test)]\n"
        "mod tests {\n"
        '    fn t() { let _ = "{"; todo!(); }\n'
        "}\n"
        "#[cfg(test)]\n"
        "const ARR: [u8; 2] = [1, 2];\n"
        "#[cfg(test)] mod ext_tests;\n"
        "pub fn live() { println!(\"hi\"); }\n"
    )
    stripped_cfg = _strip_cfg_test_items(cfg_sample)
    assert len(stripped_cfg.splitlines()) == len(cfg_sample.splitlines())
    assert "todo!" not in stripped_cfg
    assert "ext_tests" not in stripped_cfg
    assert "ARR" not in stripped_cfg
    assert "println!" in stripped_cfg


def test_python_package_has_zero_runtime_dependencies() -> None:
    """Core `mica` Python package stays pure-stdlib with zero mandatory third-party deps."""
    pyproject = _load_toml(ROOT / "pyproject.toml")
    deps = pyproject.get("project", {}).get("dependencies", [])
    assert deps == [], f"core package must keep zero runtime dependencies, found: {deps}"


def test_import_mica_is_fast_and_pure() -> None:
    """Cold `import mica` stays within budget and loads only stdlib plus `mica`."""
    budgets = _load_toml(BUDGETS_PATH)["import"]
    ceiling = float(budgets["mica_seconds"])
    forbidden = list(budgets["forbidden_modules"])

    probe = (
        "import json, sys, time; "
        "before = set(sys.modules); "
        "t0 = time.perf_counter(); "
        "import mica; "
        "dt = time.perf_counter() - t0; "
        f"loaded = [m for m in {forbidden!r} if m in sys.modules]; "
        "allowed = set(sys.stdlib_module_names) | set(sys.builtin_module_names) | {'mica', '_mica'}; "
        "non_stdlib = sorted({m.split('.', 1)[0] for m in set(sys.modules) - before} - allowed); "
        "print(json.dumps({'seconds': dt, 'loaded': loaded, 'non_stdlib': non_stdlib}))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert result["loaded"] == [], f"`import mica` eagerly imported heavy modules: {result['loaded']}"
    assert result["non_stdlib"] == [], (
        f"`import mica` imported non-stdlib modules: {result['non_stdlib']}"
    )
    assert result["seconds"] <= ceiling, (
        f"cold `import mica` took {result['seconds']:.3f}s (ceiling {ceiling:.2f}s)"
    )


def test_cli_modules_run_without_runpy_warnings() -> None:
    """Lazy `__getattr__` keeps `python -m mica.{audit,autotune,verify_cli}` warning-free."""
    for mod in ("mica.audit", "mica.autotune", "mica.verify_cli"):
        proc = subprocess.run(
            [sys.executable, "-I", "-W", "error::RuntimeWarning", "-m", mod, "--help"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"`python -I -m {mod} --help` failed:\n{proc.stderr}"


def test_file_line_budgets_and_shrink_only_ratchets() -> None:
    """Every Rust and Python core source file obeys `tests/budgets.toml` ceilings and ratchets."""
    cfg = _load_toml(BUDGETS_PATH)["file_lines"]
    rust_default = int(cfg["rust_default"])
    py_default = int(cfg["python_mica_default"])
    ratchets: dict[str, int] = {k: int(v) for k, v in cfg.get("ratchet", {}).items()}

    violations: list[str] = []
    seen_ratchets: set[str] = set()

    def check_file(path: Path, default_limit: int) -> None:
        rel = _rel(path)
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if rel in ratchets:
            seen_ratchets.add(rel)
            limit = ratchets[rel]
            if lines > limit:
                violations.append(
                    f"{rel}: {lines} lines exceeds ratchet {limit} (split instead of growing)"
                )
            elif lines <= default_limit:
                violations.append(
                    f"{rel}: {lines} lines is now <= default {default_limit}; "
                    "remove its stale entry from tests/budgets.toml"
                )
        elif lines > default_limit:
            violations.append(
                f"{rel}: {lines} lines exceeds default ceiling {default_limit} "
                "(decompose into focused submodules)"
            )

    for rs_file in sorted((ROOT / "crates").rglob("*.rs")):
        check_file(rs_file, rust_default)
    for py_file in sorted((ROOT / "python" / "mica").rglob("*.py")):
        check_file(py_file, py_default)

    stale = sorted(set(ratchets) - seen_ratchets)
    for rel in stale:
        violations.append(f"stale ratchet in tests/budgets.toml: {rel} does not exist")

    assert violations == [], "file-size budget violations:\n" + "\n".join(violations)


def test_live_binding_boundary_passes() -> None:
    """The live `crates/mica-py` crate passes the Rust `syn` binding-layer policy."""
    proc = subprocess.run(
        [sys.executable, "-m", "tools.check_binding"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"tools.check_binding failed:\n{proc.stdout}\n{proc.stderr}"


def test_public_api_all_exports_resolve() -> None:
    """Every symbol listed in `mica.__all__` is unique and resolves cleanly."""
    import mica

    names = mica.__all__
    assert len(names) == len(set(names)), "duplicate entries in mica.__all__"
    missing = [name for name in names if not hasattr(mica, name)]
    assert missing == [], f"broken exports in mica.__all__: {missing}"


def test_all_python_sources_parse_cleanly() -> None:
    """Every Python module across the repository parses cleanly."""
    errors: list[str] = []
    for folder in ("python/mica", "kernels", "tools", "inference_bench", "tests"):
        for py_file in sorted((ROOT / folder).rglob("*.py")):
            try:
                ast.parse(py_file.read_text(encoding="utf-8"), filename=_rel(py_file))
            except SyntaxError as exc:
                errors.append(f"{_rel(py_file)}: {exc}")
    assert errors == [], "\n".join(errors)


def test_compile_time_slo_within_budget() -> None:
    """Warm median build + compile + native ELF emission obeys `[compile_slo]` in `budgets.toml`."""
    import os
    import statistics
    import time

    from kernels.flash_attention import build_flash_attention
    from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
    from kernels.gemm_v5_tiled import GemmV5Config, build_gemm_v5_tiled
    from kernels.vadd import build_vadd
    from mica import compile as mica_compile

    slo = _load_toml(BUDGETS_PATH)["compile_slo"]
    samples = int(slo["samples"])
    strict = os.environ.get("MICA_STRICT_SLO") == "1"
    mult = 1.0 if strict else float(slo["ci_multiplier"])
    emit_ceiling = float(slo["emit_co_ms"]) * mult

    cases = (
        ("vadd", float(slo["small_ms"]), lambda: build_vadd(target="gfx942")),
        ("flash_attention", float(slo["medium_ms"]), lambda: build_flash_attention(target="gfx942")),
        ("gemm_v2", float(slo["medium_ms"]), lambda: build_gemm_v2_lds_mfma(target="gfx942")),
        ("gemm_v3", float(slo["large_ms"]), lambda: build_gemm_v3_swizzle_db(target="gfx942")),
        ("gemm_v5", float(slo["large_ms"]), lambda: build_gemm_v5_tiled(GemmV5Config(target="gfx942"))),
    )

    # Warm up native codec tables once before sampling.
    mica_compile(build_vadd(target="gfx942")).emit_co()

    violations: list[str] = []
    for name, tier_ms, builder in cases:
        totals_ms: list[float] = []
        emits_ms: list[float] = []
        for _ in range(samples):
            t0 = time.perf_counter()
            compiled = mica_compile(builder())
            t1 = time.perf_counter()
            compiled.emit_co()
            t2 = time.perf_counter()
            totals_ms.append((t2 - t0) * 1000.0)
            emits_ms.append((t2 - t1) * 1000.0)
        med_total = statistics.median(totals_ms)
        med_emit = statistics.median(emits_ms)
        ceiling = tier_ms * mult
        if med_total > ceiling:
            violations.append(
                f"{name}: median total {med_total:.2f}ms exceeds ceiling {ceiling:.2f}ms "
                f"(tier={tier_ms:.1f}ms, strict={strict})"
            )
        if med_emit > emit_ceiling:
            violations.append(
                f"{name}: median emit_co {med_emit:.2f}ms exceeds ceiling {emit_ceiling:.2f}ms"
            )
    assert violations == [], "compile-time SLO violations:\n" + "\n".join(violations)
