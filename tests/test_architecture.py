"""Executable architectural laws for MICA (rules as tests, never prose).

Enforces:
1. Exact workspace crate dependency DAG (including TCB isolation of `mica-verify`).
2. Workspace lint inheritance (`unsafe_code = "forbid"`, `missing_docs = "warn"`) and zero `unsafe`.
3. Rust 2018+ module layout (`foo.rs` + `foo/*.rs`, zero `mod.rs` files).
4. Target-agnostic purity of `mica-ir` (no hardcoded GPU architecture names).
5. Zero mandatory third-party Python runtime dependencies in `pyproject.toml`.
6. Fast, stdlib-pure top-level `import mica` and clean `python -m` entrypoints.
7. Shrink-only file-size ceilings locked in `tests/budgets.toml`.
8. Live `crates/mica-py` binding boundary (`tools/check_binding.py`).
9. Complete, deduplicated `mica.__all__` public surface.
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
_FORBIDDEN_LIB_MACRO_RE = re.compile(r"\b(todo|unimplemented|dbg|println|eprintln)!")


def _load_toml(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _strip_rust_line_comments_and_strings(source: str) -> str:
    """Removes `//` comments and simple double-quoted literals for token scans."""
    out: list[str] = []
    for line in source.splitlines():
        code = line.split("//", 1)[0]
        code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
        out.append(code)
    return "\n".join(out)


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_workspace_crate_dependency_dag() -> None:
    """Every crate under `crates/` matches the exact acyclic layering contract."""
    crates_dir = ROOT / "crates"
    found = sorted(p.name for p in crates_dir.iterdir() if p.is_dir() and (p / "Cargo.toml").exists())
    assert set(found) == set(ALLOWED_CRATE_DEPS), (
        f"crate set drifted: found={found}, expected={sorted(ALLOWED_CRATE_DEPS)}"
    )

    workspace_names = set(found)
    violations: list[str] = []
    for name in found:
        manifest = _load_toml(crates_dir / name / "Cargo.toml")
        deps = set((manifest.get("dependencies") or {}).keys()) & workspace_names
        dev_deps = set((manifest.get("dev-dependencies") or {}).keys()) & workspace_names
        allowed = ALLOWED_CRATE_DEPS[name]
        if deps != allowed:
            violations.append(f"{name} [dependencies]: got {sorted(deps)}, expected {sorted(allowed)}")
        extra_dev = dev_deps - allowed - {name}
        if name == "mica-verify" and "mica-passes" in dev_deps:
            violations.append("mica-verify must never depend on mica-passes even in dev-dependencies")
        elif extra_dev:
            violations.append(f"{name} [dev-dependencies] exceeds layer: {sorted(extra_dev)}")

    assert violations == [], "\n".join(violations)


def test_workspace_external_dependencies_are_minimal() -> None:
    """Core crates stay minimal; adding a third-party crate requires updating this contract."""
    crates_dir = ROOT / "crates"
    ws_names = set(ALLOWED_CRATE_DEPS)
    violations: list[str] = []
    for name, allowed in sorted(ALLOWED_EXTERNAL_DEPS.items()):
        manifest = _load_toml(crates_dir / name / "Cargo.toml")
        ext = set((manifest.get("dependencies") or {}).keys()) - ws_names
        if ext != allowed:
            violations.append(f"{name} external deps: got {sorted(ext)}, expected {sorted(allowed)}")
    assert violations == [], "\n".join(violations)


def test_library_crates_have_no_stub_or_stdio_macros() -> None:
    """Non-test library code never contains `todo!`, `unimplemented!`, `dbg!`, or `println!`/`eprintln!`."""
    hits: list[str] = []
    for rs_file in sorted((ROOT / "crates").rglob("*.rs")):
        if "tests" in rs_file.parts or rs_file.name == "tests.rs":
            continue
        body = rs_file.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        cleaned = _strip_rust_line_comments_and_strings(body)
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
        cleaned = _strip_rust_line_comments_and_strings(rs_file.read_text(encoding="utf-8"))
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if _UNSAFE_TOKEN_RE.search(line):
                unsafe_hits.append(f"{_rel(rs_file)}:{lineno}: {line.strip()}")
    assert unsafe_hits == [], f"forbidden `unsafe` token found:\n" + "\n".join(unsafe_hits)


def test_rust_2018_module_layout_has_no_mod_rs() -> None:
    """MICA consistently uses Rust 2018+ `foo.rs` + `foo/*.rs` rather than legacy `mod.rs`."""
    mod_rs_files = sorted(_rel(p) for p in (ROOT / "crates").rglob("mod.rs"))
    assert mod_rs_files == [], f"use Rust 2018+ sibling module files instead of mod.rs: {mod_rs_files}"


def test_generic_ir_crate_names_no_specific_gpu_target() -> None:
    """`mica-ir` is target-agnostic; target-specific logic belongs in `mica-isa` or passes."""
    hits: list[str] = []
    for rs_file in sorted((ROOT / "crates" / "mica-ir" / "src").rglob("*.rs")):
        body = rs_file.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        cleaned = _strip_rust_line_comments_and_strings(body)
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if _TARGET_NAMES_RE.search(line):
                hits.append(f"{_rel(rs_file)}:{lineno}: {line.strip()}")
    assert hits == [], "target name leaked into generic `mica-ir`:\n" + "\n".join(hits)


def test_python_package_has_zero_runtime_dependencies() -> None:
    """Core `mica` Python package stays pure-stdlib with zero mandatory third-party deps."""
    pyproject = _load_toml(ROOT / "pyproject.toml")
    deps = pyproject.get("project", {}).get("dependencies", [])
    assert deps == [], f"core package must keep zero runtime dependencies, found: {deps}"


def test_import_mica_is_fast_and_pure() -> None:
    """Cold `import mica` stays within budget and never eagerly loads heavy optional deps."""
    budgets = _load_toml(BUDGETS_PATH)["import"]
    ceiling = float(budgets["mica_seconds"])
    forbidden = list(budgets["forbidden_modules"])

    probe = (
        "import json, sys, time; "
        "t0 = time.perf_counter(); "
        "import mica; "
        "dt = time.perf_counter() - t0; "
        f"loaded = [m for m in {forbidden!r} if m in sys.modules]; "
        "print(json.dumps({'seconds': dt, 'loaded': loaded}))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert result["loaded"] == [], f"`import mica` eagerly imported heavy modules: {result['loaded']}"
    assert result["seconds"] <= ceiling, (
        f"cold `import mica` took {result['seconds']:.3f}s (ceiling {ceiling:.2f}s)"
    )


def test_cli_modules_run_without_runpy_warnings() -> None:
    """Lazy `__getattr__` keeps `python -m mica.{audit,autotune}` free of RuntimeWarnings."""
    for mod in ("mica.audit", "mica.autotune"):
        proc = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-m", mod, "--help"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"`python -m {mod} --help` failed:\n{proc.stderr}"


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
    """Every Python module under `python/mica/`, `kernels/`, and `tools/` parses cleanly."""
    errors: list[str] = []
    for folder in ("python/mica", "kernels", "tools"):
        for py_file in sorted((ROOT / folder).rglob("*.py")):
            try:
                ast.parse(py_file.read_text(encoding="utf-8"), filename=_rel(py_file))
            except SyntaxError as exc:
                errors.append(f"{_rel(py_file)}: {exc}")
    assert errors == [], "\n".join(errors)
