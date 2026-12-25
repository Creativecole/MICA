"""Executable documentation and public-doc hygiene tests for MICA.

Every code example in `README.md`, `docs/emulation.md`, and `docs/kernels.md` is executed
rather than trusted on faith; every markdown link and `AGENTS.md` repository-map entry is
verified against the live filesystem.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]

_FENCE_RE = re.compile(r"(?m)^```(\w*)[ \t]*\r?\n(.*?)^```[ \t]*$", re.S)
_INLINE_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_REF_DEF_RE = re.compile(r"(?m)^\[([^\]]+)\]:\s*(\S+)")
_AGENTS_TABLE_PATH_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|", re.M)
_HOST_PATH_RE = re.compile(r"(/home/\w+|/Users/\w+|[A-Za-z]:\\)")
_PLACEHOLDER_RE = re.compile(r"\b(TODO|FIXME|TBD)\b")


def _python_blocks(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [m.group(2) for m in _FENCE_RE.finditer(text) if m.group(1) in ("python", "py")]


def test_all_markdown_relative_links_resolve() -> None:
    """No public markdown document contains a broken local link."""
    broken: list[str] = []
    for doc in PUBLIC_DOCS:
        text = doc.read_text(encoding="utf-8")
        targets = _INLINE_LINK_RE.findall(text) + [m.group(2) for m in _REF_DEF_RE.finditer(text)]
        for raw in targets:
            if raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = raw.split("#", 1)[0]
            if not target:
                continue
            resolved = (doc.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{doc.relative_to(ROOT).as_posix()}: broken link `{raw}`")
    assert broken == [], "\n".join(broken)


def test_agents_md_layout_and_docs_tables_match_repo() -> None:
    """Every path named in `AGENTS.md`'s Layout and Docs tables exists on disk."""
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    missing = [
        rel
        for rel in _AGENTS_TABLE_PATH_RE.findall(agents)
        if not (ROOT / rel).exists()
    ]
    assert missing == [], f"stale paths in AGENTS.md tables: {missing}"


def test_public_docs_have_no_leaked_host_paths_or_placeholders() -> None:
    """Public docs stay free of developer host paths and unfinished TODO/FIXME markers."""
    hits: list[str] = []
    for doc in PUBLIC_DOCS:
        rel = doc.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            if _HOST_PATH_RE.search(line):
                hits.append(f"{rel}:{lineno}: host path leaked: {line.strip()}")
            if _PLACEHOLDER_RE.search(line):
                hits.append(f"{rel}:{lineno}: placeholder marker: {line.strip()}")
    assert hits == [], "\n".join(hits)


def test_all_doc_python_blocks_parse_cleanly() -> None:
    """Every ```python block in public docs is valid Python syntax."""
    errors: list[str] = []
    for doc in PUBLIC_DOCS:
        rel = doc.relative_to(ROOT).as_posix()
        for idx, code in enumerate(_python_blocks(doc)):
            try:
                ast.parse(code, filename=f"{rel}#block{idx}")
            except SyntaxError as exc:
                errors.append(f"{rel} block {idx}: {exc}")
    assert errors == [], "\n".join(errors)


def test_readme_example_executes() -> None:
    """The front-page `README.md` example compiles and passes async Wave64 emulation."""
    blocks = _python_blocks(ROOT / "README.md")
    assert len(blocks) >= 1, "expected runnable Python example in README.md"
    for idx, code in enumerate(blocks):
        ns: dict = {"__name__": "__main__"}
        exec(compile(code, f"README.md#block{idx}", "exec"), ns)


@pytest.mark.parametrize(
    "block_index",
    range(len(_python_blocks(ROOT / "docs" / "emulation.md"))),
)
def test_emulation_doc_examples_execute(block_index: int) -> None:
    """Every Wave64 CPU emulation example in `docs/emulation.md` runs and passes its asserts."""
    code = _python_blocks(ROOT / "docs" / "emulation.md")[block_index]
    ns: dict = {"__name__": "__main__"}
    exec(compile(code, f"docs/emulation.md#block{block_index}", "exec"), ns)


def test_kernels_doc_cpu_examples_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every non-torch example in `docs/kernels.md` compiles and round-trips `.co` bytes."""
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(tmp_path)
    blocks = _python_blocks(ROOT / "docs" / "kernels.md")
    assert blocks, "expected Python examples in docs/kernels.md"
    ran = 0
    for idx, code in enumerate(blocks):
        if "import torch" in code:
            continue
        ns: dict = {"__name__": "__main__"}
        exec(compile(code, f"docs/kernels.md#block{idx}", "exec"), ns)
        ran += 1
    assert ran >= 5, f"expected at least 5 runnable CPU examples in docs/kernels.md, ran {ran}"
def test_docs_use_lowercase_kebab_case_filenames() -> None:
    """Files under `docs/` (except `README.md`) use lowercase kebab-case filenames."""
    bad = [
        p.name
        for p in sorted((ROOT / "docs").glob("*.md"))
        if p.name != "README.md" and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.md", p.name)
    ]
    assert bad == [], f"docs/ files must use lowercase kebab-case: {bad}"


def test_all_kernels_are_documented_in_kernels_doc() -> None:
    """Every kernel module under `kernels/` is named in `docs/kernels.md`."""
    kernels_doc = (ROOT / "docs" / "kernels.md").read_text(encoding="utf-8")
    missing = [
        p.name
        for p in sorted((ROOT / "kernels").glob("*.py"))
        if p.name != "__init__.py" and f"kernels/{p.name}" not in kernels_doc
    ]
    assert missing == [], f"kernels missing from docs/kernels.md: {missing}"


def test_all_docs_are_indexed_in_readme_and_agents() -> None:
    """Every document under `docs/` (except `README.md`) is indexed in `docs/README.md` and `AGENTS.md`."""
    docs_readme = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    agents_md = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    missing_readme: list[str] = []
    missing_agents: list[str] = []
    for doc in sorted((ROOT / "docs").glob("*.md")):
        if doc.name == "README.md":
            continue
        if doc.name not in docs_readme:
            missing_readme.append(doc.name)
        if f"docs/{doc.name}" not in agents_md:
            missing_agents.append(f"docs/{doc.name}")
    assert missing_readme == [], f"docs missing from docs/README.md: {missing_readme}"
    assert missing_agents == [], f"docs missing from AGENTS.md: {missing_agents}"
