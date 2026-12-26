"""Executable documentation and public-doc hygiene tests for MICA.

Every code example in `README.md`, `docs/emulation.md`, and `docs/kernels.md` is executed
rather than trusted on faith; every markdown link (including `#anchor` slugs and reference
links), `AGENTS.md` Layout/Docs entry, and kernel inventory reference is verified against the
live filesystem.
"""

from __future__ import annotations

import ast
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALL_DOCS = sorted((ROOT / "docs").rglob("*.md"))
PUBLIC_DOCS = [ROOT / "README.md", ROOT / "AGENTS.md", *ALL_DOCS]

_FENCE_RE = re.compile(r"(?m)^```(\w*)[ \t]*\r?\n(.*?)^```[ \t]*$", re.S)
_INLINE_LINK_RE = re.compile(r"(?<!\!)\[[^\]]+\]\(([^)]+)\)")
_REF_DEF_RE = re.compile(r"(?m)^\[([^\]]+)\]:\s*(\S+)")
_REF_USE_RE = re.compile(r"(?<!\!)\[([^\]]+)\]\[([^\]]*)\]")
_AGENTS_TABLE_PATH_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|", re.M)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
_KERNEL_REF_RE = re.compile(r"kernels/([A-Za-z0-9_]+\.py)\b")
_HOST_PATH_RE = re.compile(r"(/home/\w+|/Users/\w+|[A-Za-z]:\\)")
_PLACEHOLDER_RE = re.compile(r"\b(TODO|FIXME|TBD)\b")


def _python_blocks(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [m.group(2) for m in _FENCE_RE.finditer(text) if m.group(1) in ("python", "py")]


def _strip_markdown_code(text: str) -> str:
    """Removes fenced code blocks and inline code spans while preserving line breaks."""
    without_fences = _FENCE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    out: list[str] = []
    i = 0
    n = len(without_fences)
    while i < n:
        if without_fences[i] == "`":
            j = i
            while j < n and without_fences[j] == "`":
                j += 1
            ticks = j - i
            close = without_fences.find("`" * ticks, j)
            if close != -1:
                out.append("\n" * without_fences[i : close + ticks].count("\n"))
                i = close + ticks
                continue
        out.append(without_fences[i])
        i += 1
    return "".join(out)


def _github_slug(heading: str) -> str:
    """Computes a GitHub-flavored markdown heading anchor slug."""
    cleaned = re.sub(r"`([^`]*)`", r"\1", heading)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = cleaned.strip().lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    cleaned = re.sub(r"\s+", "-", cleaned)
    return cleaned


def _markdown_heading_slugs(path: Path) -> set[str]:
    text = _FENCE_RE.sub("", path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for match in _HEADING_RE.finditer(text):
        base = _github_slug(match.group(2))
        if not base:
            continue
        idx = counts.get(base, 0)
        slugs.add(base if idx == 0 else f"{base}-{idx}")
        counts[base] = idx + 1
    return slugs


def _markdown_section(text: str, heading: str) -> str:
    """Returns the body under `## <heading>` up to the next level-1 or level-2 heading."""
    lines = text.splitlines()
    target = f"## {heading}"
    in_fence = False
    collecting = False
    collected: list[str] = []
    for line in lines:
        if line.startswith("```"):
            in_fence = not in_fence
            if collecting:
                collected.append(line)
            continue
        if not in_fence:
            if collecting and (line.startswith("## ") or line.startswith("# ")):
                break
            if line.strip() == target:
                collecting = True
                continue
        if collecting:
            collected.append(line)
    return "\n".join(collected)


def _normalize_link_target(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("<") and ">" in stripped:
        return stripped[1 : stripped.index(">")]
    return stripped.split()[0] if stripped else ""


def test_all_markdown_relative_links_resolve() -> None:
    """No public markdown document contains a broken local link, anchor, or ref label."""
    broken: list[str] = []
    slug_cache: dict[Path, set[str]] = {}

    def slugs_for(path: Path) -> set[str]:
        if path not in slug_cache:
            slug_cache[path] = _markdown_heading_slugs(path)
        return slug_cache[path]

    for doc in PUBLIC_DOCS:
        rel = doc.relative_to(ROOT).as_posix()
        prose = _strip_markdown_code(doc.read_text(encoding="utf-8"))
        ref_defs = {
            m.group(1).strip().lower(): _normalize_link_target(m.group(2))
            for m in _REF_DEF_RE.finditer(prose)
        }
        for match in _REF_USE_RE.finditer(prose):
            label = (match.group(2) or match.group(1)).strip().lower()
            if label not in ref_defs:
                broken.append(f"{rel}: undefined reference link `[{match.group(1)}][{match.group(2)}]`")

        targets = [_normalize_link_target(raw) for raw in _INLINE_LINK_RE.findall(prose)]
        targets.extend(ref_defs.values())
        for raw in targets:
            if not raw or raw.startswith(("http://", "https://", "mailto:")):
                continue
            if "#" in raw:
                target, anchor = raw.split("#", 1)
            else:
                target, anchor = raw, ""
            resolved = doc.resolve() if not target else (doc.parent / target).resolve()
            if not resolved.is_relative_to(ROOT):
                broken.append(f"{rel}: link escapes repository root `{raw}`")
                continue
            if not resolved.exists():
                broken.append(f"{rel}: broken link `{raw}`")
                continue
            if anchor and resolved.suffix == ".md":
                if anchor.lower() not in slugs_for(resolved):
                    broken.append(f"{rel}: broken anchor `{raw}`")
    assert broken == [], "\n".join(broken)


def test_agents_md_layout_and_docs_tables_match_repo() -> None:
    """Every path named in `AGENTS.md`'s Layout and Docs tables exists on disk."""
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    sections = [_markdown_section(agents, "Layout"), _markdown_section(agents, "Docs")]
    paths = [rel for section in sections for rel in _AGENTS_TABLE_PATH_RE.findall(section)]
    assert paths, "expected table entries under AGENTS.md Layout and Docs sections"
    missing = [rel for rel in paths if not (ROOT / rel).exists()]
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


def test_readme_example_executes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The front-page `README.md` example compiles and passes async Wave64 emulation."""
    monkeypatch.chdir(tmp_path)
    readme = ROOT / "README.md"
    blocks = _python_blocks(readme)
    assert len(blocks) >= 1, "expected runnable Python example in README.md"
    for idx, code in enumerate(blocks):
        ns: dict = {"__name__": "__main__"}
        exec(compile(code, f"README.md#block{idx}", "exec"), ns)

    from mica.audit import main

    assert (tmp_path / "vadd.co").read_bytes() == ns["kernel"].emit_co()
    example = _markdown_section(readme.read_text(encoding="utf-8"), "Example")
    commands = [shlex.split(line) for block in _FENCE_RE.finditer(example)
                if block.group(1) == "sh" for line in block.group(2).splitlines() if line.strip()]
    assert len(commands) == 3
    for command in commands:
        assert command[:4] == ["uv", "run", "--no-sync", "mica"]
        assert main(command[4:]) == 0, command
    assert (tmp_path / "vadd_opt.co").is_file()


_EMU_BLOCKS = _python_blocks(ROOT / "docs" / "emulation.md")


@pytest.mark.parametrize("block_index", range(max(1, len(_EMU_BLOCKS))))
def test_emulation_doc_examples_execute(
    block_index: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Wave64 CPU emulation example in `docs/emulation.md` runs and passes its asserts."""
    assert len(_EMU_BLOCKS) >= 1, "expected runnable Python examples in docs/emulation.md"
    monkeypatch.chdir(tmp_path)
    code = _EMU_BLOCKS[block_index]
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
        p.relative_to(ROOT / "docs").as_posix()
        for p in ALL_DOCS
        if p.name != "README.md" and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.md", p.name)
    ]
    assert bad == [], f"docs/ files must use lowercase kebab-case: {bad}"


def test_all_kernels_are_documented_in_kernels_doc() -> None:
    """Kernel inventory matches bidirectionally between `kernels/` and `docs/kernels.md`."""
    kernels_doc = (ROOT / "docs" / "kernels.md").read_text(encoding="utf-8")
    on_disk = {
        p.name
        for p in sorted((ROOT / "kernels").glob("*.py"))
        if p.name != "__init__.py"
    }
    referenced = set(_KERNEL_REF_RE.findall(kernels_doc))
    missing = sorted(on_disk - referenced)
    stale = sorted(referenced - on_disk)
    assert missing == [], f"kernels missing from docs/kernels.md: {missing}"
    assert stale == [], f"stale kernel references in docs/kernels.md: {stale}"


def test_all_docs_are_indexed_in_readme_and_agents() -> None:
    """Every document under `docs/` (except `README.md`) is indexed in `docs/README.md` and `AGENTS.md`."""
    docs_dir = ROOT / "docs"
    docs_readme = _strip_markdown_code((docs_dir / "README.md").read_text(encoding="utf-8"))
    readme_targets = {
        (docs_dir / _normalize_link_target(raw).split("#", 1)[0]).resolve()
        for raw in _INLINE_LINK_RE.findall(docs_readme)
        if not raw.startswith(("http://", "https://", "mailto:", "#"))
    }
    agents_docs_section = _markdown_section((ROOT / "AGENTS.md").read_text(encoding="utf-8"), "Docs")
    agents_entries = set(_AGENTS_TABLE_PATH_RE.findall(agents_docs_section))

    missing_readme: list[str] = []
    missing_agents: list[str] = []
    for doc in ALL_DOCS:
        rel_docs = doc.relative_to(docs_dir).as_posix()
        rel_root = doc.relative_to(ROOT).as_posix()
        if rel_docs == "README.md":
            continue
        if doc.resolve() not in readme_targets:
            missing_readme.append(rel_docs)
        if rel_root not in agents_entries:
            missing_agents.append(rel_root)
    assert missing_readme == [], f"docs missing from docs/README.md: {missing_readme}"
    assert missing_agents == [], f"docs missing from AGENTS.md Docs table: {missing_agents}"


def test_formal_launch_table_lists_the_address_contracts_once():
    from mica.verify_address import SUPPORTED_KERNELS

    text = (ROOT / "docs/formal-verification.md").read_text(encoding="utf-8")
    keys = [
        key
        for row in _markdown_section(text, "Launch contracts").splitlines()
        if row.startswith("| ")
        for key in re.findall(r"`([a-z0-9_]+)`", row.split("|")[1])
    ]
    assert sorted(keys) == sorted(SUPPORTED_KERNELS)
