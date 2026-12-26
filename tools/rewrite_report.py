"""Provenance and counts shared by the two CPU rewrite evaluations."""

from __future__ import annotations

import hashlib
import subprocess
from collections import Counter
from dataclasses import fields
from pathlib import Path

from mica import _native
from mica.roundtrip import WaitOptResult


def provenance(module: str, options: list[str], aiter_revision: str | None) -> dict:
    """Record a portable invocation without embedding local cache or output paths."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "--no-pager", *args], text=True, stderr=subprocess.DEVNULL,
                cwd=Path(__file__).resolve().parents[1],
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    command = ["uv", "run", "--no-sync", "python", "-m", module, *options]
    if aiter_revision is not None:
        command.extend(["--aiter-cache", "target/aiter"])
    command.extend(["-o", f"target/{module.rsplit('.', 1)[-1]}.json"])
    return {
        "git_revision": git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(status) if status is not None else None,
        "native_sha256": hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        "aiter_revision": aiter_revision,
        "command": command,
    }


def static_stats(opt: WaitOptResult) -> dict[str, int]:
    return {f.name: getattr(opt, f.name) for f in fields(opt) if f.name != "rebuilt"}


def summarize_runs(rows: list[dict]) -> dict:
    """Count static edits once per input image and issued instructions once per launch."""
    images: dict[str, dict] = {}
    issued: Counter[str] = Counter()
    for row in rows:
        stats = row["stats"]
        issued.update({k: v for k, v in stats.items() if k.startswith("issued_")})
        static = {k: v for k, v in stats.items() if not k.startswith("issued_")}
        if images.setdefault(row["sha256"], static) != static:
            raise ValueError("one input image has inconsistent static rewrite counts")
    totals: Counter[str] = Counter()
    for stats in images.values():
        totals.update(stats)
    return {
        "runs": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "unique_images": len(images),
        "static": dict(totals),
        "dynamic": dict(issued),
    }
