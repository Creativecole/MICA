"""Unified formal verification runner for MICA (CLI wrapper around `mica.verify_cli`).

Usage:
    uv run python -m tools.verify_formal --all --json -o formal/artifacts/report.json
    uv run python -m tools.verify_formal --lean
    uv run python -m tools.verify_formal --layout
    uv run python -m tools.verify_formal --address --target gfx942
    uv run python -m tools.verify_formal --regalloc --target gfx950
"""

from __future__ import annotations

import sys

from mica.verify_cli import main as _verify_main


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        args = ["--all"]
    return _verify_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
