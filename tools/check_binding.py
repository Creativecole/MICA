"""Launch the Rust AST checker from the source checkout."""

import subprocess
from pathlib import Path


def main() -> int:
    try:
        return subprocess.call(
            ["cargo", "run", "--locked", "--quiet", "-p", "mica-binding-check"],
            cwd=Path(__file__).resolve().parents[1],
        )
    except FileNotFoundError as error:
        raise SystemExit("Checking Rust bindings requires Cargo on PATH.") from error


if __name__ == "__main__":
    raise SystemExit(main())
