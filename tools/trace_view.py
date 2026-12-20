"""Build an offline HTML inspector from one or more run_emu_diff reports."""
import argparse
import json
from pathlib import Path


def render(paths: list[Path]) -> str:
    captures = []
    for path in paths:
        for result in json.loads(path.read_text())["results"]:
            report = result.get("report", {})
            if report.get("trace", {}).get("events"):
                captures.append(result)
    if not captures:
        raise ValueError("No trace events. Run tools.run_emu_diff with --trace.")
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(captures, separators=(",", ":"), allow_nan=False)
    return template.replace("<!--captures-->", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    args.o.write_text(render(args.reports))
