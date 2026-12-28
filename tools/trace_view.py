"""Build an offline HTML inspector for Wave64 execution traces and pipeline issue/stall timelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_pipeline_capture(
    before_co: bytes,
    after_co: bytes | None = None,
    *,
    label: str = "kernel",
    loop_iters: int | None = None,
    waves: int | None = None,
    max_events: int = 4000,
    target: str | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    """Simulate one binary (or before/after rewrite pair) into a trace_view pipeline capture."""
    from mica.roundtrip import DEFAULT_PERF_LOOP_ITERS, simulate_perf_timeline

    if loop_iters is None:
        loop_iters = DEFAULT_PERF_LOOP_ITERS
    opts = dict(loop_iters=loop_iters, waves=waves, max_events=max_events, target=target, symbol=symbol)
    before = simulate_perf_timeline(before_co, **opts)
    after = simulate_perf_timeline(after_co, **opts) if after_co is not None else None
    return {
        "kind": "pipeline",
        "kernel": label,
        "target": before["summary"]["target"],
        "pipeline": {"before": before, "after": after},
    }


def render_captures(captures: list[dict[str, Any]]) -> str:
    """Embed one or more Wave64 or pipeline captures into the standalone HTML inspector."""
    if not captures:
        raise ValueError("No trace or pipeline events supplied.")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(captures, separators=(",", ":"), allow_nan=False)
    return template.replace("<!--captures-->", payload.replace("<", r"\u003c"))


def render_pipeline(
    before_co: bytes,
    after_co: bytes | None = None,
    *,
    label: str = "kernel",
    loop_iters: int | None = None,
    waves: int | None = None,
    max_events: int = 4000,
    target: str | None = None,
    symbol: str | None = None,
) -> str:
    """Simulate and render a standalone pipeline bubble comparison HTML page."""
    cap = build_pipeline_capture(
        before_co,
        after_co,
        label=label,
        loop_iters=loop_iters,
        waves=waves,
        max_events=max_events,
        target=target,
        symbol=symbol,
    )
    return render_captures([cap])


def render(paths: list[Path]) -> str:
    """Render Wave64 `run_emu_diff` reports, pipeline timeline JSONs, or `mica benchmark` JSONs."""
    captures: list[dict[str, Any]] = []
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and "results" in doc:
            for result in doc["results"]:
                if result.get("kind") == "pipeline" and result.get("pipeline", {}).get("before"):
                    captures.append(result)
                elif result.get("report", {}).get("trace", {}).get("events"):
                    captures.append(result)
        elif isinstance(doc, dict) and "perf_timeline" in doc and doc["perf_timeline"].get("before"):
            tl = doc["perf_timeline"]
            captures.append(
                {
                    "kind": "pipeline",
                    "kernel": doc.get("symbol", path.stem),
                    "target": doc.get("target", tl["before"]["summary"]["target"]),
                    "pipeline": {"before": tl["before"], "after": tl.get("after")},
                }
            )
        elif isinstance(doc, dict) and "summary" in doc and "issues" in doc:
            captures.append(
                {
                    "kind": "pipeline",
                    "kernel": path.stem,
                    "target": doc["summary"]["target"],
                    "pipeline": {"before": doc, "after": None},
                }
            )
    if not captures:
        raise ValueError("No trace events. Run tools.run_emu_diff with --trace or pass --pipeline <.co>.")
    return render_captures(captures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="*", help="run_emu_diff or timeline JSON reports")
    parser.add_argument(
        "--pipeline",
        type=Path,
        nargs="+",
        metavar="CO",
        help="Simulate 1 or 2 AMDGPU .co binaries (before [after]) into a pipeline bubble view",
    )
    parser.add_argument("--label", default=None, help="Capture label in --pipeline mode")
    parser.add_argument("--target", choices=("gfx942", "gfx950"))
    parser.add_argument("--symbol", help="Select a kernel from a linked image or bundle")
    parser.add_argument("--loop-iters", type=int)
    parser.add_argument("--waves", type=int, default=None)
    parser.add_argument("--max-events", type=int, default=4000)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.pipeline:
        if len(args.pipeline) > 2:
            parser.error("--pipeline accepts 1 (.co) or 2 (before.co after.co) files")
        before_bytes = args.pipeline[0].read_bytes()
        after_bytes = args.pipeline[1].read_bytes() if len(args.pipeline) == 2 else None
        label = args.label or args.symbol or (
            f"{args.pipeline[0].stem} vs {args.pipeline[1].stem}" if after_bytes else args.pipeline[0].stem
        )
        html = render_pipeline(
            before_bytes,
            after_bytes,
            label=label,
            loop_iters=args.loop_iters,
            waves=args.waves,
            max_events=args.max_events,
            target=args.target,
            symbol=args.symbol,
        )
    else:
        if not args.reports:
            parser.error("supply one or more report JSON files or --pipeline <.co>")
        html = render(args.reports)
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(html, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
