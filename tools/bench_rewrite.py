"""Measure CPU rewrite and independent verification time on pinned local AITER images."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from mica import optimize_binary, verify_equivalence


def measure(image: bytes, repeat: int) -> dict:
    rewrite_ms, verify_ms = [], []
    expected = None
    for _ in range(repeat):
        start = perf_counter_ns()
        opt = optimize_binary(image)
        middle = perf_counter_ns()
        report = verify_equivalence(image, opt.rebuilt)
        end = perf_counter_ns()
        if not report["verified"] or len(image) != len(opt.rebuilt):
            raise RuntimeError("rewrite failed verification or changed image size")
        if expected is not None and expected != opt.rebuilt:
            raise RuntimeError("non-deterministic rewrite")
        expected = opt.rebuilt
        rewrite_ms.append((middle - start) / 1e6)
        verify_ms.append((end - middle) / 1e6)
    return dict(status="verified", changed=image != expected,
                optimize_ms=median(rewrite_ms), verify_ms=median(verify_ms),
                before_instrs=opt.before_instrs, after_instrs=opt.after_instrs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aiter-cache", type=Path, required=True)
    parser.add_argument("--filter", default="", help="substring of a manifest path")
    parser.add_argument("--repeat", type=int, default=3, help="runs per image, report median")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    manifest = json.loads(Path(__file__).with_name("aiter_samples.json").read_text())
    rows = []
    for name, sha in sorted(manifest["files"].items()):
        if args.filter not in name:
            continue
        image = (args.aiter_cache / name).read_bytes()
        if hashlib.sha256(image).hexdigest() != sha:
            raise ValueError(f"digest mismatch for {name}")
        try:
            result = measure(image, args.repeat)
        except ValueError as exc:
            result = dict(status="rejected", reason=str(exc))
        rows.append(dict(file=name, sha256=sha, **result))
    if not rows:
        parser.error("no matching samples")
    verified = sum(row["status"] == "verified" for row in rows)
    payload = dict(revision=manifest["revision"], repeat=args.repeat, total=len(rows),
                   verified=verified, hardware="NOT_RUN", results=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{verified}/{len(rows)} verified")
    return int(verified != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
