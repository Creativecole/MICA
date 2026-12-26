"""Measure CPU rewrite and independent verification time on pinned local AITER images."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from mica import audit_code_object, optimize_binary, repair_waits, verify_equivalence
from tools.rewrite_report import provenance, static_stats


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
                before_instrs=opt.before_instrs, after_instrs=opt.after_instrs,
                checks=report["checks"], stats=static_stats(opt),
                net_cross_block_moves=report["cross_block_moves"],
                candidate_sha256=report["candidate_sha256"])


def analyze_barriers(image: bytes, target: str, repeat: int) -> dict:
    """Keep repair evidence separate from equivalence to the original input."""
    errors = [
        finding for kernel in audit_code_object(image, target_hint=target)
        for finding in kernel["findings"] if finding["severity"] == "Error"
    ]
    if not any(f["instr_text"] == "s_barrier" for f in errors):
        return {}
    counts = Counter()
    for finding in errors:
        message = finding["message"]
        if finding["kind"] == "Hazard":
            counts[message.partition(":")[0]] += 1
        elif finding["instr_text"] == "s_barrier":
            counts[message.partition("`")[0].strip()] += 1
        else:
            counts[finding["kind"]] += 1
    try:
        fixed = repair_waits(image)
    except ValueError as exc:
        return dict(errors=counts, status="blocked", reason=str(exc))
    if len(image) != len(fixed) or fixed == image or repair_waits(fixed) != fixed:
        raise RuntimeError("invalid or unstable wait repair")
    if any(f["severity"] == "Error" for r in audit_code_object(fixed, target_hint=target)
           for f in r["findings"]):
        raise RuntimeError("post-repair audit failed")
    result = dict(errors=counts, status="repaired", sha256=hashlib.sha256(fixed).hexdigest(),
                  changed_bytes=sum(a != b for a, b in zip(image, fixed, strict=True)))
    try:
        result["rewrite_from_repaired"] = measure(fixed, repeat)
    except ValueError as exc:
        result["rewrite_from_repaired"] = dict(status="rejected", reason=str(exc))
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aiter-cache", type=Path, required=True)
    parser.add_argument("--filter", default="", help="substring of a manifest path")
    parser.add_argument("--analyze-barriers", action="store_true",
                        help="audit rejected inputs and try fixed-offset repairs in memory")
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
            if args.analyze_barriers:
                target = name.split("/")[1]
                if repair := analyze_barriers(image, target, args.repeat):
                    result["barrier_repair"] = repair
        rows.append(dict(file=name, sha256=sha, **result))
    if not rows:
        parser.error("no matching samples")
    verified = sum(row["status"] == "verified" for row in rows)
    options = ["--repeat", str(args.repeat)]
    if args.filter:
        options.extend(["--filter", args.filter])
    if args.analyze_barriers:
        options.append("--analyze-barriers")
    repair_counts = Counter(row["barrier_repair"]["status"] for row in rows if "barrier_repair" in row)
    payload = {
        "provenance": provenance("tools.bench_rewrite", options, manifest["revision"]),
        "revision": manifest["revision"],
        "repeat": args.repeat,
        "total": len(rows),
        "verified": verified,
        "rejected": len(rows) - verified,
        "barrier_repairs": dict(repair_counts),
        "hardware": "NOT_RUN",
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{verified}/{len(rows)} statically verified, {len(rows) - verified} rejected")
    return int(verified != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
