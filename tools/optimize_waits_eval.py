"""Evaluate `optimize_waits` across MICA kernels and optional AITER binaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from mica import audit_code_object, compile, optimize_binary, optimize_waits, roundtrip_co, verify_equivalence
from mica.emu import emulate_co
from tools import run_aiter_kernels as aiter, run_emu_diff as mica
from tools.rewrite_report import provenance, static_stats, summarize_runs


def _audit_errors(image: bytes, target: str) -> list[dict]:
    return [
        f
        for r in audit_code_object(image, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]


def _rewrite(image, binary):
    opt = optimize_binary(image) if binary else optimize_waits(image)
    verify_equivalence(image, opt.rebuilt)
    return opt


def _issued(before, after):
    stats = {}
    for suffix, rep in (("before", before), ("after", after)):
        counts = rep["instructions"]
        stats[f"issued_waits_{suffix}"] = counts.get("s_waitcnt", 0)
        stats[f"issued_nops_{suffix}"] = counts.get("s_nop", 0)
        stats[f"issued_total_{suffix}"] = sum(counts.values())
    return stats


def _eval_mica_case(name: str, target: str, seed: int, *, binary=False) -> dict:
    if name == "gemm_v1":
        rng = np.random.default_rng(seed)
        m, n, k = 5, 259, 9
        a = rng.integers(-8, 9, (m, k)).astype(np.float32) / 4
        b = rng.integers(-8, 9, (k, n)).astype(np.float32) / 4
        kdef = build_gemm_v1_naive(target=target)
        grid = gemm_grid(m, n, k)
        inputs = (a, b)
        scalars = (m, n, k, 4 * k, 4 * n)
        expected = a @ b
        out_fn = lambda: np.full(expected.size + mica.GUARD, np.nan, dtype=np.float32)
    else:
        case = mica.make_case(name, target, seed)
        kdef, grid, inputs, scalars, expected = (
            case.kernel,
            case.grid,
            case.inputs,
            case.scalars,
            case.expected,
        )
        out_fn = case.output

    orig = compile(kdef).emit_co()
    opt = _rewrite(orig, binary)
    errors = _audit_errors(opt.rebuilt, target)

    def run(image):
        out = out_fn()
        out[-mica.GUARD:] = -99999
        data = tuple(x.copy() for x in inputs)
        report = emulate_co(image, check_async=binary, symbol=kdef.name, grid=grid,
                            args=(*data, out, *scalars))
        if any(x.tobytes() != y.tobytes() for x, y in zip(inputs, data, strict=True)):
            raise ValueError(f"{name} modified input buffers")
        return out, report

    out_before, rep_before = run(orig)
    out_after, rep_after = run(opt.rebuilt)
    exact = bool(np.array_equal(out_before.view(np.uint32), out_after.view(np.uint32)))
    np_ok = mica.compare(out_after, expected)["passed"]
    stats = static_stats(opt)
    stats.update(_issued(rep_before, rep_after))
    passed = exact and np_ok and not errors and len(opt.rebuilt) == len(orig)
    return {
        "suite": "mica",
        "sha256": hashlib.sha256(orig).hexdigest(),
        "candidate_sha256": hashlib.sha256(opt.rebuilt).hexdigest(),
        "kernel": name,
        "target": target,
        "symbol": kdef.name,
        "exact_bits": exact,
        "numpy_passed": np_ok,
        "audit_errors": errors,
        "stats": stats,
        "passed": passed,
    }


def _eval_aiter(cache_dir: Path, seed: int, *, binary=False) -> list[dict]:
    rewrites: dict[str, dict] = {}

    def rewrite(image: bytes) -> bytes:
        key = hashlib.sha256(image).hexdigest()
        if key not in rewrites:
            opt = _rewrite(image, binary)
            target = roundtrip_co(image).target
            rewrites[key] = {
                "rebuilt": opt.rebuilt,
                "stats": static_stats(opt),
                "target": target,
                "errors": _audit_errors(opt.rebuilt, target),
                "candidate_sha256": hashlib.sha256(opt.rebuilt).hexdigest(),
            }
        return rewrites[key]["rebuilt"]

    rows = []
    for case in aiter.replay_rewrites(rewrite, cache_dir=cache_dir, seed=seed, check_async=binary):
        key = aiter.MANIFEST["files"][case["file"]]
        entry = rewrites[key]
        pair = case["report"]
        stats = {**entry["stats"], **_issued(pair["before"], pair["after"])}
        rows.append({
            "suite": "aiter",
            "file": case["file"],
            "sha256": key,
            "candidate_sha256": entry["candidate_sha256"],
            "target": entry["target"],
            "symbol": case["symbol"],
            "exact_bits": pair["exact_bits"],
            "numpy_passed": case["passed"],
            "audit_errors": entry["errors"],
            "stats": stats,
            "passed": case["passed"] and pair["exact_bits"] and not entry["errors"],
        })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", action="store_true", help="Schedule binaries and replay both wave orders")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--aiter-cache", type=Path, default=None)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)

    results = []
    for target in ("gfx942", "gfx950"):
        names = ("vadd", "gemm_v1", "decode_gemv", "gemm_v2", "gemm_v3")
        if args.binary:
            names = ("gemm_v1", *mica.KERNELS)
            if target == "gfx950":
                names += mica.WIDE_KERNELS
        for name in names:
            results.append(_eval_mica_case(name, target, args.seed, binary=args.binary))

    if args.aiter_cache is not None:
        results.extend(_eval_aiter(args.aiter_cache, args.seed, binary=args.binary))

    passed = all(r["passed"] for r in results)
    options = ["--seed", str(args.seed)]
    if args.binary:
        options.append("--binary")
    revision = aiter.MANIFEST["revision"] if args.aiter_cache is not None else None
    summaries = {
        suite: summarize_runs([r for r in results if r["suite"] == suite])
        for suite in sorted({r["suite"] for r in results})
    }
    payload = {
        "provenance": provenance("tools.optimize_waits_eval", options, revision),
        "summary": summaries,
        "hardware": "NOT_RUN",
        "check_async": args.binary,
        "optimizer": "binary" if args.binary else "waits",
        "seed": args.seed,
        "total": len(results),
        "passed_count": sum(r["passed"] for r in results),
        "passed": passed,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for suite, counts in summaries.items():
        static = counts["static"]
        print(f"{suite} {counts['passed']}/{counts['runs']} passed, {counts['unique_images']} images, "
              f"instructions {static['before_instrs']} -> {static['after_instrs']}, "
              f"waits {static['before_waits']} -> {static['after_waits']}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
