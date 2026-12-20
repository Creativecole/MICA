"""Evaluate `optimize_waits` across MICA kernels and optional AITER binaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from mica import audit_code_object, compile, optimize_waits, roundtrip_co
from mica.emu import emulate_co
from tools import run_aiter_kernels as aiter, run_emu_diff as mica


def _audit_errors(image: bytes, target: str) -> list[dict]:
    return [
        f
        for r in audit_code_object(image, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]


def _eval_mica_case(name: str, target: str, seed: int) -> dict:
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
    opt = optimize_waits(orig)
    roundtrip_co(opt.rebuilt)
    errors = _audit_errors(opt.rebuilt, target)

    out_before = out_fn()
    out_before[-mica.GUARD:] = -99999
    rep_before = emulate_co(
        orig, symbol=kdef.name, grid=grid, args=(*(x.copy() for x in inputs), out_before, *scalars)
    )

    out_after = out_fn()
    out_after[-mica.GUARD:] = -99999
    rep_after = emulate_co(
        opt.rebuilt,
        symbol=kdef.name,
        grid=grid,
        args=(*(x.copy() for x in inputs), out_after, *scalars),
    )

    exact = bool(np.array_equal(out_before.view(np.uint32), out_after.view(np.uint32)))
    np_ok = mica.compare(out_after, expected)["passed"]
    stats = {k: v for k, v in asdict(opt).items() if k != "rebuilt"}
    stats["issued_waits_before"] = rep_before["instructions"].get("s_waitcnt", 0)
    stats["issued_waits_after"] = rep_after["instructions"].get("s_waitcnt", 0)
    passed = exact and np_ok and not errors and len(opt.rebuilt) == len(orig)
    return {
        "suite": "mica",
        "kernel": name,
        "target": target,
        "symbol": kdef.name,
        "exact_bits": exact,
        "numpy_passed": np_ok,
        "audit_errors": errors,
        "stats": stats,
        "passed": passed,
    }


def _eval_aiter(cache_dir: Path, seed: int) -> list[dict]:
    # Track rewritten bytes per unique image path so stats are reported cleanly.
    rewrites: dict[str, dict] = {}
    baseline_outputs: list[str] = []

    def run_baseline(image: bytes, *, symbol: str, grid, args, trace):
        rep = emulate_co(image, symbol=symbol, grid=grid, args=args, trace=trace)
        digest = hashlib.sha256(b"".join(a.tobytes() for a in args if isinstance(a, np.ndarray))).hexdigest()
        baseline_outputs.append(digest)
        return rep

    base_res = aiter.run_suite(cache_dir=cache_dir, seed=seed, execute=run_baseline)["results"]

    def run_opt(image: bytes, *, symbol: str, grid, args, trace):
        key = hashlib.sha256(image).hexdigest()
        if key not in rewrites:
            opt = optimize_waits(image)
            roundtrip_co(opt.rebuilt)
            stats = {k: v for k, v in asdict(opt).items() if k != "rebuilt"}
            rewrites[key] = {"rebuilt": opt.rebuilt, "stats": stats, "target": roundtrip_co(image).target}
        entry = rewrites[key]
        rep = emulate_co(entry["rebuilt"], symbol=symbol, grid=grid, args=args, trace=trace)
        digest = hashlib.sha256(b"".join(a.tobytes() for a in args if isinstance(a, np.ndarray))).hexdigest()
        rep["_opt_digest"] = digest
        rep["_opt_key"] = key
        return rep

    opt_res = aiter.run_suite(cache_dir=cache_dir, seed=seed, execute=run_opt)["results"]

    rows = []
    for base, opt, base_digest in zip(base_res, opt_res, baseline_outputs, strict=True):
        rep_opt = opt["report"]
        key = rep_opt["_opt_key"]
        symbol = opt["symbol"]
        entry = rewrites[key]
        errors = _audit_errors(entry["rebuilt"], entry["target"])
        exact = rep_opt["_opt_digest"] == base_digest
        stats = dict(entry["stats"])
        stats["issued_waits_before"] = base["report"]["instructions"].get("s_waitcnt", 0)
        stats["issued_waits_after"] = rep_opt["instructions"].get("s_waitcnt", 0)
        rows.append(
            {
                "suite": "aiter",
                "file": opt["file"],
                "target": entry["target"],
                "symbol": symbol,
                "exact_bits": exact,
                "numpy_passed": opt["passed"],
                "audit_errors": errors,
                "stats": stats,
                "passed": base["passed"] and opt["passed"] and exact and not errors,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--aiter-cache", type=Path, default=None)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    results = []
    for target in ("gfx942", "gfx950"):
        for name in ("vadd", "gemm_v1", "decode_gemv", "gemm_v2", "gemm_v3"):
            results.append(_eval_mica_case(name, target, args.seed))

    if args.aiter_cache is not None:
        results.extend(_eval_aiter(args.aiter_cache, args.seed))

    passed = all(r["passed"] for r in results)
    payload = {
        "seed": args.seed,
        "total": len(results),
        "passed_count": sum(r["passed"] for r in results),
        "passed": passed,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
