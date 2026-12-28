"""Warm CPU emulation and verified binary rewrite medians on locally emitted kernels."""

import argparse
import json
import math
import resource
import statistics
import sys
import time
import tomllib

import numpy as np

from kernels.vadd import build_vadd
from mica import compile
from mica.autotune import build_gemm_dispatch_table, clear_gemm_profile_cache
from mica.emu import emulate_co
from tools.bench_compile import BUDGETS_PATH
from tools.bench_rewrite import measure
from tools.run_emu_diff import GUARD, compare, make_case


def _time_launch(kernel, grid, args, expected, samples):
    image = kernel.emit_co()
    out = args[2]
    times = []
    for _ in range(samples + 1):
        out[:-GUARD].fill(np.nan)
        start = time.perf_counter_ns()
        emulate_co(image, symbol=kernel.name, grid=grid, args=args)
        times.append((time.perf_counter_ns() - start) / 1e6)
        if not compare(out, expected)["passed"]:
            raise RuntimeError(f"{kernel.name} failed CPU reference comparison")
    return statistics.median(times[1:]), image


def _time_dispatch(target, samples):
    shapes = [(m, 4096, k) for m in (32, 64, 128, 512) for k in (256, 4096, 8192)]
    cold, warm = [], []
    for _ in range(samples):
        clear_gemm_profile_cache()
        start = time.perf_counter_ns()
        first = build_gemm_dispatch_table(shapes, target=target)
        middle = time.perf_counter_ns()
        replay = build_gemm_dispatch_table(shapes, target=target)
        end = time.perf_counter_ns()
        if first != replay or len(first["shapes"]) != len(shapes):
            raise RuntimeError("inconsistent or incomplete dispatch table")
        cold.append((middle - start) / 1e6)
        warm.append((end - middle) / 1e6)
    return statistics.median(cold), statistics.median(warm)


def benchmark(target, samples):
    times = {}
    vadd = compile(build_vadd(target=target))
    for groups in (1, 4096):
        n = 256 * groups
        x = np.arange(n, dtype="f")
        y = np.ones_like(x)
        args = (x, y, np.full(n + GUARD, -99999, dtype="f"), n)
        times[f"vadd_{groups}_ms"], _ = _time_launch(vadd, (groups, 1, 1), args, x + y, samples)
    # Fix execution at one group to isolate 32 MiB of host buffer transfers.
    x, y = np.ones(1 << 22, dtype="f"), np.ones(1 << 22, dtype="f")
    args = (x, y, np.full(256 + GUARD, -99999, dtype="f"), 256)
    times["buffer_32mib_ms"], _ = _time_launch(
        vadd, (1, 1, 1), args, x[:256] + y[:256], samples
    )
    del x, y, args
    decode = make_case("decode_gemv_bf16x2", target, 7)
    times["decode_bf16x2_ms"], _ = _time_launch(
        compile(decode.kernel), decode.grid, (*decode.inputs, decode.output(), *decode.scalars),
        decode.expected, samples,
    )
    case = make_case("gemm_v3", target, 7)
    args = (*case.inputs, case.output(), *case.scalars)
    times["gemm_v3_ms"], image = _time_launch(
        compile(case.kernel), case.grid, args, case.expected, samples
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    measure(image, 1)
    row = measure(image, samples)
    times["rewrite_ms"] = row["optimize_ms"]
    times["verify_ms"] = row["verify_ms"]
    times["dispatch_cold_ms"], times["dispatch_warm_ms"] = _time_dispatch(target, samples)
    return dict(target=target, samples=samples, median_ms=times,
                process_peak_before_rewrite_mib=peak / (2**20 if sys.platform == "darwin" else 1024),
                hazard_slots_filled=row["stats"]["hazard_slots_filled"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("gfx942", "gfx950"), default="gfx942")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--ci", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    limits = tomllib.loads(BUDGETS_PATH.read_text())["cpu_slo"]
    factor = limits["ci_multiplier"] if args.ci else 1
    report = benchmark(args.target, args.samples)
    report["over_budget"] = []
    for key, limit in limits.items():
        if key.endswith("_ms"):
            ms = report["median_ms"].get(key)
            if ms is None or not math.isfinite(ms) or not 0 < ms <= limit * factor:
                report["over_budget"].append(key)
    print(json.dumps(report, indent=2))
    return int(args.check and bool(report["over_budget"]))


if __name__ == "__main__":
    raise SystemExit(main())
