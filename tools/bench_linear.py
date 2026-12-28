"""Check CPU costs of BF16 linear tuning with and without cached timings."""

import argparse
import json
import math
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import tomllib

from tools.bench_compile import BUDGETS_PATH


def benchmark(samples):
    import torch

    from inference_bench.tune_linear import tune_linear
    from mica.autotune import build_gemm_dispatch_table

    shapes = [(1, 256, 4096), (32, 128, 1024)]
    table = build_gemm_dispatch_table(shapes)
    rng = torch.Generator().manual_seed(7)
    examples = [tuple(torch.randint(-2, 3, (r, k), generator=rng).bfloat16() for r in (m, n))
                for m, n, k in shapes]
    keys = {f"{m}x{n}x{k}" for m, n, k in shapes}
    fresh, cached = [], []
    with TemporaryDirectory() as directory:
        def measure(refresh):
            start = perf_counter_ns()
            report = tune_linear(table, examples, cache_dir=directory, refresh=refresh)
            return (perf_counter_ns() - start) / 1e6, report

        measure(True)  # Warm compilation and the device fingerprint.
        for _ in range(samples):
            elapsed, original = measure(True)
            fresh.append(elapsed)
            elapsed, replay = measure(False)
            cached.append(elapsed)
            if set(original["timings"]) != keys or original != replay:
                raise RuntimeError("missing or inconsistent tuning cache result")
    return dict(refresh_ms=median(fresh), hit_ms=median(cached), hit_ratio=median(cached)/median(fresh))


def over_budget(metrics, limits, ci):
    factor = limits["ci_multiplier"] if ci else 1
    failed = []
    for name in ("refresh_ms", "hit_ms", "hit_ratio"):
        value = metrics.get(name)
        limit = limits[name] * (factor if name.endswith("_ms") else 1)
        if value is None or not math.isfinite(value) or not 0 < value <= limit:
            failed.append(name)
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--ci", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.samples < 3:
        parser.error("use at least three samples")
    limits = tomllib.loads(BUDGETS_PATH.read_text())["linear_slo"]
    metrics = benchmark(args.samples)
    failed = over_budget(metrics, limits, args.ci)
    print(json.dumps(dict(hardware="NOT_RUN", samples=args.samples, median=metrics, over_budget=failed)))
    return int(args.check and bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
