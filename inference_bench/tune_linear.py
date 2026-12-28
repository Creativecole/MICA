"""Filter exact-shape candidates by warm end-to-end linear timings."""

import math
from statistics import median
from time import perf_counter_ns

import torch

from inference_bench.linear import _arch, linear, select, use_gemm_dispatch
from inference_bench.linear_cache import read_times, timing_path, write_times


def _sample(x, w):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    start = perf_counter_ns()
    linear(x, w)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return (perf_counter_ns() - start) / 1000


def tune_linear(table, examples, *, repeats=7, max_workspace_bytes=64 << 20,
                cache_dir=None, refresh=False):
    """Keep candidates at least 5% faster than auto on representative BF16 inputs.

    cache_dir enables persistent medians. Hits still check the current outputs.
    Set refresh=True to remeasure and replace matching records.
    """
    if type(repeats) is not int or repeats < 3:
        raise ValueError("use at least three timing rounds")
    winners, timings = {}, {}
    baseline = dict(table, shapes={})
    device = None
    for x, w in examples:
        if x.dtype != torch.bfloat16 or _arch(x) != table["target"] or device not in (None, x.device):
            raise ValueError("use BF16 examples on a single device matching the target")
        device = x.device
        m, k = x.shape
        key = f"{m}x{w.shape[0]}x{k}"
        if key in timings:
            raise ValueError("expected one representative example per shape")
        row = table["shapes"].get(key)
        if m <= 16 and k % 2 == 0:
            row = {"kind": "decode_bf16x2"}
        if row is None:
            continue
        candidate = dict(table, shapes={key: row})
        with use_gemm_dispatch(baseline):
            default = select(x, w, "auto")
            ref = linear(x, w)
        with use_gemm_dispatch(candidate, max_workspace_bytes=max_workspace_bytes):
            if select(x, w, "auto") == default:
                continue
            torch.testing.assert_close(linear(x, w), ref, rtol=1e-4, atol=1e-4)
        path = None
        if cache_dir is not None:
            path = timing_path(cache_dir, candidate, x, w, repeats, max_workspace_bytes)
        hit = read_times(path) if path is not None and not refresh else None
        if hit is not None:
            base, trial = hit
        else:
            samples = ([], [])
            for i in range(repeats):
                for j in (i % 2, 1 - i % 2):
                    with use_gemm_dispatch((baseline, candidate)[j], max_workspace_bytes=max_workspace_bytes):
                        samples[j].append(_sample(x, w))
            base, trial = map(median, samples)
            if not all(math.isfinite(t) and t > 0 for t in (base, trial)):
                raise ValueError("invalid linear timing")
            if path is not None:
                write_times(path, base, trial)
        timings[key] = dict(default_us=base, candidate_us=trial)
        if 0 < trial <= 0.95 * base:
            winners[key] = dict(row)
    if device is None:
        raise ValueError("expected at least one example")
    return dict(table, shapes=winners, timings=timings, measured_on=device.type,
                hardware="RAN" if timings and device.type == "cuda" else "NOT_RUN")
