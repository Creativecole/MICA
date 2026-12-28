"""CPU-only tests for PyTorch tuning persistence."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from inference_bench import linear_cache, tune_linear
from inference_bench.linear import select
from mica.autotune import build_gemm_dispatch_table


@pytest.fixture
def case(tmp_path, monkeypatch):
    table = build_gemm_dispatch_table([])
    x = torch.ones((1, 64), dtype=torch.bfloat16)
    w = torch.ones((4, 64), dtype=torch.bfloat16)
    calls = []

    def sample(a, b):
        calls.append(select(a, b, "auto"))
        return 10 if calls[-1] == "decode_bf16" else 5

    monkeypatch.setattr(tune_linear, "_sample", sample)

    def run(a=x, b=w, *, repeats=3, **options):
        return tune_linear.tune_linear(table, [(a, b)], repeats=repeats, cache_dir=tmp_path, **options)

    return run, calls, table


def test_hit_rechecks_results_and_refresh_replaces_winner(case, monkeypatch):
    run, calls, _ = case
    first = run()
    assert first["shapes"] and len(calls) == 6
    assert run() == first and len(calls) == 6
    with monkeypatch.context() as patch:
        patch.setattr(torch.testing, "assert_close", lambda *_a, **_kw: pytest.fail("rechecked"))
        with pytest.raises(pytest.fail.Exception, match="rechecked"):
            run()
    monkeypatch.setattr(tune_linear, "_sample", lambda *_: 10)
    second = run(refresh=True)
    assert not second["shapes"]
    monkeypatch.setattr(tune_linear, "_sample", lambda *_: pytest.fail("resampled"))
    assert run() == second


def test_cache_identity(case, monkeypatch):
    run, calls, table = case
    run()
    run(repeats=4)
    run(max_workspace_bytes=0)
    run(torch.ones((1, 128), dtype=torch.bfloat16)[:, ::2])
    run(torch.ones((2, 64), dtype=torch.bfloat16))
    table["optimized"] = False
    run()
    table["calibration"] = {"launch_us": 4}
    run()
    monkeypatch.setattr(linear_cache, "_device_id", lambda _: ["other"])
    run()
    monkeypatch.setattr(linear_cache, "_build_id", lambda: "other")
    run()
    assert len(calls) == 8 * 6 + 8


def test_corrupt_and_unwritable_cache(case, tmp_path):
    run, calls, _ = case
    first = run()
    path, = tmp_path.iterdir()
    data = json.loads(path.read_text())
    data["candidate_us"] = 500
    for i, bad in enumerate((b"{", b"[]", b"x" * 1025, json.dumps(data).encode()), 2):
        path.write_bytes(bad)
        assert run() == first and len(calls) == i * 6
        assert linear_cache.read_times(path) == (10, 5)
    with pytest.warns(RuntimeWarning, match="persist"):
        linear_cache.write_times(path / "blocked.json", 1, 2)


def test_timing_cache_survives_process_restart(case, tmp_path):
    run, _, _ = case
    run()
    code = """
import sys, torch
from inference_bench import tune_linear
from mica.autotune import build_gemm_dispatch_table
def unexpected(*args):
    raise AssertionError("unexpected cache miss")
tune_linear._sample = unexpected
x, w = [torch.ones((r, 64), dtype=torch.bfloat16) for r in (1, 4)]
t = tune_linear.tune_linear(build_gemm_dispatch_table([]), [(x, w)], repeats=3, cache_dir=sys.argv[1])
assert t['shapes']
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, cwd=Path(__file__).parents[1])


def test_interrupted_publish_preserves_old_record(case, tmp_path, monkeypatch):
    run, _, _ = case
    original = run()
    path, = tmp_path.iterdir()

    def interrupted(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "replace", interrupted)
    monkeypatch.setattr(tune_linear, "_sample", lambda *_: 10)
    with pytest.warns(RuntimeWarning, match="persist"):
        assert not run(refresh=True)["shapes"]
    assert list(tmp_path.iterdir()) == [path]
    assert run() == original


def test_invalid_timing_never_published(case, tmp_path, monkeypatch):
    run, _, _ = case
    monkeypatch.setattr(tune_linear, "_sample", lambda *_: float("inf"))
    with pytest.raises(ValueError, match="timing"):
        run()
    assert not list(tmp_path.iterdir())
