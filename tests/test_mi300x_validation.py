"""Offline checks for the MI300X validation and timing gates."""
import json
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from tools import mi300x, mi300x_validation as validation


def test_preflight_runs_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "device", lambda: pytest.fail("unexpected GPU access"))
    mi300x.main(["--preflight", "--output", str(tmp_path)])
    root, = tmp_path.iterdir()
    report = json.loads((root / "preflight.json").read_text())
    assert report["passed"] and report["hardware"] == "NOT_RUN"
    assert not (root / "timing.json").exists()
    rows = report["results"]
    assert all(r["cpu_vs_numpy"]["guard_ok"] for r in rows)
    assert all(r["hardware"]["status"] == "NOT_RUN" for r in rows)
    base = {r["kernel"]: r for r in rows if r["variant"] == "original"}
    scheduled = [r for r in rows if r["variant"] == "scheduled"]
    assert {"gemm_v1", "gemm_v3_plain", *validation.diff.KERNELS} <= set(base)
    assert scheduled
    for row in scheduled:
        original = base[row["kernel"]]
        assert original["image"]["sha256"] != row["image"]["sha256"]
        assert original["output_sha256"] == row["output_sha256"]


@pytest.mark.parametrize("failure", ["device", "output", "guard"])
def test_failed_validation_prevents_benchmark(tmp_path, monkeypatch, failure):
    name, case = next(validation.cases(7))
    monkeypatch.setattr(validation, "cases", lambda seed: [(name, case)])
    monkeypatch.setattr(mi300x, "benchmark", lambda *_: pytest.fail("timed an unvalidated kernel"))

    def device():
        if failure == "device":
            raise RuntimeError("no GPU")
        return {"name": "test device"}

    def hardware(case, *_):
        out = case.output()
        out[:-validation.diff.GUARD] = case.expected.ravel()
        out[0 if failure == "output" else -1] += 1
        return out, {}

    monkeypatch.setattr(validation, "device", device)
    monkeypatch.setattr(validation.diff, "hardware", hardware)
    with pytest.raises(SystemExit, match="validation failed"):
        mi300x.main(["--output", str(tmp_path)])
    root, = tmp_path.iterdir()
    assert json.loads((root / "preflight.json").read_text())["passed"]
    assert not json.loads((root / "diff.json").read_text())["passed"]
    assert not (root / "timing.json").exists()


def test_padded_kernargs():
    class Pointer:
        def data_ptr(self):
            return 0x123456789abcdef0

    packed = validation.pack_padded([Pointer(), np.uint32(0x80000000)])
    assert packed == struct.pack("<Q8xI12x", Pointer().data_ptr(), 0x80000000)


@pytest.mark.skipif(not os.getenv("MICA_AITER_CACHE"), reason="requires pinned AITER cache")
@pytest.mark.parametrize("binary", [False, True])
def test_pinned_gfx942_rewrites(binary):
    jobs = validation.aiter_jobs(Path(os.environ["MICA_AITER_CACHE"]), 7)
    pairs = [validation.aiter_pair(job, False, schedule_binary=binary) for job in jobs]
    assert len(pairs) == 7
    assert len({original["file"] for original, _ in pairs}) == 5
    for original, optimized in pairs:
        assert original["hardware"]["status"] == "NOT_RUN"
        changed = original["image"]["sha256"] != optimized["image"]["sha256"]
        assert optimized["image"]["changed"] == changed
        # The waits-only pass leaves the pinned MHC and TopK kernels intact.
        assert changed == (binary or "/pa/" in original["file"])
        assert optimized["reference"]["guard_ok"] and optimized["reference"]["inputs_unchanged"]


def test_binary_preflight(tmp_path, monkeypatch):
    name, case = next(validation.cases(7))
    monkeypatch.setattr(validation, "cases", lambda seed: [(name, case)])
    mi300x.main(["--preflight", "--binary", "--output", str(tmp_path)])
    root, = tmp_path.iterdir()
    report = json.loads((root / "preflight.json").read_text())
    outputs = {r["variant"]: r["output_sha256"] for r in report["results"]}
    assert outputs["original"] == outputs["binary"]
    assert report["hardware"] == "NOT_RUN"
