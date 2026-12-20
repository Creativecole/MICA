"""The external interpreter is only required in explicitly enabled tests."""
import os
from pathlib import Path

import numpy as np
import pytest

from tools.diff_oracle import external, metrics, pipeline_probes, probes, random_suite, suite


def test_oracle_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("MICA_THIN_ORACLE", raising=False)
    with pytest.raises(RuntimeError, match="disabled"):
        external(tmp_path, b"", "", (1, 1, 1), ())
    assert not list(tmp_path.iterdir())


def test_metrics():
    x = np.array([1., -1., 0., np.nan, np.inf], np.float32)
    y = np.array([1., -1., -0., np.nan, -np.inf], np.float32)
    y[1] = np.nextafter(y[1], np.float32(-2))
    m = metrics(x, y, "f32")
    assert m["exact"] == 2 and m["max_ulp"] == 1
    assert m["max_abs"] == 2**-23 and 0 < m["max_rel"] < m["max_abs"]
    assert m["boundary_mismatches"] == dict(nan=0, infinity=1, zero=1, subnormal=0)
    low = np.array([1, 0x7fc1], np.uint16)
    high = np.array([2, 0x7fc2], np.uint16)
    m = metrics(low, high, "bf16")
    assert m["max_ulp"] == 1 and m["boundary_mismatches"]["nan"] == 1
    assert m["boundary_mismatches"]["subnormal"] == 1


@pytest.mark.skipif(os.getenv("MICA_THIN_ORACLE") != "1", reason="external oracle disabled")
def test_external_oracle():
    full = bool(os.getenv("MICA_AITER_CACHE"))
    result = suite(Path(os.getenv("MICA_AITER_CACHE", ".")), 7, full)
    assert result["runs"] == (59 if full else 28)
    assert result["passed"], [(r["symbol"], r["thin"]) for r in result["results"] if not r["passed"]]
    rnd = random_suite(7)
    assert rnd["runs"] == 18
    assert rnd["passed"], [(r["name"], r["target"], r["outputs"], r["thin"]) for r in rnd["results"] if not r["passed"]]
    probe_rows = list(probes())
    assert len(probe_rows) == 22
    for probe in probe_rows:
        if probe["removed"]:
            assert probe["mica_detected"] and probe["thin_detected"]
        else:
            assert probe["metrics"]["first"] is None, probe
            assert probe["metrics"]["exact"] == probe["metrics"]["elements"], probe


@pytest.mark.skipif(os.getenv("MICA_THIN_ORACLE") != "1", reason="external oracle disabled")
def test_pipeline_detection():
    samples = list(pipeline_probes())
    assert len(samples) == 54
    for sample in samples:
        assert sample["detection_agrees"], sample
        assert sample["missing_states_delta"] in (None, 0), sample
        if sample["padded"]:
            assert sample["mica"] == [], sample
        else:
            assert [h[0] for h in sample["mica"]] == [sample["rule"]], sample
