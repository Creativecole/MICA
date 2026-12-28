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
    assert report["passed"]
    outputs = {r["variant"]: r["output_sha256"] for r in report["results"]}
    assert outputs["original"] == outputs["binary"]
    assert report["hardware"] == "NOT_RUN"


def test_mi300x_counters_multi_dispatch_and_roofline_fp32_and_bench_compile(tmp_path):
    from mica.roofline import MI300X_CEILING, compute_roofline, parse_rocprofv3_csv
    from tools import bench_compile

    assert mi300x._shape_kind("lt_32", 32) == "v5_32"
    assert mi300x._shape_kind("lt_64", 64) == "v5_64"
    assert mi300x._shape_kind("lt_256", 256) == "v5"
    shapes = mi300x._select_shapes("llm")
    assert shapes["decode_bf16_8192"] == shapes["decode_8192"]
    assert mi300x._shape_kind("decode_8192") == "decode"
    assert mi300x._shape_kind("decode_bf16_8192") == "decode_bf16"

    csv_file = tmp_path / "pmc.csv"
    csv_file.write_text(
        'Kernel_Name,Counter_Name,Counter_Value\n'
        '"gemm_v3_swizzle_db.kd",SQ_LDS_BANK_CONFLICT,0\n'
        '"gemm_v3_swizzle_db.kd",SQ_LDS_BANK_CONFLICT,12\n'
        '"decode_gemv_stream.kd",SQ_LDS_BANK_CONFLICT,3\n',
        encoding="utf-8",
    )
    got = mi300x.counters(tmp_path, {"gemm_v3_swizzle_db": 2, "decode_gemv_stream": 1}, "SQ_LDS_BANK_CONFLICT")
    assert got == {"gemm_v3_swizzle_db": [0.0, 12.0], "decode_gemv_stream": [3.0]}

    # Roofline FP32 computes against FP32 peak (163.4 TFLOP/s), not BF16 peak (1307.44).
    pt = compute_roofline("fp32_gemm", 1024, 1024, 1024, 1.0, elem_bytes=4, output_bytes=4, ceiling=MI300X_CEILING)
    expected_tflops = (2.0 * 1024**3) / 1e-3 / 1e12
    assert abs(pt.pct_datasheet_peak - (100.0 * expected_tflops / 163.4)) < 1e-6

    # parse_rocprofv3_csv strips quotes/.kd and sums across dispatches.
    parsed = parse_rocprofv3_csv(csv_file.read_text(encoding="utf-8"))
    by_k = {r.kernel: r for r in parsed}
    assert by_k["gemm_v3_swizzle_db"].lds_bank_conflicts == 12.0
    assert by_k["decode_gemv_stream"].lds_bank_conflicts == 3.0

    # bench_compile CLI smoke + accurate provenance options.
    out_json = tmp_path / "compile_slo.json"
    rc = bench_compile.main(["--target", "gfx942", "--samples", "2", "--ci", "--check", "-o", str(out_json)])
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    cmd = doc["provenance"]["command"]
    assert "--ci" in cmd and "--check" in cmd
    assert len(doc["results"]) == 15 and doc["passed"] is True
    assert {"flash_mfma_128", "paged_split_128"} <= {r["kernel"] for r in doc["results"]}


def test_cpu_budget_gate(monkeypatch):
    from tools import bench_cpu

    monkeypatch.setattr(bench_cpu, "benchmark", lambda *_: {"median_ms": {"rewrite_ms": 1e6}})
    assert bench_cpu.main([]) == 0
    assert bench_cpu.main(["--check", "--ci"]) == 1


def test_linear_gate_keeps_ratio_strict_on_shared_runners(monkeypatch):
    from tools import bench_linear

    metrics = dict(refresh_ms=100, hit_ms=10, hit_ratio=0.1)
    monkeypatch.setattr(bench_linear, "benchmark", lambda _: metrics)
    assert bench_linear.main(["--check"]) == 0
    metrics.update(refresh_ms=2000, hit_ms=220, hit_ratio=0.11)
    assert bench_linear.main(["--check"]) == 1
    assert bench_linear.main(["--check", "--ci"]) == 0
    metrics.update(refresh_ms=100, hit_ms=50, hit_ratio=0.5)
    assert bench_linear.main(["--check", "--ci"]) == 1
    assert bench_linear.main([]) == 0
    metrics["hit_ratio"] = float("nan")
    assert bench_linear.main(["--check", "--ci"]) == 1
    del metrics["hit_ratio"]
    assert bench_linear.main(["--check"]) == 1


@pytest.mark.parametrize("value", [None, 0, float("nan"), 1e6])
@pytest.mark.parametrize("key", ["decode_bf16x2_ms", "buffer_32mib_ms", "dispatch_cold_ms", "dispatch_warm_ms"])
def test_cpu_gate_requires_valid_sample(monkeypatch, value, key):
    import tomllib
    from tools import bench_cpu

    limits = tomllib.loads(bench_cpu.BUDGETS_PATH.read_text())["cpu_slo"]
    metrics = {k: v / 2 for k, v in limits.items() if k.endswith("_ms")}
    monkeypatch.setattr(bench_cpu, "benchmark", lambda *_: {"median_ms": metrics})
    assert bench_cpu.main(["--check"]) == 0
    if value is None:
        del metrics[key]
    else:
        metrics[key] = value
    assert bench_cpu.main(["--check", "--ci"]) == 1
