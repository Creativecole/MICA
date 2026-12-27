"""Execution traces, dynamic LDS phase accounting and differential verdicts."""

import json
import os

import numpy as np
import pytest

from kernels.vadd import build_vadd
from mica import analyze_lds_banks, analyze_lds_instruction, compile
from mica.emu import TraceConfig
from tools import run_emu_diff as diff


@pytest.mark.parametrize("target,banks,v2_ways", [("gfx942", 32, 8), ("gfx950", 64, 4)])
@pytest.mark.parametrize("name", diff.KERNELS)
def test_dynamic_addresses_match_layout_model(name, target, banks, v2_ways):
    case = diff.run_case(name, target, 7, trace=True)
    assert case["passed"] and case["hardware"]["status"] == "NOT_RUN"
    report = case["report"]
    trace = report["trace"]
    assert not trace["truncated"]
    events = trace["events"]
    assert events[-1]["next_pc"] is None
    assert all(a["next_pc"] == b["pc"] for a, b in zip(events, events[1:]))
    if name in ("decode_gemv", "decode_gemv_bf16", "decode_gemv_bf16x2"):
        assert any(e["next_pc"] < e["pc"] for e in events[:-1])
        assert all("lds" not in e for e in events if e["instruction"].startswith("ds_bpermute"))
    lds = report["lds"]
    assert lds["banks"] == banks
    assert sum(s["issues"] for s in lds["by_pc"].values()) == lds["issues"]
    assert lds["excess_cycles"] == sum((int(w) - 1) * n for w, n in lds["ways"].items())
    assert sum(lds["ways"].values()) == lds["phases"]
    assert lds["phases"] - lds["ways"].get("1", 0) == lds["conflicted_phases"]
    expected = {"vadd": 0, "decode_gemv": 1, "decode_gemv_bf16": 1, "decode_gemv_bf16x2": 1, "gemm_v2": v2_ways, "gemm_v2_fp16": v2_ways,
                "gemm_v2_fp8": v2_ways, "gemm_v3": 1}
    assert lds["max_way_conflict"] == expected[name]
    accesses = [e for e in events if "lds" in e]
    assert len(accesses) * report["waves"] == lds["issues"]
    for e in accesses:
        a = e["lds"]
        op = e["instruction"].split()[0]
        if op.startswith("ds_"):
            ref = analyze_lds_instruction(op, a["byte_offsets"], target=target,
                                          second_offsets=a.get("second_offsets"))
            assert ref.baseline_cycles == a["baseline_cycles"]
        else:
            ref = analyze_lds_banks(a["byte_offsets"], banks=banks, phase_lanes=banks,
                                    access_bytes=a["access_bytes"])
        assert ref.banks == a["effective_banks"]
        assert list(ref.phase_details) == a["phase_ways"]
        assert ref.max_way_conflict <= lds["by_pc"][str(e["pc"])]["max_way_conflict"]


def test_trace_lane_pointer_and_wait():
    kernel = compile(build_vadd())
    x = np.arange(513, dtype=np.float32)
    y = np.ones_like(x)
    out = np.zeros_like(x)
    trace = TraceConfig(group=(1, 0), wave=2, lane=9)
    events = kernel.emulate(grid=(3, 1, 1), args=(x, y, out, 513), trace=trace)["trace"]["events"]
    assert all((e["group"], e["wave"], e["lane"]) == ([1, 0], 2, 9) for e in events)
    index = 256 + 2*64 + 9
    reads = [e for e in events if e["instruction"].startswith("buffer_load")]
    assert reads[0]["global"] == {"buffer": 0, "byte_offset": index*4, "suppressed": False}
    assert [e["vm_pending"] for e in reads] == [1, 2]
    reg, change = next(iter(reads[0]["changes"].items()))
    assert change == ["pending", int(x[index].view(np.uint32))]
    wait = next(e for e in events if e["instruction"].startswith("s_waitcnt vmcnt"))
    assert wait["changes"][reg] == ["ready", change[1]]
    tail = kernel.emulate(grid=(3, 1, 1), args=(x, y, out, 513),
                          trace=TraceConfig(group=(2, 0), lane=1))
    assert all(e["global"]["suppressed"] for e in tail["trace"]["events"] if "global" in e)


def test_trace_limit_preserves_all_statistics():
    original = diff.run_case("gemm_v3", "gfx942", 42)
    traced = diff.run_case("gemm_v3", "gfx942", 42, trace=TraceConfig(limit=5))
    trace = traced["report"].pop("trace")
    assert trace["truncated"] and len(trace["events"]) == 5
    assert traced == original


@pytest.mark.parametrize("config", [TraceConfig(wave=4), TraceConfig(lane=64),
                                    TraceConfig(group=(0, 1)), TraceConfig(limit=0)])
def test_invalid_selection(config):
    with pytest.raises(ValueError, match="trace"):
        diff.run_case("vadd", "gfx942", 7, trace=config)


def test_hardware_mismatch_and_guard_fail(monkeypatch, tmp_path):
    def incorrect(case, image, symbol, target):
        out = case.output()
        out[:-diff.GUARD] = case.expected.ravel()
        out[4] = np.nan
        out[-1] = 0
        return out, {"name": "test double"}

    monkeypatch.setattr(diff, "hardware", incorrect)
    path = tmp_path / "diff.json"
    args = ["--kernel", "vadd", "--hardware", "-o", str(path)]
    assert diff.main(args) == 1
    result = json.loads(path.read_text())["results"][0]
    assert result["cpu_vs_numpy"]["passed"]
    assert result["hardware"]["status"] == "FAIL"
    for key in ("gpu_vs_cpu", "gpu_vs_numpy"):
        verdict = result["hardware"][key]
        assert not verdict["guard_ok"] and verdict["mismatches"] == 1
        assert verdict["first"]["index"] == [4]

    def unavailable(*args):
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(diff, "hardware", unavailable)
    assert diff.main(args) == 1
    assert "device unavailable" in path.read_text()


@pytest.mark.skipif(not os.getenv("MICA_GPU"), reason="requires ROCm and MICA_GPU")
@pytest.mark.parametrize("name", diff.KERNELS)
def test_native_differential(name):
    result = diff.run_case(name, os.environ["MICA_GPU"], 7, gpu=True)
    assert result["passed"] and result["hardware"]["status"] == "PASS", result["hardware"]


def test_v3_plain_vs_xor():
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db

    case = diff.make_case("gemm_v3", "gfx942", 7)
    for swizzle, conflicts in ((False, 2560), (True, 0)):
        out = case.output()
        kernel = compile(build_gemm_v3_swizzle_db(swizzle=swizzle))
        report = kernel.emulate(grid=case.grid, args=(*case.inputs, out, *case.scalars))
        assert diff.compare(out, case.expected)["passed"]
        assert report["lds"]["phases"] == 3584
        assert report["lds"]["conflicted_phases"] == conflicts


def test_pmc_samples_require_one_dispatch(tmp_path):
    from tools.mi300x import counters

    log = tmp_path / "pmc.csv"
    header = "Kernel_Name,Counter_Name,Counter_Value\n"
    sample = "plain,conflicts,32\nxor,conflicts,0\n"
    log.write_text(header + sample)
    assert counters(tmp_path, ["plain", "xor"], "conflicts") == {"plain": 32, "xor": 0}
    for invalid in ("", sample * 2, sample.replace("32", "nan")):
        log.write_text(header + invalid)
        with pytest.raises((ValueError, RuntimeError)):
            counters(tmp_path, ["plain", "xor"], "conflicts")


def test_batched_grid_replay_matches_serial_trace():
    kernel = compile(build_vadd())
    n = 513 * 256 - 3
    x = np.arange(n, dtype="f")
    y = np.ones_like(x)
    out = np.zeros_like(x)
    launch = dict(grid=(513, 1, 1), args=(x, y, out, n))
    serial = kernel.emulate(**launch, trace=TraceConfig(limit=1))
    serial.pop("trace")
    out.fill(0)
    replay = kernel.emulate(**launch, check_async=True, async_schedules=1, async_seed=7)
    np.testing.assert_array_equal(out, x + y)
    assert replay == serial
