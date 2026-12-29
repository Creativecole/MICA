"""Tests for the uncalibrated multi-wavefront scoreboard performance simulator."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
from mica import compile as mica_compile, simulate_perf
from mica.binary import benchmark_binary
from mica.roundtrip import optimize_binary
from tests._llvm import mc_command, require_llvm_tools


def _build_co(tmp_path: Path, name: str, body: str, target: str = "gfx942", lds: int = 0) -> bytes:
    mc, lld = require_llvm_tools()
    asm = f""".text
.amdgcn_target "amdgcn-amd-amdhsa--{target}"
.globl {name}
.p2align 8
.type {name},@function
{name}:
{body}
.Lfunc_end0:
.size {name}, .Lfunc_end0-{name}

.rodata
.p2align 6
.amdhsa_kernel {name}
    .amdhsa_group_segment_fixed_size {lds}
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 16
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_accum_offset 32
    .amdhsa_next_free_vgpr 40
    .amdhsa_next_free_sgpr 24
    .amdhsa_ieee_mode 1
    .amdhsa_dx10_clamp 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.kernels:
  - .args:
      - .offset: 0
        .size: 8
        .value_kind: global_buffer
      - .offset: 8
        .size: 8
        .value_kind: global_buffer
    .group_segment_fixed_size: {lds}
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .max_flat_workgroup_size: 64
    .name: {name}
    .private_segment_fixed_size: 0
    .sgpr_count: 24
    .symbol: {name}.kd
    .vgpr_count: 40
    .wavefront_size: 64
...
.end_amdgpu_metadata
"""
    obj = tmp_path / f"{name}.o"
    co = tmp_path / f"{name}.co"
    subprocess.run(
        [*mc_command(mc, target), "-filetype=obj", "-o", str(obj)],
        input=asm,
        text=True,
        check=True,
    )
    subprocess.run([lld, "-shared", "-o", str(co), str(obj)], check=True)
    return co.read_bytes()


def test_perf_sim_reports_uncalibrated_and_tracks_nop_and_waves(tmp_path: Path) -> None:
    with_nop = _build_co(
        tmp_path,
        "perf_with_nop",
        """
    s_load_dwordx2 s[4:5], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    global_load_dword v1, v0, s[4:5] offset:0
    s_waitcnt vmcnt(0)
    s_nop 4
    v_add_u32 v2, v1, 1
    s_endpgm
""",
    )
    no_nop = _build_co(
        tmp_path,
        "perf_no_nop",
        """
    s_load_dwordx2 s[4:5], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    global_load_dword v1, v0, s[4:5] offset:0
    s_waitcnt vmcnt(0)
    v_add_u32 v2, v1, 1
    s_endpgm
""",
    )
    r_nop = simulate_perf(with_nop, waves=1)
    r_clean = simulate_perf(no_nop, waves=1)
    r_4w = simulate_perf(no_nop, waves=4)

    assert r_nop["calibrated_on_silicon"] is False
    assert r_clean["calibrated_on_silicon"] is False
    assert r_nop["stalls"]["nop_stall_cycles"] > r_clean["stalls"]["nop_stall_cycles"]
    assert r_nop["total_cycles"] > r_clean["total_cycles"]
    assert r_nop["stalls"]["vmem_wait_cycles"] > 0
    assert r_4w["waves_per_simd"] == 4
    assert r_4w["occupancy_limiter"] == "override"
    assert r_4w["total_cycles"] < r_clean["total_cycles"] * 4


def test_perf_sim_distinguishes_hoisted_loads_and_lds_bank_conflicts(tmp_path: Path) -> None:
    unhoisted = _build_co(
        tmp_path,
        "perf_unhoisted",
        """
    s_load_dwordx2 s[4:5], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    v_add_u32 v2, v0, 1
    v_add_u32 v3, v2, 2
    v_add_u32 v4, v3, 3
    v_add_u32 v5, v4, 4
    global_load_dword v1, v0, s[4:5] offset:0
    s_waitcnt vmcnt(0)
    v_add_u32 v6, v1, v5
    s_endpgm
""",
    )
    hoisted = _build_co(
        tmp_path,
        "perf_hoisted",
        """
    s_load_dwordx2 s[4:5], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    global_load_dword v1, v0, s[4:5] offset:0
    v_add_u32 v2, v0, 1
    v_add_u32 v3, v2, 2
    v_add_u32 v4, v3, 3
    v_add_u32 v5, v4, 4
    s_waitcnt vmcnt(0)
    v_add_u32 v6, v1, v5
    s_endpgm
""",
    )
    r_unh = simulate_perf(unhoisted, waves=1)
    r_hoist = simulate_perf(hoisted, waves=1)
    assert r_hoist["stalls"]["vmem_wait_cycles"] < r_unh["stalls"]["vmem_wait_cycles"]
    assert r_hoist["total_cycles"] < r_unh["total_cycles"]

    swizzled = _build_co(
        tmp_path,
        "perf_swizzled",
        """
    v_and_b32 v21, 15, v0
    v_lshrrev_b32 v0, 4, v0
    v_and_b32 v22, 3, v0
    v_lshlrev_b32 v0, 7, v21
    v_xor_b32 v1, v21, v22
    v_lshlrev_b32 v1, 3, v1
    v_add_u32 v23, v0, v1
    ds_read_b64 v[4:5], v23 offset:49152
    s_waitcnt lgkmcnt(0)
    s_endpgm
""",
        lds=65536,
    )
    unswizzled = _build_co(
        tmp_path,
        "perf_unswizzled",
        """
    v_and_b32 v21, 15, v0
    v_lshrrev_b32 v0, 4, v0
    v_and_b32 v22, 3, v0
    v_lshlrev_b32 v0, 7, v21
    v_lshlrev_b32 v1, 3, v22
    v_add_u32 v23, v0, v1
    ds_read_b64 v[4:5], v23 offset:49152
    s_waitcnt lgkmcnt(0)
    s_endpgm
""",
        lds=65536,
    )
    r_swz = simulate_perf(swizzled, waves=1)
    r_pln = simulate_perf(unswizzled, waves=1)
    assert r_swz["lds_conflicted_ops"] == 0
    assert r_swz["stalls"]["lds_bank_conflict_cycles"] == 0
    assert r_pln["lds_conflicted_ops"] > 0
    assert r_pln["stalls"]["lds_bank_conflict_cycles"] > 0
    assert r_pln["total_cycles"] > r_swz["total_cycles"]
    for report in (r_pln, r_swz):
        assert sum(report["stalls"].values()) == report["stall_cycles"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_perf_sim_and_benchmark_binary_on_native_gemm(target: str) -> None:
    for builder in (build_gemm_v2_lds_mfma, build_gemm_v3_swizzle_db):
        k = builder(target=target)
        res = mica_compile(k)
        rep = simulate_perf(res.emit_co(), loop_iters=4)
        assert rep["target"] == target
        assert rep["calibrated_on_silicon"] is False
        assert rep["total_cycles"] > 0
        assert rep["issued_instructions"] > 0
        assert rep["ipc_per_simd"] > 0

    k = build_gemm_v2_lds_mfma(target=target)
    orig = mica_compile(k).emit_co()
    opt = optimize_binary(orig)
    bench = benchmark_binary(orig, opt.rebuilt)
    ps = bench["perf_sim"]
    assert ps["calibrated_on_silicon"] is False
    assert ps["before_cycles"] > 0
    assert ps["after_cycles"] > 0
    assert ps["delta_cycles"] == ps["after_cycles"] - ps["before_cycles"]


def test_perf_sim_on_cached_pa_bf16() -> None:
    cache = Path(os.environ.get("MICA_AITER_CACHE", "target/aiter"))
    if not cache.is_dir():
        pytest.skip("AITER cache not present")
    candidates = sorted(cache.rglob("pa_p16_d128_bf16*.co"))
    if not candidates:
        candidates = sorted(cache.rglob("*pa_*bf16*.co"))
    if not candidates:
        pytest.skip("no cached pa_bf16 .co binary found")
    data = candidates[0].read_bytes()
    rep = simulate_perf(data, loop_iters=2)
    assert rep["calibrated_on_silicon"] is False
    assert rep["total_cycles"] > 0
    assert rep["issued_instructions"] > 0

@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("waves", [1, 4, 8])
def test_each_issue_tick_counts_once(tmp_path, target, waves):
    body = "v_mov_b32 v1, 1\nv_add_u32 v2, v1, v1\ns_endpgm"
    report = simulate_perf(_build_co(tmp_path, "ticks", body, target), waves=waves)
    assert report["issued_instructions"] == 3 * waves
    assert 3 <= report["busy_cycles"] <= report["issued_instructions"]
    assert report["busy_cycles"] + report["stall_cycles"] == report["total_cycles"]
    assert sum(report["stalls"].values()) == report["stall_cycles"]
    assert 0 < report["ipc_per_simd"] <= waves


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("load, queue", [
    ("global_load_dword v2, v0, s[4:5]", "vmcnt"),
    ("s_load_dwordx2 s[4:5], s[0:1], 0x0", "lgkmcnt"),
])
def test_wait_fields_survive_export_counter_and_raw_encoding(tmp_path, target, load, queue):
    from mica import analyze_binary

    reports = []
    for wait in (f"{queue}(0)", "vmcnt(0) expcnt(0) lgkmcnt(0)", "0x0"):
        image = _build_co(tmp_path, "waits", f"{load}\ns_waitcnt {wait}\ns_endpgm", target)
        report = simulate_perf(image, waves=1)
        assert report["stalls"]["vmem_wait_cycles" if queue == "vmcnt" else "lgkm_wait_cycles"] > 0
        assert analyze_binary(image)["metrics"][f"{queue}_waits"] == 1
        reports.append(report["total_cycles"])
    assert reports[0] == reports[1] == reports[2] > 3


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_perf_timeline_and_benchmark_timeline_json(tmp_path: Path, target: str) -> None:
    import json
    from mica import simulate_perf_timeline
    from mica.binary import main as binary_main

    k = build_gemm_v2_lds_mfma(target=target)
    orig = mica_compile(k).emit_co()
    opt = optimize_binary(orig)

    tl = simulate_perf_timeline(orig, loop_iters=2, waves=2, max_events=8000)
    assert tl["truncated"] is False
    assert tl["summary"]["target"] == target
    assert tl["summary"]["waves_per_simd"] == 2
    assert len(tl["issues"]) == tl["summary"]["issued_instructions"]
    assert all(a["cycle"] <= b["cycle"] for a, b in zip(tl["issues"], tl["issues"][1:]))

    # Stall bubble segments must exactly conserve total stall cycles and per-reason breakdown.
    by_reason: dict[str, int] = {}
    for st in tl["stalls"]:
        by_reason[st["reason"]] = by_reason.get(st["reason"], 0) + st["duration"]
    assert sum(by_reason.values()) == tl["summary"]["stall_cycles"]
    for reason, field in (
        ("vmem_wait", "vmem_wait_cycles"),
        ("lgkm_wait", "lgkm_wait_cycles"),
        ("valu_raw", "valu_raw_cycles"),
        ("mfma_stall", "mfma_stall_cycles"),
        ("lds_bank_conflict", "lds_bank_conflict_cycles"),
        ("barrier_wait", "barrier_wait_cycles"),
        ("nop_stall", "nop_stall_cycles"),
        ("pipe_contention", "pipe_contention_cycles"),
    ):
        assert by_reason.get(reason, 0) == tl["summary"]["stalls"][field]

    capped = simulate_perf_timeline(orig, loop_iters=2, waves=2, max_events=10)
    assert capped["truncated"] is True
    assert len(capped["issues"]) == 10

    bench = benchmark_binary(
        orig, opt.rebuilt, include_timeline=True, timeline_loop_iters=2, timeline_max_events=10
    )
    for side, image in (("before", orig), ("after", opt.rebuilt)):
        timeline = bench["perf_timeline"][side]
        assert timeline["truncated"] and len(timeline["issues"]) == 10
        assert timeline["summary"] == bench["perf_sim"][side] == simulate_perf(image, loop_iters=2)

    orig_p, opt_p, out_json = tmp_path / "orig.co", tmp_path / "opt.co", tmp_path / "bench_tl.json"
    orig_p.write_bytes(orig)
    opt_p.write_bytes(opt.rebuilt)
    assert binary_main(["benchmark", str(orig_p), str(opt_p), "--timeline-json", str(out_json), "--json"]) == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    for side, image in (("before", orig), ("after", opt.rebuilt)):
        summary = saved["perf_timeline"][side]["summary"]
        assert summary["target"] == target
        assert summary == saved["perf_sim"][side] == simulate_perf(image)
        assert summary["total_cycles"] == saved["perf_sim"][f"{side}_cycles"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_lds_severity_reaches_scoreboard(target):
    from mica import Args, KernelDef, analyze_binary
    from mica.roundtrip import simulate_perf_timeline

    cycles = []
    for shift, expected in [(2, 0), (3, 2), (7, 62)]:
        def body(b):
            region = b.alloc_lds("tile", 8192)
            b.ds_write(b.tid_x << shift, b.tid_x, region, bytes_width=4)
            b.wait_queue("lgkmcnt", 0)
            b.endpgm()

        kernel = mica_compile(KernelDef("lds_cost", Args(), body, wgsize=64, target=target))
        image = kernel.emit_co()
        trace = simulate_perf_timeline(image, waves=1)
        assert trace["summary"] == simulate_perf(image, waves=1)
        assert analyze_binary(image)["metrics"]["lds_conflicts"]["excess_cycles"] == expected
        assert kernel.emulate(grid=(1, 1, 1), args=())["lds"]["excess_cycles"] == expected
        assert sum(row["lds_conflict_cycles"] for row in trace["issues"]) == expected
        cycles.append(trace["summary"]["total_cycles"])
    assert cycles[0] < cycles[1] < cycles[2]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_execution_limit_cannot_masquerade_as_complete(target):
    from kernels.decode_gemv import build_decode_gemv
    from mica import BinaryProfile, simulate_perf_timeline

    image = mica_compile(build_decode_gemv(target=target)).emit_co()
    profile = BinaryProfile(image)
    result = profile.simulate(loop_iters=8192, waves=1)
    assert result["completed"] is False and result["stop_reason"] == "step_limit"
    assert result["steps_per_wave"] == [200_000]
    timeline = profile.timeline(loop_iters=8192, waves=1, max_events=4)
    assert timeline["truncated"] and timeline["summary"] == result
    with pytest.raises(ValueError, match="incomplete.*step_limit"):
        benchmark_binary(image, image, include_timeline=True, timeline_loop_iters=8192, timeline_max_events=1)
    for run in (simulate_perf, simulate_perf_timeline):
        with pytest.raises(ValueError, match="loop_iters"):
            run(image, loop_iters=0)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_profile_is_reusable_without_leaking_wave_state(target):
    from mica import BinaryProfile, analyze_binary

    image = mica_compile(build_gemm_v2_lds_mfma(target=target)).emit_co()
    profile = BinaryProfile(image)
    profile.analyze()["metrics"]["pressure"].clear()
    assert profile.analyze() == analyze_binary(image)
    for loops, waves in [(1, 2), (8, None), (2, 1), (1, 2)]:
        opts = dict(loop_iters=loops, waves=waves)
        report = profile.simulate(**opts)
        assert report["completed"] and report["stop_reason"] == "completed"
        assert sum(report["steps_per_wave"]) == report["issued_instructions"]
        assert report == simulate_perf(image, **opts) == profile.timeline(max_events=1, **opts)["summary"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_wave_readiness_keeps_shared_pipe_and_remaining_lds_delay(target):
    from mica import simulate_perf_timeline
    from tests.test_binary_rewrite import _splice_text, _template

    # Four waves contend for one LDS pipe. A wave can spend part of its
    # bank-conflict delay waiting while other waves issue instructions.
    body = """v_lshlrev_b32 v1, 7, v0
        ds_read_b32 v2, v1
        s_waitcnt lgkmcnt(0)
        s_barrier
        v_add_u32 v3, v2, v1
        s_nop 1
        v_add_u32 v4, v3, v0
        s_endpgm"""
    image = _splice_text(_template(target), body, target)
    trace = simulate_perf_timeline(image, waves=4)
    report = trace["summary"]
    assert report == simulate_perf(image, waves=4)
    assert report["completed"] and report["steps_per_wave"] == [8] * 4
    assert report["total_cycles"] == 316
    assert report["stalls"]["lds_bank_conflict_cycles"] == 260
    assert report["stalls"]["lgkm_wait_cycles"] == 2
    assert report["stalls"]["pipe_contention_cycles"] == 23
    assert sum(stall["duration"] for stall in trace["stalls"]) == report["stall_cycles"]
