"""Offline and cache/online-gated AITER compatibility and regression tests."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from kernels.decode_gemv import build_decode_gemv
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
from kernels.vadd import build_vadd
from mica import compile, instruction_coverage
from tools import check_co_compat, run_aiter_kernels

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "tools" / "aiter_samples.json"
MANIFEST = json.loads(MANIFEST_PATH.read_text())


def _aiter_source() -> tuple[Path | None, bool]:
    cache = os.environ.get("MICA_AITER_CACHE")
    online = os.environ.get("MICA_AITER_ONLINE") == "1"
    if cache:
        return Path(cache), online
    return None, online


def _require_aiter_source() -> tuple[Path | None, bool]:
    cache_dir, online = _aiter_source()
    if cache_dir is not None and cache_dir.is_dir():
        return cache_dir, online
    if online:
        return None, True
    pytest.skip("set MICA_AITER_CACHE=<dir> or MICA_AITER_ONLINE=1 to run AITER tests")


def test_aiter_manifest_integrity():
    assert len(MANIFEST["files"]) == 80
    gfx942 = [p for p in MANIFEST["files"] if "/gfx942/" in p]
    gfx950 = [p for p in MANIFEST["files"] if "/gfx950/" in p]
    assert len(gfx942) == 28
    assert len(gfx950) == 52
    for digest in MANIFEST["files"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)


@pytest.mark.parametrize("builder", [
    build_vadd,
    build_decode_gemv,
    build_gemm_v2_lds_mfma,
    build_gemm_v3_swizzle_db,
])
def test_mica_kernels_instruction_coverage_is_complete(builder):
    image = compile(builder()).emit_co()
    cov = instruction_coverage(image)
    assert cov
    assert all(exact == total for exact, total in cov.values())


def test_check_co_compat_cli_on_local_code_objects(tmp_path):
    vadd_path = tmp_path / "vadd.co"
    vadd_path.write_bytes(compile(build_vadd()).emit_co())
    out_path = tmp_path / "compat.json"
    exit_code = check_co_compat.main([str(vadd_path), "-o", str(out_path)])
    assert exit_code == 0
    payload = json.loads(out_path.read_text())
    summary = payload["summary"]
    assert summary["files_total"] == 1
    assert summary["roundtrip_ok"] == 1
    assert summary["audit_decoded_ok"] == 1
    assert summary["coverage_pct"] == 100.0
    assert summary["top_missing"] == []


def test_aiter_80_sample_compat_and_coverage(tmp_path):
    cache_dir, online = _require_aiter_source()
    out_path = tmp_path / "aiter_compat.json"
    argv = ["--manifest", str(MANIFEST_PATH), "-o", str(out_path)]
    if cache_dir is not None:
        argv += ["--cache-dir", str(cache_dir)]
    if online:
        argv += ["--download"]
    check_co_compat.main(argv)
    payload = json.loads(out_path.read_text())
    summary = payload["summary"]
    assert summary["files_total"] == 80
    assert summary["roundtrip_ok"] == 80
    assert summary["audit_decoded_ok"] == 80
    assert summary["instructions_exact"] == summary["instructions_decoded"] == 152034
    assert summary["coverage_pct"] == 100.0
    assert summary["unique_mnemonics"] == 327
    assert summary["top_missing"] == []


def test_aiter_all_6_families_cpu_regression():
    cache_dir, online = _require_aiter_source()
    summary = run_aiter_kernels.run_suite("all", cache_dir=cache_dir, download=online)
    assert summary["passed"] is True
    assert summary["unique_files"] == 27
    assert summary["runs"] == 31
    assert len(summary["families"]) == 6
    assert "pa_gqa8" in summary["families"]


def test_mhc_seam_wait_experiment():
    from tools.aiter_seam import FILE, run

    cache, online = _require_aiter_source()
    image = run_aiter_kernels._load_image(FILE, cache_dir=cache, download=online)
    result = run(image, 7, drain=True)
    assert result["passed"] and result["original_sha256"] != result["co_sha256"]


@pytest.mark.parametrize("m", [1, 2])
def test_aiter_compact_waits(m):
    from tools.compact_aiter import measure

    cache, online = _require_aiter_source()
    row = measure(cache, m, 7, download=online)
    assert row["passed"]
    assert row["before"]["instructions"] - row["after"]["instructions"] == 1


@pytest.mark.parametrize("dtype", ["bf16fp8", "fp8"])
def test_sparse_fmha_binary_rewrite(dtype):
    from mica import audit_code_object, optimize_binary, roundtrip_co, verify_equivalence

    cache, online = _require_aiter_source()
    path = f"hsa/gfx942/fmha_v4_fwd/MI300/fwd_hd128_{dtype}_sparse_64x64.co"
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    rebuilt = optimize_binary(image).rebuilt
    assert rebuilt != image
    assert len(rebuilt) == len(image)
    assert verify_equivalence(image, rebuilt)["verified"]
    assert roundtrip_co(rebuilt).rebuilt == rebuilt
    errors = [
        finding
        for kernel in audit_code_object(rebuilt)
        for finding in kernel["findings"]
        if finding["severity"] == "Error"
    ]
    assert not errors, errors


@pytest.mark.parametrize("path", [
    "hsa/gfx950/fmoe/swiglu_oai/fmoe_bf16_pertokenMXfp4_g1u1_flat_novs_swiglu_oai_16x128.co",
    "hsa/gfx950/mla/mla_a8w8_qh16_qseqlen1_gqaratio16_msk0.co",
    "hsa/gfx950/mla/mla_a8w8_qh16_qseqlen1_gqaratio16_msk0_lse_ps.co",
    "hsa/gfx950/mla_opus/opus_mla_decode_a16w16_32mx1_16nx4.co",
])
def test_aiter_fixed_offset_wait_repair(path):
    from mica import audit_code_object, optimize_binary, repair_waits, roundtrip_co, verify_equivalence

    cache, online = _require_aiter_source()
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    with pytest.raises(ValueError, match="baseline wait diagnostic"):
        optimize_binary(image)
    fixed = repair_waits(image)
    assert fixed != image and repair_waits(fixed) == fixed
    before, after = map(roundtrip_co, (image, fixed))
    assert (before.offset, len(before.text)) == (after.offset, len(after.text))
    assert image[:before.offset] + after.text + image[before.offset + len(before.text):] == fixed
    for old, new in zip(before.assembly.splitlines(), after.assembly.splitlines(), strict=True):
        if old != new:
            assert old.strip().startswith(("s_waitcnt ", "s_nop 0 "))
            assert new.strip().startswith("s_waitcnt ")
            assert old.split("//")[-1] == new.split("//")[-1]
    assert not [f for r in audit_code_object(fixed, target_hint="gfx950") for f in r["findings"] if f["severity"] == "Error"]
    assert verify_equivalence(fixed, optimize_binary(fixed).rebuilt)["verified"]


def test_rewrite_reports_separate_images_and_launches():
    from tools.rewrite_report import summarize_runs

    rows = [
        dict(sha256=key, passed=True,
             stats={"before_instrs": 8, "after_instrs": 6, "issued_total_before": issued})
        for key, issued in (("one", 8), ("one", 16), ("two", 32))
    ]
    assert summarize_runs(rows) == {
        "unique_images": 2,
        "runs": 3,
        "passed": 3,
        "static": {"before_instrs": 16, "after_instrs": 12},
        "dynamic": {"issued_total_before": 56},
    }
    rows[0]["stats"]["after_instrs"] = 7
    with pytest.raises(ValueError, match="inconsistent"):
        summarize_runs(rows)


def test_rewrite_benchmark_limits_replay_to_the_requested_image(tmp_path):
    from mica import benchmark_binary, optimize_binary

    cache, online = _require_aiter_source()
    _, _, path, _ = run_aiter_kernels.TOPK_FILES[0]
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    # A single cached image is enough for both renormalization modes.
    copy = tmp_path / path
    copy.parent.mkdir(parents=True)
    copy.write_bytes(image)
    candidate = optimize_binary(image).rebuilt
    report = benchmark_binary(image, candidate, aiter_case="topksoftmax", aiter_cache=tmp_path)
    assert report["cpu_replay"]["file"] == path
    assert report["cpu_replay"]["runs"] == 2
    assert report["checks"]["reference"] == report["checks"]["cpu_differential"] == "PASS"
    assert report["checks"]["hardware"] == "NOT_RUN"
    with pytest.raises(ValueError, match="no pinned image"):
        benchmark_binary(image, candidate, aiter_case="pa_gqa8", aiter_cache=tmp_path)


def test_rewrite_benchmark_preserves_provenance_and_motion_counts(tmp_path):
    from tools import bench_rewrite

    cache, online = _require_aiter_source()
    path = "hsa/gfx942/pa/pa_bf16_pertokenFp8_gqa8_2tg_4w.co"
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    copy = tmp_path / path
    copy.parent.mkdir(parents=True)
    copy.write_bytes(image)
    out = tmp_path / "report.json"
    assert bench_rewrite.main(["--aiter-cache", str(tmp_path), "--filter", path,
                               "--repeat", "1", "-o", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["provenance"]["aiter_revision"] == MANIFEST["revision"]
    assert len(report["provenance"]["native_sha256"]) == 64
    assert str(tmp_path) not in json.dumps(report["provenance"])
    row, = report["results"]
    assert row["stats"]["cross_block_ops_moved"] >= row["net_cross_block_moves"] > 0
    assert row["checks"]["cpu_differential"] == "NOT_RUN"


def test_aiter_topk_per_row_strict_rewrite_and_equivalence():
    cache_dir, _ = _require_aiter_source()
    if cache_dir is None:
        pytest.skip("requires local MICA_AITER_CACHE")
    from mica import optimize_binary, verify_equivalence

    for rel, min_nops in [
        ("hsa/gfx942/topk_per_row_decode/asm_top_k_per_row_decode.co", 100),
        ("hsa/gfx942/topk_per_row_prefill/asm_top_k_per_row_prefill.co", 100),
    ]:
        raw = (cache_dir / rel).read_bytes()
        opt = optimize_binary(raw)
        assert opt.nops_removed >= min_nops
        eq = verify_equivalence(raw, opt.rebuilt)
        assert eq["verified"] is True


@pytest.mark.parametrize("path,metric", [
    ("hsa/gfx950/a16w8gemm/a16w8gemm_bf16_fp8_n4608_k8192_m2.co", "waits_eliminated"),
    ("hsa/gfx950/fmha_v3_bwd/bwd_hd128_dq_shuffle.co", "scheduled_ops_moved"),
    ("hsa/gfx942/topksoftmax/topksoftmax_4x128x4.co", "nops_removed"),
    ("hsa/gfx950/topksoftmax/topksoftmax_4x128x4.co", "nops_removed"),
])
def test_small_kernel_fast_paths_preserve_rewrite_opportunities(path, metric):
    from mica import optimize_binary, verify_equivalence

    cache, online = _require_aiter_source()
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    result = optimize_binary(image)
    assert getattr(result, metric) > 0
    assert result.rebuilt != image
    assert verify_equivalence(image, result.rebuilt)["verified"]


def test_nested_mla_uses_complete_scoreboard_runs():
    from mica import benchmark_binary, optimize_binary, simulate_perf

    cache, online = _require_aiter_source()
    path = "hsa/gfx950/mla_opus/opus_mla_decode_a16w16_16mx4_64nx1.co"
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    opt = optimize_binary(image)
    assert opt.scheduled_ops_moved > 0
    report = benchmark_binary(image, opt.rebuilt, timeline_loop_iters=2)
    before, after = (report["perf_sim"][side] for side in ("before", "after"))
    assert before["completed"] and after["completed"]
    assert min(before["steps_per_wave"]) > 6_000
    assert after["total_cycles"] < before["total_cycles"]
    assert simulate_perf(image, loop_iters=8)["stop_reason"] == "step_limit"
