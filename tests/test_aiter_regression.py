"""Offline and cache/online-gated AITER compatibility and regression tests."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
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
    "hsa/gfx942/mhc_seam/mhc_seam_v3_b2.co",
    "hsa/gfx942/mhc_seam/mhc_seam_v3_b2_stnt.co",
    "hsa/gfx942/mhc_seam/mhc_seam_v4s.co",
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
    assert not [f for r in audit_code_object(fixed, target_hint=path.split("/")[1]) for f in r["findings"] if f["severity"] == "Error"]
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


@pytest.mark.parametrize("path, inserted, count", [
    ("fmha_v3_bwd/bwd_hd64_dq_convert_bf16_rtz.co", "s_waitcnt lgkmcnt(0)", 8),
    ("fmha_v3_bwd/bwd_hd64_dq_convert_fp16.co", "s_waitcnt lgkmcnt(0)", 8),
    ("fmoe/silu/fmoe_fp16_pertokenInt8_g1u0_vs_silu_1tg_32x128.co", "s_nop 0", 14),
    ("fmoe/silu/fmoe_fp16_pertokenInt8_g1u0_vs_silu_1tg_ps_32x128.co", "s_nop 0", 14),
])
def test_aiter_repacking_preserves_original_rejection_and_branch_targets(path, inserted, count):
    from mica import audit_code_object, optimize_binary, repair_waits, roundtrip_co, verify_equivalence

    cache, online = _require_aiter_source()
    image = run_aiter_kernels._load_image("hsa/gfx942/" + path, cache_dir=cache, download=online)
    with pytest.raises(ValueError, match="baseline wait diagnostic"):
        optimize_binary(image)
    with pytest.raises(ValueError):
        repair_waits(image)
    fixed = repair_waits(image, allow_repack=True)
    assert fixed != image and repair_waits(fixed) == fixed
    before, after = map(roundtrip_co, (image, fixed))
    assert image[:before.offset] + after.text + image[before.offset + len(before.text):] == fixed
    assert len(before.text) == len(after.text)
    assert before.assembly.count("v_add_u32_e64") - after.assembly.count("v_add_u32_e64") == count
    assert after.assembly.count(inserted) - before.assembly.count(inserted) == count
    assert [s for s in before.assembly.splitlines() if ".L" in s] == [
        s for s in after.assembly.splitlines() if ".L" in s
    ]
    assert not [f for r in audit_code_object(fixed) for f in r["findings"] if f["severity"] == "Error"]
    optimized = optimize_binary(fixed).rebuilt
    assert verify_equivalence(fixed, optimized)["verified"]
    symbol = audit_code_object(image)[0]["kernel"]
    cases = _dq_case if path.startswith("fmha") else _moe_case
    with pytest.raises(ValueError, match="pending LDS write at barrier"):
        cases(image, symbol)
    np.testing.assert_array_equal(cases(fixed, symbol), cases(optimized, symbol))


def _dq_case(image, symbol):
    from mica.emu import emulate_co

    # Each wave converts sixteen rows. Both packed conversions round toward zero.
    src = np.random.default_rng(7).uniform(-8, 8, (64, 64)).astype("f")
    saved = src.copy()
    if "bf16" in symbol:
        expected = (src.view(np.uint32) >> 16).astype(np.uint16)
    else:
        half = src.astype(np.float16)
        rounded = np.where(np.abs(half.astype("f")) > np.abs(src),
                           np.nextafter(half, np.float16(0)), half)
        expected = rounded.view(np.uint16)
    out = np.full(src.size + 32, 65535, dtype=np.uint16)
    args = (src, out, 16384, 16384, 256, 8192, 8192, 128, 64, 64, 0, 0)
    emulate_co(image, symbol=symbol, grid=(1, 1, 1), args=args,
               check_async=True, async_seed=17, async_schedules=2)
    np.testing.assert_array_equal(out[:-32], expected.ravel())
    np.testing.assert_array_equal(src, saved)
    assert np.all(out[-32:] == 65535)
    return out


def _moe_case(image, symbol):
    from mica.emu import emulate_co

    # Single expert with per-token routing weights and unit int8 operands.
    # The final prefetched tile reads beyond the logical input rows.
    m, k, h = 32, 512, 128
    x = np.ones((m + 8, k), dtype=np.int8)
    x[m:] = 17
    gate_up = np.ones((2, h, k), dtype=np.int8)
    down = np.ones((k, h), dtype=np.int8)
    out = np.zeros(m * k + 64, dtype=np.float16)
    out[-64:] = 99
    route = np.arange(1, m + 1, dtype="f") / 8

    def scale(n):
        return np.full(n, 1 / 8, dtype="f")

    args = (out, x, gate_up, np.array([m, m], dtype="i"), down,
            scale(m), scale(h), scale(k), scale(h), np.arange(m, dtype="i"),
            route, np.array([0], dtype="i"), k, h, m, 1, k, k, h, 2 * k,
            2 * h * k, h * k, 4 * h, 4 * k, 4 * h, 1, 1, 1)
    saved = [a.copy() for a in args[1:12]]
    emulate_co(image, symbol=symbol, grid=(1, 1, 1), args=args,
               check_async=True, async_seed=17, async_schedules=2)
    # SiLU(k / 64) projected through h unit weights, both down scales 1/8.
    gate = k / 64
    reference = route * (gate / (1 + np.exp(-gate))) * (h / 64)
    np.testing.assert_allclose(out[:-64], np.repeat(reference, k), rtol=1e-3)
    for original, after in zip(saved, args[1:12], strict=True):
        np.testing.assert_array_equal(original, after)
    assert np.all(out[-64:] == 99)
    return out


@pytest.mark.parametrize("seed", [7, 11])
def test_mhc_v4s_fixed_and_rescheduled_match_reference(seed):
    from mica import optimize_binary, repair_waits
    from tools.aiter_seam import FILE, run

    cache, online = _require_aiter_source()
    image = run_aiter_kernels._load_image(FILE, cache_dir=cache, download=online)
    assert "read before s_waitcnt" in run(image, seed)["error"]
    for transform in (repair_waits, lambda data: optimize_binary(repair_waits(data)).rebuilt):
        result = run(image, seed, transform=transform, async_schedules=2)
        assert result["passed"] and result["guard_ok"]
        assert result["mismatched_halfwords"] == [0, 0, 0]


def test_repair_benchmark_does_not_reclassify_rejected_originals(tmp_path):
    from tools import bench_rewrite

    cache, online = _require_aiter_source()
    path = "hsa/gfx942/mhc_seam/mhc_seam_v3_b2.co"
    copy = tmp_path / path
    copy.parent.mkdir(parents=True)
    copy.write_bytes(run_aiter_kernels._load_image(path, cache_dir=cache, download=online))
    out = tmp_path / "repairs.json"
    args = ["--aiter-cache", str(tmp_path), "--filter", path, "--repeat", "1", "-o", str(out)]
    assert bench_rewrite.main([*args, "--analyze-barriers"]) == 1
    assert json.loads(out.read_text())["barrier_repairs"] == {}
    assert bench_rewrite.main([*args, "--analyze-repairs"]) == 1
    report = json.loads(out.read_text())
    assert (report["verified"], report["rejected"]) == (0, 1)
    assert report["repairs"] == {"fixed_offset": 1}
    row, = report["results"]
    assert row["status"] == "rejected"
    assert row["repair"]["rewrite_from_repaired"]["status"] == "verified"


@pytest.mark.parametrize("path", [
    "hsa/gfx942/bf16gemm/bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co",
    "hsa/gfx942/bf16gemm/bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk_clean.co",
    "hsa/gfx950/bf16gemm/bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co",
    "hsa/gfx950/bf16gemm/bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk_clean.co",
    "hsa/gfx942/fmha_v3_fwd/MI308/fwd_hd128_bf16_rtz.co",
    "hsa/gfx942/fmha_v3_fwd/MI308/fwd_hd128_bf16_rtz_group.co",
    "hsa/gfx942/fmoe_2stages/fmoe_stage1_bf16_pertokenFp8_doweight_g1u1_16x64_6tg_pf2.co",
    "hsa/gfx942/fmoe_2stages/fmoe_stage1_bf16_pertokenFp8_g1u1_16x64_6tg_pf2.co",
    "hsa/gfx942/fp8gemm_blockscale/fp8gemm_bf16_blockscale_BpreShuffle_32x128.co",
    "hsa/gfx942/fp8gemm_blockscale/fp8gemm_bf16_blockscale_BpreShuffle_48x128.co",
    "hsa/gfx942/i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_16x128.co",
    "hsa/gfx942/i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_32x128.co",
    "hsa/gfx942/mla/MLA_A16W16_1TG_4W_32mx1_16nx1_Coex0_Msk1_QH16_Q1.co",
    "hsa/gfx950/f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m32_s0_a4_t.co",
    "hsa/gfx950/f4f6gemm/f4f6gemm_bf16_per1x32Fp4Fp6_m32_s0_a5_nt.co",
    "hsa/gfx950/f4gemm/f4gemm_bf16_per1x32Fp4_BpreShuffle_32x128.co",
    "hsa/gfx950/f4gemm/f4gemm_bf16_per1x32Fp4_BpreShuffle_32x256.co",
    "hsa/gfx950/f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m32_s0_a4_nt.co",
    "hsa/gfx950/f6f4gemm/f6f4gemm_bf16_per1x32Fp6Fp4_m32_s0_a4_t.co",
    "hsa/gfx950/f6gemm/f6gemm_bf16_per1x32Fp6_dmabig.co",
    "hsa/gfx950/f6gemm/f6gemm_bf16_per1x32Fp6_dmabig_swz0.co",
    "hsa/gfx950/fmha_v4_fwd/fwd_hd128_bf16fp8_sparse_64x64.co",
    "hsa/gfx950/fmha_v4_fwd/fwd_hd128_bf16_sparse_64x64.co",
    "hsa/gfx950/fmoe/swiglu_oai/fmoe_bf16_pertokenMXfp4_g1u1_flat_vs_swiglu_oai_16x32.co",
    "hsa/gfx950/fmoe_2stages/fmoe_stage1_bf16_pertokenFp8_doweight_g1u1_16x64_6tg_pf2.co",
    "hsa/gfx950/fmoe_2stages/fmoe_stage1_bf16_pertokenFp8_g1u1_16x64_6tg_pf2.co",
    "hsa/gfx950/fp8gemm_blockscale/fp8gemm_bf16_blockscale_BpreShuffle_32x128.co",
    "hsa/gfx950/fp8gemm_blockscale/fp8gemm_bf16_blockscale_BpreShuffle_48x128.co",
    "hsa/gfx950/i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_16x128.co",
    "hsa/gfx950/i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_32x128.co",
])
def test_aiter_m0_repair_preserves_layout_and_memory_order(path):
    from mica import audit_code_object, optimize_binary, repair_waits, roundtrip_co, verify_equivalence

    cache, online = _require_aiter_source()
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    with pytest.raises(ValueError):
        optimize_binary(image)
    with pytest.raises(ValueError):
        repair_waits(image)
    fixed = repair_waits(image, allow_repack=True)
    assert fixed != image and repair_waits(fixed) == fixed
    before, after = map(roundtrip_co, (image, fixed))
    assert len(before.text) == len(after.text)
    assert image[:before.offset] + after.text + image[before.offset + len(before.text):] == fixed

    def boundaries(assembly):
        for line in assembly.splitlines():
            op = line.split("//", 1)[0].strip()
            if ".L" in op:
                yield line
            elif op.startswith(("buffer_", "global_", "flat_", "ds_", "s_load", "s_barrier")):
                yield op

    assert list(boundaries(before.assembly)) == list(boundaries(after.assembly))
    assert not [f for r in audit_code_object(fixed) for f in r["findings"] if f["severity"] == "Error"]
    assert verify_equivalence(fixed, optimize_binary(fixed).rebuilt)["verified"]


def _mla_inlined_wait_sites(asm):
    """Use a separate copy of the packed suffix at each call as the oracle."""
    from mica import _native

    lines = asm.splitlines()
    labels = {s.strip()[:-1]: i for i, s in enumerate(lines) if s.strip().endswith(":")}
    ret, = (i for i, s in enumerate(lines) if "s_setpc_b64 vcc" in s)
    origin = []
    for i, line in enumerate(lines):
        if i == ret:
            continue
        if i >= 2 and "s_getpc_b64 vcc" in lines[i - 2]:
            assert line.strip().startswith("s_branch ")
            start = labels[line.split()[1]]
            body = [j for j in range(start + 1, ret) if not lines[j].strip().endswith(":")]
            assert body and all("v_pk_mul_f32" in lines[j] for j in body)
            origin.extend(body)
        else:
            origin.append(i)
    expanded = "\n".join(lines[i] for i in origin)
    findings = json.loads(_native.verify_asm_waits_json(expanded, "gfx950"))
    assert all(d["kind"] == "WaitCount" for d in findings)
    return {origin[d["line"] - 1] + 1 for d in findings}


@pytest.mark.parametrize("suffix", ["", "_ps"])
def test_aiter_mla_shared_return_keeps_call_sites_and_memory_order(suffix):
    from mica import audit_asm, audit_code_object, optimize_binary, repair_waits, roundtrip_co, verify_equivalence

    cache, online = _require_aiter_source()
    path = f"hsa/gfx950/mla_v4/mla_a8w8_qh64_qseqlen1_gqaratio64_nm{suffix}.co"
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    asm = roundtrip_co(image).assembly
    assert asm.count("s_getpc_b64 vcc") == 70
    assert asm.count("s_setpc_b64 vcc") == 1
    findings = audit_asm(asm, target="gfx950")["findings"]
    waits = [d for d in findings if d["kind"] == "WaitCount"]
    assert {d["line"] for d in waits} == _mla_inlined_wait_sites(asm)
    assert any(d["instr_text"].startswith("v_pk_mul_f32") for d in waits)
    assert any(d["instr_text"] == "s_barrier" for d in waits)
    assert sum(d["kind"] == "Hazard" for d in findings) == 190
    with pytest.raises(ValueError, match="hazard"):
        optimize_binary(image)
    with pytest.raises(ValueError, match="repack"):
        repair_waits(image)
    fixed = repair_waits(image, allow_repack=True)
    assert repair_waits(fixed) == fixed
    optimized = optimize_binary(fixed)
    assert optimized.after_waits < optimized.before_waits
    assert verify_equivalence(fixed, optimized.rebuilt)["verified"]

    def boundaries(text):
        for line in text.splitlines():
            op = line.partition("//")[0].strip()
            if ".L" in op or op.startswith(("s_getpc", "s_add_i32 vcc_lo", "s_setpc", "s_endpgm")):
                yield line
            elif op.startswith(("ds_", "buffer_", "global_", "flat_", "s_load", "s_barrier")):
                yield op

    for candidate in (fixed, optimized.rebuilt):
        rt = roundtrip_co(candidate)
        assert len(candidate) == len(image)
        assert image[:rt.offset] + rt.text + image[rt.offset + len(rt.text):] == candidate
        assert list(boundaries(asm)) == list(boundaries(rt.assembly))
        assert not _mla_inlined_wait_sites(rt.assembly)
        assert not [d for k in audit_code_object(candidate) for d in k["findings"] if d["severity"] == "Error"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("m", [32, 48])
@pytest.mark.parametrize("k", [768, 1536])
def test_blockscale_fp8_repair_and_schedule_match_cpu(target, m, k):
    from mica import audit_code_object, optimize_binary, repair_waits
    from mica.emu import emulate_co

    cache, online = _require_aiter_source()
    n = 128
    path = f"hsa/{target}/fp8gemm_blockscale/fp8gemm_bf16_blockscale_BpreShuffle_{m}x{n}.co"
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    symbol = audit_code_object(image)[0]["kernel"]
    rng = np.random.default_rng(16)
    a = rng.choice([-1, 1], size=(m, k))
    b = rng.choice([-1, 1], size=(n, k))
    sa = rng.choice([0.5, 1, 2], size=(k // 128, m)).astype("f")
    sb = rng.choice([0.5, 1, 2], size=k // 128).astype("f")
    bias = rng.integers(-3, 3, n).astype("f")
    scaled_a = a * np.repeat(sa.T, 128, axis=1)
    scaled_b = b * np.repeat(sb, 128)
    # The single-split epilogue packs the high halves with v_perm_b32.
    expected = (scaled_a @ scaled_b.T + bias).astype("f").view("uint32") >> 16

    # E4M3 uses a different exponent bias on each target. Each wave
    # fetches a 16x64 tile of B as four rows of 16-byte lane loads.
    one = 0x40 if target == "gfx942" else 0x38
    a8 = np.where(a == 1, one, one | 128).astype("uint8")
    b8 = np.where(b == 1, one, one | 128).astype("uint8")
    packed = b8.reshape(n // 16, 16, k // 64, 4, 16).transpose(0, 2, 3, 1, 4).copy()

    def replay(code):
        out = np.full((m + 4, n), 0x7FC0, dtype="uint16")
        inputs = (a8, packed, sa, sb, bias)
        copies = tuple(x.copy() for x in inputs)
        emulate_co(code, symbol=symbol, grid=(1, 1, 1), check_async=True, async_schedules=2,
                   args=(out, *copies, m, n, k, k, k, 2 * n, 1, 1, 128, 128))
        for original, actual in zip(inputs, copies, strict=True):
            np.testing.assert_array_equal(original, actual)
        np.testing.assert_array_equal(out[m:], 0x7FC0)
        np.testing.assert_array_equal(out[:m], expected)

    with pytest.raises(ValueError, match="pending LDS write at barrier"):
        replay(image)
    fixed = repair_waits(image, allow_repack=True)
    replay(fixed)
    replay(optimize_binary(fixed).rebuilt)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("variant", ["", "_clean"])
@pytest.mark.parametrize("splits", [1, 2])
def test_bf16_splitk_repair_and_schedule_match_cpu(target, variant, splits):
    from mica import audit_code_object, optimize_binary, repair_waits
    from mica.emu import bf16_bits, emulate_co

    cache, online = _require_aiter_source()
    path = f"hsa/{target}/bf16gemm/bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk{variant}.co"
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    symbol = audit_code_object(image)[0]["kernel"]
    m, n, k = 32, 64, 768
    rng = np.random.default_rng(22)
    a = rng.choice([-1, 1], size=(m, k)).astype("f")
    b = rng.choice([-1, 1], size=(n, k)).astype("f")
    expected = a @ b.T
    # Four rows of 16 lanes fetch a 16x32 BF16 tile. Strides are in bytes.
    packed = bf16_bits(b).reshape(n // 16, 16, k // 32, 4, 8).transpose(0, 2, 3, 1, 4).copy()

    def replay(code):
        out = np.zeros((m + 1, n), dtype="f")
        out[m] = -999
        args = [out, np.zeros_like(out), bf16_bits(a), packed.copy(), 0x3F800000, 0,
                4 * n, 1, 4 * n, 1, 2 * k, 1, 2 * k, 1, m, n, k, splits, 0, np.zeros(n, "f"), 0]
        if variant:
            args.append(np.zeros(1, dtype="uint32"))
        # The clean kernel's second group spins until group zero publishes
        # the semaphore. Trace mode runs groups serially in grid order.
        ordered = variant == "_clean" and splits > 1
        emulate_co(code, symbol=symbol, grid=(1, 1, splits), trace=ordered,
                   check_async=not ordered, async_schedules=0 if ordered else 2, args=args)
        np.testing.assert_array_equal(out[m], -999)
        np.testing.assert_array_equal(out[:m], expected)
        np.testing.assert_array_equal(args[2], bf16_bits(a))
        np.testing.assert_array_equal(args[3], packed)

    with pytest.raises(ValueError, match="pending LDS write at barrier"):
        replay(image)
    fixed = repair_waits(image, allow_repack=True)
    replay(fixed)
    replay(optimize_binary(fixed).rebuilt)


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_aiter_split_reduce_preserves_dispatch_and_checks_both_bodies(dtype):
    from mica import optimize_binary, optimize_waits, roundtrip_co, verify_equivalence

    cache, online = _require_aiter_source()
    path = f"hsa/gfx950/reduce/pa_p16_d128_reduce_ps_{dtype}.co"
    image = run_aiter_kernels._load_image(path, cache_dir=cache, download=online)
    start = roundtrip_co(image).offset
    for rewrite in (optimize_binary, optimize_waits):
        result = rewrite(image)
        assert result.rebuilt[:start + 0x208] == image[:start + 0x208]
        assert result.after_instrs < result.before_instrs
        assert verify_equivalence(image, result.rebuilt)["kernels_checked"] == 2
