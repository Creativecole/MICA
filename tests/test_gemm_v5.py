"""Tests for Milestone 4: GEMM v5 presets, fused epilogues, BF16 output, Split-K, XCD swizzle, Autotuner 2.0, and hipBLASLt harness."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from inference_bench import bench_mi300x
from inference_bench.torch_op import GemmV5Dispatcher
from kernels import (
    GEMM_V5_PRESETS,
    GemmV5Config,
    build_gemm_v5_splitk_reduce,
    build_gemm_v5_streamk,
    build_gemm_v5_streamk_fixup,
    build_gemm_v5_tiled,
    gemm_v5_grid,
    gemm_v5_reduce_grid,
    gemm_v5_streamk_plan,
)
from mica import analyze_binary, audit_code_object, compile, optimize_binary, roundtrip_co, verify_equivalence
from mica.autotune import autotune_kernel, build_gemm_dispatch_table
from mica.emu import bf16_bits, emulate_co


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _apply_epilogue(x: np.ndarray, bias: np.ndarray | None, epilogue: str) -> np.ndarray:
    if bias is not None:
        x = x + bias[None, :]
    if epilogue == "bias_relu":
        return np.maximum(x, 0.0)
    if epilogue == "bias_silu":
        return _silu(x)
    if epilogue == "bias_gelu":
        return _gelu_tanh(x)
    return x


def _decode_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("preset_name", list(GEMM_V5_PRESETS.keys()))
def test_gemm_v5_presets_roundtrip_audit_lds_opt_and_emu(preset_name: str):
    cfg = GEMM_V5_PRESETS[preset_name]
    kdef = build_gemm_v5_tiled(cfg)
    co = compile(kdef, verify_waits=True).emit_co()
    assert roundtrip_co(co, target=cfg.target).rebuilt == co
    errors = [
        f
        for r in audit_code_object(co, target_hint=cfg.target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert not errors, f"{preset_name}: {errors}"

    m0 = analyze_binary(co)["metrics"]
    lds = m0["lds_conflicts"]
    assert lds["total_ds_ops"] > 0
    assert lds["unanalyzed_ds_ops"] == 0
    assert lds["conflicted_ops"] == 0
    assert lds["max_way_conflict"] == 1
    # Non-pingpong double-buffered loop uses 1 post-write barrier per stage (3 static total);
    # 8-wave ping-pong adds prologue/drain stagger barriers plus 3 phase barriers per stage (10).
    expected_barriers = 10 if cfg.pingpong else 3
    assert m0["barriers"] == expected_barriers, (
        f"{preset_name}: expected {expected_barriers} barriers, got {m0['barriers']}"
    )
    if cfg.pingpong:
        assert m0["pressure"]["estimated_waves_per_simd"] == 2

    opt = optimize_binary(co)
    assert verify_equivalence(co, opt.rebuilt)["verified"] is True

    # Verify both original and optimized binaries bit-exact on check_async=True.
    rng = np.random.default_rng(7)
    m, n, k = cfg.tile_m, cfg.tile_n, cfg.tile_k * 2
    a_i = rng.integers(-3, 4, size=(m, k), dtype=np.int32).astype(np.float32)
    b_i = rng.integers(-3, 4, size=(n, k), dtype=np.int32).astype(np.float32)
    a_bf = bf16_bits(a_i.ravel())
    b_bf = bf16_bits(b_i.ravel())
    c_orig = np.zeros(m * n, dtype=np.float32)
    c_opt = np.zeros(m * n, dtype=np.float32)
    grid = gemm_v5_grid(m, n, k, cfg)
    emulate_co(co, symbol=kdef.name, grid=grid, args=(a_bf.copy(), b_bf.copy(), c_orig, m, n, 2, k * 2), check_async=True)
    emulate_co(opt.rebuilt, symbol=kdef.name, grid=grid, args=(a_bf.copy(), b_bf.copy(), c_opt, m, n, 2, k * 2), check_async=True)
    ref = (a_i @ b_i.T).ravel()
    assert np.array_equal(c_orig, ref)
    assert np.array_equal(c_orig.view(np.uint8), c_opt.view(np.uint8))


@pytest.mark.parametrize("epilogue", ["none", "bias", "bias_relu", "bias_silu", "bias_gelu"])
@pytest.mark.parametrize("out_dtype", ["fp32", "bf16"])
def test_gemm_v5_fused_epilogue_and_out_dtype(epilogue: str, out_dtype: str):
    cfg = replace(GEMM_V5_PRESETS["skinny_32x128"], epilogue=epilogue, out_dtype=out_dtype)
    kdef = build_gemm_v5_tiled(cfg)
    co = compile(kdef, verify_waits=True).emit_co()
    assert roundtrip_co(co, target=cfg.target).rebuilt == co
    opt = optimize_binary(co)
    assert verify_equivalence(co, opt.rebuilt)["verified"] is True

    rng = np.random.default_rng(19)
    m, n, k = cfg.tile_m, cfg.tile_n, cfg.tile_k
    a_f = (rng.integers(-2, 3, size=(m, k)).astype(np.float32)) * 0.5
    b_f = (rng.integers(-2, 3, size=(n, k)).astype(np.float32)) * 0.5
    bias = (rng.uniform(-0.5, 0.5, size=n)).astype(np.float32)
    a_bf = bf16_bits(a_f.ravel())
    b_bf = bf16_bits(b_f.ravel())

    raw_out = np.zeros(m * n, dtype=np.uint16 if out_dtype == "bf16" else np.float32)
    grid = gemm_v5_grid(m, n, k, cfg)
    if epilogue == "none":
        args = (a_bf, b_bf, raw_out, m, n, 1, k * 2)
    else:
        args = (a_bf, b_bf, raw_out, bias, m, n, 1, k * 2)
    emulate_co(co, symbol=kdef.name, grid=grid, args=args, check_async=True)

    ref = _apply_epilogue(a_f @ b_f.T, None if epilogue == "none" else bias, epilogue).astype(np.float32)
    if out_dtype == "bf16":
        got = _decode_bf16(raw_out.reshape(m, n))
        ref_bf = _decode_bf16(bf16_bits(ref.ravel()).reshape(m, n))
        tol = 0.0 if epilogue in ("none", "bias", "bias_relu") else 2e-2
        assert np.allclose(got, ref_bf, atol=tol, rtol=tol), (
            f"{epilogue}/{out_dtype} max_err={np.max(np.abs(got - ref_bf))}"
        )
    else:
        got = raw_out.reshape(m, n)
        tol = 1e-5 if epilogue in ("none", "bias", "bias_relu") else 2e-3
        assert np.allclose(got, ref, atol=tol, rtol=tol), (
            f"{epilogue}/{out_dtype} max_err={np.max(np.abs(got - ref))}"
        )


@pytest.mark.parametrize("split_k", [2, 4])
@pytest.mark.parametrize("out_dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("preset", ["skinny_32x128", "cdna4_32x128_k64", "cdna4_64x128_k64"])
def test_gemm_v5_splitk_and_fused_reduce(split_k: int, out_dtype: str, preset: str):
    cfg = replace(GEMM_V5_PRESETS[preset], split_k=split_k)
    main_def = build_gemm_v5_tiled(cfg)
    red_def = build_gemm_v5_splitk_reduce(epilogue="bias_gelu", out_dtype=out_dtype, target=cfg.target)
    main_co = compile(main_def, verify_waits=True).emit_co()
    red_co = compile(red_def, verify_waits=True).emit_co()
    assert roundtrip_co(main_co, target=cfg.target).rebuilt == main_co
    assert roundtrip_co(red_co, target=cfg.target).rebuilt == red_co
    assert verify_equivalence(main_co, optimize_binary(main_co).rebuilt)["verified"] is True
    assert verify_equivalence(red_co, optimize_binary(red_co).rebuilt)["verified"] is True

    rng = np.random.default_rng(23)
    m, n, k = cfg.tile_m, cfg.tile_n, cfg.tile_k * split_k
    a_f = rng.integers(-2, 3, size=(m, k)).astype(np.float32) * 0.5
    b_f = rng.integers(-2, 3, size=(n, k)).astype(np.float32) * 0.5
    bias = rng.uniform(-0.5, 0.5, size=n).astype(np.float32)
    partials = np.zeros(split_k * m * n, dtype=np.float32)
    out = np.zeros(m * n, dtype=np.uint16 if out_dtype == "bf16" else np.float32)

    emulate_co(
        main_co,
        symbol=main_def.name,
        grid=gemm_v5_grid(m, n, k, cfg),
        args=(bf16_bits(a_f.ravel()), bf16_bits(b_f.ravel()), partials, m, n, k // (cfg.tile_k * split_k), k * 2),
        check_async=True,
    )
    emulate_co(
        red_co,
        symbol=red_def.name,
        grid=gemm_v5_reduce_grid(m, n, split_k=split_k),
        args=(partials, bias, out, m, n, split_k),
        check_async=True,
    )
    ref = _apply_epilogue(a_f @ b_f.T, bias, "bias_gelu").astype(np.float32)
    got = _decode_bf16(out.reshape(m, n)) if out_dtype == "bf16" else out.reshape(m, n)
    tol = 2e-2 if out_dtype == "bf16" else 2e-3
    assert np.allclose(got, ref, atol=tol, rtol=tol), f"split_k={split_k} max_err={np.max(np.abs(got - ref))}"


@pytest.mark.parametrize("n", [32, 256, 258])
@pytest.mark.parametrize("split_k", [1, 2, 4])
def test_splitk_reduction_reads_each_plane_once(n, split_k):
    kernel = build_gemm_v5_splitk_reduce()
    partials = np.arange(split_k * n, dtype=np.float32).reshape(split_k, n)
    out = np.zeros(n, np.float32)
    report = emulate_co(
        compile(kernel).emit_co(), symbol=kernel.name,
        grid=gemm_v5_reduce_grid(1, n, split_k=split_k),
        args=(partials, out, 1, n, split_k), check_async=True,
    )
    np.testing.assert_array_equal(out, partials.sum(axis=0))
    assert report["suppressed"] == 0


def test_gemm_v5_xcd_swizzle_matches_unswizzled():
    base_cfg = GEMM_V5_PRESETS["skinny_32x128"]
    swz_cfg = replace(base_cfg, xcd_swizzle=(2, 2))
    m, n, k = 64, 256, 64
    rng = np.random.default_rng(31)
    a_f = rng.integers(-2, 3, size=(m, k)).astype(np.float32)
    b_f = rng.integers(-2, 3, size=(n, k)).astype(np.float32)
    a_bf, b_bf = bf16_bits(a_f.ravel()), bf16_bits(b_f.ravel())
    c0 = np.zeros(m * n, dtype=np.float32)
    c1 = np.zeros(m * n, dtype=np.float32)
    k0, k1 = build_gemm_v5_tiled(base_cfg), build_gemm_v5_tiled(swz_cfg)
    emulate_co(compile(k0, verify_waits=True).emit_co(), symbol=k0.name, grid=gemm_v5_grid(m, n, k, base_cfg), args=(a_bf.copy(), b_bf.copy(), c0, m, n, 1, k * 2), check_async=True)
    emulate_co(compile(k1, verify_waits=True).emit_co(), symbol=k1.name, grid=gemm_v5_grid(m, n, k, swz_cfg), args=(a_bf.copy(), b_bf.copy(), c1, m, n, 1, k * 2), check_async=True)
    assert np.array_equal(c0, c1)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("double_buffer", [True, False])
def test_gemm_v5_loads_cover_both_tiles(target, double_buffer):
    grids = [(1, 4), (2, 2), (4, 1), (1, 8), (2, 4), (4, 2), (8, 1)]
    for m, n, k, (wm, wn) in product((32, 64, 128, 256), (64, 128, 256), (32, 64), grids):
        options = dict(tile_m=m, tile_n=n, tile_k=k, waves_m=wm, waves_n=wn,
                       double_buffer=double_buffer, target=target)
        chunk_elements = 64 * wm * wn * 8
        if m * k % chunk_elements or n * k % chunk_elements:
            with pytest.raises(ValueError):
                GemmV5Config(**options)
            continue
        if m % (wm * 16) or n % (wn * 16):
            continue
        if (m + n) * k * 2 * (1 + double_buffer) > (65536 if target == "gfx942" else 163840):
            continue
        if 4 * m * n > 128 * wm * wn * 16**2:
            continue
        cfg = GemmV5Config(**options)
        assert cfg.rows_per_chunk * k == chunk_elements
        for rows in (m, n):
            chunks, tail = divmod(rows, cfg.rows_per_chunk)
            assert chunks > 0 and tail == 0


def test_gemm_v5_config_validation():
    with pytest.raises(ValueError, match="full 16-byte loads"):
        GemmV5Config(tile_m=32, tile_n=128, tile_k=32)
    with pytest.raises(ValueError, match="waves_m"):
        GemmV5Config(waves_m=-2, waves_n=-2)
    with pytest.raises(ValueError, match="xcd_swizzle"):
        gemm_v5_grid(128, 128, 64, GemmV5Config(xcd_swizzle=(2, 1)))
    with pytest.raises(ValueError, match="LDS footprint"):
        GemmV5Config(tile_m=128, tile_n=256, tile_k=64, waves_m=2, waves_n=4, double_buffer=True, target="gfx942")
    with pytest.raises(ValueError, match="pingpong"):
        GemmV5Config(tile_m=128, tile_n=128, tile_k=64, waves_m=2, waves_n=2, pingpong=True)


def test_autotuner_v2_lds_aware_pareto_and_dispatch_table():
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db

    rep = autotune_kernel(
        lambda cfg, target: build_gemm_v3_swizzle_db(target=target, swizzle=cfg["swizzle"]),
        [{"swizzle": False}, {"swizzle": True}],
        target="gfx942",
        optimize=True,
    )
    assert rep.hardware == "NOT_RUN"
    plain_c, swz_c = rep.candidates
    assert plain_c.lds_max_way_conflict == 16
    assert swz_c.lds_max_way_conflict == 1
    assert rep.pareto_indices == (1,), rep

    shapes = [(32, 4096, 4096), (64, 4096, 4096), (256, 4096, 4096), (1024, 4096, 4096), (4096, 4096, 4096)]
    dtab = build_gemm_dispatch_table(shapes, target="gfx942", optimize=True)
    assert dtab["hardware"] == "NOT_RUN"
    assert len(dtab["shapes"]) == len(shapes)
    for info in dtab["shapes"].values():
        assert info["lds_max_way_conflict"] == 1
        assert info["equivalence_verified"] is True

    disp = GemmV5Dispatcher(target="gfx942")
    assert disp.select(8, 4096, 4096).regime == "decode_memory_bound"
    assert "32x128" in disp.select(32, 4096, 4096).kernel.name
    assert "128x256" in disp.select(2048, 4096, 4096).kernel.name


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_bench_dry_run_reports_small_dispatch_shapes(target, capsys):
    assert bench_mi300x.main(["--dry-run", "--target", target]) == 0
    report = capsys.readouterr().out
    assert "hardware=NOT_RUN" in report and "Est. reduce cycles" in report
    assert "32x4096x4096" in report and "64x4096x256" in report
    assert "decode_gemv_stream_bf16" in report


def test_hipblaslt_harness_structure():
    cpp = Path("inference_bench/hipblaslt.cpp").read_text(encoding="utf-8")
    for symbol in (
        "hipblasLtMatmulAlgoGetHeuristic",
        "hipblasLtMatmul",
        "HIPBLASLT_EPILOGUE_BIAS",
        "HIPBLASLT_EPILOGUE_RELU_BIAS",
        "HIPBLASLT_EPILOGUE_GELU_BIAS",
        "lt_create",
        "lt_destroy",
        "lt_project",
    ):
        assert symbol in cpp, symbol


@pytest.mark.parametrize("num_ctas", [2, 3, 5, 7])
@pytest.mark.parametrize("epilogue,out_dtype", [("none", "fp32"), ("bias_gelu", "bf16")])
def test_gemm_v5_streamk_deterministic_and_fused_fixup(num_ctas: int, epilogue: str, out_dtype: str):
    cfg = GEMM_V5_PRESETS["skinny_32x128"]
    sk_def = build_gemm_v5_streamk(cfg)
    fx_def = build_gemm_v5_streamk_fixup(
        cfg.tile_m, cfg.tile_n, epilogue="none", out_dtype="fp32", target=cfg.target
    )
    sk_co = compile(sk_def, verify_waits=True).emit_co()
    fx_co = compile(fx_def, verify_waits=True).emit_co()
    assert roundtrip_co(sk_co, target=cfg.target).rebuilt == sk_co
    assert roundtrip_co(fx_co, target=cfg.target).rebuilt == fx_co
    sk_opt = optimize_binary(sk_co)
    fx_opt = optimize_binary(fx_co)
    assert verify_equivalence(sk_co, sk_opt.rebuilt)["verified"] is True
    assert verify_equivalence(fx_co, fx_opt.rebuilt)["verified"] is True

    rng = np.random.default_rng(42 + num_ctas)
    m, n, k = 64, 256, 128  # 4 tiles x 2 k_tiles = 8 work units
    a_i = rng.integers(-3, 4, size=(m, k), dtype=np.int32).astype(np.float32)
    b_i = rng.integers(-3, 4, size=(n, k), dtype=np.int32).astype(np.float32)
    ref = (a_i @ b_i.T).ravel()
    plan = gemm_v5_streamk_plan(m, n, k, cfg, num_ctas)
    c = np.zeros(m * n, dtype=np.float32)
    partials = np.zeros(max(1, plan["num_partials"]) * cfg.tile_m * cfg.tile_n, dtype=np.float32)
    emulate_co(
        sk_opt.rebuilt,
        symbol=sk_def.name,
        grid=(num_ctas, 1, 1),
        args=(
            bf16_bits(a_i.ravel()), bf16_bits(b_i.ravel()), c, partials,
            plan["cta_offsets"], plan["work_desc"],
            m, n, num_ctas, k * 2, plan["num_partials"], plan["num_segs"],
        ),
        check_async=True,
    )
    if plan["num_split_tiles"] > 0:
        emulate_co(
            fx_opt.rebuilt,
            symbol=fx_def.name,
            grid=(plan["num_split_tiles"], 1, 1),
            args=(partials, c, plan["fixup_desc"], m, n, plan["num_partials"], plan["num_split_tiles"]),
            check_async=True,
        )
    assert np.array_equal(c, ref), f"num_ctas={num_ctas} max_err={np.max(np.abs(c - ref))}"

    # Verify fused bias_gelu + bf16 fixup path independently on split tiles.
    if epilogue == "bias_gelu" and out_dtype == "bf16" and plan["num_split_tiles"] > 0:
        fused_def = build_gemm_v5_streamk_fixup(
            cfg.tile_m, cfg.tile_n, epilogue=epilogue, out_dtype=out_dtype, target=cfg.target
        )
        fused_co = compile(fused_def, verify_waits=True).emit_co()
        assert roundtrip_co(fused_co, target=cfg.target).rebuilt == fused_co
        assert verify_equivalence(fused_co, optimize_binary(fused_co).rebuilt)["verified"] is True
        bias = rng.uniform(-0.5, 0.5, size=n).astype(np.float32)
        out_bf = np.zeros(m * n, dtype=np.uint16)
        emulate_co(
            fused_co,
            symbol=fused_def.name,
            grid=(plan["num_split_tiles"], 1, 1),
            args=(partials, bias, out_bf, plan["fixup_desc"], m, n, plan["num_partials"], plan["num_split_tiles"]),
            check_async=True,
        )
        full_ref = _apply_epilogue((a_i @ b_i.T), bias, epilogue).astype(np.float32)
        got_bf = _decode_bf16(out_bf.reshape(m, n))
        # Check every split tile matches the fused reference.
        for s_idx in range(plan["num_split_tiles"]):
            packed = int(plan["fixup_desc"][s_idx * 4])
            ty, tx = packed >> 16, packed & 0xFFFF
            r0, r1 = ty * cfg.tile_m, (ty + 1) * cfg.tile_m
            c0, c1 = tx * cfg.tile_n, (tx + 1) * cfg.tile_n
            assert np.allclose(got_bf[r0:r1, c0:c1], full_ref[r0:r1, c0:c1], atol=3e-2, rtol=3e-2)


def test_gemm_v5_config_and_reduce_edge_cases():
    # split_k > 1 must reject epilogue/bf16 on stage 1 rather than silently dropping them.
    with pytest.raises(ValueError, match="split_k"):
        GemmV5Config(split_k=2, epilogue="bias_relu")
    with pytest.raises(ValueError, match="split_k"):
        GemmV5Config(split_k=2, out_dtype="bf16")
    with pytest.raises(ValueError, match="wgsize"):
        build_gemm_v5_splitk_reduce(wgsize=33)
    with pytest.raises(ValueError, match="power of 2"):
        build_gemm_v5_streamk_fixup(32, 96)

    # Non-power-of-two N bias modulo must be exact across multiple workgroups + NaN-safe BF16 RNE.
    red_def = build_gemm_v5_splitk_reduce(epilogue="bias", out_dtype="bf16", wgsize=64)
    red_co = compile(red_def, verify_waits=True).emit_co()
    m, n, split_k = 45, 6, 2  # 270 elems -> 5 workgroups, non-pow2 n < wgsize
    partials = np.zeros((split_k, m, n), dtype=np.float32)
    partials[0] = 1.0
    partials[1] = 2.0
    partials[0, 0, 0] = np.float32("nan")
    bias = np.arange(1, n + 1, dtype=np.float32)
    out_bf = np.zeros(m * n, dtype=np.uint16)
    emulate_co(
        red_co,
        symbol=red_def.name,
        grid=gemm_v5_reduce_grid(m, n, split_k=split_k, wgsize=64),
        args=(partials, bias, out_bf, m, n, split_k),
        check_async=True,
    )
    decoded = _decode_bf16(out_bf.reshape(m, n))
    assert np.isnan(decoded[0, 0]), f"BF16 RNE dropped NaN: 0x{out_bf[0]:04x}"
    expected = np.broadcast_to(3.0 + bias, (m, n))
    np.testing.assert_allclose(decoded.ravel()[1:], expected.ravel()[1:], atol=1e-2, rtol=1e-2)

    # Stream-K fixup with dummy zero-slot descriptor must exit cleanly without hanging.
    fx_def = build_gemm_v5_streamk_fixup(32, 128, wgsize=64)
    fx_co = compile(fx_def, verify_waits=True).emit_co()
    partials_d = np.zeros(32 * 128, dtype=np.float32)
    out_d = np.full(32 * 128, 5.0, dtype=np.float32)
    dummy_fd = np.zeros(4, dtype=np.uint32)
    emulate_co(fx_co, symbol=fx_def.name, grid=(1, 1, 1), args=(partials_d, out_d, dummy_fd, 32, 128, 1, 1))
    np.testing.assert_array_equal(out_d, np.full(32 * 128, 5.0, dtype=np.float32))

    # Dispatch table normalizes target case and records reduce_kernel when split_k > 1.
    dtab = build_gemm_dispatch_table([(128, 128, 128)], target="GFX942", optimize=False, epilogue="bias_relu", out_dtype="bf16")
    assert dtab["target"] == "gfx942"
    entry = dtab["shapes"]["128x128x128"]
    if entry["split_k"] > 1:
        assert entry["reduce_kernel"] == "gemm_v5_splitk_reduce_bias_relu_bf16"


@pytest.mark.parametrize("preset_name", ["pingpong_128x256", "cdna4_128x256_k64"])
@pytest.mark.parametrize("k_tiles", [1, 2, 3, 4])
def test_gemm_v5_pingpong_randomized_async_all_k_parities(preset_name: str, k_tiles: int):
    cfg = GEMM_V5_PRESETS[preset_name]
    kdef = build_gemm_v5_tiled(cfg)
    co = compile(kdef, verify_waits=True).emit_co()
    rng = np.random.default_rng(100 + k_tiles)
    m, n, k = cfg.tile_m, cfg.tile_n, cfg.tile_k * k_tiles
    a_i = rng.integers(-2, 3, size=(m, k), dtype=np.int32).astype(np.float32)
    b_i = rng.integers(-2, 3, size=(n, k), dtype=np.int32).astype(np.float32)
    out = np.zeros(m * n, dtype=np.float32)
    emulate_co(
        co,
        symbol=kdef.name,
        grid=gemm_v5_grid(m, n, k, cfg),
        args=(bf16_bits(a_i.ravel()), bf16_bits(b_i.ravel()), out, m, n, k_tiles, k * 2),
        check_async=True,
        async_schedules=4,
        async_seed=31 + k_tiles,
    )
    np.testing.assert_array_equal(out, (a_i @ b_i.T).ravel())


def test_gemm_v5_bf16_epilogue_batches_bpermute_and_hoists_activation_consts():
    cfg = replace(GEMM_V5_PRESETS["balanced_128x128"], epilogue="bias_gelu", out_dtype="bf16")
    ck = compile(build_gemm_v5_tiled(cfg), verify_waits=True)
    # 64 epilogue elements (m_sub=4, t=4, n_sub=4): batched per row => 16 s_and_saveexec_b64 (not 64)
    # and GELU constant 0.044715 (0x3d372713) hoisted once before the epilogue loop.
    saveexec_count = ck.asm.count("s_and_saveexec_b64")
    assert saveexec_count == cfg.m_sub * 4, f"expected {cfg.m_sub * 4} row EXEC masks, got {saveexec_count}"
    assert ck.asm.count("0x3d372713") + ck.asm.count("1027024659") <= 1


def test_dispatch_score_does_not_charge_lds_conflicts_twice(monkeypatch):
    import mica.autotune as tuner

    shape = [(32, 4096, 256)]
    baseline = build_gemm_dispatch_table(shape, optimize=False)
    assert baseline["shapes"]

    analyze = tuner.BinaryProfile.analyze

    def high_conflict(profile):
        report = analyze(profile)
        report["metrics"]["lds_conflicts"]["max_way_conflict"] = 32
        return report

    monkeypatch.setattr(tuner.BinaryProfile, "analyze", high_conflict)
    tuner.clear_gemm_profile_cache()
    try:
        changed = build_gemm_dispatch_table(shape, optimize=False)
    finally:
        tuner.clear_gemm_profile_cache()
    key = "32x4096x256"
    assert changed["shapes"][key]["lds_max_way_conflict"] == 32
    assert changed["shapes"][key]["score"] == baseline["shapes"][key]["score"]


def test_cdna4_dispatch_uses_small_tiles_before_padding(monkeypatch):
    from inference_bench import torch_op

    compiled = []

    def record(definition, **kwargs):
        compiled.append(definition.name)
        return compile(definition, **kwargs)

    monkeypatch.setattr(torch_op, "compile", record)
    dispatcher = GemmV5Dispatcher(target="gfx950")
    assert not compiled
    for m, rows, cols in [(17, 32, 128), (32, 32, 128), (33, 64, 128), (64, 64, 128), (65, 128, 256)]:
        decision = dispatcher.select(m, 127, 65)
        assert decision.padded_shape == (rows, cols, 128)
        assert decision.grid == (1, 1, 1)
        assert f"{rows}x{cols}" in decision.kernel.name
    assert len(set(compiled)) == len(compiled) == 3


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_dispatch_cost_includes_k_and_reduction(target):
    shapes = [(m, 4096, k) for m in (32, 64) for k in (64, 256, 4096, 8192)]
    table = build_gemm_dispatch_table(shapes, target=target)
    assert table["hardware"] == "NOT_RUN"
    assert len(table["shapes"]) == len(shapes)
    for m, n, k in shapes:
        entry = table["shapes"][f"{m}x{n}x{k}"]
        sk = entry["split_k"]
        assert GEMM_V5_PRESETS[entry["preset"]].target == target
        assert entry["sim_waves_per_simd"] == (math.prod(entry["waves"]) + 3) // 4
        assert entry["k_tiles_per_split"] * entry["tile"][2] * sk == k
        total = entry["estimated_main_cycles"] + entry["estimated_reduce_cycles"]
        assert entry["estimated_total_cycles"] == total
        assert entry["score"] == round(2 * m * n * k / total, 4)
        if sk > 1:
            assert entry["estimated_reduce_cycles"] > 0
            assert entry["workspace_bytes"] == m * n * sk * 4
            assert tuple(entry["reduce_grid"]) == gemm_v5_reduce_grid(m, n, split_k=sk)
        else:
            assert entry["estimated_reduce_cycles"] == entry["workspace_bytes"] == 0
            assert "reduce_kernel" not in entry and "reduce_grid" not in entry
    rows = table["shapes"]
    assert rows["64x4096x256"]["split_k"] < rows["64x4096x4096"]["split_k"]
    assert rows["32x4096x8192"]["estimated_total_cycles"] > rows["32x4096x4096"]["estimated_total_cycles"]
