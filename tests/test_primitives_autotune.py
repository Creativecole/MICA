"""Tests for XCD tile swizzling, double-buffered LDS pipelines, and kernel autotuning."""

from __future__ import annotations

import numpy as np
import pytest

from mica import (
    Args,
    DoubleBufferPipeline,
    KernelDef,
    O,
    autotune_kernel,
    compile,
    gemm_config_space,
    roundtrip_co,
    xcd_swizzle_2d,
    xcd_swizzle_coords,
)


@pytest.mark.parametrize(
    "gx,gy,xcds,group_m",
    [
        (16, 16, 8, 4),
        (13, 11, 8, 4),
        (5, 7, 8, 3),
        (4, 3, 8, 8),
        (1, 5, 8, 2),
        (7, 1, 4, 4),
        (3, 2, 1, 2),
    ],
)
def test_xcd_swizzle_coords_is_bijective(gx: int, gy: int, xcds: int, group_m: int) -> None:
    seen = {
        xcd_swizzle_coords(wx, wy, gx, gy, xcds=xcds, group_m=group_m)
        for wy in range(gy)
        for wx in range(gx)
    }
    expected = {(wx, wy) for wy in range(gy) for wx in range(gx)}
    assert seen == expected


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("gx,gy,xcds,group_m", [(8, 8, 8, 4), (5, 7, 4, 3), (13, 5, 8, 2)])
def test_xcd_swizzle_2d_matches_reference_on_emulator(
    target: str, gx: int, gy: int, xcds: int, group_m: int
) -> None:
    def body(b):
        (out,) = b.load_args()
        r_out = b.make_buffer_rsrc("r_out", out, gx * gy * 8)
        sw_x, sw_y = xcd_swizzle_2d(b, b.wgid_x, b.wgid_y, gx=gx, gy=gy, xcds=xcds, group_m=group_m)
        with b.lanes(b.tid_x.eq(0), skip_if_empty=True):
            pid = (b.wgid_y * gx) + b.wgid_x
            off = b.V.u32(pid) << 3
            pair = b.v("pair", dwords=2)
            b.emit(O.v_mov_b32(pair.slice(0, 1), sw_x))
            b.emit(O.v_mov_b32(pair.slice(1, 1), sw_y))
            b.emit(O.buffer_store(pair, off, r_out, dwords=2))
            b.wait_queue("vmcnt", 0)
        b.endpgm()

    kdef = KernelDef(
        "swizzle_check",
        Args(out="ptr"),
        body,
        wgsize=64,
        target=target,
        workgroup_ids=(True, True, False),
    )
    kernel = compile(kdef)
    image = kernel.emit_co()
    assert roundtrip_co(image).rebuilt == image
    out = np.full((gy, gx, 2), 0xDEAD_BEEF, dtype=np.uint32)
    kernel.emulate(grid=(gx, gy, 1), args=(out,), check_async=True)
    for wy in range(gy):
        for wx in range(gx):
            want = xcd_swizzle_coords(wx, wy, gx, gy, xcds=xcds, group_m=group_m)
            got = (int(out[wy, wx, 0]), int(out[wy, wx, 1]))
            assert got == want, f"{target} ({wx},{wy}) in ({gx},{gy}): got={got} want={want}"


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_double_buffer_pipeline_emulates_cleanly(target: str) -> None:
    stages = 4
    n = 64

    def body(b):
        x, out = b.load_args()
        rx = b.make_buffer_rsrc("rx", x, stages * n * 4)
        rout = b.make_buffer_rsrc("rout", out, n * 4)
        pipe = DoubleBufferPipeline(b, "tile", n * 4)
        acc = b.V.f32(0.0)
        laddr = b.tid_x << 2

        def prefetch(step: int, region) -> None:
            b.set_m0(region.offset)
            voff = laddr + (step * n * 4) if step else laddr
            b.emit(O.buffer_load_lds(voff, rx, region))
            b.wait_lds(region)
            b.barrier()

        def compute(step: int, region) -> None:
            del step
            nonlocal acc
            val = b.V.f32()
            b.emit(O.ds_read(val, laddr, region, bytes_width=4, offset=region.offset))
            b.wait(val)
            acc += val
            b.barrier()

        pipe.unrolled(stages, prefetch=prefetch, compute=compute)
        b.emit(O.buffer_store(acc, laddr, rout))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    rng = np.random.default_rng(3)
    x = rng.integers(-8, 9, (stages, n)).astype(np.float32) / 2
    out = np.zeros(n, dtype=np.float32)
    kernel = compile(KernelDef("db_sum", Args(x="ptr", out="ptr"), body, wgsize=64, target=target))
    kernel.emulate(grid=(1, 1, 1), args=(x, out), check_async=True)
    np.testing.assert_array_equal(out, x.sum(axis=0))


def test_autotune_kernel_pareto_and_rejected_configs() -> None:
    from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db

    def build_fn(cfg, target):
        if cfg["kernel"] == "bad":
            raise ValueError("unsupported tile shape")
        if cfg["kernel"] == "gemm_v2":
            return build_gemm_v2_lds_mfma(target=target)
        return build_gemm_v3_swizzle_db(target=target, swizzle=cfg.get("swizzle", True))

    configs = [
        {"kernel": "bad"},
        *gemm_config_space("gfx942"),
    ]
    report = autotune_kernel(build_fn, configs, target="gfx942", optimize=False)
    assert report.hardware == "NOT_RUN"
    assert report.candidates[0].status == "rejected"
    assert "unsupported tile shape" in (report.candidates[0].error or "")
    assert len(report.pareto_indices) >= 1
    assert all(report.candidates[i].status == "ok" for i in report.pareto_indices)
    opt_cand = report.candidates[-1]
    assert opt_cand.optimized is True and opt_cand.equivalence_verified is True
    for c in report.candidates:
        if c.status == "ok":
            assert c.sim_total_cycles > 0
            assert c.sim_ipc > 0.0
            assert c.sim_stall_cycles >= 0


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "opts",
    [
        {"xcd_swizzle": (2, 2)},
        {"priority": True},
        {"ds_read2": True},
        {"xcd_swizzle": (2, 2), "priority": True, "ds_read2": True},
    ],
)
def test_gemm_v3_ablations_match_reference(target: str, opts: dict) -> None:
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
    from mica.emu import bf16_bits, emulate_co

    m, n, k = 256, 256, 128
    rng = np.random.default_rng(11)
    a, b = [rng.integers(-4, 5, (rows, k)).astype(np.float32) / 4 for rows in (m, n)]
    out = np.zeros((m, n), dtype=np.float32)
    compiled = compile(build_gemm_v3_swizzle_db(target=target, **opts))
    image = compiled.emit_co()
    assert roundtrip_co(image).rebuilt == image
    emulate_co(
        image,
        symbol=compiled.name,
        grid=gemm_v3_grid(m, n, k),
        args=(bf16_bits(a), bf16_bits(b), out, m, n, k // 128, 2 * k),
        check_async=True,
    )
    np.testing.assert_array_equal(out, a @ b.T)
