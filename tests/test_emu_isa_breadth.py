"""End-to-end native `.co` roundtrip, audit, and Wave64 `check_async=True` tests for Milestone 5 ISA breadth."""

from __future__ import annotations

import numpy as np
import pytest

from mica import audit_code_object, compile, optimize_binary, roundtrip_co, verify_equivalence
from mica.dsl import Args, Builder, KernelDef
from mica.emu import emulate_co
from mica.ops import O


def _compile_check(kdef: KernelDef) -> bytes:
    co = compile(kdef, verify_waits=True).emit_co()
    assert roundtrip_co(co, target=kdef.target).rebuilt == co
    errors = [
        f
        for r in audit_code_object(co, target_hint=kdef.target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert not errors, f"{kdef.name}: {errors}"
    return co


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_subdword_mubuf_loads_and_stores(target: str):
    args = Args(src_b="ptr", src_s="ptr", dst_u="ptr", dst_b="ptr", dst_s="ptr", n="u32")

    def body(b: Builder) -> None:
        sb_p, ss_p, du_p, db_p, ds_p, n = b.load_args()
        b.wait(sb_p, ss_p, du_p, db_p, ds_p, n)
        rsb = b.make_buffer_rsrc("rsb", sb_p, n)
        rss = b.make_buffer_rsrc("rss", ss_p, n << 1)
        rdu = b.make_buffer_rsrc("rdu", du_p, n << 4)
        rdb = b.make_buffer_rsrc("rdb", db_p, n)
        rds = b.make_buffer_rsrc("rds", ds_p, n << 1)
        t = b.tid_x
        ub = b.V.u32()
        sb = b.V.u32()
        us = b.V.u32()
        ss = b.V.u32()
        b.emit("buffer_load_ubyte", dsts=[ub], srcs=[t, rsb, 0], mods=[{"Flag": "offen"}])
        b.emit("buffer_load_sbyte", dsts=[sb], srcs=[t, rsb, 0], mods=[{"Flag": "offen"}])
        b.emit("buffer_load_ushort", dsts=[us], srcs=[t << 1, rss, 0], mods=[{"Flag": "offen"}])
        b.emit("buffer_load_sshort", dsts=[ss], srcs=[t << 1, rss, 0], mods=[{"Flag": "offen"}])
        b.wait(ub, sb, us, ss)
        out_off = t << 4
        b.emit(O.buffer_store(ub, out_off, rdu))
        b.emit(O.buffer_store(sb, out_off, rdu, offset=4))
        b.emit(O.buffer_store(us, out_off, rdu, offset=8))
        b.emit(O.buffer_store(ss, out_off, rdu, offset=12))
        b.emit("buffer_store_byte", srcs=[ub, t, rdb, 0], mods=[{"Flag": "offen"}])
        b.emit("buffer_store_short", srcs=[us, t << 1, rds, 0], mods=[{"Flag": "offen"}])
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    co = _compile_check(KernelDef("subdword_mubuf", args, body, wgsize=64, target=target))
    src_b = np.array([(i * 7 - 50) & 0xFF for i in range(64)], dtype=np.uint8)
    src_s = np.array([(i * 1021 - 30000) & 0xFFFF for i in range(64)], dtype=np.uint16)
    dst_u = np.zeros(64 * 4, dtype=np.uint32)
    dst_b = np.zeros(64, dtype=np.uint8)
    dst_s = np.zeros(64, dtype=np.uint16)
    emulate_co(co, symbol="subdword_mubuf", grid=(1, 1, 1), args=(src_b, src_s, dst_u, dst_b, dst_s, 64), check_async=True)

    got = dst_u.reshape(64, 4)
    assert np.array_equal(got[:, 0], src_b.astype(np.uint32))
    assert np.array_equal(got[:, 1].view(np.int32), src_b.view(np.int8).astype(np.int32))
    assert np.array_equal(got[:, 2], src_s.astype(np.uint32))
    assert np.array_equal(got[:, 3].view(np.int32), src_s.view(np.int16).astype(np.int32))
    assert np.array_equal(dst_b, src_b)
    assert np.array_equal(dst_s, src_s)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_fp16_packed_and_fp32_math_rounding_ops(target: str):
    args = Args(x="ptr", y="ptr", out="ptr", n="u32")

    def body(b: Builder) -> None:
        xp, yp, op, n = b.load_args()
        b.wait(xp, yp, op, n)
        rx = b.make_buffer_rsrc("rx", xp, n << 2)
        ry = b.make_buffer_rsrc("ry", yp, n << 2)
        ro = b.make_buffer_rsrc("ro", op, n * 32)
        off = b.tid_x << 2
        xv = b.V.f32()
        yv = b.V.f32()
        b.emit(O.buffer_load(xv, off, rx))
        b.emit(O.buffer_load(yv, off, ry))
        b.wait(xv, yv)

        fl, ce, tr, rn = b.V.f32(), b.V.f32(), b.V.f32(), b.V.f32()
        sq, sn, cs, m3 = b.V.f32(), b.V.f32(), b.V.f32(), b.V.f32()
        b.emit("v_floor_f32", dsts=[fl], srcs=[xv])
        b.emit("v_ceil_f32", dsts=[ce], srcs=[xv])
        b.emit("v_trunc_f32", dsts=[tr], srcs=[xv])
        b.emit("v_rndne_f32", dsts=[rn], srcs=[xv])
        b.emit("v_sqrt_f32", dsts=[sq], srcs=[yv])
        b.emit("v_sin_f32", dsts=[sn], srcs=[xv])
        b.emit("v_cos_f32", dsts=[cs], srcs=[xv])
        b.emit("v_med3_f32", dsts=[m3], srcs=[xv, yv, 0.0])

        o_off = b.tid_x << 5
        for idx, reg_v in enumerate((fl, ce, tr, rn, sq, sn, cs, m3)):
            b.emit(O.buffer_store(reg_v, o_off, ro, offset=idx * 4))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    co = _compile_check(KernelDef("math_round", args, body, wgsize=64, target=target))
    opt = optimize_binary(co)
    assert verify_equivalence(co, opt.rebuilt)["verified"] is True

    rng = np.random.default_rng(55)
    x = rng.uniform(-3.0, 3.0, size=64).astype(np.float32)
    x[0], x[1] = 2.5, -2.5
    y = rng.uniform(0.1, 16.0, size=64).astype(np.float32)
    out = np.zeros((64, 8), dtype=np.float32)
    emulate_co(opt.rebuilt, symbol="math_round", grid=(1, 1, 1), args=(x, y, out.ravel(), 64), check_async=True)
    assert np.array_equal(out[:, 0], np.floor(x))
    assert np.array_equal(out[:, 1], np.ceil(x))
    assert np.array_equal(out[:, 2], np.trunc(x))
    assert np.array_equal(out[:, 3], np.rint(x))
    assert np.allclose(out[:, 4], np.sqrt(y), atol=1e-6)
    assert np.allclose(out[:, 5], np.sin(2.0 * np.pi * x), atol=1e-5)
    assert np.allclose(out[:, 6], np.cos(2.0 * np.pi * x), atol=1e-5)
    assert np.array_equal(out[:, 7], np.median(np.stack([x, y, np.zeros_like(x)], axis=1), axis=1))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_bitfield_ballot_prefix_sum(target: str):
    args = Args(pred="ptr", out="ptr", n="u32")

    def body(b: Builder) -> None:
        pp, op, n = b.load_args()
        b.wait(pp, op, n)
        rp = b.make_buffer_rsrc("rp", pp, n << 2)
        ro = b.make_buffer_rsrc("ro", op, n << 2)
        pv = b.V.u32()
        b.emit(O.buffer_load(pv, b.tid_x << 2, rp))
        b.wait(pv)
        mask = b.s("mask", dwords=2, align=2)
        b.emit("v_cmp_ne_u32", dsts=[mask], srcs=[0, pv])
        lo = b.V.u32()
        hi = b.V.u32()
        b.emit("v_mbcnt_lo_u32_b32", dsts=[lo], srcs=[mask.slice(0, 1), 0])
        b.emit("v_mbcnt_hi_u32_b32", dsts=[hi], srcs=[mask.slice(1, 1), lo])
        b.emit(O.buffer_store(hi, b.tid_x << 2, ro))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    co = _compile_check(KernelDef("ballot_prefix", args, body, wgsize=64, target=target))
    pred = (np.arange(64) % 3 == 0).astype(np.uint32)
    out = np.zeros(64, dtype=np.uint32)
    emulate_co(co, symbol="ballot_prefix", grid=(1, 1, 1), args=(pred, out, 64), check_async=True)
    expected = np.cumsum(pred) - pred
    assert np.array_equal(out, expected)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_lds_atomics_multi_wave(target: str):
    args = Args(out_u="ptr", out_f="ptr")

    def body(b: Builder) -> None:
        ou_p, of_p = b.load_args()
        b.wait(ou_p, of_p)
        lds = b.alloc_lds("atm", 16)
        rou = b.make_buffer_rsrc("rou", ou_p, 4)
        rof = b.make_buffer_rsrc("rof", of_p, 12)

        with b.lanes(b.tid_x < 1):
            b.emit(O.ds_write(b.V.u32(0), b.V.u32(0), lds, bytes_width=4, offset=0, byte_range=(0, 4)))
            b.emit(O.ds_write(b.V.u32(0), b.V.f32(0.0), lds, bytes_width=4, offset=4, byte_range=(4, 8)))
            b.emit(O.ds_write(b.V.u32(0), b.V.f32(1000.0), lds, bytes_width=4, offset=8, byte_range=(8, 12)))
            b.emit(O.ds_write(b.V.u32(0), b.V.f32(-1000.0), lds, bytes_width=4, offset=12, byte_range=(12, 16)))
        b.wait_queue("lgkmcnt", 0)
        b.barrier()

        val_u = b.V.u32(1)
        val_f = b.V.f32()
        b.emit(O.v_cvt_f32_u32(val_f, b.tid_x))
        b.emit("ds_add_u32", srcs=[b.V.u32(0), val_u], mods=[{"KeyVal": {"key": "offset", "value": "0"}}], lds_access=lds.write((0, 4)))
        b.emit("ds_add_f32", srcs=[b.V.u32(0), val_f], mods=[{"KeyVal": {"key": "offset", "value": "4"}}], lds_access=lds.write((4, 8)))
        b.emit("ds_min_f32", srcs=[b.V.u32(0), val_f], mods=[{"KeyVal": {"key": "offset", "value": "8"}}], lds_access=lds.write((8, 12)))
        b.emit("ds_max_f32", srcs=[b.V.u32(0), val_f], mods=[{"KeyVal": {"key": "offset", "value": "12"}}], lds_access=lds.write((12, 16)))
        b.wait_queue("lgkmcnt", 0)
        b.barrier()

        with b.lanes(b.tid_x < 1):
            ru = b.V.u32()
            rf_s = b.V.f32()
            rf_mn = b.V.f32()
            rf_mx = b.V.f32()
            b.emit(O.ds_read(ru, b.V.u32(0), lds, bytes_width=4, offset=0, byte_range=(0, 4)))
            b.emit(O.ds_read(rf_s, b.V.u32(0), lds, bytes_width=4, offset=4, byte_range=(4, 8)))
            b.emit(O.ds_read(rf_mn, b.V.u32(0), lds, bytes_width=4, offset=8, byte_range=(8, 12)))
            b.emit(O.ds_read(rf_mx, b.V.u32(0), lds, bytes_width=4, offset=12, byte_range=(12, 16)))
            b.wait(ru, rf_s, rf_mn, rf_mx)
            b.emit(O.buffer_store(ru, b.V.u32(0), rou))
            b.emit(O.buffer_store(rf_s, b.V.u32(0), rof, offset=0))
            b.emit(O.buffer_store(rf_mn, b.V.u32(0), rof, offset=4))
            b.emit(O.buffer_store(rf_mx, b.V.u32(0), rof, offset=8))
            b.wait_queue("vmcnt", 0)
        b.endpgm()

    co = _compile_check(KernelDef("lds_atomics", args, body, wgsize=64, target=target))
    out_u = np.zeros(1, dtype=np.uint32)
    out_f = np.zeros(3, dtype=np.float32)
    emulate_co(co, symbol="lds_atomics", grid=(1, 1, 1), args=(out_u, out_f), check_async=True)
    assert out_u[0] == 64
    assert out_f[0] == float(64 * 63 // 2)
    assert out_f[1] == 0.0
    assert out_f[2] == 63.0


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_global_atomics_multi_wave(target: str):
    args = Args(out_u="ptr", out_f="ptr")

    def body(b: Builder) -> None:
        ou_p, of_p = b.load_args()
        b.wait(ou_p, of_p)
        old_u = b.V.u32()
        old_f = b.V.f32()
        val_f = b.V.f32(0.5)
        b.emit("global_atomic_add", dsts=[old_u], srcs=[b.V.u32(0), b.V.u32(1), ou_p], mods=[{"Flag": "glc"}])
        b.wait(old_u)
        b.emit("global_atomic_add_f32", dsts=[old_f], srcs=[b.V.u32(0), val_f, of_p], mods=[{"Flag": "glc"}])
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    co = _compile_check(KernelDef("global_atomics", args, body, wgsize=128, target=target))
    out_u = np.zeros(1, dtype=np.uint32)
    out_f = np.zeros(1, dtype=np.float32)
    emulate_co(co, symbol="global_atomics", grid=(2, 1, 1), args=(out_u, out_f), check_async=False)
    assert out_u[0] == 256
    assert out_f[0] == 128.0
