"""End-to-end tests for typed ops (`O.*`), `Val` operators, structured control flow, and new ISA ops."""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest

from mica import (
    Args,
    KernelDef,
    O,
    audit_code_object,
    cdiv,
    compile,
    optimize_binary,
    reencode_text,
    roundtrip_co,
    verify_equivalence,
)


def _check_all(kernel, *, grid, args, target):
    image = kernel.emit_co()
    assert roundtrip_co(image).rebuilt == image
    errors = [
        f
        for r in audit_code_object(image, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert not errors, errors
    kernel.emulate(grid=grid, args=args, check_async=True)
    return image


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_ergonomic_vadd_roundtrip_emulate_and_optimize(target: str) -> None:
    def body(b):
        x, y, z, n = b.load_args()
        n_bytes = n << 2
        rx = b.make_buffer_rsrc("rx", x, n_bytes)
        ry = b.make_buffer_rsrc("ry", y, n_bytes)
        rz = b.make_buffer_rsrc("rz", z, n_bytes)
        i = (b.wgid_x * 256) + b.tid_x
        with b.lanes(i < n, skip_if_empty=True):
            off = i << 2
            a, c = b.V.f32(), b.V.f32()
            b.emit(O.buffer_load(a, off, rx))
            b.emit(O.buffer_load(c, off, ry))
            b.wait(a, c)
            a += c
            b.emit(O.buffer_store(a, off, rz))
            b.wait_queue("vmcnt", 0)
        b.endpgm()

    n = 300
    rng = np.random.default_rng(11)
    x, y = rng.integers(-8, 9, (2, n)).astype(np.float32) / 4
    z = np.full(n, -9.0, dtype=np.float32)
    z_opt = np.full(n, -9.0, dtype=np.float32)
    kdef = KernelDef("vadd_ergo", Args(x="ptr", y="ptr", z="ptr", n="u32"), body, wgsize=256, target=target)
    kernel = compile(kdef, verify_waits=True)
    orig = _check_all(kernel, grid=(cdiv(n, 256), 1, 1), args=(x, y, z, n), target=target)
    np.testing.assert_array_equal(z, x + y)

    opt = optimize_binary(orig)
    assert verify_equivalence(orig, opt.rebuilt)["verified"] is True
    from mica.emu import emulate_co

    emulate_co(opt.rebuilt, symbol="vadd_ergo", grid=(cdiv(n, 256), 1, 1), args=(x, y, z_opt, n), check_async=True)
    np.testing.assert_array_equal(z_opt, x + y)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("iters", [0, 5])
def test_loop_if_scc_select_priority_and_subrev_ashr(target: str, iters: int) -> None:
    def body(b):
        out, k, flag = b.load_args()
        r_out = b.make_buffer_rsrc("r_out", out, 64 * 4)
        off = b.tid_x << 2
        acc = b.V.f32(1.0)
        with b.priority(2):
            with b.loop(k, skip_zero=True):
                acc += 2.0
        # Test v_subrev_f32 for both `v - imm` and `imm - v`.
        base_20 = b.V.f32(20.0)
        flipped = base_20 - acc
        # Test `b.select` with `LaneCond`.
        chosen = b.select(b.tid_x < 16, acc, flipped)
        # Test `b.if_scc` with `ScalarCond`.
        with b.if_scc(flag.eq(1)):
            chosen += 4.0
        b.emit(O.buffer_store(chosen, off, r_out))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    for flag in (0, 1):
        out = np.zeros(64, dtype=np.float32)
        kdef = KernelDef(
            "ctrl_ops",
            Args(out="ptr", k="u32", flag="u32"),
            body,
            wgsize=64,
            target=target,
        )
        kernel = compile(kdef)
        _check_all(kernel, grid=(1, 1, 1), args=(out, iters, flag), target=target)
        expected_acc = 1.0 + 2.0 * iters
        expected_flip = 20.0 - expected_acc
        bonus = 4.0 if flag == 1 else 0.0
        expected = np.where(np.arange(64) < 16, expected_acc, expected_flip) + bonus
        np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_signed_ashr_and_ds2_roundtrip_emulate(target: str) -> None:
    def body(b):
        lds = b.alloc_lds("buf", 64 * 8 * 2)
        (out,) = b.load_args()
        r_out = b.make_buffer_rsrc("r_out", out, 64 * 16)
        sval = b.V.i32(-16)
        shifted = sval >> 2  # v_ashrrev_i32 -> -4
        d0 = b.v("d0", dwords=2)
        d1 = b.v("d1", dwords=2)
        b.emit(O.v_mov_b32(d0.slice(0, 1), shifted))
        b.emit(O.v_mov_b32(d0.slice(1, 1), b.tid_x))
        b.emit(O.v_mov_b32(d1.slice(0, 1), b.tid_x + 100))
        b.emit(O.v_mov_b32(d1.slice(1, 1), b.tid_x + 200))
        laddr = b.tid_x << 3
        b.ds_write2(laddr, d0, d1, lds, width=64, offset0=0, offset1=64)
        b.wait_lds(lds)
        b.barrier()
        got = b.v("got", dwords=4)
        b.ds_read2(got, laddr, lds, width=64, offset0=0, offset1=64)
        b.wait(got)
        b.emit(O.buffer_store(got, b.tid_x << 4, r_out, dwords=4))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    out = np.zeros((64, 4), dtype=np.uint32)
    kernel = compile(KernelDef("ds2_smoke", Args(out="ptr"), body, wgsize=64, target=target))
    _check_all(kernel, grid=(1, 1, 1), args=(out,), target=target)
    tids = np.arange(64, dtype=np.uint32)
    assert np.all(out[:, 0].view(np.int32) == -4)
    assert np.array_equal(out[:, 1], tids)
    assert np.array_equal(out[:, 2], tids + 100)
    assert np.array_equal(out[:, 3], tids + 200)


def test_val_hashable_and_typed_op_validation() -> None:
    def body(b):
        a = b.v("a")
        c = b.v("c")
        s = b.s("s")
        assert len({a, c, a}) == 2
        assert a.eq(c).op == "eq" and a.ne(c).op == "ne"
        with pytest.raises(ValueError, match="register file"):
            O.s_add_u32(a, s, 1)
        with pytest.raises(ValueError, match="dword"):
            O.buffer_load(b.v("wide", dwords=2), a, b.srsrc("r"), dwords=1)
        with pytest.raises(ValueError, match="0..=3"):
            O.s_setprio(4)
        with pytest.raises(TypeError, match="LaneCond"):
            with b.lanes(s < 4):  # type: ignore[arg-type]
                pass
        b.endpgm()

    KernelDef("validate_only", Args(), body, wgsize=64).build_ir()


def test_new_ops_match_llvm_mc_bytes() -> None:
    llvm_mc = shutil.which("llvm-mc")
    if llvm_mc is None:
        if os.getenv("MICA_REQUIRE_LLVM") == "1":
            pytest.fail("llvm-mc not found on PATH")
        pytest.skip("llvm-mc not installed")
    cases = [
        ("gfx942", "s_setprio 0x1"),
        ("gfx942", "s_sleep 0x1"),
        ("gfx942", "v_cndmask_b32_e64 v2, v0, v1, vcc"),
        ("gfx942", "ds_read2_b64 v[8:11], v0 offset0:1 offset1:3"),
        ("gfx942", "ds_write2_b64 v0, v[4:5], v[6:7] offset0:1 offset1:3"),
        ("gfx942", "v_subrev_f32 v2, v0, v1"),
        ("gfx942", "v_ashrrev_i32 v2, 4, v1"),
    ]
    for target, text in cases:
        ours = reencode_text(f"// {target}\n.text\n{text}\n")
        res = subprocess.run(
            [llvm_mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-show-encoding"],
            input=text + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        enc_line = next(ln for ln in res.stdout.splitlines() if "encoding:" in ln)
        hex_list = enc_line.split("encoding:")[1].strip().strip("[]").split(",")
        theirs = bytes(int(tok.strip(), 16) for tok in hex_list)
        assert ours == theirs, f"{target} {text}: ours={ours.hex()} llvm={theirs.hex()}"

    # Verify standard AMDGCN DPP16 modifier syntax encodes byte-identical to llvm-mc on gfx942 & gfx950.
    dpp_cases = [
        ("gfx942", "v_add_f32_dpp", ["v0", "v0", "v0"], [{"KeyVal": {"key": "quad_perm", "value": "[1,0,3,2]"}}], "v_add_f32_dpp v0, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_add_f32_dpp", ["v0", "v0", "v0"], [{"KeyVal": {"key": "quad_perm", "value": "[2,3,0,1]"}}], "v_add_f32_dpp v0, v0, v0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_add_f32_dpp", ["v0", "v0", "v0"], [{"Flag": "row_half_mirror"}], "v_add_f32_dpp v0, v0, v0 row_half_mirror row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_add_f32_dpp", ["v0", "v0", "v0"], [{"Flag": "row_mirror"}], "v_add_f32_dpp v0, v0, v0 row_mirror row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_add_f32_dpp", ["v0", "v1", "v2"], [{"KeyVal": {"key": "row_shl", "value": "1"}}], "v_add_f32_dpp v0, v1, v2 row_shl:1 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_add_f32_dpp", ["v0", "v1", "v2"], [{"KeyVal": {"key": "row_shr", "value": "2"}}], "v_add_f32_dpp v0, v1, v2 row_shr:2 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_add_f32_dpp", ["v0", "v1", "v2"], [{"KeyVal": {"key": "row_ror", "value": "4"}}], "v_add_f32_dpp v0, v1, v2 row_ror:4 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_mov_b32_dpp", ["v0", "v1"], [{"KeyVal": {"key": "row_bcast", "value": "15"}}], "v_mov_b32_dpp v0, v1 row_bcast:15 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_mov_b32_dpp", ["v0", "v1"], [{"KeyVal": {"key": "row_bcast", "value": "31"}}], "v_mov_b32_dpp v0, v1 row_bcast:31 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_mov_b32_dpp", ["v0", "v1"], [{"KeyVal": {"key": "row_newbcast", "value": "7"}}], "v_mov_b32_dpp v0, v1 row_newbcast:7 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_mov_b32_dpp", ["v0", "v1"], [{"KeyVal": {"key": "wave_shl", "value": "1"}}], "v_mov_b32_dpp v0, v1 wave_shl:1 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_mov_b32_dpp", ["v0", "v1"], [{"KeyVal": {"key": "wave_rol", "value": "1"}}], "v_mov_b32_dpp v0, v1 wave_rol:1 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_mov_b32_dpp", ["v0", "v1"], [{"KeyVal": {"key": "wave_shr", "value": "1"}}], "v_mov_b32_dpp v0, v1 wave_shr:1 row_mask:0xf bank_mask:0xf"),
        ("gfx942", "v_mov_b32_dpp", ["v0", "v1"], [{"KeyVal": {"key": "wave_ror", "value": "1"}}], "v_mov_b32_dpp v0, v1 wave_ror:1 row_mask:0xf bank_mask:0xf"),
        ("gfx950", "v_add_f32_dpp", ["v0", "v0", "v0"], [{"KeyVal": {"key": "quad_perm", "value": "[1,0,3,2]"}}], "v_add_f32_dpp v0, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"),
        ("gfx950", "v_max_f32_dpp", ["v3", "v3", "v3"], [{"Flag": "row_mirror"}], "v_max_f32_dpp v3, v3, v3 row_mirror row_mask:0xf bank_mask:0xf"),
    ]
    for idx, (target, mnem, ops, mods, asm_text) in enumerate(dpp_cases):
        def _body(b, _mnem=mnem, _ops=ops, _mods=mods):
            b.emit(_mnem, dsts=[_ops[0]], srcs=_ops[1:], mods=_mods)
            b.endpgm()

        co = compile(KernelDef(f"dpp_enc_{idx}", Args(), _body, wgsize=64, target=target)).emit_co()
        ours = roundtrip_co(co, target=target).text[:8]
        res = subprocess.run(
            [llvm_mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-show-encoding"],
            input=asm_text + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        enc_line = next(ln for ln in res.stdout.splitlines() if "encoding:" in ln)
        hex_list = enc_line.split("encoding:")[1].strip().strip("[]").split(",")
        theirs = bytes(int(tok.strip(), 16) for tok in hex_list)
        assert ours == theirs, f"{target} {asm_text}: ours={ours.hex()} llvm={theirs.hex()}"


def test_load_arg_dtype_non_aliasing_copy_coercion_and_select_const_bus() -> None:
    def body(b):
        out, scale, bias = b.load_args()
        assert scale.dtype == "f32"
        assert bias.dtype == "i32"

        r_out = b.make_buffer_rsrc("r_out", out, 64 * 4)
        x = b.V.f32(1.5)
        y = b.V.f32(x)
        assert y is not x and y.name != x.name
        y_bits = x.bitcast("u32")
        assert y_bits.name == x.name and y_bits.dtype == "u32"

        # `f32 + int` coerces cleanly to float add.
        val = x + 2
        val = val + scale
        # `b.select` with SGPR + literal (legalized without violating constant-bus limit).
        picked = b.select(b.tid_x < 32, scale, 4.0)
        # Two distinct SGPRs passed to a VOP3 op directly must be rejected.
        with pytest.raises(ValueError, match="register file 'V'|constant bus|scalar"):
            b.emit(O.v_cndmask_b32(b.V.f32(), scale, bias, "vcc"))
        with pytest.raises(ValueError, match="constant.bus|constant bus|scalar"):
            mask2 = b.s("m2", dwords=2, align=2)
            b.emit(O.v_cndmask_b32(b.V.f32(), scale, b.V.f32(), mask2))
        # Legalize `b.select` when both arms are distinct SGPRs.
        picked2 = b.select(b.tid_x < 16, scale, bias.bitcast("f32"))
        b.emit(O.buffer_store(val + picked + picked2, b.tid_x << 2, r_out))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    out = np.zeros(64, dtype=np.float32)
    scale = np.float32(0.5)
    bias_f32 = np.float32(1.25)
    bias_i32 = int(np.frombuffer(bias_f32.tobytes(), dtype=np.int32)[0])
    kdef = KernelDef(
        "dsl_batch1",
        Args(out="ptr", scale="f32", bias="i32"),
        body,
        wgsize=64,
        target="gfx942",
    )
    kernel = compile(kdef, verify_waits=True)
    _check_all(kernel, grid=(1, 1, 1), args=(out, float(scale), bias_i32), target="gfx942")
    tids = np.arange(64)
    expected = (1.5 + 2.0 + 0.5) + np.where(tids < 32, 0.5, 4.0) + np.where(tids < 16, 0.5, 1.25)
    np.testing.assert_array_equal(out, expected.astype(np.float32))


def test_emu_global_x2_x4_and_bit_or_ops() -> None:
    def body(b):
        src, dst2, dst4 = b.load_args()
        voff2 = b.tid_x << 3
        voff4 = b.tid_x << 4
        pair = b.v("pair", dwords=2)
        b.emit("global_load_dwordx2", dsts=[pair], srcs=[voff2, src])
        b.wait_queue("vmcnt", 0)
        lo = pair.slice(0, 1)
        hi = pair.slice(1, 1)
        mixed0 = b.v("mixed0")
        mixed1 = b.v("mixed1")
        b.emit("v_lshl_or_b32", dsts=[mixed0], srcs=[lo, 4, hi])
        b.emit("v_and_or_b32", dsts=[mixed1], srcs=[lo, 0xF, hi])
        out2 = b.v("out2", dwords=2)
        b.emit("v_mov_b32", dsts=[out2.slice(0, 1)], srcs=[mixed0])
        b.emit("v_mov_b32", dsts=[out2.slice(1, 1)], srcs=[mixed1])
        b.emit("global_store_dwordx2", dsts=[], srcs=[voff2, out2, dst2])
        out4 = b.v("out4", dwords=4)
        b.emit("v_mov_b32", dsts=[out4.slice(0, 1)], srcs=[lo])
        b.emit("v_mov_b32", dsts=[out4.slice(1, 1)], srcs=[hi])
        b.emit("v_mov_b32", dsts=[out4.slice(2, 1)], srcs=[mixed0])
        b.emit("v_mov_b32", dsts=[out4.slice(3, 1)], srcs=[mixed1])
        b.emit("global_store_dwordx4", dsts=[], srcs=[voff4, out4, dst4])
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    src = np.stack(
        [np.arange(64, dtype=np.uint32) + 3, np.arange(64, dtype=np.uint32) ^ 0xA5],
        axis=1,
    )
    dst2 = np.zeros((64, 2), dtype=np.uint32)
    dst4 = np.zeros((64, 4), dtype=np.uint32)
    kdef = KernelDef(
        "global_emu_smoke",
        Args(src="ptr", dst2="ptr", dst4="ptr"),
        body,
        wgsize=64,
        target="gfx942",
    )
    kernel = compile(kdef, verify_waits=True)
    _check_all(kernel, grid=(1, 1, 1), args=(src, dst2, dst4), target="gfx942")
    lo = src[:, 0]
    hi = src[:, 1]
    m0 = ((lo << np.uint32(4)) | hi).astype(np.uint32)
    m1 = ((lo & np.uint32(0xF)) | hi).astype(np.uint32)
    np.testing.assert_array_equal(dst2, np.stack([m0, m1], axis=1))
    np.testing.assert_array_equal(dst4, np.stack([lo, hi, m0, m1], axis=1))


def test_neg_zero_bool_operand_readfirstlane_and_emu_scalars_and_gfx950_dma() -> None:
    def body(b):
        out, big64, fval = b.load_args()
        with pytest.raises(TypeError, match="bool"):
            b.emit("s_mov_b32", dsts=[b.s("bad")], srcs=[True])
        with pytest.raises(ValueError, match="scc|destination|register"):
            b.emit(O.v_readfirstlane_b32("scc", b.tid_x))
        r_out = b.make_buffer_rsrc("r_out", out, 64 * 4)
        x = b.V.f32(fval)
        y = b.select(x < -0.0, -0.0, 1.0)
        lo = b.V.u32(big64.slice(0, 1))
        hi = b.V.u32(big64.slice(1, 1))
        mixed = b.V.u32()
        b.emit(O.v_xor_b32(mixed, lo, hi))
        val = b.select(b.tid_x < 32, y.bitcast("u32"), mixed)
        b.emit(O.buffer_store(val, b.tid_x << 2, r_out))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    kdef = KernelDef(
        "dsl_edge_probe",
        Args(out="ptr", big64="u64", fval="f32"),
        body,
        wgsize=64,
        target="gfx942",
    )
    ck = compile(kdef, verify_waits=True)
    out = np.zeros(64, dtype=np.uint32)
    big = 0x1234_5678_9ABC_DEF0
    ck.emulate(grid=(1, 1, 1), args=(out, big, np.float32(-2.0)))
    assert np.all(out[:32] == 0x8000_0000)
    assert np.all(out[32:] == (0x9ABC_DEF0 ^ 0x1234_5678))

    # CDNA4 (gfx950) 16-byte buffer_load_dwordx4 ... lds DMA emulation.
    def dma_body(b):
        src, dst = b.load_args()
        lds = b.alloc_lds("tile", 64 * 16)
        r_src = b.make_buffer_rsrc("r_src", src, 64 * 16)
        r_dst = b.make_buffer_rsrc("r_dst", dst, 64 * 16)
        b.emit(O.s_mov_b32("m0", lds.offset))
        b.emit(O.buffer_load_lds(b.tid_x << 4, r_src, lds, bytes_width=16))
        b.wait_queue("vmcnt", 0)
        b.barrier()
        v4 = b.v("v4", dwords=4)
        b.emit(O.ds_read(v4, b.tid_x << 4, lds, bytes_width=16))
        b.wait(v4)
        b.emit(O.buffer_store(v4, b.tid_x << 4, r_dst, dwords=4))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    dma_k = compile(
        KernelDef("gfx950_dma_x4", Args(src="ptr", dst="ptr"), dma_body, wgsize=64, target="gfx950"),
        verify_waits=True,
    )
    src_data = np.arange(64 * 4, dtype=np.uint32)
    dst_data = np.zeros_like(src_data)
    dma_k.emulate(grid=(1, 1, 1), args=(src_data, dst_data), check_async=True)
    np.testing.assert_array_equal(dst_data, src_data)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("wgsize", [64, 192, 256])
def test_dpp_and_wg_reduction_primitives(target: str, wgsize: int) -> None:
    from mica import (
        wave_reduce_max_dpp,
        wave_reduce_sum,
        wave_reduce_sum_dpp,
        wg_reduce_max,
        wg_reduce_sum,
    )

    def body(b):
        inp, out_wsum, out_wmax, out_wgsum, out_wgmax = b.load_args()
        r_in = b.make_buffer_rsrc("r_in", inp, wgsize * 4)
        r_ws = b.make_buffer_rsrc("r_ws", out_wsum, wgsize * 4)
        r_wm = b.make_buffer_rsrc("r_wm", out_wmax, wgsize * 4)
        r_gs = b.make_buffer_rsrc("r_gs", out_wgsum, wgsize * 4)
        r_gm = b.make_buffer_rsrc("r_gm", out_wgmax, wgsize * 4)
        off = b.tid_x << 2
        x = b.V.f32()
        b.emit(O.buffer_load(x, off, r_in))
        b.wait(x)
        ws = wave_reduce_sum_dpp(b, x)
        wm = wave_reduce_max_dpp(b, x)
        gs = wg_reduce_sum(b, x, use_dpp=True)
        gm = wg_reduce_max(b, x, use_dpp=True)
        b.emit(O.buffer_store(ws, off, r_ws))
        b.emit(O.buffer_store(wm, off, r_wm))
        b.emit(O.buffer_store(gs, off, r_gs))
        b.emit(O.buffer_store(gm, off, r_gm))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    ck = compile(
        KernelDef(
            f"dpp_wg_red_{wgsize}",
            Args(inp="ptr", out_ws="ptr", out_wm="ptr", out_gs="ptr", out_gm="ptr"),
            body,
            wgsize=wgsize,
            target=target,
        ),
        verify_waits=True,
    )
    # Verify DPP wave reduction uses 2 ds_bpermute_b32 ops vs 6 for bpermute-only.
    def _only_dpp(b):
        x = b.V.f32(1.0)
        wave_reduce_sum_dpp(b, x)
        b.endpgm()

    def _only_bp(b):
        x = b.V.f32(1.0)
        wave_reduce_sum(b, x)
        b.endpgm()

    ck_dpp = compile(KernelDef("only_dpp", Args(), _only_dpp, wgsize=64, target=target))
    ck_bp = compile(KernelDef("only_bp", Args(), _only_bp, wgsize=64, target=target))
    assert ck_dpp.asm.count("ds_bpermute_b32") == 2
    assert ck_bp.asm.count("ds_bpermute_b32") == 6

    rng = np.random.default_rng(42 + wgsize)
    inp = rng.integers(-8, 9, size=wgsize).astype(np.float32) * 0.25
    out_ws = np.zeros(wgsize, dtype=np.float32)
    out_wm = np.zeros(wgsize, dtype=np.float32)
    out_gs = np.zeros(wgsize, dtype=np.float32)
    out_gm = np.zeros(wgsize, dtype=np.float32)
    _check_all(ck, grid=(1, 1, 1), args=(inp, out_ws, out_wm, out_gs, out_gm), target=target)
    for w in range(wgsize // 64):
        sl = slice(w * 64, (w + 1) * 64)
        np.testing.assert_allclose(out_ws[sl], np.sum(inp[sl]), atol=1e-5)
        np.testing.assert_array_equal(out_wm[sl], np.max(inp[sl]))
    np.testing.assert_allclose(out_gs, np.sum(inp), atol=1e-5)
    np.testing.assert_array_equal(out_gm, np.max(inp))


def test_ptr_offset_countdown_loop_and_autotune_cli() -> None:
    from mica.audit import main as mica_cli_main

    def body(b):
        src, dst, row_idx, row_pitch, n_trips = b.load_args()
        # 64-bit pointer offset via dynamic scalar idx * dynamic scalar pitch + constant pow2 pitch.
        row_ptr = b.ptr_offset(src, row_idx, row_pitch)
        dst_ptr = b.ptr_offset(dst, 1, 256)
        r_src = b.make_buffer_rsrc("r_src", row_ptr, 64 * 4)
        r_dst = b.make_buffer_rsrc("r_dst", dst_ptr, 64 * 4)
        v = b.V.u32()
        b.emit(O.buffer_load(v, b.tid_x << 2, r_src))
        b.wait(v)
        acc = b.V.u32(0)
        with b.countdown_loop(n_trips):
            b.emit(O.v_add_u32(acc, acc, v))
        # Step=2 countdown loop: 5 // 2 == 2 trips.
        step_acc = b.V.u32(0)
        with b.countdown_loop(5, step=2):
            b.emit(O.v_add_u32(step_acc, step_acc, 10))
        b.emit(O.buffer_store(acc + step_acc, b.tid_x << 2, r_dst))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    ck = compile(
        KernelDef(
            "ptr_cd_smoke",
            Args(src="ptr", dst="ptr", row_idx="u32", row_pitch="u32", n_trips="u32"),
            body,
            wgsize=64,
            target="gfx942",
        ),
        verify_waits=True,
    )
    # countdown_loop must use borrow-driven s_sub_u32 + s_cbranch_scc0 with zero s_cmp ops.
    assert "s_cmp_" not in ck.asm

    src = np.arange(3 * 64, dtype=np.uint32).reshape(3, 64)
    for trips in (0, 1, 4):
        dst = np.zeros((2, 64), dtype=np.uint32)
        ck.emulate(grid=(1, 1, 1), args=(src, dst, 2, 64 * 4, trips), check_async=True)
        np.testing.assert_array_equal(dst[0], np.zeros(64, dtype=np.uint32))
        np.testing.assert_array_equal(dst[1], src[2] * trips + 20)

    # `mica autotune --help` routes through top-level CLI dispatcher cleanly.
    with pytest.raises(SystemExit) as exc:
        mica_cli_main(["autotune", "--help"])
    assert exc.value.code == 0
