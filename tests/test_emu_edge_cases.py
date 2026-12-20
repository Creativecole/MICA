"""Edge-case tests for numeric formats, EXEC masking, tail shapes, and padded strides."""

from __future__ import annotations

import numpy as np
import pytest

from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from kernels.vadd import build_vadd, vadd_grid
from mica import Args, Builder, KernelDef, compile
from mica.emu import bf16_bits, emulate_co, fp8_bits


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("n", [1, 63, 64, 65, 255, 257, 513])
def test_vadd_tail_shapes(target: str, n: int) -> None:
    rng = np.random.default_rng(1000 + n)
    x = rng.normal(size=n).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    out = np.full(n + 64, np.nan, dtype=np.float32)
    out[-64:] = -12345.0
    kernel = compile(build_vadd(target=target))
    kernel.emulate(grid=vadd_grid(n), args=(x, y, out, n))
    np.testing.assert_array_equal(out[:-64], x + y)
    assert (out[-64:] == -12345.0).all()


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("m,n,k,pad_a,pad_b", [(1, 1, 1, 0, 0), (3, 65, 7, 16, 20)])
def test_gemm_v1_tails_and_padded_strides(target: str, m: int, n: int, k: int, pad_a: int, pad_b: int) -> None:
    rng = np.random.default_rng(2000 + m + n + k)
    a_logical = rng.integers(-4, 5, (m, k)).astype(np.float32) / 2
    b_logical = rng.integers(-4, 5, (k, n)).astype(np.float32) / 2
    lda = 4 * k + pad_a
    ldb = 4 * n + pad_b
    a_buf = np.zeros(m * (lda // 4), dtype=np.float32)
    b_buf = np.zeros(k * (ldb // 4), dtype=np.float32)
    for r in range(m):
        a_buf[r * (lda // 4) : r * (lda // 4) + k] = a_logical[r]
    for r in range(k):
        b_buf[r * (ldb // 4) : r * (ldb // 4) + n] = b_logical[r]
    out = np.full(m * n + 64, np.nan, dtype=np.float32)
    out[-64:] = -999.0
    kernel = compile(build_gemm_v1_naive(target=target))
    kernel.emulate(
        grid=gemm_grid(m, n, k, lda_bytes=lda, ldb_bytes=ldb),
        args=(a_buf, b_buf, out, m, n, k, lda, ldb),
    )
    np.testing.assert_array_equal(out[:-64].reshape(m, n), a_logical @ b_logical)
    assert (out[-64:] == -999.0).all()


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("eager_wait", [False, True])
@pytest.mark.parametrize("m,n,k", [(1, 1, 1), (2, 3, 63), (2, 3, 65), (3, 5, 257)])
def test_decode_gemv_tail_shapes(target: str, eager_wait: bool, m: int, n: int, k: int) -> None:
    rng = np.random.default_rng(3000 + m * 100 + n * 10 + k)
    x = rng.integers(-4, 5, (m, k)).astype(np.float32)
    w = rng.integers(-4, 5, (n, k)).astype(np.float32)
    y = np.full((m, n), np.nan, dtype=np.float32)
    kernel = compile(build_decode_gemv(target=target, eager_wait=eager_wait))
    kernel.emulate(grid=decode_grid(m, n, k), args=(x, w, y, n, 4 * k))
    np.testing.assert_array_equal(y, x @ w.T)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_fp32_special_values_in_emulator(target: str) -> None:
    # Check canonical AMD negative quiet NaN, qNaN payload preservation, sNaN quieting, and IEEE min/max.
    args = Args(x="ptr", y="ptr", out="ptr", n="u32")

    def make_bin(op: str) -> KernelDef:
        def body(b: Builder) -> None:
            px, py, po, n = (b.load_arg(k) for k in ("x", "y", "out", "n"))
            b.wait(px, py, po, n)
            nb = b.s("nb")
            b.emit("s_lshl_b32", dsts=[nb], srcs=[n, 2])
            rx, ry, ro = (b.make_buffer_rsrc(nm, p, nb) for nm, p in (("rx", px), ("ry", py), ("ro", po)))
            off = b.v("off")
            b.emit("v_lshlrev_b32", dsts=[off], srcs=[2, b.tid_x])
            vx, vy, vz = b.v("vx"), b.v("vy"), b.v("vz")
            b.buffer_load(vx, off, rx)
            b.buffer_load(vy, off, ry)
            b.wait(vx, vy)
            b.emit(op, dsts=[vz], srcs=[vx, vy])
            b.buffer_store(vz, off, ro)
            b.wait_queue("vmcnt", 0)
            b.endpgm()

        return KernelDef(f"edge_{op}", args, body, wgsize=64, target=target)

    x_bits = np.array(
        [0x7F800000, 0x7F800000, 0x00000000, 0xFF800000, 0x7FC00042, 0x7F800001, 0x00000001],
        dtype=np.uint32,
    )
    y_bits = np.array(
        [0xFF800000, 0x7F800000, 0x7F800000, 0x00000000, 0x40400000, 0x00000000, 0x00000000],
        dtype=np.uint32,
    )
    expected = {
        "v_add_f32": [0xFFC00000, 0x7F800000, 0x7F800000, 0xFF800000, 0x7FC00042, 0x7FC00001, 0x00000000],
        "v_sub_f32": [0x7F800000, 0xFFC00000, 0xFF800000, 0xFF800000, 0x7FC00042, 0x7FC00001, 0x00000000],
        "v_mul_f32": [0xFF800000, 0x7F800000, 0xFFC00000, 0xFFC00000, 0x7FC00042, 0x7FC00001, 0x00000000],
        "v_max_f32": [0x7F800000, 0x7F800000, 0x7F800000, 0x00000000, 0x40400000, 0x7FC00001, 0x00000000],
        "v_min_f32": [0xFF800000, 0x7F800000, 0x00000000, 0xFF800000, 0x40400000, 0x7FC00001, 0x00000000],
    }
    for op, exp_bits in expected.items():
        co = compile(make_bin(op)).emit_co()
        out = np.zeros(x_bits.size, dtype=np.uint32)
        emulate_co(co, symbol=f"edge_{op}", grid=(1, 1, 1), args=(x_bits, y_bits, out, x_bits.size))
        np.testing.assert_array_equal(out, np.array(exp_bits, dtype=np.uint32), err_msg=f"{target} {op}")


def test_bf16_and_fp8_packing_special_values() -> None:
    # BF16 ties-to-even rounding on halfway bit pattern.
    vals = np.array([1.0, 1.0 + 2**-8, 1.0 + 2**-7 + 2**-8, -0.0, np.inf], dtype=np.float32)
    bits = bf16_bits(vals)
    assert bits[0] == 0x3F80
    assert bits[1] == 0x3F80  # round-to-even keeps LSB 0
    assert bits[2] == 0x3F82  # round-to-even rounds odd up to even
    assert bits[3] == 0x8000
    assert bits[4] == 0x7F80

    # FP8 FNUZ (gfx942) vs OCP (gfx950) NaN & saturation encodings.
    special = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, 1e6, -1e6], dtype=np.float32)
    fnuz = fp8_bits(special, "gfx942")
    ocp = fp8_bits(special, "gfx950")
    assert fnuz[0] == 0x00 and fnuz[1] == 0x00  # FNUZ has no -0.0
    assert fnuz[2] == 0x80
    assert fnuz[3] == 0x7F and fnuz[4] == 0xFF
    assert fnuz[5] == 0x7F and fnuz[6] == 0xFF
    assert ocp[0] == 0x00 and ocp[1] == 0x80  # OCP preserves -0.0
    assert ocp[2] == 0x7F
    assert ocp[3] == 0x7E and ocp[4] == 0xFE
    assert ocp[5] == 0x7E and ocp[6] == 0xFE


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_partial_exec_mask_preserves_inactive_lanes_and_retires_issue_mask(target: str) -> None:
    args = Args(src="ptr", dst="ptr", n="u32")

    def body(b: Builder) -> None:
        ps, pd, n = (b.load_arg(k) for k in ("src", "dst", "n"))
        b.wait(ps, pd, n)
        nb = b.s("nb")
        b.emit("s_lshl_b32", dsts=[nb], srcs=[n, 2])
        rs = b.make_buffer_rsrc("rs", ps, nb)
        rd = b.make_buffer_rsrc("rd", pd, nb)
        off = b.v("off")
        b.emit("v_lshlrev_b32", dsts=[off], srcs=[2, b.tid_x])
        val = b.v("val")
        b.emit("v_mov_b32", dsts=[val], srcs=[77])
        saved = b.s("saved", dwords=2, align=2)
        b.emit("s_mov_b64", dsts=[saved], srcs=["exec"])
        # Mask to lanes < 8 before issuing async load; restore exec before waiting.
        b.emit("v_cmpx_gt_u32_e64", dsts=["vcc"], srcs=[8, b.tid_x])
        b.buffer_load(val, off, rs)
        b.emit("s_mov_b64", dsts=["exec"], srcs=[saved])
        b.wait_queue("vmcnt", 0)
        b.buffer_store(val, off, rd)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    src = np.arange(1, 65, dtype=np.uint32)
    dst = np.zeros(64, dtype=np.uint32)
    co = compile(KernelDef("exec_mask_test", args, body, wgsize=64, target=target)).emit_co()
    emulate_co(co, symbol="exec_mask_test", grid=(1, 1, 1), args=(src, dst, 64))
    expected = np.where(np.arange(64) < 8, src, 77).astype(np.uint32)
    np.testing.assert_array_equal(dst, expected)
