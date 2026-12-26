"""GEMM launch contracts for the verified tile and type of each generator."""

from __future__ import annotations

from typing import Any

from mica.address.contracts.common import (
    _compile_physical,
    _make_ptr_pair,
    _make_scalar_sym,
    _make_tid_sym,
)
from mica.address.model import BufferSpec, KernelVerifyContext, _U32_LIMIT, _U64_LIMIT


def gemm_v1(z3: Any, *, target: str, wgsize: int | None = None, k_unroll: int | None = None) -> KernelVerifyContext:
    from kernels.gemm_v1_naive import build_gemm_v1_naive

    wg = 256 if wgsize is None else wgsize
    ku = 4 if k_unroll is None else k_unroll
    kdef = build_gemm_v1_naive(target=target, wgsize=wg, k_unroll=ku)
    compiled, pp = _compile_physical(kdef)
    opts = {"target": target, "wgsize": wg, "k_unroll": ku, "insert_hazards": True, "verify_waits": True}

    a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
    b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
    c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "c")
    m_int, n_int, k_int, lda_dw, ldb_dw, groups_int, iters_int = z3.Ints(
        "m n k lda_dw ldb_dw groups k_loop_iters"
    )
    lda_int = 4 * lda_dw
    ldb_int = 4 * ldb_dw
    wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")
    m_sym = _make_scalar_sym(z3, "m", m_int)
    n_sym = _make_scalar_sym(z3, "n", n_int)
    k_sym = _make_scalar_sym(z3, "k", k_int)
    lda_sym = _make_scalar_sym(z3, "lda_bytes", lda_int, aligned_mod=4)
    ldb_sym = _make_scalar_sym(z3, "ldb_bytes", ldb_int, aligned_mod=4)
    wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
    wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
    tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

    span_b = (k_int - 1) * ldb_int + 4 * n_int
    cap_a = m_int * lda_int
    cap_c = m_int * (4 * n_int)
    pre_int = [
        m_int >= 1,
        m_int <= 65535,
        n_int >= 1,
        k_int >= 1,
        lda_dw >= k_int,
        lda_int < _U32_LIMIT,
        ldb_dw >= n_int,
        ldb_int < _U32_LIMIT,
        groups_int >= 1,
        (groups_int - 1) * wg < n_int,
        n_int <= groups_int * wg,
        span_b < _U32_LIMIT,
        (k_int - 1) * ldb_int + groups_int * wg * 4 <= _U32_LIMIT,
        iters_int >= 1,
        (iters_int - 1) * ku < k_int,
        k_int <= iters_int * ku,
        wgx_int >= 0,
        wgx_int < groups_int,
        wgy_int >= 0,
        wgy_int < m_int,
        tid_int >= 0,
        tid_int < wg,
        a_int >= 0,
        a_int + cap_a <= _U64_LIMIT,
        b_int >= 0,
        b_int + span_b <= _U64_LIMIT,
        c_int >= 0,
        c_int + cap_c <= _U64_LIMIT,
    ]
    pre_bv = [(lda_sym.bv & 3) == 0, (ldb_sym.bv & 3) == 0, z3.ULT(tid_bv, wg)]
    pre_texts = [
        f"1 <= wgsize == {wg} <= 1024, k_unroll == {ku}, 1 <= m <= 65535, n >= 1, k >= 1",
        "4 | lda_bytes, 4*k <= lda_bytes < 2^32; 4 | ldb_bytes, 4*n <= ldb_bytes < 2^32",
        f"groups = cdiv(n, {wg}), (k-1)*ldb_bytes + 4*n < 2^32, (k-1)*ldb_bytes + groups*{wg}*4 <= 2^32",
        "0 <= wgid_x < groups, 0 <= wgid_y < m, 0 <= tid_x < wgsize",
        "a_ptr + m*lda_bytes <= 2^64, b_ptr + ((k-1)*ldb_bytes + 4*n) <= 2^64, c_ptr + 4*m*n <= 2^64",
    ]
    buffers = {
        "a": BufferSpec("a", a_int, a64, cap_a, row_stride_int=lda_int, row_index_int=wgy_int),
        "b": BufferSpec("b", b_int, b64, span_b),
        "c": BufferSpec("c", c_int, c64, cap_c, row_stride_int=4 * n_int, row_index_int=wgy_int),
    }
    return KernelVerifyContext(
        kernel_key="gemm_v1",
        target=target,
        compiled=compiled,
        physical_program=pp,
        compile_options=opts,
        precondition_texts=pre_texts,
        pre_int=pre_int,
        pre_bv=pre_bv,
        witness_vars_int={
            "m": m_int,
            "n": n_int,
            "k": k_int,
            "lda_bytes": lda_int,
            "ldb_bytes": ldb_int,
            "groups": groups_int,
            "wgid_x": wgx_int,
            "wgid_y": wgy_int,
            "tid_x": tid_int,
        },
        kernarg_vals={
            "a": (a_lo, a_hi),
            "b": (b_lo, b_hi),
            "c": (c_lo, c_hi),
            "m": (m_sym, None),
            "n": (n_sym, None),
            "k": (k_sym, None),
            "lda_bytes": (lda_sym, None),
            "ldb_bytes": (ldb_sym, None),
        },
        wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
        tid_val=tid_sym,
        tid_bv=tid_bv,
        buffers=buffers,
        total_iters_int=iters_int,
        loop_step_k=ku,
        allow_mubuf_suppression={"b", "c"},
    )


def gemm_v2(z3: Any, *, target: str) -> KernelVerifyContext:
    from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma

    kdef = build_gemm_v2_lds_mfma(target=target)
    compiled, pp = _compile_physical(kdef)
    opts = {"target": target, "wgsize": 256, "tile": [64, 64, 32], "insert_hazards": True, "verify_waits": True}

    a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
    b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
    c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "c")
    mt, nt, ki = z3.Ints("m_tiles n_tiles k_iters")
    m_int, n_int, stride_int = 64 * mt, 64 * nt, 64 * ki
    wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")

    m_sym = _make_scalar_sym(z3, "m", m_int, aligned_mod=64)
    n_sym = _make_scalar_sym(z3, "n", n_int, aligned_mod=64)
    ki_sym = _make_scalar_sym(z3, "k_iters", ki)
    stride_sym = _make_scalar_sym(z3, "stride_bytes", stride_int, aligned_mod=64)
    wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
    wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
    tid_sym, tid_bv, tid_int = _make_tid_sym(z3, 256)

    cap_a = m_int * stride_int
    cap_b = n_int * stride_int
    cap_c = m_int * n_int * 4
    pre_int = [
        mt >= 1,
        mt <= 65535,
        nt >= 1,
        ki >= 1,
        stride_int < (1 << 23),
        n_int < (1 << 23),
        cap_a < _U32_LIMIT,
        cap_b < _U32_LIMIT,
        cap_c < _U32_LIMIT,
        wgx_int >= 0,
        wgx_int < nt,
        wgy_int >= 0,
        wgy_int < mt,
        tid_int >= 0,
        tid_int < 256,
        a_int >= 0,
        a_int + cap_a <= _U64_LIMIT,
        b_int >= 0,
        b_int + cap_b <= _U64_LIMIT,
        c_int >= 0,
        c_int + cap_c <= _U64_LIMIT,
    ]
    pre_bv = [
        (m_sym.bv & 63) == 0,
        (n_sym.bv & 63) == 0,
        (stride_sym.bv & 63) == 0,
        z3.ULT(stride_sym.bv, 1 << 23),
        z3.ULT(n_sym.bv, 1 << 23),
        z3.ULT(tid_bv, 256),
    ]
    pre_texts = [
        "wgsize == 256, tile == (64, 64, 32), lds_bytes == 8192",
        "m = 64*mt, n = 64*nt, k = 32*k_iters, stride_bytes = 2*k = 64*k_iters; mt, nt, k_iters >= 1; mt <= 65535",
        "stride_bytes < 2^23 and n < 2^23 (signed 24-bit multiply exactness)",
        "m*stride_bytes < 2^32, n*stride_bytes < 2^32, 4*m*n < 2^32",
        "0 <= wgid_x < nt, 0 <= wgid_y < mt, 0 <= tid_x < 256",
        "a_ptr + m*stride_bytes <= 2^64, b_ptr + n*stride_bytes <= 2^64, c_ptr + 4*m*n <= 2^64",
    ]
    buffers = {
        "a": BufferSpec("a", a_int, a64, cap_a),
        "b": BufferSpec("b", b_int, b64, cap_b),
        "c": BufferSpec("c", c_int, c64, cap_c),
    }
    return KernelVerifyContext(
        kernel_key="gemm_v2",
        target=target,
        compiled=compiled,
        physical_program=pp,
        compile_options=opts,
        precondition_texts=pre_texts,
        pre_int=pre_int,
        pre_bv=pre_bv,
        witness_vars_int={
            "m_tiles": mt,
            "n_tiles": nt,
            "k_iters": ki,
            "wgid_x": wgx_int,
            "wgid_y": wgy_int,
            "tid_x": tid_int,
        },
        kernarg_vals={
            "a": (a_lo, a_hi),
            "b": (b_lo, b_hi),
            "c": (c_lo, c_hi),
            "m": (m_sym, None),
            "n": (n_sym, None),
            "k_iters": (ki_sym, None),
            "stride_bytes": (stride_sym, None),
        },
        wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
        tid_val=tid_sym,
        tid_bv=tid_bv,
        buffers=buffers,
        total_iters_int=ki,
    )


def gemm_v3(z3: Any, *, target: str) -> KernelVerifyContext:
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db

    kdef = build_gemm_v3_swizzle_db(target=target)
    compiled, pp = _compile_physical(kdef)
    opts = {"target": target, "wgsize": 256, "tile": [128, 128, 64], "insert_hazards": True, "verify_waits": True}

    a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
    b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
    c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "c")
    mt, nt, kp = z3.Ints("m_tiles n_tiles k_pairs")
    m_int, n_int, stride_int = 128 * mt, 128 * nt, 256 * kp
    wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")

    m_sym = _make_scalar_sym(z3, "m", m_int, aligned_mod=128)
    n_sym = _make_scalar_sym(z3, "n", n_int, aligned_mod=128)
    kp_sym = _make_scalar_sym(z3, "k_pairs", kp)
    stride_sym = _make_scalar_sym(z3, "stride_bytes", stride_int, aligned_mod=256)
    wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
    wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
    tid_sym, tid_bv, tid_int = _make_tid_sym(z3, 256)

    cap_a = m_int * stride_int
    cap_b = n_int * stride_int
    cap_c = m_int * n_int * 4
    pre_int = [
        mt >= 1,
        mt <= 65535,
        nt >= 1,
        kp >= 1,
        stride_int < (1 << 23),
        n_int < (1 << 23),
        cap_a < _U32_LIMIT,
        cap_b < _U32_LIMIT,
        cap_c < _U32_LIMIT,
        wgx_int >= 0,
        wgx_int < nt,
        wgy_int >= 0,
        wgy_int < mt,
        tid_int >= 0,
        tid_int < 256,
        a_int >= 0,
        a_int + cap_a <= _U64_LIMIT,
        b_int >= 0,
        b_int + cap_b <= _U64_LIMIT,
        c_int >= 0,
        c_int + cap_c <= _U64_LIMIT,
    ]
    pre_bv = [
        (m_sym.bv & 127) == 0,
        (n_sym.bv & 127) == 0,
        (stride_sym.bv & 255) == 0,
        z3.ULT(stride_sym.bv, 1 << 23),
        z3.ULT(n_sym.bv, 1 << 23),
        z3.ULT(tid_bv, 256),
    ]
    pre_texts = [
        "wgsize == 256, tile == (128, 128, 64), double-buffered lds_bytes == 65536",
        "m = 128*mt, n = 128*nt, k = 128*k_pairs, stride_bytes = 2*k = 256*k_pairs; mt, nt, k_pairs >= 1; mt <= 65535",
        "stride_bytes < 2^23 and n < 2^23 (signed 24-bit multiply exactness)",
        "m*stride_bytes < 2^32, n*stride_bytes < 2^32, 4*m*n < 2^32",
        "0 <= wgid_x < nt, 0 <= wgid_y < mt, 0 <= tid_x < 256",
        "a_ptr + m*stride_bytes <= 2^64, b_ptr + n*stride_bytes <= 2^64, c_ptr + 4*m*n <= 2^64",
    ]
    buffers = {
        "a": BufferSpec("a", a_int, a64, cap_a),
        "b": BufferSpec("b", b_int, b64, cap_b),
        "c": BufferSpec("c", c_int, c64, cap_c),
    }
    return KernelVerifyContext(
        kernel_key="gemm_v3",
        target=target,
        compiled=compiled,
        physical_program=pp,
        compile_options=opts,
        precondition_texts=pre_texts,
        pre_int=pre_int,
        pre_bv=pre_bv,
        witness_vars_int={
            "m_tiles": mt,
            "n_tiles": nt,
            "k_pairs": kp,
            "wgid_x": wgx_int,
            "wgid_y": wgy_int,
            "tid_x": tid_int,
        },
        kernarg_vals={
            "a": (a_lo, a_hi),
            "b": (b_lo, b_hi),
            "c": (c_lo, c_hi),
            "m": (m_sym, None),
            "n": (n_sym, None),
            "k_pairs": (kp_sym, None),
            "stride_bytes": (stride_sym, None),
        },
        wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
        tid_val=tid_sym,
        tid_bv=tid_bv,
        buffers=buffers,
        total_iters_int=kp,
    )


def gemm_v4(z3: Any, *, target: str) -> KernelVerifyContext:
    from kernels.gemm_v4_fp8_splitk import build_gemm_fp8_splitk

    wg = 256
    kdef = build_gemm_fp8_splitk(target=target)
    compiled, pp = _compile_physical(kdef)
    opts = {"target": target, "wgsize": wg, "insert_hazards": True, "verify_waits": True}

    a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
    b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
    p_lo, p_hi, p64, p_int = _make_ptr_pair(z3, "partial")
    m_tiles, n_tiles, split_k, k_steps = z3.Ints("m_tiles n_tiles split_k k_steps_per_split")
    wgx_int, wgy_int, wgz_int = z3.Ints("wgid_x wgid_y wgid_z")
    m_int = 64 * m_tiles
    n_int = 64 * n_tiles
    k_bytes_int = 32 * split_k * k_steps

    m_sym = _make_scalar_sym(z3, "m", m_int, aligned_mod=64)
    n_sym = _make_scalar_sym(z3, "n", n_int, aligned_mod=64)
    ks_sym = _make_scalar_sym(z3, "k_steps_per_split", k_steps)
    kb_sym = _make_scalar_sym(z3, "k_bytes", k_bytes_int, aligned_mod=32)
    wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
    wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
    wgz_sym = _make_scalar_sym(z3, "wgid_z", wgz_int)
    tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

    cap_a = m_int * k_bytes_int
    cap_b = n_int * k_bytes_int
    cap_p = split_k * m_int * n_int * 4
    pre_int = [
        m_tiles >= 1,
        m_tiles <= 65535,
        n_tiles >= 1,
        n_tiles <= 65535,
        split_k >= 1,
        split_k <= 65535,
        k_steps >= 1,
        k_bytes_int < _U32_LIMIT,
        cap_a < _U32_LIMIT,
        cap_b < _U32_LIMIT,
        cap_p < _U32_LIMIT,
        wgx_int >= 0,
        wgx_int < n_tiles,
        wgy_int >= 0,
        wgy_int < m_tiles,
        wgz_int >= 0,
        wgz_int < split_k,
        tid_int >= 0,
        tid_int < wg,
        a_int >= 0,
        a_int + cap_a <= _U64_LIMIT,
        b_int >= 0,
        b_int + cap_b <= _U64_LIMIT,
        p_int >= 0,
        p_int + cap_p <= _U64_LIMIT,
    ]
    pre_bv = [
        (m_sym.bv & 63) == 0,
        (n_sym.bv & 63) == 0,
        (kb_sym.bv & 31) == 0,
        z3.UGT(m_sym.bv, 0),
        z3.UGT(n_sym.bv, 0),
        z3.UGT(kb_sym.bv, 0),
        z3.ULT(tid_bv, wg),
    ]
    pre_texts = [
        "wgsize == 256, m == 64*m_tiles, n == 64*n_tiles, k_bytes == 32*split_k*k_steps_per_split",
        "1 <= m_tiles, n_tiles, split_k <= 65535, k_steps_per_split >= 1",
        "m*k_bytes < 2^32, n*k_bytes < 2^32, split_k*m*n*4 < 2^32",
        "0 <= wgid_x < n_tiles, 0 <= wgid_y < m_tiles, 0 <= wgid_z < split_k, 0 <= tid_x < 256",
        "a + m*k_bytes <= 2^64, b + n*k_bytes <= 2^64, partial + split_k*m*n*4 <= 2^64",
    ]
    buffers = {
        "a": BufferSpec("a", a_int, a64, cap_a),
        "b": BufferSpec("b", b_int, b64, cap_b),
        "partial": BufferSpec("partial", p_int, p64, cap_p, row_stride_int=m_int * n_int * 4, row_index_int=wgz_int),
    }
    return KernelVerifyContext(
        kernel_key="gemm_v4",
        target=target,
        compiled=compiled,
        physical_program=pp,
        compile_options=opts,
        precondition_texts=pre_texts,
        pre_int=pre_int,
        pre_bv=pre_bv,
        witness_vars_int={
            "m_tiles": m_tiles,
            "n_tiles": n_tiles,
            "split_k": split_k,
            "k_steps_per_split": k_steps,
            "wgid_x": wgx_int,
            "wgid_y": wgy_int,
            "wgid_z": wgz_int,
            "tid_x": tid_int,
        },
        kernarg_vals={
            "a": (a_lo, a_hi),
            "b": (b_lo, b_hi),
            "partial": (p_lo, p_hi),
            "m": (m_sym, None),
            "n": (n_sym, None),
            "k_steps_per_split": (ks_sym, None),
            "k_bytes": (kb_sym, None),
        },
        wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym, "wgid_z": wgz_sym},
        tid_val=tid_sym,
        tid_bv=tid_bv,
        buffers=buffers,
        total_iters_int=k_steps,
    )


def gemm_v5(z3: Any, *, target: str, cfg: Any = None, grouped: bool = False) -> KernelVerifyContext:
    from kernels.gemm_v5_tiled import GemmV5Config, build_gemm_v5_grouped, build_gemm_v5_tiled

    from dataclasses import asdict

    cfg = GemmV5Config(target=target) if cfg is None else cfg
    if not isinstance(cfg, GemmV5Config) or cfg.target != target:
        raise ValueError("expected a GEMM v5 configuration matching the verification target")
    if cfg.split_k != 1 or cfg.epilogue != "none" or cfg.out_dtype != "fp32" or cfg.xcd_swizzle is not None:
        raise ValueError("GEMM v5 address contract requires unsplit FP32 output without epilogue or XCD remapping")
    wg = cfg.wgsize
    kdef = build_gemm_v5_grouped(cfg) if grouped else build_gemm_v5_tiled(cfg)
    compiled, pp = _compile_physical(kdef)
    opts = {**asdict(cfg), "wgsize": wg}

    a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
    b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
    c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "c")
    m_tiles, n_tiles, k_tiles, iters_int = z3.Ints("m_tiles n_tiles k_tiles v5_iters")
    wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")
    m_int = cfg.tile_m * m_tiles
    n_int = cfg.tile_n * n_tiles
    stride_int = cfg.row_bytes * k_tiles

    m_sym = _make_scalar_sym(z3, "m", m_int, aligned_mod=cfg.tile_m)
    n_sym = _make_scalar_sym(z3, "n", n_int, aligned_mod=cfg.tile_n)
    kt_sym = _make_scalar_sym(z3, "k_tiles", k_tiles)
    sb_sym = _make_scalar_sym(z3, "stride_bytes", stride_int, aligned_mod=cfg.row_bytes)
    wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
    wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
    tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

    cap_a = m_int * stride_int
    cap_b = n_int * stride_int
    cap_c = m_int * n_int * 4
    pre_int = [
        m_tiles >= 1,
        m_tiles <= 65535,
        n_tiles >= 1,
        n_tiles <= 65535,
        k_tiles >= 1,
        z3.Or(
            z3.And(k_tiles == 1, iters_int == 1),
            z3.And(
                k_tiles >= 2,
                iters_int >= 1,
                2 * (iters_int - 1) < k_tiles - 1,
                k_tiles - 1 <= 2 * iters_int,
            ),
        ) if cfg.double_buffer else iters_int == k_tiles,
        cap_a < _U32_LIMIT,
        cap_b < _U32_LIMIT,
        cap_c < _U32_LIMIT,
        stride_int < (1 << 23),
        n_int * 4 < (1 << 23),
        wgx_int >= 0,
        wgx_int < n_tiles,
        wgy_int >= 0,
        wgy_int < m_tiles,
        tid_int >= 0,
        tid_int < wg,
        a_int >= 0,
        a_int + cap_a <= _U64_LIMIT,
        b_int >= 0,
        b_int + cap_b <= _U64_LIMIT,
        c_int >= 0,
        c_int + cap_c <= _U64_LIMIT,
    ]
    pre_bv = [
        (m_sym.bv & (cfg.tile_m - 1)) == 0,
        (n_sym.bv & (cfg.tile_n - 1)) == 0,
        (sb_sym.bv & (cfg.row_bytes - 1)) == 0,
        z3.ULT(sb_sym.bv, 1 << 23),
        z3.ULT(n_sym.bv, 1 << 21),
        z3.ULT(tid_bv, wg),
    ]
    pre_texts = [
        f"wgsize == {wg}, tile == ({cfg.tile_m}, {cfg.tile_n}, {cfg.tile_k}), double_buffer == {cfg.double_buffer}",
        f"m == {cfg.tile_m}*m_tiles, n == {cfg.tile_n}*n_tiles, stride_bytes == {cfg.row_bytes}*k_tiles",
        "1 <= m_tiles, n_tiles <= 65535",
        "k_tiles >= 1, stride_bytes < 2^23, 4*n < 2^23, m*stride < 2^32, n*stride < 2^32, m*n*4 < 2^32",
        f"0 <= wgid_x < n_tiles, 0 <= wgid_y < m_tiles, 0 <= tid_x < {wg}",
        "a + m*stride <= 2^64, b + n*stride <= 2^64, c + m*n*4 <= 2^64",
    ]
    buffers = {
        "a": BufferSpec("a", a_int, a64, cap_a),
        "b": BufferSpec("b", b_int, b64, cap_b),
        "c": BufferSpec("c", c_int, c64, cap_c),
    }
    extra_args, witnesses, bindings = {}, {}, {}
    if grouped:
        opts["grouped"] = True
        lo, hi, ptr, base = _make_ptr_pair(z3, "tile_experts")
        count, expert = z3.Ints("num_experts expert")
        extra_args["tile_experts"] = (lo, hi)
        witnesses.update(num_experts=count, expert=expert)
        bindings["tile_experts"] = _make_scalar_sym(z3, "expert", expert)
        buffers["tile_experts"] = BufferSpec("tile_experts", base, ptr, 4 * m_tiles)
        buffers["b"] = BufferSpec("b", b_int, b64, count * cap_b)
        pre_int.extend([
            count >= 1, count <= _U32_LIMIT, expert >= 0, expert < count,
            base >= 0, base + 4 * m_tiles <= _U64_LIMIT, b_int + count * cap_b <= _U64_LIMIT,
        ])
        pre_texts.extend([
            "1 <= num_experts <= 2^32, 0 <= tile_experts[i] < num_experts for every M tile",
            "tile_experts + 4*m_tiles <= 2^64, b + num_experts*n*stride <= 2^64",
        ])
    if cfg.input_dtype == "mxfp4":
        for key, rows in (("scale_a", m_int), ("scale_b", n_int)):
            lo, hi, ptr, base = _make_ptr_pair(z3, key)
            size = rows * k_tiles * 4
            buffers[key] = BufferSpec(key, base, ptr, size)
            extra_args[key] = (lo, hi)
            pre_int.extend([base >= 0, base + size <= _U64_LIMIT])
        pre_texts.append("scale_a + 4*m*k_tiles <= 2^64, scale_b + 4*n*k_tiles <= 2^64")
    return KernelVerifyContext(
        kernel_key="gemm_v5",
        target=target,
        compiled=compiled,
        physical_program=pp,
        compile_options=opts,
        precondition_texts=pre_texts,
        pre_int=pre_int,
        pre_bv=pre_bv,
        smem_value_bindings=bindings,
        witness_vars_int={
            **witnesses,
            "m_tiles": m_tiles,
            "n_tiles": n_tiles,
            "k_tiles": k_tiles,
            "v5_iters": iters_int,
            "wgid_x": wgx_int,
            "wgid_y": wgy_int,
            "tid_x": tid_int,
        },
        kernarg_vals={
            **extra_args,
            "a": (a_lo, a_hi),
            "b": (b_lo, b_hi),
            "c": (c_lo, c_hi),
            "m": (m_sym, None),
            "n": (n_sym, None),
            "k_tiles": (kt_sym, None),
            "stride_bytes": (sb_sym, None),
        },
        wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
        tid_val=tid_sym,
        tid_bv=tid_bv,
        buffers=buffers,
        total_iters_int=iters_int,
        allow_zero_trip_loop=cfg.double_buffer,
    )



def gemm_mxfp4(z3: Any, *, target: str) -> KernelVerifyContext:
    from kernels.gemm_v4_fp8_splitk import build_gemm_mxfp4_cdna4

    kernel = build_gemm_mxfp4_cdna4(target=target)
    compiled, pp = _compile_physical(kernel)
    mt, nt, steps, x, y = z3.Ints("m_tiles n_tiles k_steps wgid_x wgid_y")
    m, n = 16 * mt, 16 * nt
    tid, tid_bv, tid_int = _make_tid_sym(z3, 64)
    pre = [
        mt >= 1, nt >= 1, mt <= 65535, nt <= 65535, steps >= 1,
        x >= 0, x < nt, y >= 0, y < mt, tid_int >= 0, tid_int < 64,
    ]
    sizes = {
        "a": m * steps * 64, "b": n * steps * 64,
        "scale_a": m * steps * 4, "scale_b": n * steps * 4, "c": m * n * 4,
    }
    args, buffers = {}, {}
    for name, size in sizes.items():
        lo, hi, base, address = _make_ptr_pair(z3, name)
        args[name] = (lo, hi)
        buffers[name] = BufferSpec(name, address, base, size)
        pre.extend([size < _U32_LIMIT, address >= 0, address + size <= _U64_LIMIT])
    for name, val in (("m", m), ("n", n), ("k_steps", steps)):
        args[name] = (_make_scalar_sym(z3, name, val), None)
    return KernelVerifyContext(
        kernel_key="gemm_mxfp4", target=target, compiled=compiled, physical_program=pp,
        compile_options={"target": target, "wgsize": 64},
        precondition_texts=[
            "m = 16*m_tiles, n = 16*n_tiles, 1 <= m_tiles,n_tiles <= 65535, k = 128*k_steps > 0",
            "0 <= wgid_x < n_tiles, 0 <= wgid_y < m_tiles, 0 <= tid_x < 64",
            "A and B use k/2 bytes and E8M0 scales use k/32 bytes per row, C uses 4*n bytes per row",
            "each byte count fits u32 and each base plus byte count is at most 2^64",
        ],
        pre_int=pre, pre_bv=[z3.ULT(tid_bv, 64)],
        witness_vars_int={"m_tiles": mt, "n_tiles": nt, "k_steps": steps, "wgid_x": x, "wgid_y": y, "tid_x": tid_int},
        kernarg_vals=args, wgid_vals={"wgid_x": _make_scalar_sym(z3, "wgid_x", x),
                                     "wgid_y": _make_scalar_sym(z3, "wgid_y", y)},
        tid_val=tid, tid_bv=tid_bv, buffers=buffers, total_iters_int=steps,
    )


def splitk_reduce(z3: Any, *, target: str, v5: bool = False, wgsize: int = 256) -> KernelVerifyContext:
    from kernels.gemm_v4_fp8_splitk import build_splitk_reduce
    from kernels.gemm_v5_tiled import build_gemm_v5_splitk_reduce

    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    build = build_gemm_v5_splitk_reduce if v5 else build_splitk_reduce
    compiled, pp = _compile_physical(build(target=target, wgsize=wgsize))
    tid, tid_bv, tid_int = _make_tid_sym(z3, wgsize)
    groups, x, split = z3.Ints("groups wgid_x split_k")
    wg_x = _make_scalar_sym(z3, "wgid_x", x)
    split_sym = _make_scalar_sym(z3, "split_k", split)
    args = {"split_k": (split_sym, None)}
    witness = {"wgid_x": x, "groups": groups, "split_k": split, "tid_x": tid_int}
    pre = []
    if v5:
        m, n = z3.Ints("m n")
        m_sym, n_sym = _make_scalar_sym(z3, "m", m), _make_scalar_sym(z3, "n", n)
        args.update(m=(m_sym, None), n=(n_sym, None))
        pre.extend([m >= 1, n >= 1, n % 2 == 0])
        witness.update(m=m, n=n)
        elems, elems_bv = m * n, m_sym.bv * n_sym.bv
    else:
        elems = z3.Int("total_elems")
        total = _make_scalar_sym(z3, "total_elems", elems)
        args["total_elems"] = (total, None)
        witness["total_elems"] = elems
        elems_bv = total.bv
    pre.extend([
        elems >= 1, split >= 1, 4 * elems * split < _U32_LIMIT,
        (groups - 1) * wgsize < elems, elems <= groups * wgsize, groups * wgsize < _U32_LIMIT,
        0 <= x, x < groups, 0 <= tid_int, tid_int < wgsize,
    ])
    buffers = {}
    for name, size in (("partials" if v5 else "partial", elems * split * 4), ("out", elems * 4)):
        lo, hi, base, addr = _make_ptr_pair(z3, name)
        args[name] = (lo, hi)
        buffers[name] = BufferSpec(name, addr, base, size)
        pre.extend([addr >= 0, addr + size <= _U64_LIMIT])

    return KernelVerifyContext(
        kernel_key="gemm_v5_splitk_reduce" if v5 else "splitk_reduce",
        target=target, compiled=compiled, physical_program=pp,
        compile_options={"target": target, "wgsize": wgsize},
        precondition_texts=[
            "total_elems = m*n, m and n positive, n even" if v5 else "total_elems > 0",
            "split_k >= 1, 4*split_k*total_elems < 2^32, partials and output fit at their 64-bit base addresses",
            f"wgsize = {wgsize}, 0 <= wgid_x < ceil(total_elems/wgsize), 0 <= tid_x < wgsize",
        ],
        pre_int=pre, pre_bv=[z3.ULT(tid_bv, wgsize)],
        witness_vars_int=witness, kernarg_vals=args, wgid_vals={"wgid_x": wg_x},
        tid_val=tid, tid_bv=tid_bv, buffers=buffers, total_iters_int=split,
        lane_guard=(x * wgsize + tid_int < elems, z3.ULT(wg_x.bv * wgsize + tid_bv, elems_bv)),
    )
