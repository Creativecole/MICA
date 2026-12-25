"""Extended launch-contract `KernelVerifyContext` builders for Z3 address verification.

Covers `gemm_v1` (moved out of `verify_address.py` for line-budget headroom) plus
`rmsnorm`, `paged_attention`, and `gemm_v5` so all 13 MICA kernels are verified.
"""

from __future__ import annotations

import json
from typing import Any

EXTRA2_ADDRESS_KERNELS: tuple[str, ...] = (
    "rmsnorm",
    "paged_attention",
    "gemm_v5",
)


def build_extra2_kernel_context(
    z3: Any,
    kernel_key: str,
    *,
    target: str,
    wgsize: int | None = None,
    k_unroll: int | None = None,
) -> Any:
    """Builds non-vacuous `KernelVerifyContext` specs for `gemm_v1`, `rmsnorm`, `paged_attention`, and `gemm_v5`."""
    from mica import compile as mica_compile
    from mica.verify_address import (
        BufferSpec,
        KernelVerifyContext,
        SymVal,
        _U32_LIMIT,
        _U64_LIMIT,
        _make_ptr_pair,
        _make_scalar_sym,
        _make_tid_sym,
    )
    from mica.verify_artifact import ensure_repo_on_syspath

    ensure_repo_on_syspath()

    if kernel_key == "gemm_v1":
        from kernels.gemm_v1_naive import build_gemm_v1_naive

        wg = 256 if wgsize is None else wgsize
        ku = 4 if k_unroll is None else k_unroll
        kdef = build_gemm_v1_naive(target=target, wgsize=wg, k_unroll=ku)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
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
            kernel_key=kernel_key,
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

    if kernel_key == "rmsnorm":
        from kernels.rmsnorm import build_rmsnorm

        wg = 256 if wgsize is None else wgsize
        kdef = build_rmsnorm(target=target, wgsize=wg)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "insert_hazards": True, "verify_waits": True}

        x_lo, x_hi, x64, x_int = _make_ptr_pair(z3, "x")
        w_lo, w_hi, w64, w_int = _make_ptr_pair(z3, "weight")
        y_lo, y_hi, y64, y_int = _make_ptr_pair(z3, "y")
        rows_int, hidden_int, iters_int, wgx_int = z3.Ints("rows hidden rms_iters wgid_x")
        rows_sym = _make_scalar_sym(z3, "rows", rows_int)
        hid_sym = _make_scalar_sym(z3, "hidden", hidden_int)
        eps_sym = SymVal(bv=z3.BitVec("eps", 32), opaque=True)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        row_bytes = 4 * hidden_int
        cap_xy = rows_int * row_bytes
        cap_w = row_bytes
        pre_int = [
            rows_int >= 1,
            rows_int <= 65535,
            hidden_int >= 1,
            hidden_int < (1 << 30),
            iters_int >= 1,
            (iters_int - 1) * wg < hidden_int,
            hidden_int <= iters_int * wg,
            iters_int * wg <= (1 << 30),
            wgx_int >= 0,
            wgx_int < rows_int,
            tid_int >= 0,
            tid_int < wg,
            x_int >= 0,
            x_int + cap_xy <= _U64_LIMIT,
            w_int >= 0,
            w_int + cap_w <= _U64_LIMIT,
            y_int >= 0,
            y_int + cap_xy <= _U64_LIMIT,
        ]
        pre_bv = [z3.UGT(hid_sym.bv, 0), z3.ULT(hid_sym.bv, 1 << 30), z3.ULT(tid_bv, wg)]
        pre_texts = [
            f"wgsize == {wg}, 1 <= rows <= 65535, 1 <= hidden < 2^30",
            f"iters = cdiv(hidden, {wg}), iters * {wg} <= 2^30",
            "0 <= wgid_x < rows and 0 <= tid_x < wgsize",
            "x/y + rows*4*hidden <= 2^64, weight + 4*hidden <= 2^64",
        ]
        buffers = {
            "x": BufferSpec("x", x_int, x64, cap_xy, row_stride_int=row_bytes, row_index_int=wgx_int),
            "weight": BufferSpec("weight", w_int, w64, cap_w),
            "y": BufferSpec("y", y_int, y64, cap_xy, row_stride_int=row_bytes, row_index_int=wgx_int),
        }
        return KernelVerifyContext(
            kernel_key=kernel_key,
            target=target,
            compiled=compiled,
            physical_program=pp,
            compile_options=opts,
            precondition_texts=pre_texts,
            pre_int=pre_int,
            pre_bv=pre_bv,
            witness_vars_int={
                "rows": rows_int,
                "hidden": hidden_int,
                "rms_iters": iters_int,
                "wgid_x": wgx_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "x": (x_lo, x_hi),
                "weight": (w_lo, w_hi),
                "y": (y_lo, y_hi),
                "rows": (rows_sym, None),
                "hidden": (hid_sym, None),
                "eps": (eps_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=iters_int,
            loop_iters_list=[iters_int, iters_int],
            allow_mubuf_suppression={"x", "weight", "y"},
        )

    if kernel_key == "paged_attention":
        from kernels.paged_attention import build_paged_attention

        wg = 64
        head_dim = 64
        block_size = 16
        row_bytes = head_dim * 4
        kdef = build_paged_attention(target=target, head_dim=head_dim, block_size=block_size, gqa_ratio=1)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "head_dim": head_dim, "block_size": block_size, "gqa_ratio": 1}

        q_lo, q_hi, q64, q_int = _make_ptr_pair(z3, "q")
        k_lo, k_hi, k64, k_int = _make_ptr_pair(z3, "k_cache")
        v_lo, v_hi, v64, v_int = _make_ptr_pair(z3, "v_cache")
        bt_lo, bt_hi, bt64, bt_int = _make_ptr_pair(z3, "block_tables")
        cl_lo, cl_hi, cl64, cl_int = _make_ptr_pair(z3, "context_lens")
        o_lo, o_hi, o64, o_int = _make_ptr_pair(z3, "out")

        ns_int, nh_int, mb_int, nb_int = z3.Ints("num_seqs num_heads max_blocks num_blocks")
        ctx_int, pblk_int, wgx_int, wgy_int = z3.Ints("ctx_len phys_blk wgid_x wgid_y")
        nh_sym = _make_scalar_sym(z3, "num_heads", nh_int)
        nkh_sym = _make_scalar_sym(z3, "num_kv_heads", nh_int)
        mb_sym = _make_scalar_sym(z3, "max_blocks", mb_int)
        scale_sym = SymVal(bv=z3.BitVec("scale", 32), opaque=True)
        ctx_sym = _make_scalar_sym(z3, "ctx_len", ctx_int)
        pblk_sym = _make_scalar_sym(z3, "phys_blk", pblk_int)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        cap_q = ns_int * nh_int * row_bytes
        cap_kv = nb_int * nh_int * block_size * row_bytes
        cap_bt = ns_int * mb_int * 4
        cap_cl = ns_int * 4
        pre_int = [
            ns_int >= 1,
            ns_int <= 65535,
            nh_int >= 1,
            nh_int <= 65535,
            mb_int >= 1,
            mb_int <= 65535,
            nb_int >= 1,
            ns_int * nh_int < _U32_LIMIT,
            ns_int * mb_int * 4 < _U32_LIMIT,
            nb_int * nh_int * block_size < _U32_LIMIT,
            ctx_int >= 1,
            ctx_int <= mb_int * block_size,
            pblk_int >= 0,
            pblk_int < nb_int,
            wgx_int >= 0,
            wgx_int < nh_int,
            wgy_int >= 0,
            wgy_int < ns_int,
            tid_int >= 0,
            tid_int < wg,
            q_int >= 0,
            q_int + cap_q <= _U64_LIMIT,
            k_int >= 0,
            k_int + cap_kv <= _U64_LIMIT,
            v_int >= 0,
            v_int + cap_kv <= _U64_LIMIT,
            bt_int >= 0,
            bt_int + cap_bt <= _U64_LIMIT,
            cl_int >= 0,
            cl_int + cap_cl <= _U64_LIMIT,
            o_int >= 0,
            o_int + cap_q <= _U64_LIMIT,
        ]
        pre_bv = [z3.UGT(nh_sym.bv, 0), z3.ULT(nh_sym.bv, 65536), z3.ULT(tid_bv, wg)]
        pre_texts = [
            "wgsize == 64, head_dim == 64, block_size == 16, gqa_ratio == 1",
            "1 <= num_seqs, num_heads, max_blocks <= 65535, num_blocks >= 1",
            "host invariant: 1 <= context_lens[seq] <= max_blocks * 16",
            "host invariant: 0 <= block_tables[seq, b] < num_blocks",
            "num_seqs*num_heads < 2^32, num_seqs*max_blocks*4 < 2^32, num_blocks*num_kv_heads*16 < 2^32",
            "all 6 buffer allocations fit in 64-bit address space (base + cap <= 2^64)",
        ]
        buffers = {
            "q": BufferSpec("q", q_int, q64, cap_q),
            "k_cache": BufferSpec("k_cache", k_int, k64, cap_kv),
            "v_cache": BufferSpec("v_cache", v_int, v64, cap_kv),
            "block_tables": BufferSpec("block_tables", bt_int, bt64, cap_bt),
            "context_lens": BufferSpec("context_lens", cl_int, cl64, cap_cl),
            "out": BufferSpec("out", o_int, o64, cap_q),
        }
        return KernelVerifyContext(
            kernel_key=kernel_key,
            target=target,
            compiled=compiled,
            physical_program=pp,
            compile_options=opts,
            precondition_texts=pre_texts,
            pre_int=pre_int,
            pre_bv=pre_bv,
            witness_vars_int={
                "num_seqs": ns_int,
                "num_heads": nh_int,
                "max_blocks": mb_int,
                "num_blocks": nb_int,
                "ctx_len": ctx_int,
                "phys_blk": pblk_int,
                "wgid_x": wgx_int,
                "wgid_y": wgy_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "q": (q_lo, q_hi),
                "k_cache": (k_lo, k_hi),
                "v_cache": (v_lo, v_hi),
                "block_tables": (bt_lo, bt_hi),
                "context_lens": (cl_lo, cl_hi),
                "out": (o_lo, o_hi),
                "num_heads": (nh_sym, None),
                "num_kv_heads": (nkh_sym, None),
                "max_blocks": (mb_sym, None),
                "scale": (scale_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=ctx_int,
            smem_value_bindings={"context_lens": ctx_sym, "block_tables": pblk_sym},
        )

    if kernel_key == "gemm_v5":
        from kernels.gemm_v5_tiled import GemmV5Config, build_gemm_v5_tiled

        cfg = GemmV5Config(target=target)
        wg = cfg.wgsize
        kdef = build_gemm_v5_tiled(cfg)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "tile": [cfg.tile_m, cfg.tile_n, cfg.tile_k], "double_buffer": cfg.double_buffer}

        a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
        b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
        c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "c")
        m_tiles, n_tiles, k_tiles, iters_int = z3.Ints("m_tiles n_tiles k_tiles v5_iters")
        wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")
        m_int = cfg.tile_m * m_tiles
        n_int = cfg.tile_n * n_tiles
        stride_int = 2 * cfg.tile_k * k_tiles

        m_sym = _make_scalar_sym(z3, "m", m_int, aligned_mod=cfg.tile_m)
        n_sym = _make_scalar_sym(z3, "n", n_int, aligned_mod=cfg.tile_n)
        kt_sym = _make_scalar_sym(z3, "k_tiles", k_tiles)
        sb_sym = _make_scalar_sym(z3, "stride_bytes", stride_int, aligned_mod=2 * cfg.tile_k)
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
            ),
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
            (sb_sym.bv & (2 * cfg.tile_k - 1)) == 0,
            z3.ULT(sb_sym.bv, 1 << 23),
            z3.ULT(n_sym.bv, 1 << 21),
            z3.ULT(tid_bv, wg),
        ]
        pre_texts = [
            f"wgsize == {wg}, tile == ({cfg.tile_m}, {cfg.tile_n}, {cfg.tile_k}), double_buffer == True",
            "m == 128*m_tiles, n == 128*n_tiles, stride_bytes == 128*k_tiles, 1 <= m_tiles, n_tiles <= 65535",
            "k_tiles >= 1, stride_bytes < 2^23, 4*n < 2^23, m*stride < 2^32, n*stride < 2^32, m*n*4 < 2^32",
            "0 <= wgid_x < n_tiles, 0 <= wgid_y < m_tiles, 0 <= tid_x < 256",
            "a + m*stride <= 2^64, b + n*stride <= 2^64, c + m*n*4 <= 2^64",
        ]
        buffers = {
            "a": BufferSpec("a", a_int, a64, cap_a),
            "b": BufferSpec("b", b_int, b64, cap_b),
            "c": BufferSpec("c", c_int, c64, cap_c),
        }
        return KernelVerifyContext(
            kernel_key=kernel_key,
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
                "k_tiles": k_tiles,
                "v5_iters": iters_int,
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
                "k_tiles": (kt_sym, None),
                "stride_bytes": (sb_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=iters_int,
            allow_zero_trip_loop=True,
        )

    raise ValueError(f"unknown extra2 kernel_key {kernel_key!r}")
