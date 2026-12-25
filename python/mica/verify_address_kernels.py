"""Kernel launch-contract `KernelVerifyContext` builders for Z3 address verification.

Split out of `python/mica/verify_address.py` so the core symbolic executor remains
within its shrink-only line ceiling while supporting additional MICA kernels.
"""

from __future__ import annotations

import json
from typing import Any

EXTRA_ADDRESS_KERNELS: tuple[str, ...] = (
    "swiglu",
    "moe_topk_router",
    "gemm_v4",
    "flash_attention",
    "rope",
)


def build_extra_kernel_context(
    z3: Any,
    kernel_key: str,
    *,
    target: str,
    wgsize: int | None = None,
    unroll: int | None = None,
) -> Any:
    """Builds a non-vacuous `KernelVerifyContext` for extracted and added kernels."""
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

    if kernel_key == "vadd":
        from kernels.vadd import build_vadd

        wg = 256 if wgsize is None else wgsize
        kdef = build_vadd(target=target, wgsize=wg)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "insert_hazards": True, "verify_waits": True}

        x_lo, x_hi, x64, x_int = _make_ptr_pair(z3, "x")
        y_lo, y_hi, y64, y_int = _make_ptr_pair(z3, "y")
        z_lo, z_hi, z64, z_int = _make_ptr_pair(z3, "z")
        n_int, groups_int, wgx_int = z3.Ints("n groups wgid_x")
        n_sym = _make_scalar_sym(z3, "n", n_int)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        cap = 4 * n_int
        pre_int = [
            n_int >= 1,
            n_int < (1 << 30),
            groups_int >= 1,
            (groups_int - 1) * wg < n_int,
            n_int <= groups_int * wg,
            groups_int * wg <= (1 << 30),
            wgx_int >= 0,
            wgx_int < groups_int,
            tid_int >= 0,
            tid_int < wg,
            x_int >= 0,
            x_int + cap <= _U64_LIMIT,
            y_int >= 0,
            y_int + cap <= _U64_LIMIT,
            z_int >= 0,
            z_int + cap <= _U64_LIMIT,
        ]
        pre_bv = [z3.UGT(n_sym.bv, 0), z3.ULT(n_sym.bv, 1 << 30), z3.ULT(tid_bv, wg)]
        pre_texts = [
            f"1 <= wgsize == {wg} <= 1024",
            "0 < n < 2^30",
            f"groups = cdiv(n, {wg}) and groups * {wg} <= 2^30",
            "0 <= wgid_x < groups and 0 <= tid_x < wgsize",
            "x_ptr + 4*n <= 2^64, y_ptr + 4*n <= 2^64, z_ptr + 4*n <= 2^64",
        ]
        buffers = {
            "x": BufferSpec("x", x_int, x64, cap),
            "y": BufferSpec("y", y_int, y64, cap),
            "z": BufferSpec("z", z_int, z64, cap),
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
                "n": n_int,
                "groups": groups_int,
                "wgid_x": wgx_int,
                "tid_x": tid_int,
                "x_ptr": x_int,
                "y_ptr": y_int,
                "z_ptr": z_int,
            },
            kernarg_vals={"x": (x_lo, x_hi), "y": (y_lo, y_hi), "z": (z_lo, z_hi), "n": (n_sym, None)},
            wgid_vals={"wgid_x": wgx_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            allow_mubuf_suppression={"x", "y", "z"},
        )

    if kernel_key == "decode_gemv":
        from kernels.decode_gemv import build_decode_gemv

        wg = 256 if wgsize is None else wgsize
        unr = 4 if unroll is None else unroll
        step = wg * unr
        kdef = build_decode_gemv(target=target, wgsize=wg, unroll=unr)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "unroll": unr, "insert_hazards": True, "verify_waits": True}

        x_lo, x_hi, x64, x_int = _make_ptr_pair(z3, "x")
        w_lo, w_hi, w64, w_int = _make_ptr_pair(z3, "w")
        y_lo, y_hi, y64, y_int = _make_ptr_pair(z3, "y")
        m_int, n_int, k_int, iters_int = z3.Ints("m n k k_iters")
        row_bytes_int = 4 * k_int
        wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")

        n_sym = _make_scalar_sym(z3, "n", n_int)
        row_sym = _make_scalar_sym(z3, "row_bytes", row_bytes_int, aligned_mod=4)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        cap_x = m_int * row_bytes_int
        cap_w = n_int * row_bytes_int
        cap_y = m_int * (4 * n_int)
        pre_int = [
            m_int >= 1,
            m_int <= 65535,
            n_int >= 1,
            n_int < (1 << 30),
            k_int >= 1,
            k_int < (1 << 30),
            iters_int >= 1,
            (iters_int - 1) * step < k_int,
            k_int <= iters_int * step,
            iters_int * step <= (1 << 30),
            n_int * wg < _U32_LIMIT,
            wgx_int >= 0,
            wgx_int < n_int,
            wgy_int >= 0,
            wgy_int < m_int,
            tid_int >= 0,
            tid_int < wg,
            x_int >= 0,
            x_int + cap_x <= _U64_LIMIT,
            w_int >= 0,
            w_int + cap_w <= _U64_LIMIT,
            y_int >= 0,
            y_int + cap_y <= _U64_LIMIT,
        ]
        pre_bv = [(row_sym.bv & 3) == 0, z3.UGT(row_sym.bv, 0), z3.ULT(tid_bv, wg)]
        pre_texts = [
            f"wgsize == {wg} (multiple of 64), unroll == {unr}, step == {step}",
            "1 <= m <= 65535, 0 < n < 2^30, 0 < k < 2^30, row_bytes == 4*k",
            f"iters = cdiv(k, {step}), iters * {step} <= 2^30, n * {wg} < 2^32",
            "0 <= wgid_x < n, 0 <= wgid_y < m, 0 <= tid_x < wgsize",
            "x_ptr + m*4*k <= 2^64, w_ptr + n*4*k <= 2^64, y_ptr + 4*m*n <= 2^64",
        ]
        buffers = {
            "x": BufferSpec("x", x_int, x64, cap_x, row_stride_int=row_bytes_int, row_index_int=wgy_int),
            "w": BufferSpec("w", w_int, w64, cap_w, row_stride_int=row_bytes_int, row_index_int=wgx_int),
            "y": BufferSpec(
                "y",
                y_int,
                y64,
                cap_y,
                row_stride_int=4 * n_int,
                row_index_int=wgy_int,
                col_offset_int=4 * wgx_int,
            ),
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
                "k_iters": iters_int,
                "wgid_x": wgx_int,
                "wgid_y": wgy_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "x": (x_lo, x_hi),
                "w": (w_lo, w_hi),
                "y": (y_lo, y_hi),
                "n": (n_sym, None),
                "row_bytes": (row_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=iters_int,
            allow_mubuf_suppression={"x", "w", "y"},
        )

    if kernel_key == "swiglu":
        from kernels.swiglu import build_swiglu

        wg = 256 if wgsize is None else wgsize
        kdef = build_swiglu(target=target, wgsize=wg)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "insert_hazards": True, "verify_waits": True}

        g_lo, g_hi, g64, g_int = _make_ptr_pair(z3, "gate")
        u_lo, u_hi, u64, u_int = _make_ptr_pair(z3, "up")
        o_lo, o_hi, o64, o_int = _make_ptr_pair(z3, "out")
        n_int, groups_int, wgx_int = z3.Ints("n groups wgid_x")
        n_sym = _make_scalar_sym(z3, "n", n_int)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        cap = 4 * n_int
        pre_int = [
            n_int >= 1,
            n_int < (1 << 30),
            groups_int >= 1,
            (groups_int - 1) * wg < n_int,
            n_int <= groups_int * wg,
            groups_int * wg <= (1 << 30),
            wgx_int >= 0,
            wgx_int < groups_int,
            tid_int >= 0,
            tid_int < wg,
            g_int >= 0,
            g_int + cap <= _U64_LIMIT,
            u_int >= 0,
            u_int + cap <= _U64_LIMIT,
            o_int >= 0,
            o_int + cap <= _U64_LIMIT,
        ]
        pre_bv = [z3.UGT(n_sym.bv, 0), z3.ULT(n_sym.bv, 1 << 30), z3.ULT(tid_bv, wg)]
        pre_texts = [
            f"1 <= wgsize == {wg} <= 1024",
            "0 < n < 2^30",
            f"groups = cdiv(n, {wg}) and groups * {wg} <= 2^30",
            "0 <= wgid_x < groups and 0 <= tid_x < wgsize",
            "gate_ptr + 4*n <= 2^64, up_ptr + 4*n <= 2^64, out_ptr + 4*n <= 2^64",
        ]
        buffers = {
            "gate": BufferSpec("gate", g_int, g64, cap),
            "up": BufferSpec("up", u_int, u64, cap),
            "out": BufferSpec("out", o_int, o64, cap),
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
                "n": n_int,
                "groups": groups_int,
                "wgid_x": wgx_int,
                "tid_x": tid_int,
            },
            kernarg_vals={"gate": (g_lo, g_hi), "up": (u_lo, u_hi), "out": (o_lo, o_hi), "n": (n_sym, None)},
            wgid_vals={"wgid_x": wgx_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            allow_mubuf_suppression={"gate", "up", "out"},
        )

    if kernel_key == "moe_topk_router":
        from kernels.moe_topk_router import build_moe_topk_router

        wg = 64
        top_k = 2
        kdef = build_moe_topk_router(target=target, top_k=top_k)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "top_k": top_k, "insert_hazards": True, "verify_waits": True}

        lg_lo, lg_hi, lg64, lg_int = _make_ptr_pair(z3, "logits")
        wt_lo, wt_hi, wt64, wt_int = _make_ptr_pair(z3, "weights")
        id_lo, id_hi, id64, id_int = _make_ptr_pair(z3, "ids")
        tok_int, exp_int, wgx_int = z3.Ints("tokens num_experts wgid_x")
        tok_sym = _make_scalar_sym(z3, "tokens", tok_int)
        exp_sym = _make_scalar_sym(z3, "num_experts", exp_int)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        cap_lg = tok_int * exp_int * 4
        cap_wt = tok_int * (top_k * 4)
        cap_id = tok_int * (top_k * 4)
        pre_int = [
            tok_int >= 1,
            tok_int <= 65535,
            exp_int >= 1,
            exp_int <= 64,
            wgx_int >= 0,
            wgx_int < tok_int,
            tid_int >= 0,
            tid_int < wg,
            lg_int >= 0,
            lg_int + cap_lg <= _U64_LIMIT,
            wt_int >= 0,
            wt_int + cap_wt <= _U64_LIMIT,
            id_int >= 0,
            id_int + cap_id <= _U64_LIMIT,
        ]
        pre_bv = [z3.UGT(exp_sym.bv, 0), z3.ULE(exp_sym.bv, 64), z3.ULT(tid_bv, wg)]
        pre_texts = [
            "wgsize == 64, top_k == 2",
            "1 <= tokens <= 65535, 1 <= num_experts <= 64",
            "0 <= wgid_x < tokens and 0 <= tid_x < 64",
            "logits + 4*tokens*num_experts <= 2^64, weights + 8*tokens <= 2^64, ids + 8*tokens <= 2^64",
        ]
        buffers = {
            "logits": BufferSpec("logits", lg_int, lg64, cap_lg, row_stride_int=4 * exp_int, row_index_int=wgx_int),
            "weights": BufferSpec("weights", wt_int, wt64, cap_wt, row_stride_int=top_k * 4, row_index_int=wgx_int),
            "ids": BufferSpec("ids", id_int, id64, cap_id, row_stride_int=top_k * 4, row_index_int=wgx_int),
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
                "tokens": tok_int,
                "num_experts": exp_int,
                "wgid_x": wgx_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "logits": (lg_lo, lg_hi),
                "weights": (wt_lo, wt_hi),
                "ids": (id_lo, id_hi),
                "tokens": (tok_sym, None),
                "num_experts": (exp_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            allow_mubuf_suppression={"logits"},
        )

    if kernel_key == "gemm_v4":
        from kernels.gemm_v4_fp8_splitk import build_gemm_fp8_splitk

        wg = 256
        kdef = build_gemm_fp8_splitk(target=target)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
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

    if kernel_key == "flash_attention":
        from kernels.flash_attention import build_flash_attention

        wg = 64
        head_dim = 64
        row_bytes = head_dim * 4
        kdef = build_flash_attention(target=target, head_dim=head_dim, causal=False)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "head_dim": head_dim, "insert_hazards": True, "verify_waits": True}

        q_lo, q_hi, q64, q_int = _make_ptr_pair(z3, "q")
        k_lo, k_hi, k64, k_int = _make_ptr_pair(z3, "k")
        v_lo, v_hi, v64, v_int = _make_ptr_pair(z3, "v")
        o_lo, o_hi, o64, o_int = _make_ptr_pair(z3, "out")
        bh_int, sq_int, skv_int, wgx_int, wgy_int = z3.Ints("batch_heads seq_q seq_kv wgid_x wgid_y")
        sq_sym = _make_scalar_sym(z3, "seq_q", sq_int)
        skv_sym = _make_scalar_sym(z3, "seq_kv", skv_int)
        scale_sym = SymVal(bv=z3.BitVec("scale", 32), opaque=True)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        cap_q = bh_int * sq_int * row_bytes
        cap_kv = bh_int * skv_int * row_bytes
        pre_int = [
            bh_int >= 1,
            bh_int <= 65535,
            sq_int >= 1,
            sq_int <= 65535,
            skv_int >= 1,
            bh_int * sq_int < _U32_LIMIT,
            bh_int * skv_int < _U32_LIMIT,
            skv_int * row_bytes < _U32_LIMIT,
            wgx_int >= 0,
            wgx_int < sq_int,
            wgy_int >= 0,
            wgy_int < bh_int,
            tid_int >= 0,
            tid_int < wg,
            q_int >= 0,
            q_int + cap_q <= _U64_LIMIT,
            k_int >= 0,
            k_int + cap_kv <= _U64_LIMIT,
            v_int >= 0,
            v_int + cap_kv <= _U64_LIMIT,
            o_int >= 0,
            o_int + cap_q <= _U64_LIMIT,
        ]
        pre_bv = [z3.UGT(sq_sym.bv, 0), z3.UGT(skv_sym.bv, 0), z3.ULT(tid_bv, wg)]
        pre_texts = [
            "wgsize == 64, head_dim == 64, row_bytes == 256, causal == False",
            "1 <= batch_heads <= 65535, 1 <= seq_q <= 65535, seq_kv >= 1",
            "batch_heads * seq_kv < 2^32, seq_kv * 256 < 2^32",
            "0 <= wgid_x < seq_q, 0 <= wgid_y < batch_heads, 0 <= tid_x < 64",
            "q/out + BH*Sq*256 <= 2^64, k/v + BH*Skv*256 <= 2^64",
        ]
        buffers = {
            "q": BufferSpec("q", q_int, q64, cap_q),
            "k": BufferSpec("k", k_int, k64, cap_kv),
            "v": BufferSpec("v", v_int, v64, cap_kv),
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
                "batch_heads": bh_int,
                "seq_q": sq_int,
                "seq_kv": skv_int,
                "wgid_x": wgx_int,
                "wgid_y": wgy_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "q": (q_lo, q_hi),
                "k": (k_lo, k_hi),
                "v": (v_lo, v_hi),
                "out": (o_lo, o_hi),
                "seq_q": (sq_sym, None),
                "seq_kv": (skv_sym, None),
                "scale": (scale_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=skv_int,
        )

    if kernel_key == "rope":
        from kernels.rope import build_rope

        wg = 64
        kdef = build_rope(target=target, wgsize=wg)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": wg, "insert_hazards": True, "verify_waits": True}

        x_lo, x_hi, x64, x_int = _make_ptr_pair(z3, "x")
        c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "cos")
        s_lo, s_hi, s64, s_int = _make_ptr_pair(z3, "sin")
        o_lo, o_hi, o64, o_int = _make_ptr_pair(z3, "out")
        tok_int, nh_int, half_int, iters_int = z3.Ints("tokens num_heads half_dim rope_iters")
        hd_int = 2 * half_int
        wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")

        nh_sym = _make_scalar_sym(z3, "num_heads", nh_int)
        hd_sym = _make_scalar_sym(z3, "head_dim", hd_int, aligned_mod=2)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

        cap_x = tok_int * nh_int * hd_int * 4
        cap_c = tok_int * half_int * 4
        pre_int = [
            tok_int >= 1,
            tok_int <= 65535,
            nh_int >= 1,
            nh_int <= 65535,
            half_int >= 1,
            half_int <= 128,
            iters_int >= 1,
            iters_int <= 2,
            (iters_int - 1) * wg < half_int,
            half_int <= iters_int * wg,
            wgx_int >= 0,
            wgx_int < nh_int,
            wgy_int >= 0,
            wgy_int < tok_int,
            tid_int >= 0,
            tid_int < wg,
            x_int >= 0,
            x_int + cap_x <= _U64_LIMIT,
            c_int >= 0,
            c_int + cap_c <= _U64_LIMIT,
            s_int >= 0,
            s_int + cap_c <= _U64_LIMIT,
            o_int >= 0,
            o_int + cap_x <= _U64_LIMIT,
        ]
        pre_bv = [
            (hd_sym.bv & 1) == 0,
            z3.UGT(hd_sym.bv, 0),
            z3.ULE(hd_sym.bv, 256),
            z3.ULT(tid_bv, wg),
        ]
        pre_texts = [
            "wgsize == 64, 1 <= tokens <= 65535, 1 <= num_heads <= 65535",
            "1 <= half_dim <= 128, head_dim == 2 * half_dim",
            "1 <= iters <= 2, (iters - 1) * 64 < half_dim <= iters * 64",
            "0 <= wgid_x < num_heads, 0 <= wgid_y < tokens, 0 <= tid_x < 64",
            "x/out + T*H*D*4 <= 2^64, cos/sin + T*(D/2)*4 <= 2^64",
        ]
        buffers = {
            "x": BufferSpec("x", x_int, x64, cap_x),
            "cos": BufferSpec("cos", c_int, c64, cap_c),
            "sin": BufferSpec("sin", s_int, s64, cap_c),
            "out": BufferSpec("out", o_int, o64, cap_x),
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
                "tokens": tok_int,
                "num_heads": nh_int,
                "half_dim": half_int,
                "rope_iters": iters_int,
                "wgid_x": wgx_int,
                "wgid_y": wgy_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "x": (x_lo, x_hi),
                "cos": (c_lo, c_hi),
                "sin": (s_lo, s_hi),
                "out": (o_lo, o_hi),
                "num_heads": (nh_sym, None),
                "head_dim": (hd_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=iters_int,
            allow_mubuf_suppression={"x", "cos", "sin", "out"},
        )

    raise ValueError(f"unknown extra kernel_key {kernel_key!r}")
