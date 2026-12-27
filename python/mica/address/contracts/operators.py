"""Launch contracts for vector, reduction and attention kernels."""

from __future__ import annotations

from typing import Any

from mica.address.contracts.common import (
    _compile_physical,
    _make_ptr_pair,
    _make_scalar_sym,
    _make_tid_sym,
)
from mica.address.model import BufferSpec, KernelVerifyContext, SymVal, _U32_LIMIT, _U64_LIMIT


def vadd(z3: Any, *, target: str, wgsize: int | None = None) -> KernelVerifyContext:
    from kernels.vadd import build_vadd

    wg = 256 if wgsize is None else wgsize
    kdef = build_vadd(target=target, wgsize=wg)
    compiled, pp = _compile_physical(kdef)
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
        kernel_key="vadd",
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


def decode_gemv(
    z3: Any, *, target: str, wgsize: int | None = None, unroll: int | None = None, dtype: str = "fp32",
) -> KernelVerifyContext:
    from kernels.decode_gemv import build_decode_gemv

    wg = 256 if wgsize is None else wgsize
    unr = 4 if unroll is None else unroll
    packed = dtype == "bf16x2"
    step = wg * unr * (2 if packed else 1)
    kdef = build_decode_gemv(target=target, wgsize=wg, unroll=unr, dtype=dtype)
    width = 4 if dtype == "fp32" else 2
    limit = _U32_LIMIT // width
    compiled, pp = _compile_physical(kdef)
    opts = {"target": target, "wgsize": wg, "unroll": unr, "insert_hazards": True, "verify_waits": True}

    if dtype != "fp32":
        opts["dtype"] = dtype

    x_lo, x_hi, x64, x_int = _make_ptr_pair(z3, "x")
    w_lo, w_hi, w64, w_int = _make_ptr_pair(z3, "w")
    y_lo, y_hi, y64, y_int = _make_ptr_pair(z3, "y")
    m_int, n_int, k_int, iters_int = z3.Ints("m n k k_iters")
    row_bytes_int = width * k_int
    wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")

    n_sym = _make_scalar_sym(z3, "n", n_int)
    row_sym = _make_scalar_sym(z3, "row_bytes", row_bytes_int, aligned_mod=width)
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
        k_int < limit,
        iters_int >= 1,
        (iters_int - 1) * step < k_int,
        k_int <= iters_int * step,
        iters_int * step <= limit,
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
    pre_bv = [(row_sym.bv & (width - 1)) == 0, z3.UGT(row_sym.bv, 0), z3.ULT(tid_bv, wg)]
    pre_texts = [
        f"wgsize == {wg} (multiple of 64), unroll == {unr}, step == {step}",
        f"1 <= m <= 65535, 0 < n < 2^30, 0 < k < {limit}, row_bytes == {width}*k",
        f"iters = cdiv(k, {step}), iters * {step} <= {limit}, n * {wg} < 2^32",
        "0 <= wgid_x < n, 0 <= wgid_y < m, 0 <= tid_x < wgsize",
        f"x_ptr + m*{width}*k <= 2^64, w_ptr + n*{width}*k <= 2^64, y_ptr + 4*m*n <= 2^64",
    ]
    if packed:
        pre_int.append(k_int % 2 == 0)
        pre_texts.append("k is even")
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
        kernel_key="decode_gemv",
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


def swiglu(z3: Any, *, target: str, wgsize: int | None = None) -> KernelVerifyContext:
    from kernels.swiglu import build_swiglu

    wg = 256 if wgsize is None else wgsize
    kdef = build_swiglu(target=target, wgsize=wg)
    compiled, pp = _compile_physical(kdef)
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
        kernel_key="swiglu",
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


def moe_topk_router(z3: Any, *, target: str) -> KernelVerifyContext:
    from kernels.moe_topk_router import build_moe_topk_router

    wg = 64
    top_k = 2
    kdef = build_moe_topk_router(target=target, top_k=top_k)
    compiled, pp = _compile_physical(kdef)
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
        kernel_key="moe_topk_router",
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


def flash_attention(z3: Any, *, target: str, head_dim: int = 64, causal: bool = False) -> KernelVerifyContext:
    from kernels.flash_attention import build_flash_attention

    wg = 64
    row_bytes = head_dim * 4
    kdef = build_flash_attention(target=target, head_dim=head_dim, causal=causal)
    compiled, pp = _compile_physical(kdef)
    opts = {"target": target, "wgsize": wg, "head_dim": head_dim, "causal": causal, "insert_hazards": True, "verify_waits": True}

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
        f"wgsize == 64, head_dim == {head_dim}, row_bytes == {row_bytes}, causal == {causal}",
        "1 <= batch_heads <= 65535, 1 <= seq_q <= 65535, seq_kv >= 1",
        f"batch_heads * seq_kv < 2^32, seq_kv * {row_bytes} < 2^32",
        "0 <= wgid_x < seq_q, 0 <= wgid_y < batch_heads, 0 <= tid_x < 64",
        f"q/out + BH*Sq*{row_bytes} <= 2^64, k/v + BH*Skv*{row_bytes} <= 2^64",
    ]
    buffers = {
        "q": BufferSpec("q", q_int, q64, cap_q),
        "k": BufferSpec("k", k_int, k64, cap_kv),
        "v": BufferSpec("v", v_int, v64, cap_kv),
        "out": BufferSpec("out", o_int, o64, cap_q),
    }
    return KernelVerifyContext(
        kernel_key="flash_attention",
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
        total_iters_int=z3.If(wgx_int + 1 < skv_int, wgx_int + 1, skv_int) if causal else skv_int,
    )


def flash_attention_mfma(
    z3: Any, *, target: str, head_dim: int = 64, causal: bool = False, gqa_ratio: int = 1, double_buffer: bool = True,
) -> KernelVerifyContext:
    from dataclasses import asdict
    from kernels.flash_attention import FlashAttnMfmaConfig, build_flash_attention_mfma

    cfg = FlashAttnMfmaConfig(
        head_dim=head_dim, causal=causal, gqa_ratio=gqa_ratio, double_buffer=double_buffer, target=target,
    )
    wg, in_row_bytes, out_row_bytes = cfg.wgsize, head_dim * 2, head_dim * 4
    compiled, pp = _compile_physical(build_flash_attention_mfma(cfg))
    opts = {**asdict(cfg), "wgsize": wg, "insert_hazards": True, "verify_waits": True}

    q_lo, q_hi, q64, q_int = _make_ptr_pair(z3, "q")
    k_lo, k_hi, k64, k_int = _make_ptr_pair(z3, "k")
    v_lo, v_hi, v64, v_int = _make_ptr_pair(z3, "v")
    o_lo, o_hi, o64, o_int = _make_ptr_pair(z3, "out")
    bh_kv_int, sq_int, skv_int, q_blocks_int, kv_tiles_int, iters_int, wgx_int, wgy_int = z3.Ints(
        "bh_kv seq_q seq_kv q_blocks kv_tiles fam_iters wgid_x wgid_y"
    )
    bh_int = gqa_ratio * bh_kv_int
    sq_sym, skv_sym = _make_scalar_sym(z3, "seq_q", sq_int), _make_scalar_sym(z3, "seq_kv", skv_int)
    scale_sym = SymVal(bv=z3.BitVec("scale", 32), opaque=True)
    wgx_sym, wgy_sym = _make_scalar_sym(z3, "wgid_x", wgx_int), _make_scalar_sym(z3, "wgid_y", wgy_int)
    tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

    cap_q, cap_o, cap_kv = bh_int * sq_int * in_row_bytes, bh_int * sq_int * out_row_bytes, bh_kv_int * skv_int * in_row_bytes
    kv_limit_int = z3.If(wgx_int * 64 + 64 < skv_int, wgx_int * 64 + 64, skv_int) if causal else skv_int
    iter_rel = (
        z3.Or(
            z3.And(kv_tiles_int == 1, iters_int == 1),
            z3.And(kv_tiles_int >= 2, iters_int >= 1, 2 * (iters_int - 1) < kv_tiles_int - 1, kv_tiles_int - 1 <= 2 * iters_int),
        )
        if double_buffer
        else iters_int == kv_tiles_int
    )
    pre_int = [
        bh_kv_int >= 1, bh_int <= 65535, sq_int >= 1, skv_int >= 1,
        q_blocks_int >= 1, q_blocks_int <= 65535, (q_blocks_int - 1) * 64 < sq_int, sq_int <= q_blocks_int * 64,
        kv_tiles_int >= 1, (kv_tiles_int - 1) * 16 < kv_limit_int, kv_limit_int <= kv_tiles_int * 16, iter_rel,
        q_blocks_int * 64 * out_row_bytes < _U32_LIMIT, kv_tiles_int * 16 * in_row_bytes < _U32_LIMIT,
        (skv_int + 15) * in_row_bytes < _U32_LIMIT,
        wgx_int >= 0, wgx_int < q_blocks_int, wgy_int >= 0, wgy_int < bh_int, tid_int >= 0, tid_int < wg,
        q_int >= 0, q_int + cap_q <= _U64_LIMIT, k_int >= 0, k_int + cap_kv <= _U64_LIMIT,
        v_int >= 0, v_int + cap_kv <= _U64_LIMIT, o_int >= 0, o_int + cap_o <= _U64_LIMIT,
    ]
    pre_bv = [z3.UGT(sq_sym.bv, 0), z3.UGT(skv_sym.bv, 0), z3.ULT(tid_bv, wg)]
    pre_texts = [
        f"wgsize == 256, head_dim == {head_dim}, causal == {causal}, gqa_ratio == {gqa_ratio}, double_buffer == {double_buffer}",
        f"1 <= batch_heads <= 65535, batch_heads == {gqa_ratio} * batch_kv_heads",
        f"seq_q >= 1, seq_kv >= 1, cdiv(seq_q, 64) <= 65535, cdiv(seq_q, 64)*64*{out_row_bytes} < 2^32, (seq_kv+15)*{in_row_bytes} < 2^32",
        "0 <= wgid_x < cdiv(seq_q, 64), 0 <= wgid_y < batch_heads, 0 <= tid_x < 256",
        "all 4 buffers fit within 2^64",
    ]
    buffers = {
        "q": BufferSpec("q", q_int, q64, cap_q), "k": BufferSpec("k", k_int, k64, cap_kv),
        "v": BufferSpec("v", v_int, v64, cap_kv), "out": BufferSpec("out", o_int, o64, cap_o),
    }
    return KernelVerifyContext(
        kernel_key="flash_attention_mfma", target=target, compiled=compiled, physical_program=pp,
        compile_options=opts, precondition_texts=pre_texts, pre_int=pre_int, pre_bv=pre_bv,
        witness_vars_int={
            "bh_kv": bh_kv_int, "seq_q": sq_int, "seq_kv": skv_int, "q_blocks": q_blocks_int,
            "kv_tiles": kv_tiles_int, "fam_iters": iters_int, "wgid_x": wgx_int, "wgid_y": wgy_int, "tid_x": tid_int,
        },
        kernarg_vals={
            "q": (q_lo, q_hi), "k": (k_lo, k_hi), "v": (v_lo, v_hi), "out": (o_lo, o_hi),
            "seq_q": (sq_sym, None), "seq_kv": (skv_sym, None), "scale": (scale_sym, None),
        },
        wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym}, tid_val=tid_sym, tid_bv=tid_bv,
        buffers=buffers, allow_mubuf_suppression={"q", "k", "v", "out"},
        total_iters_int=iters_int, allow_zero_trip_loop=double_buffer,
    )


def rope(z3: Any, *, target: str) -> KernelVerifyContext:
    from kernels.rope import build_rope

    wg = 64
    kdef = build_rope(target=target, wgsize=wg)
    compiled, pp = _compile_physical(kdef)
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
        kernel_key="rope",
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


def rmsnorm(z3: Any, *, target: str, wgsize: int | None = None) -> KernelVerifyContext:
    from kernels.rmsnorm import build_rmsnorm

    wg = 256 if wgsize is None else wgsize
    kdef = build_rmsnorm(target=target, wgsize=wg)
    compiled, pp = _compile_physical(kdef)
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
        kernel_key="rmsnorm",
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


def paged_attention(
    z3: Any, *, target: str, gqa_ratio: int = 1, block_size: int = 16,
    head_dim: int = 64, dtype: str = "fp32", use_dpp: bool = True, page_loop: bool = True,
    split_kv: int = 1, merge: bool = False,
) -> KernelVerifyContext:
    if merge:
        return _paged_merge(z3, target, head_dim, split_kv)
    from kernels.paged_attention import build_paged_attention

    wg = 64
    row_bytes = head_dim * (4 if dtype == "fp32" else 2)
    config = dict(target=target, head_dim=head_dim, block_size=block_size, gqa_ratio=gqa_ratio,
                  dtype=dtype, use_dpp=use_dpp, page_loop=page_loop, split_kv=split_kv)
    kdef = build_paged_attention(**config)
    compiled, pp = _compile_physical(kdef)
    opts = dict(config, wgsize=wg)

    q_lo, q_hi, q64, q_int = _make_ptr_pair(z3, "q")
    k_lo, k_hi, k64, k_int = _make_ptr_pair(z3, "k_cache")
    v_lo, v_hi, v64, v_int = _make_ptr_pair(z3, "v_cache")
    bt_lo, bt_hi, bt64, bt_int = _make_ptr_pair(z3, "block_tables")
    cl_lo, cl_hi, cl64, cl_int = _make_ptr_pair(z3, "context_lens")
    o_lo, o_hi, o64, o_int = _make_ptr_pair(z3, "out")

    ns_int, nh_int, mb_int, nb_int = z3.Ints("num_seqs num_heads max_blocks num_blocks")
    ctx_int, pblk_int, wgx_int, wgy_int = z3.Ints("ctx_len phys_blk wgid_x wgid_y")
    nh_sym = _make_scalar_sym(z3, "num_heads", nh_int)
    nkh_int = z3.Int("num_kv_heads")
    nkh_sym = _make_scalar_sym(z3, "num_kv_heads", nkh_int)
    mb_sym = _make_scalar_sym(z3, "max_blocks", mb_int)
    scale_sym = SymVal(bv=z3.BitVec("scale", 32), opaque=True)
    ctx_sym = _make_scalar_sym(z3, "ctx_len", ctx_int)
    pblk_sym = _make_scalar_sym(z3, "phys_blk", pblk_int)
    wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
    wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
    tid_sym, tid_bv, tid_int = _make_tid_sym(z3, wg)

    wz = z3.Int("wgid_z")
    cap_out = ns_int * nh_int * split_kv * (head_dim + (2 if split_kv > 1 else 0)) * 4
    cap_q = ns_int * nh_int * row_bytes
    cap_kv = nb_int * nkh_int * block_size * row_bytes
    cap_bt = ns_int * mb_int * 4
    cap_cl = ns_int * 4
    pre_int = [
        ns_int >= 1,
        ns_int <= 65535,
        nh_int >= 1,
        nh_int <= 65535,
        mb_int >= 1,
        mb_int <= 65535,
        mb_int * block_size < _U32_LIMIT,
        nh_int == nkh_int * gqa_ratio,
        nkh_int >= 1,
        # Implied by 0 <= wgid_x < num_heads = num_kv_heads * gqa_ratio.
        # Expose the quotient bound before multiplying by the physical block.
        wgx_int / gqa_ratio >= 0,
        wgx_int / gqa_ratio < nkh_int,
        nb_int >= 1,
        ns_int * nh_int < _U32_LIMIT,
        ns_int * mb_int * 4 < _U32_LIMIT,
        nb_int * nkh_int * block_size < _U32_LIMIT,
        wz >= 0, wz < split_kv,
        ctx_int >= (0 if page_loop else 1),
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
        o_int + cap_out <= _U64_LIMIT,
    ]
    pre_bv = [z3.UGT(nh_sym.bv, 0), z3.ULT(nh_sym.bv, 65536), z3.ULT(tid_bv, wg)]
    pre_texts = [
        f"wgsize == 64, head_dim == {head_dim}, block_size == {block_size}, gqa_ratio == {gqa_ratio}",
        "num_heads == num_kv_heads * gqa_ratio, max_blocks * block_size < 2^32",
        "1 <= num_seqs, num_heads, max_blocks <= 65535, num_blocks >= 1",
        "0 <= wgid_x / gqa_ratio < num_kv_heads",
        f"host invariant: {0 if page_loop else 1} <= context_lens[seq] <= max_blocks * block_size",
        f"0 <= wgid_z < split_kv == {split_kv}, input dtype == {dtype}",
        "host invariant: 0 <= block_tables[seq, b] < num_blocks for 0 <= b*block_size < context_lens[seq]",
        "num_seqs*num_heads < 2^32, num_seqs*max_blocks*4 < 2^32, num_blocks*num_kv_heads*block_size < 2^32",
        "all 6 buffer allocations fit in 64-bit address space (base + cap <= 2^64)",
    ]
    buffers = {
        "q": BufferSpec("q", q_int, q64, cap_q),
        "k_cache": BufferSpec("k_cache", k_int, k64, cap_kv),
        "v_cache": BufferSpec("v_cache", v_int, v64, cap_kv),
        "block_tables": BufferSpec("block_tables", bt_int, bt64, cap_bt),
        "context_lens": BufferSpec("context_lens", cl_int, cl64, cap_cl),
        "out": BufferSpec("out", o_int, o64, cap_out),
    }
    return KernelVerifyContext(
        kernel_key="paged_attention",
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
            "num_kv_heads": nkh_int,
            "max_blocks": mb_int,
            "num_blocks": nb_int,
            "ctx_len": ctx_int,
            "phys_blk": pblk_int,
            "wgid_x": wgx_int,
            "wgid_z": wz,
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
        wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym, "wgid_z": _make_scalar_sym(z3, "wgid_z", wz)},
        tid_val=tid_sym,
        tid_bv=tid_bv,
        buffers=buffers,
        total_iters_int=ctx_int,
        smem_value_bindings={"context_lens": ctx_sym, "block_tables": pblk_sym},
    )


def _paged_merge(z3, target, head_dim, split_kv):
    from kernels.paged_attention import build_paged_attention_merge

    opts = dict(target=target, head_dim=head_dim, split_kv=split_kv)
    compiled, pp = _compile_physical(build_paged_attention_merge(**opts))
    s, h, x, y = z3.Ints("num_seqs num_heads wgid_x wgid_y")
    lane, tid, i = _make_tid_sym(z3, 64)
    pre = [1 <= s, s <= 65535, 1 <= h, h <= 65535, x >= 0, x < h, y >= 0, y < s, i >= 0, i < 64]
    buffers, args = {}, {"num_heads": (_make_scalar_sym(z3, "num_heads", h), None)}
    for key, words in (("partials", split_kv * (head_dim + 2)), ("out", head_dim)):
        lo, hi, ptr, base = _make_ptr_pair(z3, key)
        cap = s * h * words * 4
        pre.extend([base >= 0, base + cap <= _U64_LIMIT])
        buffers[key] = BufferSpec(key, base, ptr, cap)
        args[key] = (lo, hi)
    return KernelVerifyContext(
        kernel_key="paged_attention", target=target, compiled=compiled, physical_program=pp,
        compile_options=dict(opts, merge=True, wgsize=64), pre_int=pre, pre_bv=[z3.ULT(tid, 64)],
        precondition_texts=["grid (H,S,1) with 1 <= S,H <= 65535 and Wave64",
                            f"FP32 partials[S,H,{split_kv},{head_dim+2}] and out[S,H,{head_dim}] fit u64"],
        witness_vars_int={"num_seqs": s, "num_heads": h, "wgid_x": x, "wgid_y": y, "tid_x": i},
        kernarg_vals=args, wgid_vals={"wgid_x": _make_scalar_sym(z3, "wgid_x", x),
                                     "wgid_y": _make_scalar_sym(z3, "wgid_y", y)},
        tid_val=lane, tid_bv=tid, buffers=buffers, total_iters_int=z3.IntVal(split_kv),
    )
