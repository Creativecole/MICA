"""PagedAttention decode kernel with GQA support and online softmax for Wave64."""

from __future__ import annotations

import math

from mica.dsl import Args, Builder, KernelDef
from mica.ops import O
from mica.primitives import wave_reduce_sum

_LOG2E = math.log2(math.e)


def paged_attention_grid(
    num_seqs: int,
    num_heads: int,
    head_dim: int,
) -> tuple[int, int, int]:
    """One Wave64 per `(head, seq)`. Currently requires `head_dim == 64`."""
    if min(num_seqs, num_heads) <= 0:
        raise ValueError("paged_attention requires positive num_seqs and num_heads")
    if head_dim != 64:
        raise ValueError("paged_attention requires head_dim == 64")
    if num_heads > 65535 or num_seqs > 65535:
        raise ValueError("grid dimensions exceed 16-bit limit")
    return num_heads, num_seqs, 1


def build_paged_attention(
    *,
    target: str = "gfx942",
    head_dim: int = 64,
    block_size: int = 16,
    gqa_ratio: int = 1,
) -> KernelDef:
    """Build native `paged_attn_f32` for KV cache `[num_blocks, H_kv, B, D]`."""
    if head_dim != 64:
        raise ValueError("paged_attention requires head_dim == 64")
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError("block_size must be a positive power of 2")
    if gqa_ratio <= 0 or (gqa_ratio & (gqa_ratio - 1)) != 0:
        raise ValueError("gqa_ratio must be a positive power of 2")
    block_shift = block_size.bit_length() - 1
    gqa_shift = gqa_ratio.bit_length() - 1
    row_bytes = head_dim * 4
    args = Args(
        q="ptr",
        k_cache="ptr",
        v_cache="ptr",
        block_tables="ptr",
        context_lens="ptr",
        out="ptr",
        num_heads="u32",
        num_kv_heads="u32",
        max_blocks="u32",
        scale="f32",
    )

    def body(b: Builder) -> None:
        (
            q_ptr,
            k_ptr,
            v_ptr,
            bt_ptr,
            ctx_ptr,
            out_ptr,
            num_heads,
            num_kv_heads,
            max_blocks,
            scale,
        ) = b.load_args()
        assert b.wgid_x is not None and b.wgid_y is not None

        def ptr_add_64(tag: str, ptr, elem_idx, pitch):
            lo, hi = b.s(f"{tag}_lo"), b.s(f"{tag}_hi")
            base = b.s(f"{tag}_base", dwords=2, align=2)
            b.emit(O.s_mul_i32(lo, elem_idx, pitch))
            b.emit(O.s_mul_hi_u32(hi, elem_idx, pitch))
            b.emit(O.s_add_u32(base.slice(0, 1), ptr.slice(0, 1), lo))
            b.emit(O.s_addc_u32(base.slice(1, 1), ptr.slice(1, 1), hi))
            return base

        head = b.wgid_x
        seq = b.wgid_y
        kv_head = b.s("kv_head")
        b.emit(O.s_lshr_b32(kv_head, head, gqa_shift))

        q_row_idx = b.s("q_row_idx")
        b.emit(O.s_mul_i32(q_row_idx, seq, num_heads))
        b.emit(O.s_add_u32(q_row_idx, q_row_idx, head))
        rq = b.make_buffer_rsrc("rq", ptr_add_64("q", q_ptr, q_row_idx, row_bytes), row_bytes)
        ro = b.make_buffer_rsrc("ro", ptr_add_64("o", out_ptr, q_row_idx, row_bytes), row_bytes)

        # Load context_len[seq] via scalar SMEM load.
        ctx_off = b.s("ctx_off")
        b.emit(O.s_lshl_b32(ctx_off, seq, 2))
        ctx_len = b.s("ctx_len")
        b.emit("s_load_dword", dsts=[ctx_len], srcs=[ctx_ptr, ctx_off])
        b.wait(ctx_len)

        max_blk_b = b.s("max_blk_bytes")
        b.emit(O.s_lshl_b32(max_blk_b, max_blocks, 2))
        bt_row_base = ptr_add_64("bt_row", bt_ptr, seq, max_blk_b)

        lane_off = b.tid_x << 2
        q_reg = b.V.f32()
        b.emit(O.buffer_load(q_reg, lane_off, rq))
        b.wait(q_reg)

        acc = b.V.f32(0.0)
        m_i = b.V.f32(-1.0e30)
        l_i = b.V.f32(0.0)
        log2e = b.V.f32(_LOG2E)
        pos = b.s("pos")
        b.emit(O.s_mov_b32(pos, 0))
        left = b.s("left")
        b.emit(O.s_sub_u32(left, ctx_len, 1))
        done_lbl = ".L_pa_done"
        b.emit("s_cmp_eq_u32", srcs=[ctx_len, 0])
        b.emit("s_cbranch_scc1", srcs=[done_lbl])

        loop_lbl = b.label(".L_pa_kv")
        log_blk = b.s("log_blk")
        b.emit(O.s_lshr_b32(log_blk, pos, block_shift))
        blk_off = b.s("blk_off")
        b.emit(O.s_and_b32(blk_off, pos, block_size - 1))
        bt_off = b.s("bt_off")
        b.emit(O.s_lshl_b32(bt_off, log_blk, 2))
        phys_blk = b.s("phys_blk")
        b.emit("s_load_dword", dsts=[phys_blk], srcs=[bt_row_base, bt_off])
        b.wait(phys_blk)

        # kv_row = ((phys_blk * num_kv_heads + kv_head) * block_size + blk_off)
        kv_row = b.s("kv_row")
        b.emit(O.s_mul_i32(kv_row, phys_blk, num_kv_heads))
        b.emit(O.s_add_u32(kv_row, kv_row, kv_head))
        b.emit(O.s_lshl_b32(kv_row, kv_row, block_shift))
        b.emit(O.s_add_u32(kv_row, kv_row, blk_off))

        rk = b.make_buffer_rsrc("rk", ptr_add_64("k", k_ptr, kv_row, row_bytes), row_bytes)
        rv = b.make_buffer_rsrc("rv", ptr_add_64("v", v_ptr, kv_row, row_bytes), row_bytes)
        k_reg = b.V.f32()
        v_reg = b.V.f32()
        b.emit(O.buffer_load(k_reg, lane_off, rk))
        b.emit(O.buffer_load(v_reg, lane_off, rv))
        b.wait(k_reg)

        prod = b.V.f32()
        b.emit(O.v_mul_f32(prod, q_reg, k_reg))
        qk = wave_reduce_sum(b, prod)
        b.emit(O.v_mul_f32(qk, qk, scale))

        m_new = b.V.f32()
        b.emit(O.v_max_f32(m_new, m_i, qk))
        d_m = b.V.f32()
        b.emit(O.v_sub_f32(d_m, m_i, m_new))
        b.emit(O.v_mul_f32(d_m, d_m, log2e))
        alpha = b.V.f32()
        b.emit(O.v_exp_f32(alpha, d_m))

        d_q = b.V.f32()
        b.emit(O.v_sub_f32(d_q, qk, m_new))
        b.emit(O.v_mul_f32(d_q, d_q, log2e))
        p_val = b.V.f32()
        b.emit(O.v_exp_f32(p_val, d_q))

        b.emit(O.v_fma_f32(l_i, l_i, alpha, p_val))
        b.wait(v_reg)
        b.emit(O.v_mul_f32(acc, acc, alpha))
        b.emit(O.v_fma_f32(acc, p_val, v_reg, acc))
        b.emit(O.v_mov_b32(m_i, m_new))

        b.emit(O.s_add_u32(pos, pos, 1))
        b.emit(O.s_sub_u32(left, left, 1))
        b.emit("s_cbranch_scc0", srcs=[loop_lbl])

        b.label(done_lbl)
        inv_l = b.V.f32()
        b.emit(O.v_rcp_f32(inv_l, l_i))
        out_v = b.V.f32()
        b.emit(O.v_mul_f32(out_v, acc, inv_l))
        b.emit(O.buffer_store(out_v, lane_off, ro))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        "paged_attn_f32",
        args,
        body,
        wgsize=64,
        target=target,
        workgroup_ids=(True, True, False),
    )
