"""Online-softmax FP32 FlashAttention (causal and non-causal) for Wave64."""

from __future__ import annotations

import math

from mica.dsl import Args, Builder, KernelDef
from mica.ops import O
from mica.primitives import wave_reduce_sum

_LOG2E = math.log2(math.e)


def flash_attention_grid(
    batch_heads: int,
    seq_q: int,
    seq_kv: int,
    head_dim: int,
) -> tuple[int, int, int]:
    """One Wave64 per `(q_idx, batch_head)`. Require `head_dim` in `(64, 128)`."""
    if min(batch_heads, seq_q, seq_kv) <= 0:
        raise ValueError("flash_attention requires positive batch_heads, seq_q, seq_kv")
    if head_dim not in (64, 128):
        raise ValueError("flash_attention supports head_dim in (64, 128)")
    if seq_q > 65535 or batch_heads > 65535:
        raise ValueError("grid dimensions exceed 16-bit limit")
    if batch_heads * seq_kv >= 1 << 32 or seq_kv * head_dim * 4 >= 1 << 32:
        raise ValueError("KV row index or descriptor byte count exceeds 32 bits")
    return seq_q, batch_heads, 1


def build_flash_attention(
    *,
    target: str = "gfx942",
    head_dim: int = 64,
    causal: bool = False,
) -> KernelDef:
    """Build native online-softmax FlashAttention for Q `[BH,Sq,D]`, K/V `[BH,Skv,D]`."""
    if head_dim not in (64, 128):
        raise ValueError("head_dim must be 64 or 128")
    elems_per_lane = head_dim // 64
    row_bytes = head_dim * 4
    name = "flash_attn_causal_f32" if causal else "flash_attn_f32"
    args = Args(
        q="ptr",
        k="ptr",
        v="ptr",
        out="ptr",
        seq_q="u32",
        seq_kv="u32",
        scale="f32",
    )

    def body(b: Builder) -> None:
        q_ptr, k_ptr, v_ptr, out_ptr, seq_q, seq_kv, scale = b.load_args()
        assert b.wgid_x is not None and b.wgid_y is not None

        def ptr_add_64(tag: str, ptr, row_idx, pitch):
            lo, hi = b.s(f"{tag}_lo"), b.s(f"{tag}_hi")
            base = b.s(f"{tag}_base", dwords=2, align=2)
            b.emit(O.s_mul_i32(lo, row_idx, pitch))
            b.emit(O.s_mul_hi_u32(hi, row_idx, pitch))
            b.emit(O.s_add_u32(base.slice(0, 1), ptr.slice(0, 1), lo))
            b.emit(O.s_addc_u32(base.slice(1, 1), ptr.slice(1, 1), hi))
            return base

        q_row_idx = b.s("q_row_idx")
        b.emit(O.s_mul_i32(q_row_idx, b.wgid_y, seq_q))
        b.emit(O.s_add_u32(q_row_idx, q_row_idx, b.wgid_x))

        kv_base_idx = b.s("kv_base_idx")
        b.emit(O.s_mul_i32(kv_base_idx, b.wgid_y, seq_kv))

        rq = b.make_buffer_rsrc("rq", ptr_add_64("q", q_ptr, q_row_idx, row_bytes), row_bytes)
        ro = b.make_buffer_rsrc("ro", ptr_add_64("o", out_ptr, q_row_idx, row_bytes), row_bytes)
        k_head = ptr_add_64("k_bh", k_ptr, kv_base_idx, row_bytes)
        v_head = ptr_add_64("v_bh", v_ptr, kv_base_idx, row_bytes)
        kv_bytes = b.s("kv_bytes")
        b.emit(O.s_mul_i32(kv_bytes, seq_kv, row_bytes))
        rk = b.make_buffer_rsrc("rk", k_head, kv_bytes)
        rv = b.make_buffer_rsrc("rv", v_head, kv_bytes)

        # Determine number of KV positions to visit.
        if causal:
            q_plus1 = b.s("q_plus1")
            b.emit(O.s_add_u32(q_plus1, b.wgid_x, 1))
            kv_limit = b.s("kv_limit")
            b.emit("s_min_u32", dsts=[kv_limit], srcs=[q_plus1, seq_kv])
        else:
            kv_limit = seq_kv

        lane_off = b.tid_x << 2
        q_regs = [b.V.f32() for _ in range(elems_per_lane)]
        acc_regs = [b.V.f32(0.0) for _ in range(elems_per_lane)]
        for e in range(elems_per_lane):
            b.emit(O.buffer_load(q_regs[e], lane_off, rq, offset=e * 256))
        b.wait(*q_regs)

        m_i = b.V.f32(-1.0e30)
        l_i = b.V.f32(0.0)
        log2e = b.V.f32(_LOG2E)
        kv_off = b.V.u32(lane_off)
        left = b.s("kv_left")
        b.emit(O.s_sub_u32(left, kv_limit, 1))
        done_lbl = ".L_fa_done"
        b.emit("s_cmp_eq_u32", srcs=[kv_limit, 0])
        b.emit("s_cbranch_scc1", srcs=[done_lbl])

        loop_lbl = b.label(".L_fa_kv")
        k_regs = [b.V.f32() for _ in range(elems_per_lane)]
        v_regs = [b.V.f32() for _ in range(elems_per_lane)]
        for e in range(elems_per_lane):
            b.emit(O.buffer_load(k_regs[e], kv_off, rk, offset=e * 256))
        for e in range(elems_per_lane):
            b.emit(O.buffer_load(v_regs[e], kv_off, rv, offset=e * 256))
        b.wait(*k_regs)
        dot = b.V.f32(0.0)
        for e in range(elems_per_lane):
            b.emit(O.v_fma_f32(dot, q_regs[e], k_regs[e], dot))
        qk = wave_reduce_sum(b, dot)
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
        b.wait(*v_regs)
        for e in range(elems_per_lane):
            b.emit(O.v_mul_f32(acc_regs[e], acc_regs[e], alpha))
            b.emit(O.v_fma_f32(acc_regs[e], p_val, v_regs[e], acc_regs[e]))
        b.emit(O.v_mov_b32(m_i, m_new))

        b.emit(O.v_add_u32(kv_off, row_bytes, kv_off))
        b.emit(O.s_sub_u32(left, left, 1))
        b.emit("s_cbranch_scc0", srcs=[loop_lbl])

        b.label(done_lbl)
        inv_l = b.V.f32()
        b.emit(O.v_rcp_f32(inv_l, l_i))
        inv_l = b.select(l_i > 0.0, inv_l, 0.0)
        for e in range(elems_per_lane):
            out_v = b.V.f32()
            b.emit(O.v_mul_f32(out_v, acc_regs[e], inv_l))
            b.emit(O.buffer_store(out_v, lane_off, ro, offset=e * 256))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        name,
        args,
        body,
        wgsize=64,
        target=target,
        workgroup_ids=(True, True, False),
    )
