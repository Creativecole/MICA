"""Wave64 decode over a paged KV cache with optional page-striped Split-KV."""

from __future__ import annotations

import math

from mica.dsl import Args, Builder, KernelDef
from mica.ops import O
from mica.primitives import wave_reduce_sum, wave_reduce_sum_dpp

_LOG2E = math.log2(math.e)
_MIN_F32 = -3.4028234663852886e38
_SPLITS = (1, 2, 4, 8, 16)


def _check_layout(head_dim, block_size, gqa_ratio, split_kv) -> None:
    if type(head_dim) is not int or head_dim not in (64, 128):
        raise ValueError("paged_attention requires head_dim in (64, 128)")
    for name, value in (("block_size", block_size), ("gqa_ratio", gqa_ratio)):
        if type(value) is not int or not 0 < value < 1 << 32 or value & (value - 1):
            raise ValueError(f"{name} must be a positive 32-bit power of 2")
    if block_size * head_dim * 4 >= 1 << 32:
        raise ValueError("page size exceeds the buffer descriptor limit")
    if type(split_kv) is not int or split_kv not in _SPLITS:
        raise ValueError(f"split_kv must be one of {_SPLITS}")


def paged_attention_grid(
    num_seqs: int, num_heads: int, head_dim: int, *, num_kv_heads: int,
    max_blocks: int, num_blocks: int, block_size: int = 16, gqa_ratio: int = 1,
    split_kv: int = 1,
) -> tuple[int, int, int]:
    """Validate capacities. Callers must check active page indices and context lengths."""
    _check_layout(head_dim, block_size, gqa_ratio, split_kv)
    if not 1 <= num_heads <= 65535 or not 1 <= num_seqs <= 65535:
        raise ValueError("paged_attention grid dimensions must be in [1, 65535]")
    if num_heads != num_kv_heads * gqa_ratio:
        raise ValueError("num_heads must equal num_kv_heads * gqa_ratio")
    if not 1 <= max_blocks <= 65535 or num_seqs * max_blocks * 4 >= 1 << 32:
        raise ValueError("invalid max_blocks or block table byte count exceeds 32 bits")
    if max_blocks * block_size >= 1 << 32 or not 0 < num_blocks * num_kv_heads * block_size < 1 << 32:
        raise ValueError("invalid cache capacity or KV row count exceeds 32 bits")
    return num_heads, num_seqs, split_kv


def _offset(b, base, index, pitch):
    # Keep the product halves paired for the physical-IR carry proof.
    lo, hi = b.S.u32(), b.S.u32()
    b.emit(O.s_mul_i32(lo, index, pitch))
    b.emit(O.s_mul_hi_u32(hi, index, pitch))
    ptr = b.s(f"ptr_{lo.name}", dwords=2, align=2)
    b.emit(O.s_add_u32(ptr.slice(0, 1), base.slice(0, 1), lo))
    b.emit(O.s_addc_u32(ptr.slice(1, 1), base.slice(1, 1), hi))
    return ptr


def _row(b, heads):
    row = b.s("row")
    b.emit(O.s_mul_i32(row, b.wgid_y, heads))
    b.emit(O.s_add_u32(row, row, b.wgid_x))
    return row


def _finish(b, acc, mass, out, lane):
    inv = b.V.f32()
    b.emit(O.v_rcp_f32(inv, mass))
    inv = b.select(mass > 0.0, inv, 0.0)
    for i, x in enumerate(acc):
        b.emit(O.v_mul_f32(x, x, inv))
        b.emit(O.buffer_store(x, lane, out, offset=i * 256))
    b.wait_queue("vmcnt", 0)
    b.endpgm()


def _weights(b, old, score, log2e):
    new = b.V.f32()
    b.emit(O.v_max_f32(new, old, score))

    def weight(x):
        y = b.V.f32()
        b.emit(O.v_sub_f32(y, x, new))
        b.emit(O.v_mul_f32(y, y, log2e))
        b.emit(O.v_exp_f32(y, y))
        return y

    return new, weight(old), weight(score)


def build_paged_attention(
    *, target: str = "gfx942", head_dim: int = 64, block_size: int = 16,
    gqa_ratio: int = 1, dtype: str = "fp32", split_kv: int = 1,
    use_dpp: bool = True, page_loop: bool = True,
) -> KernelDef:
    """Decode Q[S,H,D] and K/V[P,Hkv,B,D]. Output is FP32.

    For split_kv > 1, out is scratch [S,H,split_kv,D+2] holding unnormalized
    sums, max and mass. Launch build_paged_attention_merge on (H,S,1).
    The single-token loop remains available for differential verification.
    """
    _check_layout(head_dim, block_size, gqa_ratio, split_kv)
    if dtype not in ("fp32", "fp16", "bf16"):
        raise ValueError("dtype must be fp32, fp16 or bf16")
    if not page_loop and split_kv != 1:
        raise ValueError("split_kv requires page_loop")
    shift = block_size.bit_length() - 1
    elem = 4 if dtype == "fp32" else 2
    row_bytes = head_dim * elem
    parts = head_dim // 64
    out_bytes = 4 * (head_dim + (2 if split_kv > 1 else 0))
    reduce = wave_reduce_sum_dpp if use_dpp else wave_reduce_sum
    args = Args(q="ptr", k_cache="ptr", v_cache="ptr", block_tables="ptr",
                context_lens="ptr", out="ptr", num_heads="u32", num_kv_heads="u32",
                max_blocks="u32", scale="f32")

    def body(b: Builder) -> None:
        q, k, v, table, lengths, out, heads, kv_heads, pages, scale = b.load_args()
        head, seq = b.wgid_x, b.wgid_y
        kv_head = b.s("kv_head")
        b.emit(O.s_lshr_b32(kv_head, head, gqa_ratio.bit_length() - 1))
        row = _row(b, heads)
        rq = b.make_buffer_rsrc("rq", _offset(b, q, row, row_bytes), row_bytes)
        out_base = _offset(b, out, row, split_kv * out_bytes)
        if split_kv > 1:
            out_base = _offset(b, out_base, b.wgid_z, out_bytes)
        ro = b.make_buffer_rsrc("ro", out_base, out_bytes)
        ctx_off, ctx = b.s("ctx_off"), b.s("ctx")
        b.emit(O.s_lshl_b32(ctx_off, seq, 2))
        b.emit("s_load_dword", dsts=[ctx], srcs=[lengths, ctx_off])
        b.wait(ctx)
        pitch = b.s("table_pitch")
        b.emit(O.s_lshl_b32(pitch, pages, 2))
        table_base = _offset(b, table, seq, pitch)
        lane = b.tid_x << (2 if elem == 4 else 1)

        def load(desc, soff=0):
            regs = [b.V.f32() for _ in range(parts)]
            for i, x in enumerate(regs):
                if elem == 4:
                    b.emit(O.buffer_load(x, lane, desc, soffset=soff, offset=i * 256))
                else:
                    mods = [{"Flag": "offen"}]
                    if i:
                        mods.append({"KeyVal": {"key": "offset", "value": "128"}})
                    b.emit("buffer_load_ushort", dsts=[x], srcs=[lane, desc, soff], mods=mods)
            return regs

        def unpack(regs):
            b.wait(*regs)
            for x in regs:
                if dtype == "bf16":
                    b.emit(O.v_lshlrev_b32(x, 16, x))
                elif dtype == "fp16":
                    b.emit("v_cvt_f32_f16", dsts=[x], srcs=[x])

        query = load(rq)
        unpack(query)
        acc = [b.V.f32(0.0) for _ in range(parts)]
        maximum, mass, log2e = b.V.f32(_MIN_F32), b.V.f32(0.0), b.V.f32(_LOG2E)
        page, pos, left = b.s("page"), b.s("pos"), b.s("left")
        done = ".L_pa_done"
        if page_loop:
            b.emit(O.s_mov_b32(page, b.wgid_z if split_kv > 1 else 0))
            page_loop_label = b.label(".L_pa_page")
            b.emit("s_cmp_ge_u32", srcs=[page, pages])
            b.emit("s_cbranch_scc1", srcs=[done])
            b.emit(O.s_lshl_b32(pos, page, shift))
            b.emit("s_cmp_ge_u32", srcs=[pos, ctx])
            b.emit("s_cbranch_scc1", srcs=[done])
            b.emit(O.s_sub_u32(left, ctx, pos))
            b.emit("s_min_u32", dsts=[left], srcs=[left, block_size])
            b.emit(O.s_sub_u32(left, left, 1))
        else:
            b.emit(O.s_mov_b32(pos, 0))
            b.emit(O.s_sub_u32(left, ctx, 1))
            b.emit("s_cmp_eq_u32", srcs=[ctx, 0])
            b.emit("s_cbranch_scc1", srcs=[done])
            loop = b.label(".L_pa_kv")
            b.emit(O.s_lshr_b32(page, pos, shift))

        bt_off, phys = b.s("bt_off"), b.s("phys")
        b.emit(O.s_lshl_b32(bt_off, page, 2))
        b.emit("s_load_dword", dsts=[phys], srcs=[table_base, bt_off])
        b.wait(phys)
        index = b.s("kv_row")
        b.emit(O.s_mul_i32(index, phys, kv_heads))
        b.emit(O.s_add_u32(index, index, kv_head))
        b.emit(O.s_lshl_b32(index, index, shift))
        if not page_loop:
            blk_off = b.s("blk_off")
            b.emit(O.s_and_b32(blk_off, pos, block_size - 1))
            b.emit(O.s_add_u32(index, index, blk_off))
        size = row_bytes * (block_size if page_loop else 1)
        rk = b.make_buffer_rsrc("rk", _offset(b, k, index, row_bytes), size)
        rv = b.make_buffer_rsrc("rv", _offset(b, v, index, row_bytes), size)
        if page_loop:
            b.emit(O.s_mov_b32(pos, 0))
            loop = b.label(".L_pa_kv")
        keys = load(rk, pos if page_loop else 0)
        values = load(rv, pos if page_loop else 0)
        unpack(keys)
        prod = b.V.f32()
        b.emit(O.v_mul_f32(prod, query[0], keys[0]))
        if parts == 2:
            b.emit(O.v_fma_f32(prod, query[1], keys[1], prod))
        score = reduce(b, prod)
        b.emit(O.v_mul_f32(score, score, scale))
        new, alpha, prob = _weights(b, maximum, score, log2e)
        b.emit(O.v_fma_f32(mass, mass, alpha, prob))
        unpack(values)
        for x, val in zip(acc, values, strict=True):
            b.emit(O.v_mul_f32(x, x, alpha))
            b.emit(O.v_fma_f32(x, prob, val, x))
        b.emit(O.v_mov_b32(maximum, new))
        b.emit(O.s_add_u32(pos, pos, row_bytes if page_loop else 1))
        b.emit(O.s_sub_u32(left, left, 1))
        b.emit("s_cbranch_scc0", srcs=[loop])
        if page_loop:
            b.emit(O.s_add_u32(page, page, split_kv))
            b.emit("s_branch", srcs=[page_loop_label])
        b.label(done)
        lane_out = lane if elem == 4 else b.tid_x << 2
        if split_kv == 1:
            _finish(b, acc, mass, ro, lane_out)
        else:
            for i, x in enumerate(acc):
                b.emit(O.buffer_store(x, lane_out, ro, offset=i * 256))
            zero = b.V.u32(0)
            with b.lanes(b.tid_x.eq(0)):
                b.emit(O.buffer_store(maximum, zero, ro, offset=head_dim * 4))
                b.emit(O.buffer_store(mass, zero, ro, offset=head_dim * 4 + 4))
            b.wait_queue("vmcnt", 0)
            b.endpgm()

    name = f"paged_attn_{dtype}_d{head_dim}_s{split_kv}"
    if page_loop and head_dim == 64 and dtype == "fp32" and split_kv == 1:
        name = "paged_attn_f32"
    return KernelDef(name, args, body, wgsize=64, target=target, workgroup_ids=(True, True, split_kv > 1))


def build_paged_attention_merge(*, head_dim: int, split_kv: int, target: str = "gfx942") -> KernelDef:
    """Merge partial online softmax states. Empty partitions have zero mass and sum."""
    _check_layout(head_dim, 1, 1, split_kv)
    if split_kv == 1:
        raise ValueError("merge requires split_kv > 1")
    stride = (head_dim + 2) * 4

    def body(b: Builder) -> None:
        partials, out, heads = b.load_args()
        row = _row(b, heads)
        span = stride * split_kv
        src = b.make_buffer_rsrc("states", _offset(b, partials, row, span), span)
        dst = b.make_buffer_rsrc("output", _offset(b, out, row, head_dim * 4), head_dim * 4)
        lane, zero = b.tid_x << 2, b.V.u32(0)
        maximum, mass, log2e = b.V.f32(_MIN_F32), b.V.f32(0.0), b.V.f32(_LOG2E)
        acc = [b.V.f32(0.0) for _ in range(head_dim // 64)]
        off, left = b.s("offset"), b.s("left")
        b.emit(O.s_mov_b32(off, 0))
        b.emit(O.s_mov_b32(left, split_kv - 1))
        loop = b.label(".L_merge")
        m, l = b.V.f32(), b.V.f32()
        values = [b.V.f32() for _ in acc]
        b.emit(O.buffer_load(m, zero, src, soffset=off, offset=head_dim * 4))
        b.emit(O.buffer_load(l, zero, src, soffset=off, offset=head_dim * 4 + 4))
        for i, val in enumerate(values):
            b.emit(O.buffer_load(val, lane, src, soffset=off, offset=i * 256))
        b.wait(m, l, *values)
        new, a, p = _weights(b, maximum, m, log2e)
        b.emit(O.v_mul_f32(mass, mass, a))
        b.emit(O.v_fma_f32(mass, p, l, mass))
        for x, val in zip(acc, values, strict=True):
            b.emit(O.v_mul_f32(x, x, a))
            b.emit(O.v_fma_f32(x, p, val, x))
        b.emit(O.v_mov_b32(maximum, new))
        b.emit(O.s_add_u32(off, off, stride))
        b.emit(O.s_sub_u32(left, left, 1))
        b.emit("s_cbranch_scc0", srcs=[loop])
        _finish(b, acc, mass, dst, lane)

    return KernelDef(f"paged_merge_d{head_dim}_s{split_kv}", Args(partials="ptr", out="ptr", num_heads="u32"),
                     body, wgsize=64, target=target, workgroup_ids=(True, True, False))
