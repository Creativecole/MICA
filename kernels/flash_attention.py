"""Online-softmax FlashAttention kernels (FP32 Wave64 and MFMA-tiled BF16 FlashAttention-2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mica.dsl import Args, Builder, KernelDef, Val, cdiv
from mica.ops import O
from mica.primitives import wave_reduce_sum

_LOG2E = math.log2(math.e)
_NEG_INF_BITS = 0xFF80_0000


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


@dataclass(frozen=True)
class FlashAttnMfmaConfig:
    """Configuration for MFMA-tiled BF16 FlashAttention-2 (`Br=64`, `Bc=16`, 4 waves)."""

    head_dim: int = 64
    causal: bool = False
    gqa_ratio: int = 1
    double_buffer: bool = True
    target: str = "gfx942"

    def __post_init__(self) -> None:
        if self.target not in ("gfx942", "gfx950"):
            raise ValueError(f"unsupported target {self.target!r}")
        if self.head_dim not in (64, 128):
            raise ValueError(f"head_dim must be 64 or 128, got {self.head_dim}")
        if isinstance(self.gqa_ratio, bool) or not isinstance(self.gqa_ratio, int) or self.gqa_ratio < 1:
            raise ValueError(f"gqa_ratio must be a positive power of 2, got {self.gqa_ratio!r}")
        if self.gqa_ratio & (self.gqa_ratio - 1):
            raise ValueError(f"gqa_ratio must be a power of 2, got {self.gqa_ratio}")

    @property
    def wgsize(self) -> int:
        return 256

    @property
    def tile_q(self) -> int:
        return 64

    @property
    def tile_kv(self) -> int:
        return 16

    @property
    def use_wide_mfma(self) -> bool:
        return self.target == "gfx950"

    @property
    def use_swizzle_d64(self) -> bool:
        # 64-bank gfx950 D=64 uses zero-padding XOR swizzle so both 32-lane ds_write_b64
        # and 16-lane ds_read_b128/b32 stay 1-way conflict-free.
        return self.target == "gfx950" and self.head_dim == 64

    @property
    def use_swizzle_d128(self) -> bool:
        # D=128 uses zero-padding, alignment-safe XOR swizzle on both 32-bank gfx942 and 64-bank gfx950.
        return self.head_dim == 128

    @property
    def use_swizzle(self) -> bool:
        return self.use_swizzle_d64 or self.use_swizzle_d128

    @property
    def k_row_stride(self) -> int:
        if self.use_swizzle:
            return self.head_dim * 2
        # +8 B pad for gfx942 D=64 keeps 8B ds_write_b64/ds_read_b64 aligned and 1-way conflict-free.
        return self.head_dim * 2 + 8

    @property
    def v_row_stride(self) -> int:
        if self.use_swizzle:
            return self.head_dim * 2
        # +8 B pad makes 4-row stride congruent to 8 banks mod 32 => 1-way broadcast on ds_read_b32.
        return self.head_dim * 2 + 8

    @property
    def stages(self) -> int:
        return 2 if self.double_buffer else 1

    @property
    def stage_k_bytes(self) -> int:
        return self.tile_kv * self.k_row_stride

    @property
    def stage_v_bytes(self) -> int:
        return self.tile_kv * self.v_row_stride

    @property
    def lds_bytes(self) -> int:
        return self.stages * (self.stage_k_bytes + self.stage_v_bytes)

    @property
    def name(self) -> str:
        parts = [f"flash_attn_mfma_bf16_d{self.head_dim}"]
        if self.causal:
            parts.append("causal")
        if self.gqa_ratio > 1:
            parts.append(f"gqa{self.gqa_ratio}")
        if not self.double_buffer:
            parts.append("sb")
        return "_".join(parts)


def flash_attention_mfma_grid(
    batch_heads: int,
    seq_q: int,
    seq_kv: int,
    cfg: FlashAttnMfmaConfig,
) -> tuple[int, int, int]:
    """Validate shapes and return `(grid_x, grid_y, 1)` for MFMA FlashAttention-2."""
    if min(batch_heads, seq_q, seq_kv) <= 0:
        raise ValueError("flash_attention_mfma requires positive batch_heads, seq_q, seq_kv")
    if batch_heads % cfg.gqa_ratio:
        raise ValueError(f"batch_heads={batch_heads} must be divisible by gqa_ratio={cfg.gqa_ratio}")
    gx = cdiv(seq_q, cfg.tile_q)
    gy = batch_heads
    if gx > 65535 or gy > 65535:
        raise ValueError("grid dimensions exceed 16-bit limit")
    in_row_bytes = cfg.head_dim * 2
    out_row_bytes = cfg.head_dim * 4
    if gx * cfg.tile_q * out_row_bytes >= (1 << 32):
        raise ValueError("Q/O per-head byte span exceeds 32-bit buffer descriptor limit")
    if cdiv(seq_kv, cfg.tile_kv) * cfg.tile_kv * in_row_bytes >= (1 << 32):
        raise ValueError("K/V per-head byte span exceeds 32-bit buffer descriptor limit")
    if batch_heads * seq_q >= (1 << 32) or (batch_heads // cfg.gqa_ratio) * seq_kv >= (1 << 32):
        raise ValueError("head row count exceeds 32-bit index limit")
    return gx, gy, 1


def _pack_two_f32_to_bf16_rne(b: Builder, lo_f: Val, hi_f: Val, dst: Val) -> None:
    """Round-to-nearest-even pack of two non-negative finite FP32 probabilities into one BF16 pair."""
    def _rne16(v: Val) -> Val:
        lsb = b.V.u32()
        b.emit(O.v_lshrrev_b32(lsb, 16, v))
        b.emit(O.v_and_b32(lsb, 1, lsb))
        bias = b.V.u32()
        b.emit(O.v_add_u32(bias, 0x7FFF, lsb))
        rnd = b.V.u32()
        b.emit(O.v_add_u32(rnd, v, bias))
        out = b.V.u32()
        b.emit(O.v_lshrrev_b32(out, 16, rnd))
        return out

    lo16 = _rne16(lo_f)
    hi16 = _rne16(hi_f)
    b.emit("v_lshl_or_b32", dsts=[dst], srcs=[hi16, 16, lo16])


def build_flash_attention_mfma(cfg: FlashAttnMfmaConfig | None = None) -> KernelDef:
    """Build MFMA-tiled BF16 FlashAttention-2 (`K@Q^T` -> online softmax -> `V^T@P^T`).

    Uses register-resident `Q`/`O` and transposed `S^T = K@Q^T` / `O^T = V^T@P^T` so softmax
    probabilities pack straight into the `P` MFMA operand with zero LDS transpose of `P`.
    """
    cfg = FlashAttnMfmaConfig() if cfg is None else cfg
    in_row_bytes = cfg.head_dim * 2
    out_row_bytes = cfg.head_dim * 4
    in_row_shift = in_row_bytes.bit_length() - 1
    out_row_shift = out_row_bytes.bit_length() - 1
    load_dwords = 2 if cfg.head_dim == 64 else 4
    load_bytes = load_dwords * 4
    load_shift = load_bytes.bit_length() - 1
    d_tiles = cfg.head_dim // 16
    k_step = 32 if cfg.use_wide_mfma else 16
    k_subs = cfg.head_dim // k_step
    k_frag_dwords = 4 if cfg.use_wide_mfma else 2
    k_frag_bytes = k_frag_dwords * 4
    k_frag_shift = k_frag_bytes.bit_length() - 1
    qk_mfma_op = "v_mfma_f32_16x16x32_bf16" if cfg.use_wide_mfma else "v_mfma_f32_16x16x16_bf16"
    tile_kv_bytes = cfg.tile_kv * in_row_bytes
    gqa_shift = cfg.gqa_ratio.bit_length() - 1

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
        def scalar(name: str, op: str, *src) -> Val:
            dst = b.s(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        def vector(name: str, op: str, *src) -> Val:
            dst = b.v(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        stages = [
            (b.alloc_lds(f"k{s}", cfg.stage_k_bytes), b.alloc_lds(f"v{s}", cfg.stage_v_bytes))
            for s in range(cfg.stages)
        ]

        q_ptr, k_ptr, v_ptr, out_ptr, seq_q, seq_kv, scale = b.load_args()
        assert b.wgid_x is not None and b.wgid_y is not None

        q_head_bytes = scalar("q_head_bytes", "s_lshl_b32", seq_q, in_row_shift)
        o_head_bytes = scalar("o_head_bytes", "s_lshl_b32", seq_q, out_row_shift)
        kv_head_bytes = scalar("kv_head_bytes", "s_lshl_b32", seq_kv, in_row_shift)

        q_head_ptr = b.ptr_offset(q_ptr, b.wgid_y, q_head_bytes, tag="q_head_ptr")
        o_head_ptr = b.ptr_offset(out_ptr, b.wgid_y, o_head_bytes, tag="o_head_ptr")
        kv_head_idx = scalar("kv_head_idx", "s_lshr_b32", b.wgid_y, gqa_shift) if gqa_shift else b.wgid_y
        k_head_ptr = b.ptr_offset(k_ptr, kv_head_idx, kv_head_bytes, tag="k_head_ptr")
        v_head_ptr = b.ptr_offset(v_ptr, kv_head_idx, kv_head_bytes, tag="v_head_ptr")

        rq = b.make_buffer_rsrc("rq", q_head_ptr, q_head_bytes)
        ro = b.make_buffer_rsrc("ro", o_head_ptr, o_head_bytes)
        rk = b.make_buffer_rsrc("rk", k_head_ptr, kv_head_bytes)
        rv = b.make_buffer_rsrc("rv", v_head_ptr, kv_head_bytes)

        # Wave & lane coordinates.
        lane = vector("lane", "v_and_b32", 63, b.tid_x)
        wave_v = vector("wave_v", "v_lshrrev_b32", 6, b.tid_x)
        j = vector("j", "v_and_b32", 15, lane)
        g = vector("g", "v_lshrrev_b32", 4, lane)
        g4 = vector("g4", "v_lshlrev_b32", 2, g)
        g4_r = [g4 if r == 0 else vector(f"g4_{r}", "v_add_u32", r, g4) for r in range(4)]

        # Query row owned by this lane: wgid_x * 64 + wave_id * 16 + j.
        wg_q0 = scalar("wg_q0", "s_lshl_b32", b.wgid_x, 6)
        wave_q_off = vector("wave_q_off", "v_lshlrev_b32", 4, wave_v)
        q_local_row = vector("q_local_row", "v_add_u32", wave_q_off, j)
        q_row = vector("q_row", "v_add_u32", wg_q0, q_local_row)

        # Load Q tile [16, D] per wave directly into register fragments (reused across all KV tiles).
        q_row_off = vector("q_row_off", "v_lshlrev_b32", in_row_shift, q_row)
        q_col_off = vector("q_col_off", "v_lshlrev_b32", k_frag_shift, g)
        q_addr0 = vector("q_addr0", "v_add_u32", q_row_off, q_col_off)
        q_frags = [b.v(f"q_f{s}", dwords=k_frag_dwords, align=k_frag_dwords) for s in range(k_subs)]
        for s, qf in enumerate(q_frags):
            b.emit(O.buffer_load(qf, q_addr0, rq, dwords=k_frag_dwords, offset=s * k_step * 2))

        # Cooperative 256-thread load geometry for K and V [16, D] (16 rows x 16 threads/row).
        row_ld = vector("row_ld", "v_lshrrev_b32", 4, b.tid_x)
        col_ld = vector("col_ld", "v_and_b32", 15, b.tid_x)
        row_ld_g = vector("row_ld_g", "v_lshlrev_b32", in_row_shift, row_ld)
        col_ld_b = vector("col_ld_b", "v_lshlrev_b32", load_shift, col_ld)
        kv_gaddr = vector("kv_gaddr", "v_add_u32", row_ld_g, col_ld_b)

        if cfg.use_swizzle_d64:
            # Zero-padding XOR swizzle for 64-bank gfx950 D=64 (128 B/row):
            # K: XOR 16B chunk (col_ld >> 1) with (row_ld >> 1) & 7  <=> col_ld ^ (row_ld & 14)
            # V: XOR 8B chunk col_ld with (row_ld & 12) so g=0..3 occupy disjoint 8-bank quadrants.
            k_col_swz = vector("k_col_swz", "v_xor_b32", col_ld, vector("row_k_swz", "v_and_b32", 14, row_ld))
            v_col_swz = vector("v_col_swz", "v_xor_b32", col_ld, vector("row_v_swz", "v_and_b32", 12, row_ld))
            k_waddr = vector("k_waddr", "v_add_u32", row_ld_g, vector("kw_c", "v_lshlrev_b32", load_shift, k_col_swz))
            v_waddr = vector("v_waddr", "v_add_u32", row_ld_g, vector("vw_c", "v_lshlrev_b32", load_shift, v_col_swz))
            j_k_swz = vector("j_k_swz", "v_and_b32", 7, vector("j_half", "v_lshrrev_b32", 1, j))
            k_raddr = vector(
                "k_raddr",
                "v_add_u32",
                vector("kr_r", "v_lshlrev_b32", in_row_shift, j),
                vector("kr_c", "v_lshlrev_b32", k_frag_shift, vector("k_g_swz", "v_xor_b32", g, j_k_swz)),
            )
            v_col_even = vector("v_col_even", "v_lshlrev_b32", 1, vector("j_even", "v_and_b32", 14, j))
            v_quad_swz = vector("v_quad_swz", "v_xor_b32", v_col_even, vector("g_q_b", "v_lshlrev_b32", 5, g))
            v_raddr = vector("v_raddr", "v_add_u32", vector("vr_r", "v_lshlrev_b32", in_row_shift, g4), v_quad_swz)
        elif cfg.use_swizzle_d128:
            # Zero-padding XOR swizzle for D=128 (256 B/row):
            # V: 16B-aligned ds_write_b128 with col_ld ^ ((row_ld >> 1) & 6); ds_read_b32 hits disjoint 8-bank quadrants.
            row_v_swz = vector("row_v_swz", "v_and_b32", 6, vector("row_v_h", "v_lshrrev_b32", 1, row_ld))
            v_col_swz = vector("v_col_swz", "v_xor_b32", col_ld, row_v_swz)
            v_waddr = vector("v_waddr", "v_add_u32", row_ld_g, vector("vw_c", "v_lshlrev_b32", load_shift, v_col_swz))
            v_col_even = vector("v_col_even", "v_lshlrev_b32", 1, vector("j_even", "v_and_b32", 14, j))
            v_quad_swz = vector("v_quad_swz", "v_xor_b32", v_col_even, vector("g_q_b", "v_lshlrev_b32", 5, g))
            v_raddr = vector("v_raddr", "v_add_u32", vector("vr_r", "v_lshlrev_b32", in_row_shift, g4), v_quad_swz)
            if cfg.use_wide_mfma:
                # 64-bank gfx950 K: 16B-aligned ds_write_b128 + ds_read_b128 with col16 ^ row.
                k_col_swz = vector("k_col_swz", "v_xor_b32", col_ld, row_ld)
                k_waddr = vector("k_waddr", "v_add_u32", row_ld_g, vector("kw_c", "v_lshlrev_b32", 4, k_col_swz))
                k_raddr = vector(
                    "k_raddr",
                    "v_add_u32",
                    vector("kr_r", "v_lshlrev_b32", in_row_shift, j),
                    vector("kr_c", "v_lshlrev_b32", 4, vector("k_g_swz", "v_xor_b32", g, j)),
                )
            else:
                # 32-bank gfx942 K: split into [0,2048) even-8B / [2048,4096) odd-8B halves
                # with 8B-aligned 2x ds_write_b64 + ds_read_b64 via bit-(0,4) swap + XOR row.
                c0_lo = vector("c0_lo", "v_lshlrev_b32", 1, vector("c0_m", "v_and_b32", 7, col_ld))
                c0_hi = vector("c0_hi", "v_lshrrev_b32", 3, col_ld)
                c0_pi = vector("c0_pi", "v_or_b32", c0_lo, c0_hi)
                k_col_swz = vector("k_col_swz", "v_xor_b32", c0_pi, row_ld)
                k_waddr = vector(
                    "k_waddr",
                    "v_add_u32",
                    vector("kw_r", "v_lshlrev_b32", 7, row_ld),
                    vector("kw_c", "v_lshlrev_b32", 3, k_col_swz),
                )
                g_half = vector("g_half", "v_lshlrev_b32", 11, vector("g_b0", "v_and_b32", 1, g))
                g_bit1 = vector("g_b1", "v_and_b32", 2, g)
                k_raddr = vector(
                    "k_raddr",
                    "v_add_u32",
                    vector("kr_rh", "v_add_u32", g_half, vector("kr_r", "v_lshlrev_b32", 7, j)),
                    vector("kr_c", "v_lshlrev_b32", 3, vector("k_g_swz", "v_xor_b32", g_bit1, j)),
                )
        else:
            k_waddr = vector("k_waddr", "v_add_u32", vector("kw_r", "v_mul_u32_u24", cfg.k_row_stride, row_ld), col_ld_b)
            v_waddr = vector("v_waddr", "v_add_u32", vector("vw_r", "v_mul_u32_u24", cfg.v_row_stride, row_ld), col_ld_b)
            k_raddr = vector("k_raddr", "v_add_u32", vector("kr_r", "v_mul_u32_u24", cfg.k_row_stride, j), q_col_off)
            v_col_even = vector("v_col_even", "v_lshlrev_b32", 1, vector("j_even", "v_and_b32", 14, j))
            v_raddr = vector("v_raddr", "v_add_u32", vector("vr_r", "v_mul_u32_u24", cfg.v_row_stride, g4), v_col_even)
        odd_shift = vector("odd_shift", "v_lshlrev_b32", 4, vector("j_odd", "v_and_b32", 1, j))

        # Cross-group (g = 0..3) bpermute addresses keeping query row j fixed.
        lane_b = vector("lane_b", "v_lshlrev_b32", 2, lane)
        peer16 = vector("peer16", "v_xor_b32", 16 * 4, lane_b)
        peer32 = vector("peer32", "v_xor_b32", 32 * 4, lane_b)

        # Online softmax state & VGPR O accumulators (zero AGPR roundtrip on rescaling).
        neg_inf = b.V.u32(_NEG_INF_BITS).bitcast("f32")
        neg_guard = b.V.f32(-1.0e29)
        neg_big = b.V.f32(-1.0e30)
        log2e = b.V.f32(_LOG2E)
        mask_lo16 = b.V.u32(0xFFFF)
        m_i = b.V.f32(neg_inf)
        l_i = b.V.f32(0.0)
        o_acc = [b.v(f"o_acc_{dt}", dwords=4, align=4) for dt in range(d_tiles)]
        for tile in o_acc:
            for r in range(4):
                b.emit(O.v_mov_b32(tile.slice(r, 1), 0))

        # KV tile count (with exact FlashAttention-2 triangular skip when causal=True).
        if cfg.causal:
            wg_q_end = scalar("wg_q_end", "s_add_u32", wg_q0, cfg.tile_q)
            kv_limit = scalar("kv_limit", "s_min_u32", wg_q_end, seq_kv)
        else:
            kv_limit = seq_kv
        kv_tiles = scalar("kv_tiles", "s_lshr_b32", scalar("kv_p15", "s_add_u32", kv_limit, 15), 4)
        kv_left = scalar("kv_left", "s_sub_u32", kv_tiles, 1)
        kv_byte_off = scalar("kv_byte_off", "s_mov_b32", 0)
        kv_base_s = scalar("kv_base_s", "s_mov_b32", 0)

        def issue_kv_loads(soff: Val, tag: str) -> tuple[Val, Val]:
            kb = b.v(f"lk_{tag}", dwords=load_dwords, align=load_dwords)
            vb = b.v(f"lv_{tag}", dwords=load_dwords, align=load_dwords)
            b.emit(O.buffer_load(kb, kv_gaddr, rk, dwords=load_dwords, soffset=soff))
            b.emit(O.buffer_load(vb, kv_gaddr, rv, dwords=load_dwords, soffset=soff))
            return kb, vb

        def write_kv_stage(stage: int, kb: Val, vb: Val) -> None:
            lk, lv = stages[stage]
            if cfg.use_swizzle_d128 and not cfg.use_wide_mfma:
                b.emit(O.ds_write(k_waddr, kb.slice(0, 2), lk, bytes_width=8, offset=lk.offset, byte_range=(0, 2048)))
                b.emit(
                    O.ds_write(
                        k_waddr, kb.slice(2, 2), lk, bytes_width=8, offset=lk.offset + 2048, byte_range=(2048, 4096)
                    )
                )
            else:
                b.emit(O.ds_write(k_waddr, kb, lk, bytes_width=load_bytes, offset=lk.offset))
            b.emit(O.ds_write(v_waddr, vb, lv, bytes_width=load_bytes, offset=lv.offset))

        def compute_stage(stage: int, tag: str) -> None:
            lk, lv = stages[stage]
            # 1. S^T = K @ Q^T -> lane (j, g) holds S[q=j, kv=kv_base+4*g+r] for r=0..3.
            s_acc = b.v(f"s_acc_{tag}", dwords=4, align=4)
            for s in range(k_subs):
                kf = b.v(f"kf_{tag}_{s}", dwords=k_frag_dwords, align=k_frag_dwords)
                if cfg.use_swizzle:
                    if cfg.use_swizzle_d128 and not cfg.use_wide_mfma:
                        s_xor = (((s & 3) << 2) | (s >> 2)) * 8
                    else:
                        s_xor = s * k_step * 2
                    k_addr_s = k_raddr if s_xor == 0 else vector(f"kr_{tag}_{s}", "v_xor_b32", s_xor, k_raddr)
                    b.emit(O.ds_read(kf, k_addr_s, lk, bytes_width=k_frag_bytes, offset=lk.offset))
                else:
                    b.emit(O.ds_read(kf, k_raddr, lk, bytes_width=k_frag_bytes, offset=lk.offset + s * k_step * 2))
                b.wait(kf)
                b.mfma(qk_mfma_op, s_acc, kf, q_frags[s], 0 if s == 0 else s_acc)

            # 2. Scale + tail/causal masking into -inf.
            scores: list[Val] = []
            for r in range(4):
                sv = b.V.f32()
                b.emit(O.v_mul_f32(sv, s_acc.slice(r, 1), scale))
                kv_pos = vector(f"kvp_{tag}_{r}", "v_add_u32", kv_base_s, g4_r[r])
                sv = b.select(kv_pos < seq_kv, sv, neg_inf)
                if cfg.causal:
                    sv = b.select(kv_pos <= q_row, sv, neg_inf)
                scores.append(sv)

            # 3. Online softmax across 16 KV positions (4 local + 2 cross-group bpermutes).
            m01 = b.V.f32()
            m23 = b.V.f32()
            m_loc = b.V.f32()
            b.emit(O.v_max_f32(m01, scores[0], scores[1]))
            b.emit(O.v_max_f32(m23, scores[2], scores[3]))
            b.emit(O.v_max_f32(m_loc, m01, m23))
            for peer_i, peer_addr in enumerate((peer16, peer32)):
                pv = b.V.f32()
                b.emit(O.ds_bpermute_b32(pv, peer_addr, m_loc))
                b.wait(pv)
                b.emit(O.v_max_f32(m_loc, m_loc, pv))

            m_new = b.V.f32()
            b.emit(O.v_max_f32(m_new, m_i, m_loc))
            dm_raw = b.V.f32()
            b.emit(O.v_sub_f32(dm_raw, m_i, m_new))
            dm = b.select(m_new > neg_guard, dm_raw, neg_big)
            dm_s = b.V.f32()
            b.emit(O.v_mul_f32(dm_s, dm, log2e))
            alpha = b.V.f32()
            b.emit(O.v_exp_f32(alpha, dm_s))

            b.emit(O.v_mul_f32(l_i, l_i, alpha))
            for tile in o_acc:
                for r in range(4):
                    b.emit(O.v_mul_f32(tile.slice(r, 1), tile.slice(r, 1), alpha))

            probs: list[Val] = []
            for r in range(4):
                pd_raw = b.V.f32()
                b.emit(O.v_sub_f32(pd_raw, scores[r], m_new))
                pd = b.select(m_new > neg_guard, pd_raw, neg_big)
                pd_s = b.V.f32()
                b.emit(O.v_mul_f32(pd_s, pd, log2e))
                pr = b.V.f32()
                b.emit(O.v_exp_f32(pr, pd_s))
                probs.append(pr)

            l01 = b.V.f32()
            l23 = b.V.f32()
            l_loc = b.V.f32()
            b.emit(O.v_add_f32(l01, probs[0], probs[1]))
            b.emit(O.v_add_f32(l23, probs[2], probs[3]))
            b.emit(O.v_add_f32(l_loc, l01, l23))
            for peer_addr in (peer16, peer32):
                pv = b.V.f32()
                b.emit(O.ds_bpermute_b32(pv, peer_addr, l_loc))
                b.wait(pv)
                b.emit(O.v_add_f32(l_loc, l_loc, pv))
            b.emit(O.v_add_f32(l_i, l_i, l_loc))
            b.emit(O.v_mov_b32(m_i, m_new))

            # Pack P[q=j, kv=4*g..4*g+3] directly into MFMA B operand (zero LDS transpose).
            p_bf = b.v(f"pbf_{tag}", dwords=2, align=2)
            _pack_two_f32_to_bf16_rne(b, probs[0], probs[1], p_bf.slice(0, 1))
            _pack_two_f32_to_bf16_rne(b, probs[2], probs[3], p_bf.slice(1, 1))

            # 4. O^T += V^T @ P^T (zero-conflict aligned ds_read_b32 broadcast + pack).
            for dt in range(d_tiles):
                raw_w = [b.V.u32() for _ in range(4)]
                if cfg.use_swizzle:
                    v_addr_d = v_raddr if dt == 0 else vector(f"vr_{tag}_{dt}", "v_xor_b32", dt * 32, v_raddr)
                    v_dt_off = 0
                else:
                    v_addr_d = v_raddr
                    v_dt_off = dt * 32
                for r in range(4):
                    b.emit(
                        O.ds_read(
                            raw_w[r],
                            v_addr_d,
                            lv,
                            bytes_width=4,
                            offset=lv.offset + v_dt_off + r * cfg.v_row_stride,
                        )
                    )
                b.wait(*raw_w)
                vf = b.v(f"vf_{tag}_{dt}", dwords=2, align=2)
                for p_idx, (w_lo, w_hi) in enumerate(((raw_w[0], raw_w[1]), (raw_w[2], raw_w[3]))):
                    e0 = b.V.u32()
                    e1 = b.V.u32()
                    b.emit(O.v_lshrrev_b32(e0, odd_shift, w_lo))
                    b.emit(O.v_and_b32(e0, mask_lo16, e0))
                    b.emit(O.v_lshrrev_b32(e1, odd_shift, w_hi))
                    b.emit(O.v_and_b32(e1, mask_lo16, e1))
                    b.emit("v_lshl_or_b32", dsts=[vf.slice(p_idx, 1)], srcs=[e1, 16, e0])
                b.mfma("v_mfma_f32_16x16x16_bf16", o_acc[dt], vf, p_bf, o_acc[dt])

        # Wait for Q fragments before entering the KV loop.
        b.wait(*q_frags)

        if cfg.double_buffer:
            kb0, vb0 = issue_kv_loads(kv_byte_off, "p0")
            b.wait(kb0, vb0)
            write_kv_stage(0, kb0, vb0)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            b.emit("s_add_u32", dsts=[kv_byte_off], srcs=[kv_byte_off, tile_kv_bytes])

            b.emit("s_cmp_eq_u32", srcs=[kv_left, 0])
            b.emit("s_cbranch_scc1", srcs=[".L_fam_drain0"])

            loop_lbl = b.label(".L_fam_loop")
            kb1, vb1 = issue_kv_loads(kv_byte_off, "s1")
            compute_stage(0, "c0")
            b.wait(kb1, vb1)
            write_kv_stage(1, kb1, vb1)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            b.emit("s_add_u32", dsts=[kv_byte_off], srcs=[kv_byte_off, tile_kv_bytes])
            b.emit("s_add_u32", dsts=[kv_base_s], srcs=[kv_base_s, cfg.tile_kv])
            b.emit("s_sub_u32", dsts=[kv_left], srcs=[kv_left, 1])
            b.emit("s_cmp_eq_u32", srcs=[kv_left, 0])
            b.emit("s_cbranch_scc1", srcs=[".L_fam_drain1"])

            kb2, vb2 = issue_kv_loads(kv_byte_off, "s0")
            compute_stage(1, "c1")
            b.wait(kb2, vb2)
            write_kv_stage(0, kb2, vb2)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            b.emit("s_add_u32", dsts=[kv_byte_off], srcs=[kv_byte_off, tile_kv_bytes])
            b.emit("s_add_u32", dsts=[kv_base_s], srcs=[kv_base_s, cfg.tile_kv])
            b.emit("s_sub_u32", dsts=[kv_left], srcs=[kv_left, 1])
            b.emit("s_cmp_eq_u32", srcs=[kv_left, 0])
            b.emit("s_cbranch_scc0", srcs=[loop_lbl])

            b.label(".L_fam_drain0")
            compute_stage(0, "d0")
            b.emit("s_branch", srcs=[".L_fam_epi"])

            b.label(".L_fam_drain1")
            compute_stage(1, "d1")
            b.label(".L_fam_epi")
        else:
            loop_lbl = b.label(".L_fam_sb")
            kb, vb = issue_kv_loads(kv_byte_off, "sb")
            b.wait(kb, vb)
            write_kv_stage(0, kb, vb)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            compute_stage(0, "csb")
            b.barrier()
            b.emit("s_add_u32", dsts=[kv_byte_off], srcs=[kv_byte_off, tile_kv_bytes])
            b.emit("s_add_u32", dsts=[kv_base_s], srcs=[kv_base_s, cfg.tile_kv])
            b.emit("s_sub_u32", dsts=[kv_left], srcs=[kv_left, 1])
            b.emit("s_cbranch_scc0", srcs=[loop_lbl])

        # Epilogue: normalize O[q_row, d_tile*16 + 4*g + 0..3] and emit coalesced 16B stores.
        inv_l = b.V.f32()
        b.emit(O.v_rcp_f32(inv_l, l_i))
        inv_l = b.select(l_i > 0.0, inv_l, 0.0)
        o_row_off = vector("o_row_off", "v_lshlrev_b32", out_row_shift, q_row)
        o_col_off = vector("o_col_off", "v_lshlrev_b32", 4, g)
        o_addr0 = vector("o_addr0", "v_add_u32", o_row_off, o_col_off)
        for dt, tile in enumerate(o_acc):
            out4 = b.v(f"out4_{dt}", dwords=4, align=4)
            for r in range(4):
                b.emit(O.v_mul_f32(out4.slice(r, 1), tile.slice(r, 1), inv_l))
            b.emit(O.buffer_store(out4, o_addr0, ro, dwords=4, offset=dt * 64))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        cfg.name,
        args,
        body,
        wgsize=cfg.wgsize,
        target=cfg.target,
        workgroup_ids=(True, True, False),
        meta={
            "head_dim": cfg.head_dim,
            "causal": cfg.causal,
            "gqa_ratio": cfg.gqa_ratio,
            "double_buffer": cfg.double_buffer,
            "lds_bytes": cfg.lds_bytes,
            "wide_mfma": cfg.use_wide_mfma,
        },
    )
