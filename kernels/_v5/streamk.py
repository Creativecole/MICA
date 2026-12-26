"""Persistent Stream-K schedule, partial tiles and deterministic fixup."""

from __future__ import annotations

from mica.dsl import Args, Builder, KernelDef
from mica.ops import O

from .config import GemmV5Config, _VALID_EPILOGUES, _VALID_OUT_DTYPES
from .epilogue import _emit_activation, _f32_to_bf16_rne
from .lds import _emit_ds_read_with_base, _emit_ds_write_with_base


def gemm_v5_streamk_plan(
    m: int,
    n: int,
    k: int,
    cfg: GemmV5Config,
    num_ctas: int,
) -> dict[str, object]:
    """Build a deterministic, atomic-free Stream-K work schedule across `num_ctas` CTAs.

    Returns numpy `uint32` tables (`cta_offsets`, `work_desc`, `fixup_desc`) plus counts
    (`num_partials`, `num_split_tiles`, `num_ctas`). Partial slices for every split tile
    are ordered by ascending `k_start` so fixup reduction is batch-invariant.
    """
    if cfg.input_dtype != "bf16":
        raise ValueError("Stream-K requires BF16 inputs")
    import numpy as np

    if min(m, n, k, num_ctas) <= 0:
        raise ValueError("m, n, k, and num_ctas must be positive")
    if m % cfg.tile_m or n % cfg.tile_n or k % cfg.tile_k:
        raise ValueError("m, n, k must be multiples of (tile_m, tile_n, tile_k)")
    if max(m * k * 2, n * k * 2, m * n * 4) >= (1 << 32):
        raise ValueError("tensor size exceeds 32-bit buffer descriptor limit")
    if max(k * 2, n * 4) >= (1 << 23):
        raise ValueError("stride exceeds signed 24-bit multiply range")
    tiles_m = m // cfg.tile_m
    tiles_n = n // cfg.tile_n
    k_tiles = k // cfg.tile_k
    total_tiles = tiles_m * tiles_n
    if total_tiles > 0xFFFF_FFFF or tiles_m > 0xFFFF or tiles_n > 0xFFFF:
        raise ValueError("tile grid exceeds 16-bit packed descriptor limits")
    total_iters = total_tiles * k_tiles

    base = total_iters // num_ctas
    rem = total_iters % num_ctas

    cta_offsets: list[int] = []
    raw_segs: list[tuple[int, int, int, int]] = []  # (tile_packed, k_start, k_len, seg_idx)
    by_tile: dict[int, list[int]] = {}
    cursor = 0
    for cid in range(num_ctas):
        span = base + (1 if cid < rem else 0)
        c_start = cursor
        c_end = cursor + span
        cursor = c_end
        seg_start = len(raw_segs)
        pos = c_start
        while pos < c_end:
            tile_idx = pos // k_tiles
            k_start = pos % k_tiles
            tile_end = (tile_idx + 1) * k_tiles
            k_end = min(c_end, tile_end) - (tile_idx * k_tiles)
            k_len = k_end - k_start
            ty = tile_idx // tiles_n
            tx = tile_idx % tiles_n
            packed = (ty << 16) | tx
            seg_idx = len(raw_segs)
            raw_segs.append((packed, k_start, k_len, seg_idx))
            by_tile.setdefault(packed, []).append(seg_idx)
            pos += k_len
        cta_offsets.extend([seg_start, len(raw_segs) - seg_start])

    work_desc: list[int] = [0] * (len(raw_segs) * 4)
    fixup_desc: list[int] = []
    next_slot = 0
    for packed in sorted(by_tile.keys()):
        segs = sorted(by_tile[packed], key=lambda si: raw_segs[si][1])
        if len(segs) == 1 and raw_segs[segs[0]][1] == 0 and raw_segs[segs[0]][2] == k_tiles:
            si = segs[0]
            _, ks, kl, _ = raw_segs[si]
            work_desc[si * 4 : si * 4 + 4] = [packed, ks, kl, 0xFFFF_FFFF]
        else:
            first_slot = next_slot
            for si in segs:
                _, ks, kl, _ = raw_segs[si]
                work_desc[si * 4 : si * 4 + 4] = [packed, ks, kl, next_slot]
                next_slot += 1
            fixup_desc.extend([packed, first_slot, len(segs), 0])

    num_partials = next_slot
    num_split_tiles = len(fixup_desc) // 4
    if num_partials * cfg.tile_m * cfg.tile_n * 4 >= (1 << 32):
        raise ValueError("Stream-K partial buffer exceeds 32-bit descriptor limit")
    return {
        "cta_offsets": np.asarray(cta_offsets, dtype=np.uint32),
        "work_desc": np.asarray(work_desc if work_desc else [0, 0, 0, 0], dtype=np.uint32),
        "fixup_desc": np.asarray(fixup_desc if fixup_desc else [0, 0, 0, 0], dtype=np.uint32),
        "num_segs": len(raw_segs),
        "num_partials": num_partials,
        "num_split_tiles": num_split_tiles,
        "num_ctas": num_ctas,
    }


def build_gemm_v5_streamk(cfg: GemmV5Config) -> KernelDef:
    """Build a persistent table-driven Stream-K BF16 GEMM v5 kernel (atomic-free, deterministic).

    Launch with `grid = (num_ctas, 1, 1)` using tables produced by [`gemm_v5_streamk_plan`].
    Full tiles write directly to `c` (FP32); split tiles write FP32 partial slices to
    `partials` for [`build_gemm_v5_streamk_fixup`].
    """
    if cfg.input_dtype != "bf16":
        raise ValueError("Stream-K requires BF16 inputs")
    args = Args(
        a="ptr",
        b="ptr",
        c="ptr",
        partials="ptr",
        cta_offsets="ptr",
        work_desc="ptr",
        m="u32",
        n="u32",
        num_ctas="u32",
        stride_bytes="u32",
        num_partials="u32",
        num_segs="u32",
    )

    def body(b: Builder) -> None:
        def scalar(name, op, *src):
            dst = b.s(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        def vector(name, op, *src):
            dst = b.v(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        la = b.alloc_lds("sk_a", cfg.stage_a_bytes)
        lb = b.alloc_lds("sk_b", cfg.stage_b_bytes)

        (a, wt, c, partials_p, cta_off_p, work_p, m, n, num_ctas, stride, num_partials, num_segs) = (
            b.load_arg(name)
            for name in (
                "a", "b", "c", "partials", "cta_offsets", "work_desc",
                "m", "n", "num_ctas", "stride_bytes", "num_partials", "num_segs",
            )
        )
        b.wait(a, wt, c, partials_p, cta_off_p, work_p, m, n, num_ctas, stride, num_partials, num_segs)

        assert b.wgid_x is not None
        cid = b.wgid_x
        rco = b.make_buffer_rsrc("rco", cta_off_p, scalar("rco_b", "s_lshl_b32", num_ctas, 3))
        rwd = b.make_buffer_rsrc("rwd", work_p, scalar("rwd_b", "s_lshl_b32", num_segs, 4))
        ra = b.make_buffer_rsrc("ra", a, scalar("size_a", "s_mul_i32", m, stride))
        rb = b.make_buffer_rsrc("rb", wt, scalar("size_b", "s_mul_i32", n, stride))
        pitch = scalar("pitch", "s_lshl_b32", n, 2)
        rc = b.make_buffer_rsrc("rc", c, scalar("size_c", "s_mul_i32", m, pitch))
        tile_elems = cfg.tile_m * cfg.tile_n
        tile_bytes = tile_elems * 4
        safe_partials = scalar("safe_p", "s_max_u32", num_partials, 1)
        rp = b.make_buffer_rsrc("rp", partials_p, scalar("size_p", "s_mul_i32", safe_partials, tile_bytes))

        # Load (seg_start, seg_count) for this CTA from cta_offsets[cid*2 ..].
        seg_off = scalar("seg_off", "s_lshl_b32", cid, 3)
        seg_start = b.s("seg_start")
        seg_count = b.s("seg_count")
        seg_pair_off = scalar("seg_off_hi", "s_add_u32", seg_off, 4)
        b.emit("s_buffer_load_dword", dsts=[seg_start], srcs=[rco, seg_off])
        b.emit("s_buffer_load_dword", dsts=[seg_count], srcs=[rco, seg_pair_off])
        b.emit("s_waitcnt", mods=[{"WaitCnt": {"counter": "lgkmcnt", "value": 0}}])

        b.emit("s_cmp_eq_u32", srcs=[seg_count, 0])
        b.emit("s_cbranch_scc1", srcs=[".L_sk_exit"])

        wave_v = vector("wave_v", "v_lshrrev_b32", 6, b.tid_x)
        wave_s = scalar("wave_s", "v_readfirstlane_b32", wave_v)
        wn_shift = cfg.waves_n.bit_length() - 1
        wm_s = scalar("wm_s", "s_lshr_b32", wave_s, wn_shift)
        wn_s = scalar("wn_s", "s_and_b32", wave_s, cfg.waves_n - 1)

        row_bytes = cfg.tile_k * 2
        threads_per_row = cfg.threads_per_row
        col_shift = threads_per_row.bit_length() - 1
        rows_per_chunk = cfg.rows_per_chunk
        a_chunks = cfg.tile_m // rows_per_chunk
        b_chunks = cfg.tile_n // rows_per_chunk

        col16 = vector("col16", "v_and_b32", threads_per_row - 1, b.tid_x)
        row_ld = vector("row_ld", "v_lshrrev_b32", col_shift, b.tid_x)
        col_byte_g = vector("col_byte_g", "v_lshlrev_b32", 4, col16)
        row_byte_g = vector("row_byte_g", "v_mul_i32_i24", stride, row_ld)
        local_g = vector("local_g", "v_add_u32", row_byte_g, col_byte_g)
        chunk_stride_g = scalar("chunk_stride_g", "s_mul_i32", stride, rows_per_chunk)
        chunk_bytes_lds = rows_per_chunk * row_bytes

        j = vector("j", "v_and_b32", 15, b.tid_x)
        group = vector("group", "v_lshrrev_b32", 4, b.tid_x)
        g = vector("g", "v_and_b32", 3, group)

        if cfg.use_wide_mfma:
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, row_half_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            lds_waddr = vector("lds_waddr", "v_add_u32", vector("rw", "v_lshlrev_b32", 7, row_ld), vector("cw", "v_lshlrev_b32", 4, col_swz_w))
            swap_flag = None
            j_swz = vector("j_swz", "v_and_b32", 7, vector("jh", "v_lshrrev_b32", 1, j))
            lds_frag = vector("lds_frag", "v_add_u32", vector("rr", "v_lshlrev_b32", 7, j), vector("cr", "v_lshlrev_b32", 4, vector("xr", "v_xor_b32", g, j_swz)))
            sub_steps, sub_xor_step, read_width, mfma_op = 2, 64, 16, "v_mfma_f32_16x16x32_bf16"
        elif cfg.tile_k == 64:
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, vector("rh", "v_lshrrev_b32", 1, row_ld))
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            lds_waddr = vector("lds_waddr", "v_add_u32", vector("rw", "v_lshlrev_b32", 7, row_ld), vector("cw", "v_lshlrev_b32", 4, col_swz_w))
            lds_frag = vector("lds_frag", "v_add_u32", vector("rr", "v_lshlrev_b32", 7, j), vector("cr", "v_lshlrev_b32", 3, vector("xr", "v_xor_b32", j, g)))
            sub_steps, sub_xor_step, read_width, mfma_op = 4, 32, 8, "v_mfma_f32_16x16x16_bf16"
        else:
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_half_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 3, vector("rq", "v_lshrrev_b32", 2, row_ld))
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            lds_waddr = vector("lds_waddr", "v_add_u32", vector("rw", "v_lshlrev_b32", 6, row_ld), vector("cw", "v_lshlrev_b32", 4, col_swz_w))
            j_swz = vector("j_swz", "v_and_b32", 7, vector("jh", "v_lshrrev_b32", 1, j))
            lds_frag = vector("lds_frag", "v_add_u32", vector("rr", "v_lshlrev_b32", 6, j), vector("cr", "v_lshlrev_b32", 3, vector("xr", "v_xor_b32", g, j_swz)))
            sub_steps, sub_xor_step, read_width, mfma_op = 2, 32, 8, "v_mfma_f32_16x16x16_bf16"

        wave_m_rows = cfg.m_sub * 16
        wave_n_rows = cfg.n_sub * 16
        a_wave_off_s = scalar("a_wave_off", "s_mul_i32", wm_s, wave_m_rows * row_bytes)
        b_wave_off_s = scalar("b_wave_off", "s_mul_i32", wn_s, wave_n_rows * row_bytes)
        a_tile_bytes = scalar("a_tile_bytes", "s_mul_i32", stride, cfg.tile_m)
        b_tile_bytes = scalar("b_tile_bytes", "s_mul_i32", stride, cfg.tile_n)
        g4 = vector("g4", "v_lshlrev_b32", 2, g)
        row_off_c = vector("row_off_c", "v_mul_i32_i24", pitch, g4)
        col_off_c = vector("col_off_c", "v_lshlrev_b32", 2, j)
        c_local = vector("c_local", "v_add_u32", row_off_c, col_off_c)
        p_pitch = cfg.tile_n * 4
        p_row_off = vector("p_row_off", "v_mul_i32_i24", p_pitch, g4)
        p_local = vector("p_local", "v_add_u32", p_row_off, col_off_c)
        wm_row0 = scalar("wm_row0", "s_mul_i32", wm_s, wave_m_rows)
        wn_col0 = scalar("wn_col0", "s_mul_i32", wn_s, wave_n_rows)
        p_wave_off = scalar("p_wave_off", "s_add_u32", scalar("pwo0", "s_mul_i32", wm_row0, p_pitch), scalar("pwo1", "s_lshl_b32", wn_col0, 2))
        stripe_pitch = scalar("stripe_pitch", "s_lshl_b32", pitch, 4)

        seg_idx = scalar("seg_idx", "s_mov_b32", seg_start)
        seg_loop = b.label(".L_sk_seg")
        wd_off = scalar("wd_off", "s_lshl_b32", seg_idx, 4)
        packed = b.s("packed")
        k_start = b.s("k_start")
        k_len = b.s("k_len")
        dst_slot = b.s("dst_slot")
        b.emit("s_buffer_load_dword", dsts=[packed], srcs=[rwd, wd_off])
        b.emit("s_buffer_load_dword", dsts=[k_start], srcs=[rwd, scalar("wd4", "s_add_u32", wd_off, 4)])
        b.emit("s_buffer_load_dword", dsts=[k_len], srcs=[rwd, scalar("wd8", "s_add_u32", wd_off, 8)])
        b.emit("s_buffer_load_dword", dsts=[dst_slot], srcs=[rwd, scalar("wd12", "s_add_u32", wd_off, 12)])
        b.emit("s_waitcnt", mods=[{"WaitCnt": {"counter": "lgkmcnt", "value": 0}}])

        ty = scalar("ty", "s_lshr_b32", packed, 16)
        tx = scalar("tx", "s_and_b32", packed, 0xFFFF)
        a_origin_g = vector("a_origin_g", "v_add_u32", scalar("ag0", "s_mul_i32", ty, a_tile_bytes), local_g)
        b_origin_g = vector("b_origin_g", "v_add_u32", scalar("bg0", "s_mul_i32", tx, b_tile_bytes), local_g)

        acc = [[b.a(f"acc_{r}_{i}", dwords=4, align=4) for i in range(cfg.n_sub)] for r in range(cfg.m_sub)]
        for stripe in acc:
            for tile in stripe:
                for t in range(4):
                    b.emit(O.v_accvgpr_write_b32(tile.slice(t, 1), 0))

        k_off = scalar("k_off", "s_mul_i32", k_start, row_bytes)
        k_left = scalar("k_left", "s_mov_b32", k_len)
        k_loop = b.label(".L_sk_k")
        a_bufs = [b.v(f"la_{i}", dwords=4, align=4) for i in range(a_chunks)]
        b_bufs = [b.v(f"lb_{i}", dwords=4, align=4) for i in range(b_chunks)]
        addr = a_origin_g
        for i, buf in enumerate(a_bufs):
            if i:
                addr = vector(f"ag_{i}", "v_add_u32", chunk_stride_g, addr)
            b.emit(O.buffer_load(buf, addr, ra, dwords=4, soffset=k_off))
        addr = b_origin_g
        for i, buf in enumerate(b_bufs):
            if i:
                addr = vector(f"bg_{i}", "v_add_u32", chunk_stride_g, addr)
            b.emit(O.buffer_load(buf, addr, rb, dwords=4, soffset=k_off))
        b.wait(*a_bufs, *b_bufs)

        if swap_flag is not None:
            b.emit("v_cmp_ne_u32", dsts=["vcc"], srcs=[0, swap_flag])
        for i, buf in enumerate(a_bufs):
            sub_off = i * chunk_bytes_lds
            if swap_flag is not None:
                wb = b.v(f"swa_{i}", dwords=4, align=4)
                b.emit(O.v_cndmask_b32(wb.slice(0, 1), buf.slice(0, 1), buf.slice(2, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(1, 1), buf.slice(1, 1), buf.slice(3, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(2, 1), buf.slice(2, 1), buf.slice(0, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(3, 1), buf.slice(3, 1), buf.slice(1, 1), "vcc"))
                _emit_ds_write_with_base(b, lds_waddr, wb, la, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
            else:
                _emit_ds_write_with_base(b, lds_waddr, buf, la, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
        for i, buf in enumerate(b_bufs):
            sub_off = i * chunk_bytes_lds
            if swap_flag is not None:
                wb = b.v(f"swb_{i}", dwords=4, align=4)
                b.emit(O.v_cndmask_b32(wb.slice(0, 1), buf.slice(0, 1), buf.slice(2, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(1, 1), buf.slice(1, 1), buf.slice(3, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(2, 1), buf.slice(2, 1), buf.slice(0, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(3, 1), buf.slice(3, 1), buf.slice(1, 1), "vcc"))
                _emit_ds_write_with_base(b, lds_waddr, wb, lb, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
            else:
                _emit_ds_write_with_base(b, lds_waddr, buf, lb, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
        b.wait_queue("lgkmcnt", 0)
        b.barrier()

        frag_dwords = read_width // 4
        for sub in range(sub_steps):
            pos = vector(f"pos_{sub}", "v_xor_b32", sub * sub_xor_step, lds_frag) if sub else lds_frag
            a_pos = vector(f"apos_{sub}", "v_add_u32", a_wave_off_s, pos)
            b_pos = vector(f"bpos_{sub}", "v_add_u32", b_wave_off_s, pos)
            xs = [b.v(f"x_{sub}_{r}", dwords=frag_dwords, align=frag_dwords) for r in range(cfg.m_sub)]
            ys = [b.v(f"y_{sub}_{i}", dwords=frag_dwords, align=frag_dwords) for i in range(cfg.n_sub)]
            for r, x in enumerate(xs):
                _emit_ds_read_with_base(b, x, a_pos, la, bytes_width=read_width, sub_off=r * 16 * row_bytes)
            for i, y in enumerate(ys):
                _emit_ds_read_with_base(b, y, b_pos, lb, bytes_width=read_width, sub_off=i * 16 * row_bytes)
            for i, y in enumerate(ys):
                if i == 0:
                    b.wait(*xs, y)
                else:
                    b.wait(y)
                for r, x in enumerate(xs):
                    b.mfma(mfma_op, acc[r][i], x, y, acc[r][i])
        b.barrier()
        b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
        b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
        b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
        b.emit("s_cbranch_scc0", srcs=[k_loop])

        # Store full tile directly to C if dst_slot == 0xFFFFFFFF, else to partials[dst_slot].
        b.emit("s_cmp_eq_u32", srcs=[dst_slot, 0xFFFF_FFFF])
        b.emit("s_cbranch_scc0", srcs=[".L_sk_store_partial"])

        row0 = scalar("c_row0", "s_add_u32", scalar("cr0a", "s_mul_i32", ty, cfg.tile_m), wm_row0)
        col0 = scalar("c_col0", "s_add_u32", scalar("cc0a", "s_mul_i32", tx, cfg.tile_n), wn_col0)
        c_base_s = scalar("c_base_s", "s_add_u32", scalar("cb0", "s_mul_i32", row0, pitch), scalar("cb1", "s_lshl_b32", col0, 2))
        c_first = vector("c_first", "v_add_u32", c_base_s, c_local)
        for r, stripe in enumerate(acc):
            out = c_first if r == 0 else vector(f"cr_{r}", "v_add_u32", stripe_pitch, out_r_base)  # noqa: F821
            out_r_base = out
            for t in range(4):
                if t:
                    out = vector(f"co_{r}_{t}", "v_add_u32", pitch, out)
                for i, tile in enumerate(stripe):
                    val = vector(f"cv_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                    b.emit(O.buffer_store(val, out, rc, offset=i * 64))
        b.wait_queue("vmcnt", 0)
        b.emit("s_branch", srcs=[".L_sk_next_seg"])

        b.label(".L_sk_store_partial")
        p_base_s = scalar("p_base_s", "s_add_u32", scalar("pb0", "s_mul_i32", dst_slot, tile_bytes), p_wave_off)
        p_first = vector("p_first", "v_add_u32", p_base_s, p_local)
        for r, stripe in enumerate(acc):
            pout = p_first if r == 0 else vector(f"pr_{r}", "v_add_u32", 16 * p_pitch, pout_r_base)  # noqa: F821
            pout_r_base = pout
            for t in range(4):
                if t:
                    pout = vector(f"po_{r}_{t}", "v_add_u32", p_pitch, pout)
                for i, tile in enumerate(stripe):
                    val = vector(f"pv_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                    b.emit(O.buffer_store(val, pout, rp, offset=i * 64))
        b.wait_queue("vmcnt", 0)

        b.label(".L_sk_next_seg")
        b.emit("s_add_u32", dsts=[seg_idx], srcs=[seg_idx, 1])
        b.emit("s_sub_u32", dsts=[seg_count], srcs=[seg_count, 1])
        b.emit("s_cmp_eq_u32", srcs=[seg_count, 0])
        b.emit("s_cbranch_scc0", srcs=[seg_loop])

        b.label(".L_sk_exit")
        b.endpgm()

    return KernelDef(
        f"gemm_v5_streamk_{cfg.tile_m}x{cfg.tile_n}x{cfg.tile_k}_w{cfg.waves_m}x{cfg.waves_n}",
        args,
        body,
        wgsize=cfg.wgsize,
        target=cfg.target,
        workgroup_ids=(True, False, False),
        meta={"tile": (cfg.tile_m, cfg.tile_n, cfg.tile_k), "stream_k": True},
    )


def build_gemm_v5_streamk_fixup(
    tile_m: int,
    tile_n: int,
    *,
    epilogue: str = "none",
    out_dtype: str = "fp32",
    target: str = "gfx942",
    wgsize: int = 256,
) -> KernelDef:
    """Deterministically reduce Stream-K partial tiles in ascending `k_start` order into `out`."""
    if epilogue not in _VALID_EPILOGUES:
        raise ValueError(f"epilogue must be in {_VALID_EPILOGUES}, got {epilogue!r}")
    if out_dtype not in _VALID_OUT_DTYPES:
        raise ValueError(f"out_dtype must be in {_VALID_OUT_DTYPES}, got {out_dtype!r}")
    if tile_m <= 0 or tile_n <= 0 or (tile_n & (tile_n - 1)) != 0:
        raise ValueError("tile_m must be positive and tile_n must be a positive power of 2")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    has_bias = epilogue != "none"
    if has_bias:
        args = Args(
            partials="ptr", bias="ptr", out="ptr", fixup_desc="ptr",
            m="u32", n="u32", num_partials="u32", num_split_tiles="u32",
        )
    else:
        args = Args(
            partials="ptr", out="ptr", fixup_desc="ptr",
            m="u32", n="u32", num_partials="u32", num_split_tiles="u32",
        )

    def body(b: Builder) -> None:
        if has_bias:
            partials_p, bias_p, out_p, fdesc_p, m, n, num_partials, num_split = b.load_args()
            b.wait(partials_p, bias_p, out_p, fdesc_p, m, n, num_partials, num_split)
        else:
            bias_p = None
            partials_p, out_p, fdesc_p, m, n, num_partials, num_split = b.load_args()
            b.wait(partials_p, out_p, fdesc_p, m, n, num_partials, num_split)

        assert b.wgid_x is not None
        tile_elems = tile_m * tile_n
        tile_bytes = tile_elems * 4
        safe_p = b.s("safe_p")
        b.emit("s_max_u32", dsts=[safe_p], srcs=[num_partials, 1])
        rp = b.make_buffer_rsrc("rp", partials_p, safe_p * tile_bytes)
        out_shift = 1 if out_dtype == "bf16" else 2
        ro = b.make_buffer_rsrc("ro", out_p, (m * n) << out_shift)
        rfd = b.make_buffer_rsrc("rfd", fdesc_p, num_split << 4)
        rbias = b.make_buffer_rsrc("rbias", bias_p, n << 2) if has_bias else None

        foff = b.wgid_x << 4
        packed = b.s("packed")
        first_slot = b.s("first_slot")
        slot_count = b.s("slot_count")
        b.emit("s_buffer_load_dword", dsts=[packed], srcs=[rfd, foff])
        b.emit("s_buffer_load_dword", dsts=[first_slot], srcs=[rfd, foff + 4])
        b.emit("s_buffer_load_dword", dsts=[slot_count], srcs=[rfd, foff + 8])
        b.emit("s_waitcnt", mods=[{"WaitCnt": {"counter": "lgkmcnt", "value": 0}}])
        b.emit("s_cmp_eq_u32", srcs=[slot_count, 0])
        b.emit("s_cbranch_scc1", srcs=[".L_fx_done"])

        ty = b.s("ty")
        tx = b.s("tx")
        b.emit(O.s_lshr_b32(ty, packed, 16))
        b.emit(O.s_and_b32(tx, packed, 0xFFFF))
        row_base = ty * tile_m
        col_base = tx * tile_n
        p_base = first_slot * tile_bytes

        # Runtime loop over all tile_m * tile_n elements in steps of wgsize (low VGPR pressure).
        tn_shift = tile_n.bit_length() - 1
        base_elem = b.s("base_elem")
        b.emit(O.s_mov_b32(base_elem, 0))
        elem_loop = b.label(".L_fx_loop")
        local_idx = b.V.u32()
        b.emit(O.v_add_u32(local_idx, base_elem, b.tid_x))
        with b.lanes(local_idx < tile_elems, skip_if_empty=True):
            lr = b.V.u32()
            lc = b.V.u32()
            b.emit(O.v_lshrrev_b32(lr, tn_shift, local_idx))
            b.emit(O.v_and_b32(lc, tile_n - 1, local_idx))
            acc = b.V.f32(0.0)
            soff = b.s("fx_so")
            b.emit(O.s_mov_b32(soff, p_base))
            rem = b.s("fx_rm")
            b.emit(O.s_mov_b32(rem, slot_count))
            ll = b.label(".L_fx_red")
            pv = b.V.f32()
            b.emit(O.buffer_load(pv, local_idx << 2, rp, soffset=soff))
            b.wait(pv)
            b.emit(O.v_add_f32(acc, acc, pv))
            b.emit(O.s_add_u32(soff, soff, tile_bytes))
            b.emit(O.s_sub_u32(rem, rem, 1))
            b.emit("s_cmp_eq_u32", srcs=[rem, 0])
            b.emit("s_cbranch_scc0", srcs=[ll])

            col = b.V.u32()
            b.emit(O.v_add_u32(col, col_base, lc))
            if has_bias and rbias is not None:
                bv = b.V.f32()
                b.emit(O.buffer_load(bv, col << 2, rbias))
                b.wait(bv)
                b.emit(O.v_add_f32(acc, acc, bv))
            acc = _emit_activation(b, acc, epilogue)

            row = b.V.u32()
            b.emit(O.v_add_u32(row, row_base, lr))
            lin = b.V.u32()
            b.emit(O.v_mul_lo_u32(lin, row, n))
            b.emit(O.v_add_u32(lin, lin, col))
            if out_dtype == "bf16":
                lo_bf = _f32_to_bf16_rne(b, acc)
                partner = b.V.u32()
                b.emit(O.v_xor_b32(partner, 1, b.tid_x))
                partner_addr = b.V.u32()
                b.emit(O.v_lshlrev_b32(partner_addr, 2, partner))
                hi_bf = b.V.u32()
                b.emit(O.ds_bpermute_b32(hi_bf, partner_addr, lo_bf))
                b.wait_queue("lgkmcnt", 0)
                hi_sh = b.V.u32()
                b.emit(O.v_lshlrev_b32(hi_sh, 16, hi_bf))
                packed_bf = b.V.u32()
                b.emit(O.v_or_b32(packed_bf, lo_bf, hi_sh))
                even = b.V.u32()
                b.emit(O.v_and_b32(even, 1, b.tid_x))
                with b.lanes(even.eq(0), skip_if_empty=False):
                    b.emit(O.buffer_store(packed_bf, lin << 1, ro))
            else:
                b.emit(O.buffer_store(acc, lin << 2, ro))
            b.wait_queue("vmcnt", 0)
        b.emit(O.s_add_u32(base_elem, base_elem, wgsize))
        b.emit("s_cmp_lt_u32", srcs=[base_elem, tile_elems])
        b.emit("s_cbranch_scc1", srcs=[elem_loop])
        b.label(".L_fx_done")
        b.endpgm()

    parts = ["gemm_v5_streamk_fixup"]
    if epilogue != "none":
        parts.append(epilogue)
    if out_dtype != "fp32":
        parts.append(out_dtype)
    return KernelDef("_".join(parts), args, body, wgsize=wgsize, target=target)
