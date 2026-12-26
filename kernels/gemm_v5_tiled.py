"""Tiled GEMM v5 with swizzled LDS, optional ping-pong issue and fused epilogues."""

from __future__ import annotations

from kernels._v5.config import GEMM_V5_PRESETS, GemmV5Config, gemm_v5_grid, gemm_v5_reduce_grid
from kernels._v5.epilogue import (
    _activation_consts, _emit_activation, _f32_to_bf16_rne, build_gemm_v5_splitk_reduce,
)
from kernels._v5.lds import _emit_ds_read_with_base, _emit_ds_write_with_base
from kernels._v5.pipeline import emit_pipeline
from kernels._v5.scales import BlockScales
from kernels._v5.streamk import build_gemm_v5_streamk, build_gemm_v5_streamk_fixup, gemm_v5_streamk_plan
from mica.dsl import Args, Builder, KernelDef, Val
from mica.ops import O
from mica.primitives import xcd_swizzle_2d

__all__ = [
    "build_gemm_v5_grouped", "gemm_v5_grouped_plan",
    "GEMM_V5_PRESETS", "GemmV5Config", "build_gemm_v5_tiled", "gemm_v5_grid",
    "build_gemm_v5_splitk_reduce", "gemm_v5_reduce_grid", "gemm_v5_streamk_plan",
    "build_gemm_v5_streamk", "build_gemm_v5_streamk_fixup",
]


def build_gemm_v5_tiled(cfg: GemmV5Config) -> KernelDef:
    """Build A @ B.T with k_tiles per split and full input stride in bytes.

    A[M,K] and B[N,K] store BF16, or E4M3 bytes with FNUZ encoding on
    gfx942 and OCP encoding on gfx950. Outputs are FP32 by default.

    For MXFP4, insert scale_a and scale_b after the packed inputs. Scale arrays
    have shape [rows, K/32] and store E8M0 bytes. Each byte of A/B packs two
    E2M1 values, low nibble first.
    """
    return _build_tiled(cfg, grouped=False)


def _check_grouped(cfg):
    if cfg.split_k != 1 or cfg.epilogue != "none" or cfg.input_dtype not in ("bf16", "fp8"):
        raise ValueError("grouped GEMM requires unsplit BF16 or FP8 and no bias epilogue")


def gemm_v5_grouped_plan(group_sizes, n: int, k: int, cfg: GemmV5Config) -> dict:
    """Map each padded M tile to one expert. Empty experts consume no tiles.

    Inputs are packed in expert order at row_offsets[e]. B is [E,N,K].
    All groups share N and K. The returned table holds one uint32 per M tile.
    """
    _check_grouped(cfg)
    sizes = tuple(group_sizes)
    if not sizes or any(type(m) is not int or m < 0 for m in sizes) or not any(sizes):
        raise ValueError("group_sizes must be nonnegative counts with at least one live row")
    offsets = [0]
    for m in sizes:
        offsets.append(offsets[-1] + m + (-m) % cfg.tile_m)
    grid = gemm_v5_grid(offsets[-1], n, k, cfg)
    experts = [e for e, m in enumerate(sizes) for _ in range((m + cfg.tile_m - 1) // cfg.tile_m)]
    return dict(grid=grid, row_offsets=offsets, tile_experts=experts)


def build_gemm_v5_grouped(cfg: GemmV5Config) -> KernelDef:
    """Launch all experts using (a, b, c, tile_experts, padded_m, n, k_tiles, stride_bytes)."""
    _check_grouped(cfg)
    return _build_tiled(cfg, grouped=True)


def _build_tiled(cfg: GemmV5Config, *, grouped: bool) -> KernelDef:
    has_bias = cfg.split_k == 1 and cfg.epilogue != "none"
    scaled = cfg.input_dtype == "mxfp4"
    pointers = dict(a="ptr", b="ptr")
    if scaled:
        pointers.update(scale_a="ptr", scale_b="ptr")
    pointers["c"] = "ptr"
    if grouped:
        pointers["tile_experts"] = "ptr"
    if has_bias:
        pointers["bias"] = "ptr"
    args = Args(**pointers, m="u32", n="u32", k_tiles="u32", stride_bytes="u32")

    def body(b: Builder) -> None:
        def scalar(name, op, *src):
            dst = b.s(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        def vector(name, op, *src):
            dst = b.v(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        stages = [
            (b.alloc_lds(f"a{s}", cfg.stage_a_bytes), b.alloc_lds(f"b{s}", cfg.stage_b_bytes))
            for s in range(cfg.stages)
        ]

        *bases, m, n, k_tiles, stride = b.load_args()
        ptr = dict(zip(pointers, bases, strict=True))
        a, wt, c, bias_p = ptr["a"], ptr["b"], ptr["c"], ptr.get("bias")

        assert b.wgid_x is not None and b.wgid_y is not None
        wg_x, wg_y = b.wgid_x, b.wgid_y
        if cfg.xcd_swizzle is not None:
            gx_s, gy_s = cfg.xcd_swizzle
            wg_x, wg_y = xcd_swizzle_2d(b, wg_x, wg_y, gx=gx_s, gy=gy_s)

        if grouped:
            expert = b.S.u32()
            tile_offset = scalar("tile_offset", "s_lshl_b32", wg_y, 2)
            b.emit("s_load_dword", dsts=[expert], srcs=[ptr["tile_experts"], tile_offset])
            matrix_bytes = scalar("matrix_bytes", "s_mul_i32", n, stride)
            b.wait(expert)
            wt = b.ptr_offset(wt, expert, matrix_bytes, tag="expert_weight")

        ra = b.make_buffer_rsrc("ra", a, scalar("size_a", "s_mul_i32", m, stride))
        rb = b.make_buffer_rsrc("rb", wt, scalar("size_b", "s_mul_i32", n, stride))
        out_elem_shift = 1 if (cfg.split_k == 1 and cfg.out_dtype == "bf16") else 2
        pitch = scalar("pitch", "s_lshl_b32", n, out_elem_shift)
        plane_bytes = scalar("plane_bytes", "s_mul_i32", m, pitch)
        if cfg.split_k > 1:
            assert b.wgid_z is not None
            total_c = scalar("total_c", "s_mul_i32", plane_bytes, cfg.split_k)
            rc = b.make_buffer_rsrc("rc", c, total_c)
            c_plane_off = scalar("c_plane_off", "s_mul_i32", b.wgid_z, plane_bytes)
            k_slice_bytes = scalar("k_slice_bytes", "s_mul_i32", k_tiles, cfg.row_bytes)
            k_base = scalar("k_base", "s_mul_i32", b.wgid_z, k_slice_bytes)
        else:
            rc = b.make_buffer_rsrc("rc", c, plane_bytes)
            c_plane_off = scalar("c_plane_off", "s_mov_b32", 0)
            k_base = scalar("k_base", "s_mov_b32", 0)
        rbias = b.make_buffer_rsrc("rbias", bias_p, scalar("bias_bytes", "s_lshl_b32", n, 2)) if has_bias else None

        # Wave grid coordinates.
        wave_v = vector("wave_v", "v_lshrrev_b32", 6, b.tid_x)
        wave_s = scalar("wave_s", "v_readfirstlane_b32", wave_v)
        # Map waves in row-major (waves_m x waves_n): wm = wave // waves_n, wn = wave % waves_n.
        wn_shift = cfg.waves_n.bit_length() - 1
        wm_s = scalar("wm_s", "s_lshr_b32", wave_s, wn_shift)
        wn_s = scalar("wn_s", "s_and_b32", wave_s, cfg.waves_n - 1)
        wm_v = vector("wm_v", "v_lshrrev_b32", wn_shift, wave_v)
        wn_v = vector("wn_v", "v_and_b32", cfg.waves_n - 1, wave_v)

        # Global -> register -> LDS geometry: 16B per lane.
        row_bytes = cfg.row_bytes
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

        a_tile_bytes = scalar("a_tile_bytes", "s_mul_i32", stride, cfg.tile_m)
        b_tile_bytes = scalar("b_tile_bytes", "s_mul_i32", stride, cfg.tile_n)
        a_base_g = scalar("a_base_g", "s_mul_i32", wg_y, a_tile_bytes)
        b_base_g = scalar("b_base_g", "s_mul_i32", wg_x, b_tile_bytes)
        a_origin_g = vector("a_origin_g", "v_add_u32", a_base_g, local_g)
        b_origin_g = vector("b_origin_g", "v_add_u32", b_base_g, local_g)
        chunk_stride_g = scalar("chunk_stride_g", "s_mul_i32", stride, rows_per_chunk)
        chunk_bytes_lds = rows_per_chunk * row_bytes

        # Precompute swizzled LDS write and read addresses directly from tid_x (`v0`).
        j = vector("j", "v_and_b32", 15, b.tid_x)
        group = vector("group", "v_lshrrev_b32", 4, b.tid_x)
        g = vector("g", "v_and_b32", 3, group)

        if cfg.use_wide_mfma:
            row_shift = row_bytes.bit_length() - 1
            xor_shift = 8 - row_shift
            mask = threads_per_row - 1
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", xor_shift, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", mask, row_half_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", row_shift, row_ld)
            col_lds_w = vector("col_lds_w", "v_lshlrev_b32", 4, col_swz_w)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w)

            j_half = vector("j_half", "v_lshrrev_b32", xor_shift, j)
            j_swz = vector("j_swz", "v_and_b32", mask, j_half)
            chunk_r = vector("chunk_r", "v_xor_b32", g, j_swz)
            row_lds_r = vector("row_lds_r", "v_lshlrev_b32", row_shift, j)
            col_lds_r = vector("col_lds_r", "v_lshlrev_b32", 4, chunk_r)
            lds_frag = vector("lds_frag", "v_add_u32", row_lds_r, col_lds_r)
            sub_steps = row_bytes // 64
            sub_xor_step = 64
            read_width = 16
        elif row_bytes == 128:
            # 128 B/row: 8B XOR swizzle mapped to single 16B ds_write_b128 by
            # swapping the two 8B halves in registers on odd rows (zero mid-stage barrier).
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_ld)
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, row_half_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", 7, row_ld)
            col_lds_w = vector("col_lds_w", "v_lshlrev_b32", 4, col_swz_w)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w)

            chunk_r = vector("chunk_r", "v_xor_b32", j, g)
            row_lds_r = vector("row_lds_r", "v_lshlrev_b32", 7, j)
            col_lds_r = vector("col_lds_r", "v_lshlrev_b32", 3, chunk_r)
            lds_frag = vector("lds_frag", "v_add_u32", row_lds_r, col_lds_r)
            sub_steps = 4
            sub_xor_step = 32
            read_width = 8
        else:
            # 64 B/row: 8B XOR swizzle mapped to single 16B ds_write_b128 by
            # swapping the two 8B halves in registers when (row >> 1) is odd.
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_half_ld)
            row_q_ld = vector("row_q_ld", "v_lshrrev_b32", 2, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 3, row_q_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", 6, row_ld)
            col_lds_w = vector("col_lds_w", "v_lshlrev_b32", 4, col_swz_w)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w)

            j_half = vector("j_half", "v_lshrrev_b32", 1, j)
            j_swz = vector("j_swz", "v_and_b32", 7, j_half)
            chunk_r = vector("chunk_r", "v_xor_b32", g, j_swz)
            row_lds_r = vector("row_lds_r", "v_lshlrev_b32", 6, j)
            col_lds_r = vector("col_lds_r", "v_lshlrev_b32", 3, chunk_r)
            lds_frag = vector("lds_frag", "v_add_u32", row_lds_r, col_lds_r)
            sub_steps = 2
            sub_xor_step = 32
            read_width = 8

        # Wave-specific read base offsets in LDS.
        wave_m_rows = cfg.m_sub * 16
        wave_n_rows = cfg.n_sub * 16
        a_wave_off_s = scalar("a_wave_off", "s_mul_i32", wm_s, wave_m_rows * row_bytes)
        b_wave_off_s = scalar("b_wave_off", "s_mul_i32", wn_s, wave_n_rows * row_bytes)
        a_sub_stride = 16 * row_bytes
        b_sub_stride = 16 * row_bytes

        scales = None
        if scaled:
            scales = BlockScales(b, cfg, ptr["scale_a"], ptr["scale_b"], m, n, stride,
                                 wg_y, wg_x, wm_s, wn_s, j, g, k_base, k_tiles)

        # Initialize accumulators.
        acc = [[b.a(f"acc_{r}_{i}", dwords=4, align=4) for i in range(cfg.n_sub)] for r in range(cfg.m_sub)]
        for stripe in acc:
            for tile in stripe:
                for t in range(4):
                    b.emit(O.v_accvgpr_write_b32(tile.slice(t, 1), 0))

        # Global load helpers (reusable 4-dword buffers for low register pressure).
        def issue_global_loads(soff, tag):
            a_bufs = [b.v(f"la_{tag}_{i}", dwords=4, align=4) for i in range(a_chunks)]
            b_bufs = [b.v(f"lb_{tag}_{i}", dwords=4, align=4) for i in range(b_chunks)]
            addr = a_origin_g
            for i, buf in enumerate(a_bufs):
                if i:
                    addr = vector(f"ag_{tag}_{i}", "v_add_u32", chunk_stride_g, addr)
                b.emit(O.buffer_load(buf, addr, ra, dwords=4, soffset=soff))
            addr = b_origin_g
            for i, buf in enumerate(b_bufs):
                if i:
                    addr = vector(f"bg_{tag}_{i}", "v_add_u32", chunk_stride_g, addr)
                b.emit(O.buffer_load(buf, addr, rb, dwords=4, soffset=soff))
            return a_bufs, b_bufs

        def _swap_and_write_b128(buf, region, sub_off):
            if cfg.use_wide_mfma:
                _emit_ds_write_with_base(
                    b, lds_waddr0, buf, region, bytes_width=16, sub_off=sub_off,
                    byte_range=(sub_off, sub_off + chunk_bytes_lds),
                )
                return
            wbuf = b.v(f"sw_{region.name}_{sub_off}", dwords=4, align=4)
            b.emit(O.v_cndmask_b32(wbuf.slice(0, 1), buf.slice(0, 1), buf.slice(2, 1), "vcc"))
            b.emit(O.v_cndmask_b32(wbuf.slice(1, 1), buf.slice(1, 1), buf.slice(3, 1), "vcc"))
            b.emit(O.v_cndmask_b32(wbuf.slice(2, 1), buf.slice(2, 1), buf.slice(0, 1), "vcc"))
            b.emit(O.v_cndmask_b32(wbuf.slice(3, 1), buf.slice(3, 1), buf.slice(1, 1), "vcc"))
            _emit_ds_write_with_base(
                b, lds_waddr0, wbuf, region, bytes_width=16, sub_off=sub_off,
                byte_range=(sub_off, sub_off + chunk_bytes_lds),
            )

        def write_lds_stage(stage, a_bufs, b_bufs):
            la, lb = stages[stage]
            if not cfg.use_wide_mfma:
                b.emit("v_cmp_ne_u32", dsts=["vcc"], srcs=[0, swap_flag])
            for i, buf in enumerate(a_bufs):
                _swap_and_write_b128(buf, la, i * chunk_bytes_lds)
            for i, buf in enumerate(b_bufs):
                _swap_and_write_b128(buf, lb, i * chunk_bytes_lds)

        # Double-buffer LDS fragment reads across `sub_steps` so next sub-tile's ds_read
        # overlaps with current sub-tile's MFMA issue (when unified VGPR budget permits).
        frag_dwords = read_width // 4
        use_ds_db = sub_steps >= 2 and (cfg.agprs_per_wave + 2 * (cfg.m_sub + cfg.n_sub) * frag_dwords + 80 <= 256)

        def compute_stage(stage, tag, *, drain=False):
            la, lb = stages[stage]

            def issue_sub(sub, bank_tag):
                pos = vector(f"pos_{tag}_{sub}", "v_xor_b32", sub * sub_xor_step, lds_frag) if sub else lds_frag
                a_pos = vector(f"apos_{tag}_{sub}", "v_add_u32", a_wave_off_s, pos)
                b_pos = vector(f"bpos_{tag}_{sub}", "v_add_u32", b_wave_off_s, pos)
                xs = [b.v(f"x_{bank_tag}_{r}", dwords=frag_dwords, align=frag_dwords) for r in range(cfg.m_sub)]
                ys = [b.v(f"y_{bank_tag}_{i}", dwords=frag_dwords, align=frag_dwords) for i in range(cfg.n_sub)]
                for r, x in enumerate(xs):
                    _emit_ds_read_with_base(b, x, a_pos, la, bytes_width=read_width, sub_off=r * a_sub_stride)
                for i, y in enumerate(ys):
                    _emit_ds_read_with_base(b, y, b_pos, lb, bytes_width=read_width, sub_off=i * b_sub_stride)
                return xs, ys

            if scales is not None:
                scale_a, scale_b = scales.load(drain)
            pending = issue_sub(0, f"{tag}_b0") if use_ds_db else None
            for sub in range(sub_steps):
                xs, ys = pending if pending is not None else issue_sub(sub, f"{tag}_{sub}")
                if use_ds_db and sub + 1 < sub_steps:
                    pending = issue_sub(sub + 1, f"{tag}_b{sub + 1}")
                if cfg.pingpong:
                    b.emit(O.s_setprio(1))
                for i, y in enumerate(ys):
                    if i == 0:
                        b.wait(*xs, y)
                    else:
                        b.wait(y)
                    for r, x in enumerate(xs):
                        tile = acc[r][i]
                        if scales is None:
                            b.mfma(cfg.mfma_op, tile, x, y, tile)
                        else:
                            b.emit(O.mfma_scale_mxfp4_16x16x128(tile, x, y, scale_a[r], scale_b[i]))
                if cfg.pingpong:
                    b.emit(O.s_setprio(0))

        k_off = scalar("k_off", "s_mov_b32", k_base)
        k_left = scalar("k_left", "s_sub_u32", k_tiles, 1)

        emit_pipeline(b, cfg, wave_v, k_off, k_left, issue_global_loads, write_lds_stage, compute_stage)

        # Epilogue: C[row, col] where row = wg_y*tile_m + wm*wave_m + r*16 + 4*g + t,
        # col = wg_x*tile_n + wn*wave_n + i*16 + j.
        wg_row0 = scalar("wg_row0", "s_mul_i32", wg_y, cfg.tile_m)
        wm_row0 = scalar("wm_row0", "s_mul_i32", wm_s, wave_m_rows)
        row_origin_s = scalar("row_origin_s", "s_add_u32", wg_row0, wm_row0)
        row_origin_bytes_s = scalar("row_origin_bytes_s", "s_mul_i32", row_origin_s, pitch)

        wg_col0 = scalar("wg_col0", "s_mul_i32", wg_x, cfg.tile_n)
        wn_col0 = scalar("wn_col0", "s_mul_i32", wn_s, wave_n_rows)
        col_origin_s = scalar("col_origin_s", "s_add_u32", wg_col0, wn_col0)

        # Load bias once per N subtile if fused epilogue is enabled.
        biases: list[Val | None] = [None] * cfg.n_sub
        if has_bias and rbias is not None:
            bias_base_byte = vector("bias_base_byte", "v_lshlrev_b32", 2, j)
            col_orig_b = scalar("col_orig_b", "s_lshl_b32", col_origin_s, 2)
            bias_col_v = vector("bias_col_v", "v_add_u32", col_orig_b, bias_base_byte)
            for i in range(cfg.n_sub):
                bv = b.V.f32()
                b.emit(O.buffer_load(bv, bias_col_v, rbias, offset=i * 64))
                biases[i] = bv
            b.wait(*[bv for bv in biases if bv is not None])

        c_base_s = scalar("c_base_s", "s_add_u32", c_plane_off, row_origin_bytes_s)
        col_origin_bytes_s = scalar("col_origin_bytes_s", "s_lshl_b32", col_origin_s, out_elem_shift)
        c_base_s = scalar("c_base_s2", "s_add_u32", c_base_s, col_origin_bytes_s)

        g4 = vector("g4", "v_lshlrev_b32", 2, g)
        row_off_v = vector("row_off_v", "v_mul_i32_i24", pitch, g4)
        col_off_v = vector("col_off_v", "v_lshlrev_b32", out_elem_shift, j)
        c_first = vector("c_first", "v_add_u32", row_off_v, col_off_v)
        c_first = vector("c_first2", "v_add_u32", c_base_s, c_first)
        stripe_pitch = scalar("stripe_pitch", "s_lshl_b32", pitch, 4)

        is_bf16 = cfg.split_k == 1 and cfg.out_dtype == "bf16"
        act_consts = _activation_consts(b, cfg.epilogue) if cfg.split_k == 1 else {}
        if is_bf16:
            # Partner lane `tid ^ 1` byte address for ds_bpermute_b32 packing.
            partner = vector("partner", "v_xor_b32", 1, b.tid_x)
            partner_addr = vector("partner_addr", "v_lshlrev_b32", 2, partner)
            even_lane = vector("even_lane", "v_and_b32", 1, b.tid_x)
            bf16_mask_abs = b.V.u32(0x7FFF_FFFF)
            bf16_exp_inf = b.V.u32(0x7F80_0000)

        for r, stripe in enumerate(acc):
            out = c_first if r == 0 else vector(f"c_row_{r}", "v_add_u32", stripe_pitch, out_r_base)  # noqa: F821
            out_r_base = out
            for t in range(4):
                if t:
                    out = vector(f"out_{r}_{t}", "v_add_u32", pitch, out)
                if is_bf16:
                    row_lo: list[Val] = []
                    row_hi: list[Val] = []
                    for i, tile in enumerate(stripe):
                        val = vector(f"cval_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                        if has_bias and biases[i] is not None:
                            tmp = b.V.f32()
                            b.emit(O.v_add_f32(tmp, val, biases[i]))
                            val = tmp
                        if cfg.split_k == 1 and cfg.epilogue != "none":
                            val = _emit_activation(b, val, cfg.epilogue, consts=act_consts)
                        lo_bf = _f32_to_bf16_rne(b, val, mask_abs=bf16_mask_abs, exp_inf=bf16_exp_inf)
                        hi_src = b.V.u32()
                        b.emit(O.ds_bpermute_b32(hi_src, partner_addr, lo_bf))
                        row_lo.append(lo_bf)
                        row_hi.append(hi_src)
                    b.wait_queue("lgkmcnt", 0)
                    packed_row: list[Val] = []
                    for lo_bf, hi_src in zip(row_lo, row_hi):
                        hi_shift = b.V.u32()
                        b.emit(O.v_lshlrev_b32(hi_shift, 16, hi_src))
                        packed = b.V.u32()
                        b.emit(O.v_or_b32(packed, lo_bf, hi_shift))
                        packed_row.append(packed)
                    # Mask EXEC once per row so odd lanes never issue stores (safe even when C >= 2 GiB).
                    with b.lanes(even_lane.eq(0), skip_if_empty=False):
                        for i, packed in enumerate(packed_row):
                            b.emit(O.buffer_store(packed, out, rc, offset=i * 32))
                else:
                    for i, tile in enumerate(stripe):
                        val = vector(f"cval_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                        if has_bias and biases[i] is not None:
                            tmp = b.V.f32()
                            b.emit(O.v_add_f32(tmp, val, biases[i]))
                            val = tmp
                        if cfg.split_k == 1 and cfg.epilogue != "none":
                            val = _emit_activation(b, val, cfg.epilogue, consts=act_consts)
                        b.emit(O.buffer_store(val, out, rc, offset=i * 64))

        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        cfg.name + ("_grouped" if grouped else ""),
        args,
        body,
        wgsize=cfg.wgsize,
        target=cfg.target,
        workgroup_ids=(True, True, cfg.split_k > 1),
        meta={
            "tile": (cfg.tile_m, cfg.tile_n, cfg.tile_k),
            "waves": (cfg.waves_m, cfg.waves_n),
            "split_k": cfg.split_k,
            "double_buffer": cfg.double_buffer,
            "pingpong": cfg.pingpong,
            "epilogue": cfg.epilogue,
            "out_dtype": cfg.out_dtype,
            "lds_bytes": cfg.lds_bytes,
            "wide_mfma": cfg.use_wide_mfma,
        },
    )
