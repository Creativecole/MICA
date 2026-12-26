"""FP8 MFMA split-K GEMM (`gfx942`/`gfx950`) and CDNA4 MXFP4 scaled MFMA GEMM (`gfx950`)."""

from __future__ import annotations

from mica.dsl import Args, Builder, KernelDef, cdiv
from mica.ops import O


def gemm_fp8_splitk_grid(
    m: int,
    n: int,
    k: int,
    *,
    split_k: int = 1,
) -> tuple[int, int, int]:
    """Grid `(N/64, M/64, split_k)` for FP8 `A[M,K] @ B[N,K].T` into `partial[split_k, M, N]`."""
    if min(m, n, k, split_k) <= 0:
        raise ValueError("gemm_fp8_splitk requires positive m, n, k, split_k")
    if m % 64 or n % 64 or k % (32 * split_k):
        raise ValueError("require m % 64 == 0, n % 64 == 0, k % (32 * split_k) == 0")
    if n // 64 > 65535 or m // 64 > 65535 or split_k > 65535:
        raise ValueError("grid dimensions exceed 16-bit limit")
    if max(m * k, n * k, split_k * m * n * 4) >= (1 << 32):
        raise ValueError("buffer size exceeds 32-bit descriptor limit")
    return n // 64, m // 64, split_k


def build_gemm_fp8_splitk(*, target: str = "gfx942") -> KernelDef:
    """Build 4-wave (64x64 tile, k_step=32) FP8 MFMA GEMM with Z-axis split-K.

    On `gfx942` operands are FNUZ E4M3; on `gfx950` operands are OCP E4M3.
    """
    args = Args(
        a="ptr",
        b="ptr",
        partial="ptr",
        m="u32",
        n="u32",
        k_steps_per_split="u32",
        k_bytes="u32",
    )

    def body(b: Builder) -> None:
        a_ptr, b_ptr, p_ptr, m, n, k_steps, k_bytes = b.load_args()
        assert b.wgid_x is not None and b.wgid_y is not None and b.wgid_z is not None

        def ptr_add_64(tag: str, ptr, elem_idx, pitch):
            lo, hi = b.s(f"{tag}_lo"), b.s(f"{tag}_hi")
            base = b.s(f"{tag}_base", dwords=2, align=2)
            b.emit(O.s_mul_i32(lo, elem_idx, pitch))
            b.emit(O.s_mul_hi_u32(hi, elem_idx, pitch))
            b.emit(O.s_add_u32(base.slice(0, 1), ptr.slice(0, 1), lo))
            b.emit(O.s_addc_u32(base.slice(1, 1), ptr.slice(1, 1), hi))
            return base

        # Each WG computes 64x64 using 4 waves (2x2 arrangement of 32x32 wave tiles).
        size_a = b.s("size_a")
        size_b = b.s("size_b")
        b.emit(O.s_mul_i32(size_a, m, k_bytes))
        b.emit(O.s_mul_i32(size_b, n, k_bytes))
        ra = b.make_buffer_rsrc("ra", a_ptr, size_a)
        rb = b.make_buffer_rsrc("rb", b_ptr, size_b)

        mn = b.s("mn")
        b.emit(O.s_mul_i32(mn, m, n))
        c_pitch = b.s("c_pitch")
        b.emit(O.s_lshl_b32(c_pitch, n, 2))
        mn_bytes = b.s("mn_bytes_real")
        b.emit(O.s_lshl_b32(mn_bytes, mn, 2))
        p_split_base = ptr_add_64("p_sp", p_ptr, b.wgid_z, mn_bytes)
        rc = b.make_buffer_rsrc("rc", p_split_base, mn_bytes)

        wave_v = b.tid_x >> 6
        wave = b.s("wave")
        b.emit(O.v_readfirstlane_b32(wave, wave_v))
        wave_r = b.s("wave_r")
        b.emit(O.s_lshr_b32(wave_r, wave, 1))
        wave_c = b.s("wave_c")
        b.emit(O.s_and_b32(wave_c, wave, 1))

        # Tile origins in elements.
        wg_m = b.s("wg_m")
        wg_n = b.s("wg_n")
        b.emit(O.s_lshl_b32(wg_m, b.wgid_y, 6))
        b.emit(O.s_lshl_b32(wg_n, b.wgid_x, 6))
        wm_off = b.s("wm_off")
        wn_off = b.s("wn_off")
        b.emit(O.s_lshl_b32(wm_off, wave_r, 5))
        b.emit(O.s_lshl_b32(wn_off, wave_c, 5))
        row_base_s = b.s("row_base_s")
        col_base_s = b.s("col_base_s")
        b.emit(O.s_add_u32(row_base_s, wg_m, wm_off))
        b.emit(O.s_add_u32(col_base_s, wg_n, wn_off))

        # Initial K byte offset for this split: wgid_z * k_steps * 32.
        k_slice_bytes = b.s("k_slice_bytes")
        b.emit(O.s_lshl_b32(k_slice_bytes, k_steps, 5))
        k_off = b.s("k_off")
        b.emit(O.s_mul_i32(k_off, b.wgid_z, k_slice_bytes))

        # MFMA 16x16x32 FP8: lane 16*g + j holds 8 bytes at K = 8*g of row j.
        lane = b.tid_x & 63
        j = lane & 15
        g = lane >> 4
        g_bytes = g << 3

        # Precompute row byte bases for both 16-row A subtiles and both 16-col B subtiles.
        a_row_byte = []
        b_row_byte = []
        for s_idx in range(2):
            sub_m = b.s(f"sub_m_{s_idx}")
            b.emit(O.s_add_u32(sub_m, row_base_s, s_idx * 16))
            ar = b.V.u32()
            b.emit(O.v_add_u32(ar, sub_m, j))
            a_row_byte.append(ar * k_bytes + g_bytes)

            sub_n = b.s(f"sub_n_{s_idx}")
            b.emit(O.s_add_u32(sub_n, col_base_s, s_idx * 16))
            br = b.V.u32()
            b.emit(O.v_add_u32(br, sub_n, j))
            b_row_byte.append(br * k_bytes + g_bytes)

        acc = [[b.a(f"acc_{mi}_{ni}", dwords=4, align=4) for ni in range(2)] for mi in range(2)]
        for mi in range(2):
            for ni in range(2):
                for r in range(4):
                    b.emit(O.v_accvgpr_write_b32(acc[mi][ni].slice(r, 1), 0))

        left = b.s("k_left")
        b.emit(O.s_sub_u32(left, k_steps, 1))
        lbl = b.label(".L_fp8_k")
        a_frags = [b.v(f"af_{mi}", dwords=2, align=2) for mi in range(2)]
        b_frags = [b.v(f"bf_{ni}", dwords=2, align=2) for ni in range(2)]
        for mi in range(2):
            b.emit(O.buffer_load(a_frags[mi], a_row_byte[mi], ra, dwords=2, soffset=k_off))
        for ni in range(2):
            b.emit(O.buffer_load(b_frags[ni], b_row_byte[ni], rb, dwords=2, soffset=k_off))
        b.wait(*a_frags, *b_frags)
        for mi in range(2):
            for ni in range(2):
                b.emit(O.mfma_fp8_16x16x32(acc[mi][ni], a_frags[mi], b_frags[ni]))
        b.emit(O.s_add_u32(k_off, k_off, 32))
        b.emit(O.s_sub_u32(left, left, 1))
        b.emit("s_cbranch_scc0", srcs=[lbl])

        # Store 2x2 tiles of 16x16 FP32 output.
        c_col = j << 2
        c_row_in_tile = g << 2
        for mi in range(2):
            sub_m = b.s(f"cm_{mi}")
            b.emit(O.s_add_u32(sub_m, row_base_s, mi * 16))
            for ni in range(2):
                sub_n = b.s(f"cn_{ni}")
                b.emit(O.s_add_u32(sub_n, col_base_s, ni * 16))
                tile = acc[mi][ni]
                for r in range(4):
                    row_v = b.V.u32()
                    b.emit(O.v_add_u32(row_v, sub_m, c_row_in_tile + r))
                    col_v = b.V.u32()
                    b.emit(O.v_add_u32(col_v, sub_n << 2, c_col))
                    out_off = row_v * c_pitch + col_v
                    val = b.V.f32()
                    b.emit(O.v_accvgpr_read_b32(val, tile.slice(r, 1)))
                    b.emit(O.buffer_store(val, out_off, rc))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        "gemm_fp8_splitk",
        args,
        body,
        wgsize=256,
        target=target,
        workgroup_ids=(True, True, True),
    )


def splitk_reduce_grid(total_elems: int, *, split_k: int = 1, wgsize: int = 256) -> tuple[int, int, int]:
    """Grid for summing `partial[split_k, total_elems]` into `out[total_elems]`."""
    if min(total_elems, split_k) <= 0:
        raise ValueError("splitk_reduce requires positive total_elems and split_k")
    if total_elems * split_k * 4 >= 1 << 32:
        raise ValueError("partial planes exceed the 32-bit descriptor limit")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    return cdiv(total_elems, wgsize), 1, 1


def build_splitk_reduce(*, target: str = "gfx942", wgsize: int = 256) -> KernelDef:
    """Reduce `split_k` FP32 partial buffers into a single `[M, N]` output."""
    args = Args(partial="ptr", out="ptr", total_elems="u32", split_k="u32")

    def body(b: Builder) -> None:
        p_ptr, out_ptr, total_elems, split_k = b.load_args()
        assert b.wgid_x is not None
        elem_bytes = total_elems << 2
        total_bytes = b.s("total_bytes")
        b.emit(O.s_mul_i32(total_bytes, elem_bytes, split_k))
        rp = b.make_buffer_rsrc("rp", p_ptr, total_bytes)
        ro = b.make_buffer_rsrc("ro", out_ptr, elem_bytes)

        idx = (b.wgid_x * wgsize) + b.tid_x
        with b.lanes(idx < total_elems, skip_if_empty=True):
            # Advance a uniform plane offset so inactive tail lanes never
            # participate in the loop-carried vector address calculation.
            off = b.V.u32(idx << 2)
            plane = b.s("plane_offset")
            b.emit(O.s_mov_b32(plane, 0))
            acc = b.V.f32(0.0)
            left = b.s("left")
            b.emit(O.s_sub_u32(left, split_k, 1))
            lbl = b.label(".L_sk_red")
            val = b.V.f32()
            b.emit(O.buffer_load(val, off, rp, soffset=plane))
            b.wait(val)
            b.emit(O.v_add_f32(acc, acc, val))
            b.emit(O.s_add_u32(plane, plane, elem_bytes))
            b.emit(O.s_sub_u32(left, left, 1))
            b.emit("s_cbranch_scc0", srcs=[lbl])
            b.emit(O.buffer_store(acc, idx << 2, ro))
            b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef("splitk_reduce_f32", args, body, wgsize=wgsize, target=target)


def gemm_mxfp4_grid(m: int, n: int, k: int) -> tuple[int, int, int]:
    """Grid `(N/16, M/16, 1)` for CDNA4 MXFP4 `A[M,K/2] @ B[N,K/2].T` with E8M0 block scales."""
    if min(m, n, k) <= 0:
        raise ValueError("gemm_mxfp4 requires positive m, n, k")
    if m % 16 or n % 16 or k % 128:
        raise ValueError("gemm_mxfp4 requires m % 16 == 0, n % 16 == 0, k % 128 == 0")
    if n // 16 > 65535 or m // 16 > 65535:
        raise ValueError("grid dimensions exceed 16-bit limit")
    if max(m * (k // 2), n * (k // 2), m * n * 4) >= 1 << 32:
        raise ValueError("MXFP4 buffer size exceeds the 32-bit descriptor limit")
    return n // 16, m // 16, 1


def build_gemm_mxfp4_cdna4(*, target: str = "gfx950") -> KernelDef:
    """Build native `gfx950` Wave64 MXFP4 scaled MFMA GEMM (`v_mfma_scale_f32_16x16x128_f8f6f4`)."""
    if target.lower() != "gfx950":
        raise ValueError("MXFP4 scaled MFMA requires target='gfx950'")
    args = Args(
        a="ptr",
        b="ptr",
        scale_a="ptr",
        scale_b="ptr",
        c="ptr",
        m="u32",
        n="u32",
        k_steps="u32",
    )

    def body(b: Builder) -> None:
        a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, m, n, k_steps = b.load_args()
        assert b.wgid_x is not None and b.wgid_y is not None

        k_bytes = b.s("k_bytes")
        b.emit(O.s_lshl_b32(k_bytes, k_steps, 6))  # K/2 bytes = k_steps * 64
        s_bytes = b.s("s_bytes")
        b.emit(O.s_lshl_b32(s_bytes, k_steps, 2))  # K/32 scale bytes = k_steps * 4

        size_a = b.s("size_a")
        size_b = b.s("size_b")
        size_sa = b.s("size_sa")
        size_sb = b.s("size_sb")
        c_pitch = b.s("c_pitch")
        size_c = b.s("size_c")
        b.emit(O.s_mul_i32(size_a, m, k_bytes))
        b.emit(O.s_mul_i32(size_b, n, k_bytes))
        b.emit(O.s_mul_i32(size_sa, m, s_bytes))
        b.emit(O.s_mul_i32(size_sb, n, s_bytes))
        b.emit(O.s_lshl_b32(c_pitch, n, 2))
        b.emit(O.s_mul_i32(size_c, m, c_pitch))

        ra = b.make_buffer_rsrc("ra", a_ptr, size_a)
        rb = b.make_buffer_rsrc("rb", b_ptr, size_b)
        rsa = b.make_buffer_rsrc("rsa", sa_ptr, size_sa)
        rsb = b.make_buffer_rsrc("rsb", sb_ptr, size_sb)
        rc = b.make_buffer_rsrc("rc", c_ptr, size_c)

        # Lane 16*g + j holds 16 bytes (32 FP4 elements) at byte offset g*16 of row j,
        # and E8M0 scale byte at offset `row * s_bytes + k_step * 4 + g`.
        lane = b.tid_x & 63
        j = lane & 15
        g = lane >> 4
        wg_m = b.s("wg_m")
        wg_n = b.s("wg_n")
        b.emit(O.s_lshl_b32(wg_m, b.wgid_y, 4))
        b.emit(O.s_lshl_b32(wg_n, b.wgid_x, 4))

        row_a = b.V.u32()
        row_b = b.V.u32()
        b.emit(O.v_add_u32(row_a, wg_m, j))
        b.emit(O.v_add_u32(row_b, wg_n, j))
        a_off = b.V.u32(row_a * k_bytes + (g << 4))
        b_off = b.V.u32(row_b * k_bytes + (g << 4))
        # Load the aligned 4-byte E8M0 scale word per row and extract lane's byte `g`.
        sa_off = b.V.u32(row_a * s_bytes)
        sb_off = b.V.u32(row_b * s_bytes)
        g_shift = g << 3

        acc = b.a("acc", dwords=4, align=4)
        for r in range(4):
            b.emit(O.v_accvgpr_write_b32(acc.slice(r, 1), 0))

        left = b.s("k_left")
        b.emit(O.s_sub_u32(left, k_steps, 1))
        lbl = b.label(".L_mxfp4_k")
        af = b.v("af", dwords=4, align=4)
        bf = b.v("bf", dwords=4, align=4)
        sa_w = b.V.u32()
        sb_w = b.V.u32()
        b.emit(O.buffer_load(af, a_off, ra, dwords=4))
        b.emit(O.buffer_load(bf, b_off, rb, dwords=4))
        b.emit(O.buffer_load(sa_w, sa_off, rsa))
        b.emit(O.buffer_load(sb_w, sb_off, rsb))
        b.wait(af, bf, sa_w, sb_w)
        sa_b = b.V.u32()
        sb_b = b.V.u32()
        b.emit(O.v_lshrrev_b32(sa_b, g_shift, sa_w))
        b.emit(O.v_lshrrev_b32(sb_b, g_shift, sb_w))
        b.emit(O.v_and_b32(sa_b, 0xFF, sa_b))
        b.emit(O.v_and_b32(sb_b, 0xFF, sb_b))
        b.emit(O.mfma_scale_mxfp4_16x16x128(acc, af, bf, sa_b, sb_b))
        b.emit(O.v_add_u32(a_off, 64, a_off))
        b.emit(O.v_add_u32(b_off, 64, b_off))
        b.emit(O.v_add_u32(sa_off, 4, sa_off))
        b.emit(O.v_add_u32(sb_off, 4, sb_off))
        b.emit(O.s_sub_u32(left, left, 1))
        b.emit("s_cbranch_scc0", srcs=[lbl])

        c_col = j << 2
        c_row_base = g << 2
        for r in range(4):
            rv = b.V.u32()
            b.emit(O.v_add_u32(rv, wg_m, c_row_base + r))
            cv = b.V.u32()
            b.emit(O.v_add_u32(cv, wg_n << 2, c_col))
            val = b.V.f32()
            b.emit(O.v_accvgpr_read_b32(val, acc.slice(r, 1)))
            b.emit(O.buffer_store(val, rv * c_pitch + cv, rc))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        "gemm_mxfp4_cdna4",
        args,
        body,
        wgsize=64,
        target=target,
        workgroup_ids=(True, True, False),
    )
