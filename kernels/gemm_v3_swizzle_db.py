"""Full-tile BF16 A @ B.T with alternating 32 KiB LDS stages and FP32 output."""

from __future__ import annotations

from mica.dsl import Args, Builder, KernelDef
from mica.layout import BankConflictReport, Swizzle, analyze_lds_banks
from mica.primitives import xcd_swizzle_2d


# A row holds 64 BF16s. XOR the 8-byte chunk index with the low four row bits.
_SWIZZLE = Swizzle(bits=4, base=3, shift=7)


def gemm_v3_grid(m: int, n: int, k: int) -> tuple[int, int, int]:
    """Validate full pairs of K stages. Use k_pairs=K/128 and stride_bytes=2*K."""
    if min(m, n, k) <= 0 or m % 128 or n % 128 or k % 128:
        raise ValueError("v3 requires positive multiples of 128 for M, N and K")
    if m // 128 > 65535 or max(m*k*2, n*k*2, m*n*4) >= 1 << 32:
        raise ValueError("grid Y or 32-bit descriptor limit exceeded")
    if max(k*2, n) >= 1 << 23:
        raise ValueError("stride exceeds signed 24-bit multiply range")
    return n // 128, m // 128, 1


def verify_gemm_lds_swizzle(
    tile_m: int = 128, tile_k: int = 64, banks: int = 32, *,
    wgsize: int = 256, tile_n: int = 128, swizzle: bool = True,
) -> BankConflictReport:
    """Worst ds_read_b64 under a contiguous, one-dword-per-bank phase model."""
    if banks not in (32, 64) or wgsize not in (64, 128, 192, 256):
        raise ValueError("expected 32 or 64 banks and one to four complete waves")
    if (tile_m, tile_n, tile_k) != (128, 128, 64):
        raise ValueError("reads may exceed bounds outside the 128x128x64 layout")
    # Every A/B subtile and stage starts on a 2048-byte boundary. Translation
    # by that multiple preserves both the XOR mask and every bank index.
    reports = []
    for sub in range(4):
        raw = [(tid % 16)*128 + sub*32 + (tid//16 % 4)*8 for tid in range(wgsize)]
        offsets = [_SWIZZLE(x) for x in raw] if swizzle else raw
        reports.append(analyze_lds_banks(offsets, banks=banks, access_bytes=8, phase_lanes=banks))
    return max(reports, key=lambda report: report.max_way_conflict)


def build_gemm_v3_swizzle_db(
    *, target: str = "gfx942", wgsize: int = 256, tile_m: int = 128,
    tile_n: int = 128, tile_k: int = 64, swizzle: bool = True,
    xcd_swizzle: tuple[int, int] | None = None,
    ds_read2: bool = False,
    priority: bool = False,
) -> KernelDef:
    """Each wave computes 32x128. Call gemm_v3_grid before launching."""
    if (wgsize, tile_m, tile_n, tile_k) != (256, 128, 128, 64):
        raise ValueError("v3 requires 256 threads and a 128x128x64 tile")
    report = verify_gemm_lds_swizzle(banks=64 if target.lower() == "gfx950" else 32, swizzle=swizzle)
    args = Args(a="ptr", b="ptr", c="ptr", m="u32", n="u32", k_pairs="u32", stride_bytes="u32")

    def body(b: Builder) -> None:
        def scalar(name, op, *src):
            dst = b.s(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        def vector(name, op, *src):
            dst = b.v(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        stages = [(b.alloc_lds(f"a{i}", 16384), b.alloc_lds(f"b{i}", 16384)) for i in range(2)]
        a, wt, c, m, n, pairs, stride = (b.load_arg(name) for name in
                                        ("a", "b", "c", "m", "n", "k_pairs", "stride_bytes"))
        b.wait(a, wt, c, m, n, pairs, stride)
        assert b.wgid_x is not None and b.wgid_y is not None
        wg_x, wg_y = b.wgid_x, b.wgid_y
        if xcd_swizzle is not None:
            gx, gy = xcd_swizzle
            wg_x, wg_y = xcd_swizzle_2d(b, wg_x, wg_y, gx=gx, gy=gy)
        ra = b.make_buffer_rsrc("ra", a, scalar("size_a", "s_mul_i32", m, stride))
        rb = b.make_buffer_rsrc("rb", wt, scalar("size_b", "s_mul_i32", n, stride))
        pitch = scalar("pitch", "s_lshl_b32", n, 2)
        rc = b.make_buffer_rsrc("rc", c, scalar("size_c", "s_mul_i32", m, pitch))

        # DMA destinations are fixed: M0 + lane*4. Apply the inverse XOR to
        # the global source instead. Each 1 KiB slab contains eight rows.
        wave_v = vector("wave_v", "v_lshrrev_b32", 6, b.tid_x)
        wave = scalar("wave", "v_readfirstlane_b32", wave_v)
        row = vector("row", "v_lshrrev_b32", 5, b.tid_x)
        pair = vector("pair", "v_and_b32", 31, b.tid_x)
        byte = vector("byte", "v_lshlrev_b32", 2, pair)
        shuffled = byte
        if swizzle:
            mask = vector("mask", "v_lshlrev_b32", _SWIZZLE.base, row)
            shuffled = vector("shuffled", "v_xor_b32", mask, byte)
        line = vector("line", "v_mul_i32_i24", stride, row)
        local = vector("local", "v_add_u32", line, shuffled)
        wave_base = scalar("wave_base", "s_lshl_b32", wave, 8)
        slab = scalar("slab", "s_lshl_b32", stride, 3)
        block = scalar("block", "s_lshl_b32", stride, 7)
        origins = []
        for name, axis in (("a", wg_y), ("b", wg_x)):
            base = scalar(name + "_block", "s_mul_i32", axis, block)
            origins.append(vector(name + "_origin", "v_add_u32", base, local))

        # Lane 16*g+j supplies four BF16 values starting at K=sub*16+4*g.
        j = vector("j", "v_and_b32", 15, b.tid_x)
        group = vector("group", "v_lshrrev_b32", 4, b.tid_x)
        g = vector("g", "v_and_b32", 3, group)
        row_start = vector("row_start", "v_lshlrev_b32", _SWIZZLE.shift, j)
        chunk = vector("chunk", "v_xor_b32", j, g) if swizzle else g
        inner = vector("inner", "v_lshlrev_b32", _SWIZZLE.base, chunk)
        frag = vector("frag", "v_add_u32", row_start, inner)
        wave_rows = scalar("wave_rows", "s_lshl_b32", wave, 12)
        acc = [[b.a(f"acc{r}_{i}", dwords=4, align=4) for i in range(8)] for r in range(2)]
        for stripe in acc:
            for tile in stripe:
                for t in range(4):
                    b.emit("v_accvgpr_write_b32", dsts=[tile.slice(t, 1)], srcs=[0])
        offset = scalar("offset", "s_mov_b32", 0)
        left = scalar("left", "s_sub_u32", pairs, 1)

        def prefetch(stage, tag):
            for side, (region, desc, addr) in enumerate(zip(stages[stage], (ra, rb), origins)):
                for i in range(16):
                    key = f"{tag}_{side}_{i}"
                    if i:
                        addr = vector("addr" + key, "v_add_u32", slab, addr)
                    # Row bit 3 toggles chunk bit 3 in alternating slabs.
                    src = vector("odd" + key, "v_xor_b32", 64, addr) if swizzle and i % 2 else addr
                    dest = scalar("dest" + key, "s_add_u32", wave_base, region.offset + i*1024)
                    b.set_m0(dest)
                    b.buffer_load_lds(src, desc, region, offset, byte_range=(i*1024, (i+1)*1024))
            b.emit("s_add_u32", dsts=[offset], srcs=[offset, 128])

        def compute(stage, tag):
            la, lb = stages[stage]
            for sub in range(4):
                key = f"{tag}_{sub}"
                pos = vector("pos" + key, "v_xor_b32", sub*32, frag) if sub else frag
                a_pos = vector("apos" + key, "v_add_u32", wave_rows, pos)
                xs = [b.v(f"x{key}_{r}", dwords=2, align=2) for r in range(2)]
                ys = [b.v(f"y{key}_{i}", dwords=2, align=2) for i in range(8)]
                if ds_read2:
                    # Pair reads spaced 2048 bytes apart using `ds_read2st64_b64` (stride 512 B, delta 4).
                    a_base = vector(f"abase{key}", "v_add_u32", la.offset, a_pos) if la.offset else a_pos
                    x_pair = b.v(f"xp{key}", dwords=4, align=2)
                    b.emit(
                        "ds_read2st64_b64",
                        dsts=[x_pair],
                        srcs=[a_base],
                        mods=[{"KeyVal": {"key": "offset1", "value": "4"}}],
                        lds_access=la.read(),
                    )
                    xs = [x_pair.slice(0, 2), x_pair.slice(2, 2)]
                    b_base = vector(f"bbase{key}", "v_add_u32", lb.offset, pos) if lb.offset else pos
                    y_pairs = [b.v(f"yp{key}_{p}", dwords=4, align=2) for p in range(4)]
                    for p, yp in enumerate(y_pairs):
                        o0 = p * 8
                        mods = [{"KeyVal": {"key": "offset1", "value": str(o0 + 4)}}]
                        if o0:
                            mods.insert(0, {"KeyVal": {"key": "offset0", "value": str(o0)}})
                        b.emit("ds_read2st64_b64", dsts=[yp], srcs=[b_base], mods=mods, lds_access=lb.read())
                    if priority:
                        b.setprio(1)
                    for p, yp in enumerate(y_pairs):
                        if p == 0:
                            b.wait(x_pair, yp)
                        else:
                            b.wait(yp)
                        for slot in range(2):
                            y = yp.slice(slot * 2, 2)
                            i = p * 2 + slot
                            for r, x in enumerate(xs):
                                tile = acc[r][i]
                                b.mfma("v_mfma_f32_16x16x16_bf16", tile, x, y, tile)
                    if priority:
                        b.setprio(0)
                else:
                    for r, x in enumerate(xs):
                        b.ds_read(x, a_pos, la, bytes_width=8, offset=la.offset + r*2048)
                    for i, y in enumerate(ys):
                        b.ds_read(y, pos, lb, bytes_width=8, offset=lb.offset + i*2048)
                    if priority:
                        b.setprio(1)
                    for i, y in enumerate(ys):
                        if i == 0:
                            b.wait(*xs, y)
                        else:
                            b.wait(y)
                        for r, x in enumerate(xs):
                            tile = acc[r][i]
                            b.mfma("v_mfma_f32_16x16x16_bf16", tile, x, y, tile)
                    if priority:
                        b.setprio(0)

        def swap():
            b.wait_queue("vmcnt", 0)
            b.barrier()

        prefetch(0, "prime")
        swap()
        loop = b.label(".L_pingpong")
        prefetch(1, "odd")
        compute(0, "even")
        swap()
        b.emit("s_sub_u32", dsts=[left], srcs=[left, 1])
        b.emit("s_cbranch_scc1", srcs=[".L_drain"])
        prefetch(0, "even")
        compute(1, "odd")
        swap()
        b.emit("s_branch", srcs=[loop])
        b.label(".L_drain")
        compute(1, "last")

        # C row = 128*wg_y + 32*wave + 16*r + 4*g + t.
        row0 = scalar("row0", "s_lshl_b32", wg_y, 7)
        start = scalar("start", "s_mul_i32", row0, pitch)
        col0 = scalar("col0", "s_lshl_b32", wg_x, 9)
        origin = scalar("origin", "s_add_u32", start, col0)
        wave_group = vector("wave_group", "v_lshlrev_b32", 3, wave_v)
        group0 = vector("group0", "v_add_u32", wave_group, g)
        rows = vector("rows", "v_mul_i32_i24", n, group0)
        delta = vector("delta", "v_lshlrev_b32", 4, rows)
        col = vector("col", "v_lshlrev_b32", 2, j)
        pos = vector("pos", "v_add_u32", col, delta)
        first = vector("first", "v_add_u32", origin, pos)
        stripe_pitch = scalar("stripe_pitch", "s_lshl_b32", pitch, 4)
        for r, stripe in enumerate(acc):
            out = first if not r else vector("second", "v_add_u32", stripe_pitch, first)
            for t in range(4):
                if t:
                    out = vector(f"out{r}_{t}", "v_add_u32", pitch, out)
                for i, tile in enumerate(stripe):
                    val = vector(f"c{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                    b.buffer_store(val, out, rc, offset=i*64)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef("gemm_v3_swizzle_db" if swizzle else "gemm_v3_plain_db", args, body, wgsize=wgsize, target=target,
                     workgroup_ids=(True, True, False),
                     meta={"tile": (tile_m, tile_n, tile_k), "bank_proof": report.summary()})
