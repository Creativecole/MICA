"""Single-buffered BF16, FP16 or FP8 A[M,K] @ B[N,K].T -> FP32 C[M,N], full tiles only."""

from __future__ import annotations

from mica.dsl import Args, Builder, KernelDef


_MFMA = {
    "bf16": "v_mfma_f32_16x16x16_bf16",
    "fp16": "v_mfma_f32_16x16x16_f16",
    "fp8": "v_mfma_f32_16x16x32_fp8_fp8",
}


def _tile_k(dtype: str) -> int:
    if dtype not in _MFMA:
        raise ValueError("expected bf16, fp16 or fp8")
    return 64 if dtype == "fp8" else 32


def gemm_v2_grid(m: int, n: int, k: int, *, dtype: str = "bf16") -> tuple[int, int, int]:
    """Validate contiguous tensors and return the grid for 64 bytes per row per K iteration."""
    step = _tile_k(dtype)
    stride = k * (64 // step)
    if min(m, n, k) <= 0 or m % 64 or n % 64 or k % step:
        raise ValueError(f"require positive multiples of (64, 64, {step})")
    if m // 64 > 65535 or max(m*stride, n*stride, m*n*4) >= 1 << 32:
        raise ValueError("grid Y or 32-bit descriptor limit exceeded")
    if max(stride, n) >= 1 << 23:
        raise ValueError("row stride exceeds signed 24-bit multiply range")
    return n // 64, m // 64, 1


def build_gemm_v2_lds_mfma(
    *, target: str = "gfx942", wgsize: int = 256,
    tile_m: int = 64, tile_n: int = 64, tile_k: int | None = None, dtype: str = "bf16",
    wide: bool = False,
) -> KernelDef:
    """Use gemm_v2_grid before launching. Each of four waves computes 16x64."""
    step = _tile_k(dtype)
    if wide and (target.lower() != "gfx950" or dtype == "fp8"):
        raise ValueError("wide MFMA requires gfx950 BF16 or FP16")
    words = 4 if wide else 2
    opcode = _MFMA[dtype]
    if wide:
        opcode = "v_mfma_f32_16x16x32_bf16" if dtype == "bf16" else "v_mfma_f32_16x16x32_f16"
    if tile_k is None:
        tile_k = step
    if (wgsize, tile_m, tile_n, tile_k) != (256, 64, 64, step):
        raise ValueError(f"v2 requires 256 threads and a 64x64x{step} tile")
    args = Args(a="ptr", b="ptr", c="ptr", m="u32", n="u32", k_iters="u32", stride_bytes="u32")

    def body(b: Builder) -> None:
        def scalar(name, op, *src):
            dst = b.s(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        def vector(name, op, *src):
            dst = b.v(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        la, lb = b.alloc_lds("tile_a", 4096), b.alloc_lds("tile_b", 4096)
        a, wt, c, m, n, iters, stride = (b.load_arg(name) for name in
                                          ("a", "b", "c", "m", "n", "k_iters", "stride_bytes"))
        b.wait(a, wt, c, m, n, iters, stride)
        assert b.wgid_x is not None and b.wgid_y is not None
        ra = b.make_buffer_rsrc("ra", a, scalar("size_a", "s_mul_i32", m, stride))
        rb = b.make_buffer_rsrc("rb", wt, scalar("size_b", "s_mul_i32", n, stride))
        pitch = scalar("pitch", "s_lshl_b32", n, 2)
        rc = b.make_buffer_rsrc("rc", c, scalar("size_c", "s_mul_i32", m, pitch))

        # A DMA writes one dword per lane to m0 + 4*lane. Each round covers
        # 16 rows of 16 dwords each, split into four disjoint wave slices.
        group = vector("group", "v_lshrrev_b32", 4, b.tid_x)
        index = vector("index", "v_and_b32", 15, b.tid_x)
        wave_v = vector("wave_v", "v_lshrrev_b32", 6, b.tid_x)
        wave = scalar("wave", "v_readfirstlane_b32", wave_v)
        col = vector("col", "v_lshlrev_b32", 2, index)
        row = vector("row", "v_mul_i32_i24", stride, group)
        local = vector("local", "v_add_u32", col, row)
        wave_base = scalar("wave_base", "s_lshl_b32", wave, 8)
        slab = scalar("slab", "s_lshl_b32", stride, 4)
        block = scalar("block", "s_lshl_b32", stride, 6)
        dma = []
        for name, axis, region, desc in (("a", b.wgid_y, la, ra), ("b", b.wgid_x, lb, rb)):
            base = scalar(name + "_block", "s_mul_i32", axis, block)
            addr = vector(name + "_addr0", "v_add_u32", base, local)
            for i in range(4):
                if i:
                    addr = vector(f"{name}_addr{i}", "v_add_u32", slab, addr)
                dest = scalar(f"{name}_dest{i}", "s_add_u32", wave_base, region.offset + i*1024)
                dma.append((dest, addr, desc, region, i))

        # Lane 16*g+j supplies one contiguous fragment for row/column j.
        g = vector("g", "v_and_b32", 3, group)
        part = vector("part", "v_lshlrev_b32", 4 if wide else 3, g)
        line = vector("line", "v_lshlrev_b32", 6, index)
        frag = vector("frag", "v_add_u32", part, line)
        wave_rows = scalar("wave_rows", "s_lshl_b32", wave, 10)
        frag_a = vector("frag_a", "v_add_u32", wave_rows, frag)
        acc = [b.a(f"acc{i}", dwords=4, align=4) for i in range(4)]
        for tile in acc:
            for r in range(4):
                b.emit("v_accvgpr_write_b32", dsts=[tile.slice(r, 1)], srcs=[0])

        offset = scalar("offset", "s_mov_b32", 0)
        left = scalar("left", "s_sub_u32", iters, 1)
        loop = b.label(".L_k_loop")
        for dest, addr, desc, region, i in dma:
            b.set_m0(dest)
            b.buffer_load_lds(addr, desc, region, offset, byte_range=(i*1024, (i+1)*1024))
        b.wait_queue("vmcnt", 0)
        b.barrier()
        for half in range(4 // words):
            x = b.v(f"x{half}", dwords=words, align=words)
            ys = [b.v(f"y{half}_{i}", dwords=words, align=words) for i in range(4)]
            b.ds_read(x, frag_a, la, bytes_width=4*words, offset=half*32)
            for i, y in enumerate(ys):
                b.ds_read(y, frag, lb, bytes_width=4*words, offset=lb.offset + i*1024 + half*32)
            b.wait(x, *ys)
            for tile, y in zip(acc, ys):
                b.mfma(opcode, tile, x, y, tile)
        b.barrier()
        b.emit("s_add_u32", dsts=[offset], srcs=[offset, 64])
        b.emit("s_sub_u32", dsts=[left], srcs=[left, 1])
        b.emit("s_cbranch_scc0", srcs=[loop])

        # Lane 16*g+j owns rows 4*g..4*g+3 at column j in each 16x16 tile.
        row0 = scalar("row0", "s_lshl_b32", b.wgid_y, 6)
        start = scalar("start", "s_mul_i32", row0, pitch)
        col0 = scalar("col0", "s_lshl_b32", b.wgid_x, 8)
        origin = scalar("origin", "s_add_u32", start, col0)
        rows = vector("rows", "v_mul_i32_i24", n, group)
        delta = vector("delta", "v_lshlrev_b32", 4, rows)
        pos = vector("pos", "v_add_u32", col, delta)
        out = vector("out", "v_add_u32", origin, pos)
        for r in range(4):
            if r:
                out = vector(f"out{r}", "v_add_u32", pitch, out)
            for i, tile in enumerate(acc):
                val = vector(f"c{r}_{i}", "v_accvgpr_read_b32", tile.slice(r, 1))
                b.buffer_store(val, out, rc, offset=i*64)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    name = "gemm_v2_lds_mfma" + ("" if dtype == "bf16" else "_" + dtype)
    if wide:
        name += "_wide"
    return KernelDef(name, args, body, wgsize=wgsize, target=target,
                     workgroup_ids=(True, True, False), meta={"tile": (tile_m, tile_n, tile_k)})
