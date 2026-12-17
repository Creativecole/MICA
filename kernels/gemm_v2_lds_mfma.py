"""GEMM v2 (LDS Tiling + MFMA): single-buffered LDS staging with CDNA `v_mfma_f32_16x16x16_bf16`.

Demonstrates:
- Direct VMEM-to-LDS DMA (`buffer_load_dwordx4 ... lds`) into named `LdsRegion`s
- Automatic `s_nop 0` hazard insertion after `m0` writes prior to LDS DMA
- Exact `s_waitcnt vmcnt(N)` and `lgkmcnt(M)` calculation and `s_barrier` epoch checks
- AGPR accumulator allocation (`a[0:3]`) via CDNA unified VGPR+AGPR register file
"""

from __future__ import annotations

from cdna_kit.dsl import Args, Builder, KernelDef


def build_gemm_v2_lds_mfma(
    *,
    target: str = "gfx942",
    wgsize: int = 256,
    tile_m: int = 64,
    tile_n: int = 64,
    tile_k: int = 32,
) -> KernelDef:
    """Builds a single-buffered LDS-tiled BF16 MFMA GEMM kernel."""
    args = Args(a="ptr", b="ptr", c="ptr", m="u32", n="u32", k_iters="u32", stride_bytes="u32")

    def body(b: Builder) -> None:
        a_bytes = tile_m * tile_k * 2
        b_bytes = tile_k * tile_n * 2
        lds_a = b.alloc_lds("tile_a", a_bytes)
        lds_b = b.alloc_lds("tile_b", b_bytes)

        a_ptr = b.load_arg("a")
        b_ptr = b.load_arg("b")
        c_ptr = b.load_arg("c")
        k_iters = b.load_arg("k_iters")
        stride = b.load_arg("stride_bytes")
        b.wait(a_ptr, b_ptr, c_ptr, k_iters, stride)

        assert b.wgid_x is not None
        off_lo = b.s("off_lo")
        off_hi = b.s("off_hi")
        b.emit("s_mul_i32", dsts=[off_lo], srcs=[b.wgid_x, stride])
        b.emit("s_mul_hi_u32", dsts=[off_hi], srcs=[b.wgid_x, stride])
        a_base = b.s("a_base", dwords=2, align=2)
        b.emit("s_add_u32", dsts=[a_base.slice(0, 1)], srcs=[a_ptr.slice(0, 1), off_lo])
        b.emit("s_addc_u32", dsts=[a_base.slice(1, 1)], srcs=[a_ptr.slice(1, 1), off_hi])

        limit = b.s("limit")
        b.emit("s_mov_b32", dsts=[limit], srcs=[0x7FFF_FFFF])
        ra = b.make_buffer_rsrc("rsrc_a", a_base, limit)
        rb = b.make_buffer_rsrc("rsrc_b", b_ptr, limit)
        rc = b.make_buffer_rsrc("rsrc_c", c_ptr, limit)

        # Per-lane byte offset for coalesced 16-byte global->LDS DMA and LDS reads.
        v_gmem_off = b.v("v_gmem_off")
        b.emit("v_lshlrev_b32", dsts=[v_gmem_off], srcs=[4, b.tid_x], comment="tid * 16B")
        v_lds_a = b.v("v_lds_a")
        b.emit("v_lshlrev_b32", dsts=[v_lds_a], srcs=[3, b.tid_x], comment="LDS A read addr")
        v_lds_b = b.v("v_lds_b")
        b.emit("v_add_u32", dsts=[v_lds_b], srcs=[lds_b.offset, v_lds_a], comment="LDS B read addr")

        acc0 = b.a("acc0", dwords=4, align=4)
        acc1 = b.a("acc1", dwords=4, align=4)
        k_soff = b.s("k_soff")
        b.emit("s_mov_b32", dsts=[k_soff], srcs=[0])

        k_loop = b.label(".L_k_loop")

        # Stage: VMEM -> LDS DMA (compiler inserts `s_nop 0` after each `set_m0`).
        b.set_m0(lds_a.offset, comment="DMA dest = tile_a")
        b.buffer_load_lds(v_gmem_off, ra, lds_a, k_soff, dwords=4, comment="DMA A -> LDS")
        b.set_m0(lds_b.offset, comment="DMA dest = tile_b")
        b.buffer_load_lds(v_gmem_off, rb, lds_b, k_soff, dwords=4, comment="DMA B -> LDS")

        # Drain both LDS DMAs before barrier so every wave sees complete tiles.
        b.wait_lds(lds_a)
        b.wait_lds(lds_b)
        b.barrier(comment="publish LDS tiles A & B")

        # Two K=16 slices per K=32 tile using `v_mfma_f32_16x16x16_bf16`.
        for k_sub in range(2):
            frag_a = b.v(f"frag_a_{k_sub}", dwords=2, align=2)
            frag_b0 = b.v(f"frag_b0_{k_sub}", dwords=2, align=2)
            frag_b1 = b.v(f"frag_b1_{k_sub}", dwords=2, align=2)
            b.ds_read(frag_a, v_lds_a, lds_a, bytes_width=8, offset=k_sub * 32)
            b.ds_read(frag_b0, v_lds_b, lds_b, bytes_width=8, offset=k_sub * 32)
            b.ds_read(frag_b1, v_lds_b, lds_b, bytes_width=8, offset=k_sub * 32 + 512)
            b.wait(frag_a, frag_b0, frag_b1)
            b.mfma(
                "v_mfma_f32_16x16x16_bf16",
                acc0,
                frag_a,
                frag_b0,
                0 if k_sub == 0 else acc0,
                comment=f"MFMA tile 0 k={k_sub}",
            )
            b.mfma(
                "v_mfma_f32_16x16x16_bf16",
                acc1,
                frag_a,
                frag_b1,
                0 if k_sub == 0 else acc1,
                comment=f"MFMA tile 1 k={k_sub}",
            )

        b.barrier(comment="finish LDS reads before next K-tile DMA")
        b.emit("s_add_u32", dsts=[k_soff], srcs=[k_soff, tile_k * 2])
        b.emit("s_sub_u32", dsts=[k_iters], srcs=[k_iters, 1])
        b.emit("s_cbranch_scc1", srcs=[k_loop])

        # Epilogue: read AGPR accumulators into VGPRs and store to global C.
        out_v = b.v("out_v", dwords=4, align=4)
        for lane_r in range(4):
            b.emit(
                "v_accvgpr_read_b32",
                dsts=[out_v.slice(lane_r, 1)],
                srcs=[acc0.slice(lane_r, 1)],
            )
        b.buffer_store(out_v, v_gmem_off, rc, dwords=4, nt=True, comment="store C tile")
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        "gemm_v2_lds_mfma",
        args,
        body,
        wgsize=wgsize,
        target=target,
        workgroup_ids=(True, True, False),
        meta={"tile": (tile_m, tile_n, tile_k)},
    )
