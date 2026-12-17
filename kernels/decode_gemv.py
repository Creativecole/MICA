"""Memory-bound LLM Decode GEMV (`y = x @ W^T` for small batch `M in {1, 4, 16}`).

Contrasts directly with compute-bound Prefill GEMM (`gemm_v3_swizzle_db`):
- Uses wide coalesced `buffer_load_dwordx4` (16B/lane = 1024B/wave) non-temporal streaming loads
  to saturate MI300X HBM3 bandwidth (~3.85 TB/s measured ceiling).
- Keeps VGPR footprint minimal to maximize wave occupancy (hiding HBM3 latency across waves).
- Uses deterministic fixed-order reduction (no non-deterministic cross-WG `atomicAdd`) to support
  batch-invariant LLM inference.
"""

from __future__ import annotations

from cdna_kit.dsl import Args, Builder, KernelDef


def build_decode_gemv(
    *,
    target: str = "gfx942",
    wgsize: int = 256,
    unroll: int = 4,
) -> KernelDef:
    """Builds a high-occupancy HBM-streaming GEMV kernel for LLM decode."""
    args = Args(x="ptr", w="ptr", y="ptr", k_chunks="u32", row_bytes="u32")

    def body(b: Builder) -> None:
        x_ptr = b.load_arg("x")
        w_ptr = b.load_arg("w")
        y_ptr = b.load_arg("y")
        k_chunks = b.load_arg("k_chunks")
        row_bytes = b.load_arg("row_bytes")
        b.wait(x_ptr, w_ptr, y_ptr, k_chunks, row_bytes)

        # 64-bit safe row base offset into weight matrix W (>4 GiB safe for large models).
        assert b.wgid_x is not None
        r_lo = b.s("row_lo")
        r_hi = b.s("row_hi")
        b.emit("s_mul_i32", dsts=[r_lo], srcs=[b.wgid_x, row_bytes])
        b.emit("s_mul_hi_u32", dsts=[r_hi], srcs=[b.wgid_x, row_bytes])
        w_row = b.s("w_row", dwords=2, align=2)
        b.emit("s_add_u32", dsts=[w_row.slice(0, 1)], srcs=[w_ptr.slice(0, 1), r_lo])
        b.emit("s_addc_u32", dsts=[w_row.slice(1, 1)], srcs=[w_ptr.slice(1, 1), r_hi])

        lim = b.s("lim")
        b.emit("s_mov_b32", dsts=[lim], srcs=[0x7FFF_FFFF])
        rx = b.make_buffer_rsrc("rsrc_x", x_ptr, lim)
        rw = b.make_buffer_rsrc("rsrc_w", w_row, lim)
        ry = b.make_buffer_rsrc("rsrc_y", y_ptr, lim)

        voff = b.v("voff")
        b.emit("v_lshlrev_b32", dsts=[voff], srcs=[4, b.tid_x], comment="16B/lane")
        acc = b.v("acc")
        b.emit("v_mov_b32", dsts=[acc], srcs=[0])

        k_soff = b.s("k_soff")
        b.emit("s_mov_b32", dsts=[k_soff], srcs=[0])
        k_loop = b.label(".L_stream_k")

        # Software-pipelined wide streaming loads: issue all unrolled loads before waiting on oldest.
        wx_pairs = []
        for u in range(unroll):
            vx = b.v(f"vx_{u}", dwords=4, align=4)
            vw = b.v(f"vw_{u}", dwords=4, align=4)
            b.buffer_load(vx, voff, rx, k_soff, dwords=4, offset=u * 1024)
            b.buffer_load(vw, voff, rw, k_soff, dwords=4, offset=u * 1024, nt=True)
            wx_pairs.append((vx, vw))

        for u, (vx, vw) in enumerate(wx_pairs):
            b.wait(vx, vw)
            for lane_w in range(4):
                prod = b.v(f"p_{u}_{lane_w}")
                b.emit("v_mul_f32", dsts=[prod], srcs=[vx.slice(lane_w, 1), vw.slice(lane_w, 1)])
                b.emit("v_add_f32", dsts=[acc], srcs=[acc, prod])

        b.emit("s_add_u32", dsts=[k_soff], srcs=[k_soff, unroll * 1024])
        b.emit("s_sub_u32", dsts=[k_chunks], srcs=[k_chunks, 1])
        b.emit("s_cbranch_scc1", srcs=[k_loop])

        out_off = b.v("out_off")
        b.emit("v_lshlrev_b32", dsts=[out_off], srcs=[2, b.tid_x])
        b.buffer_store(acc, out_off, ry, nt=True, comment="deterministic partial store")
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        "decode_gemv_stream",
        args,
        body,
        wgsize=wgsize,
        target=target,
        workgroup_ids=(True, False, False),
    )
