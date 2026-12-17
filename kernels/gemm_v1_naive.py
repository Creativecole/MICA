"""GEMM v1 (Naive baseline): direct global memory loads with 64-bit safe row addressing.

Serves as step 1 of the MI300X Roofline optimization ladder (no LDS reuse, no MFMA):
memory-bandwidth-bound and illustrates why 64-bit address arithmetic (`s_mul_hi_u32` +
`s_addc_u32`) is required to avoid silent >4 GiB tensor wraparound.
"""

from __future__ import annotations

from cdna_kit.dsl import Args, Builder, KernelDef


def build_gemm_v1_naive(
    *,
    target: str = "gfx942",
    wgsize: int = 256,
    k_unroll: int = 4,
) -> KernelDef:
    """Builds a naive global-memory GEMM inner loop (baseline for Roofline comparison)."""
    args = Args(a="ptr", b="ptr", c="ptr", m="u32", n="u32", k="u32", lda_bytes="u32", ldb_bytes="u32")

    def body(b: Builder) -> None:
        a_ptr = b.load_arg("a")
        b_ptr = b.load_arg("b")
        c_ptr = b.load_arg("c")
        k_dim = b.load_arg("k")
        lda = b.load_arg("lda_bytes")
        ldb = b.load_arg("ldb_bytes")
        b.wait(a_ptr, b_ptr, c_ptr, k_dim, lda, ldb)

        # 64-bit safe workgroup row base offset (prevents >4 GiB silent wraparound).
        assert b.wgid_x is not None
        row_lo = b.s("row_lo")
        row_hi = b.s("row_hi")
        b.emit("s_mul_i32", dsts=[row_lo], srcs=[b.wgid_x, lda], comment="64-bit row offset lo")
        b.emit("s_mul_hi_u32", dsts=[row_hi], srcs=[b.wgid_x, lda], comment="64-bit row offset hi")

        a_base = b.s("a_base", dwords=2, align=2)
        b.emit("s_add_u32", dsts=[a_base.slice(0, 1)], srcs=[a_ptr.slice(0, 1), row_lo])
        b.emit("s_addc_u32", dsts=[a_base.slice(1, 1)], srcs=[a_ptr.slice(1, 1), row_hi])

        # Max 4 GiB-1 clamped window per row slice.
        max_rec = b.s("max_rec")
        b.emit("s_mov_b32", dsts=[max_rec], srcs=[0x7FFF_FFFF])
        ra = b.make_buffer_rsrc("rsrc_a", a_base, max_rec)
        rb = b.make_buffer_rsrc("rsrc_b", b_ptr, max_rec)
        rc = b.make_buffer_rsrc("rsrc_c", c_ptr, max_rec)

        voff = b.v("voff")
        b.emit("v_lshlrev_b32", dsts=[voff], srcs=[2, b.tid_x])

        acc = b.v("acc")
        b.emit("v_mov_b32", dsts=[acc], srcs=[0])

        k_idx = b.s("k_idx")
        b.emit("s_mov_b32", dsts=[k_idx], srcs=[0])
        k_loop = b.label(".L_k_loop")

        for step in range(k_unroll):
            va = b.v(f"va_{step}")
            vb = b.v(f"vb_{step}")
            b.buffer_load(va, voff, ra, k_idx, offset=step * 4, comment=f"global A[{step}]")
            b.buffer_load(vb, voff, rb, k_idx, offset=step * 4, comment=f"global B[{step}]")
            b.wait(va, vb)
            prod = b.v(f"prod_{step}")
            b.emit("v_mul_f32", dsts=[prod], srcs=[va, vb])
            b.emit("v_add_f32", dsts=[acc], srcs=[acc, prod])

        b.emit("s_add_u32", dsts=[k_idx], srcs=[k_idx, k_unroll * 4])
        b.emit("s_sub_u32", dsts=[k_dim], srcs=[k_dim, k_unroll])
        b.emit("s_cbranch_scc1", srcs=[k_loop])

        b.buffer_store(acc, voff, rc, nt=True, comment="store C")
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        "gemm_v1_naive",
        args,
        body,
        wgsize=wgsize,
        target=target,
        workgroup_ids=(True, True, False),
    )
