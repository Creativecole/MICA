"""Row-major FP32 GEMM with one output per lane and no LDS or MFMA."""

from __future__ import annotations

from mica.dsl import Args, Builder, KernelDef, cdiv


def gemm_grid(
    m: int, n: int, k: int, wgsize: int = 256, *,
    lda_bytes: int | None = None, ldb_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Validate byte strides and return workgroup counts for C[m,n] = A[m,k] @ B[k,n]."""
    if not 1 <= wgsize <= 1024 or not 1 <= m <= 65535 or min(n, k) < 1:
        raise ValueError("require positive dimensions, m <= 65535 and wgsize in [1, 1024]")
    lda = 4 * k if lda_bytes is None else lda_bytes
    ldb = 4 * n if ldb_bytes is None else ldb_bytes
    for stride, width in ((lda, k), (ldb, n)):
        if stride % 4 or not width * 4 <= stride < 1 << 32:
            raise ValueError("expected an aligned u32 byte stride covering the row")
    groups = cdiv(n, wgsize)
    # Even inactive columns compute vector offsets before the bounded C store.
    if (k - 1) * ldb + n * 4 >= 1 << 32 or (k - 1) * ldb + groups * wgsize * 4 > 1 << 32:
        raise ValueError("B descriptor or padded lane offset exceeds 32 bits")
    return groups, m, 1


def build_gemm_v1_naive(
    *, target: str = "gfx942", wgsize: int = 256, k_unroll: int = 4,
) -> KernelDef:
    """Launch with gemm_grid and the same dimensions, strides and workgroup size."""
    if not 1 <= wgsize <= 1024 or not 1 <= k_unroll <= 64:
        raise ValueError("wgsize must be in [1, 1024] and k_unroll in [1, 64]")
    args = Args(a="ptr", b="ptr", c="ptr", m="u32", n="u32", k="u32", lda_bytes="u32", ldb_bytes="u32")

    def body(b: Builder) -> None:
        a, weights, c, n, k, lda, ldb = (
            b.load_arg(name) for name in ("a", "b", "c", "n", "k", "lda_bytes", "ldb_bytes")
        )
        b.wait(a, weights, c, n, k, lda, ldb)
        assert b.wgid_x is not None and b.wgid_y is not None

        def row_base(name, ptr, stride):
            lo, hi = b.s(name + "_lo"), b.s(name + "_hi")
            base = b.s(name + "_base", dwords=2, align=2)
            b.emit("s_mul_i32", dsts=[lo], srcs=[b.wgid_y, stride])
            b.emit("s_mul_hi_u32", dsts=[hi], srcs=[b.wgid_y, stride])
            b.emit("s_add_u32", dsts=[base.slice(0, 1)], srcs=[ptr.slice(0, 1), lo])
            b.emit("s_addc_u32", dsts=[base.slice(1, 1)], srcs=[ptr.slice(1, 1), hi])
            return base

        width, span = b.s("width"), b.s("span")
        b.emit("s_lshl_b32", dsts=[width], srcs=[n, 2])
        remaining = b.s("remaining")
        b.emit("s_sub_u32", dsts=[remaining], srcs=[k, 1])
        b.emit("s_mul_i32", dsts=[span], srcs=[remaining, ldb])
        b.emit("s_add_u32", dsts=[span], srcs=[span, width])
        ra = b.make_buffer_rsrc("rsrc_a", row_base("a_row", a, lda), lda)
        rb = b.make_buffer_rsrc("rsrc_b", weights, span)
        rc = b.make_buffer_rsrc("rsrc_c", row_base("c_row", c, width), width)

        tile, col = b.s("tile"), b.v("col")
        b.emit("s_mul_i32", dsts=[tile], srcs=[b.wgid_x, wgsize])
        b.emit("v_add_u32", dsts=[col], srcs=[tile, b.tid_x])
        b.emit("v_lshlrev_b32", dsts=[col], srcs=[2, col])
        a_off, b_off, acc = b.v("a_off"), b.v("b_off"), b.v("acc")
        b.emit("v_mov_b32", dsts=[a_off], srcs=[0])
        b.emit("v_mov_b32", dsts=[b_off], srcs=[col])
        b.emit("v_mov_b32", dsts=[acc], srcs=[0])

        # s_sub_u32 sets SCC on borrow. Count from K-1 so each unrolled
        # step can exit immediately after consuming the final element.
        loop = b.label(".L_k_loop")
        for step in range(k_unroll):
            va, vb = b.v(f"va_{step}"), b.v(f"vb_{step}")
            b.buffer_load(va, a_off, ra)
            b.buffer_load(vb, b_off, rb)
            b.wait(va, vb)
            prod = b.v(f"prod_{step}")
            b.emit("v_mul_f32", dsts=[prod], srcs=[va, vb])
            b.emit("v_add_f32", dsts=[acc], srcs=[acc, prod])
            b.emit("s_sub_u32", dsts=[remaining], srcs=[remaining, 1])
            b.emit("s_cbranch_scc1", srcs=[".L_store"])
            b.emit("v_add_u32", dsts=[a_off], srcs=[4, a_off])
            b.emit("v_add_u32", dsts=[b_off], srcs=[ldb, b_off])
        b.emit("s_branch", srcs=[loop])

        b.label(".L_store")
        b.buffer_store(acc, col, rc, nt=True)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef("gemm_v1_naive", args, body, wgsize=wgsize, target=target,
                     workgroup_ids=(True, True, False))
