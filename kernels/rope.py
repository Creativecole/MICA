"""Half-split NeoX/Llama rotary position embedding (RoPE) in FP32."""

from __future__ import annotations

from mica.dsl import Args, Builder, KernelDef
from mica.ops import O


def rope_grid(tokens: int, num_heads: int, head_dim: int) -> tuple[int, int, int]:
    """One workgroup per `(head, token)`. Require even `head_dim <= 256`."""
    if tokens <= 0 or num_heads <= 0 or head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("rope requires positive tokens, num_heads, and even head_dim")
    if head_dim > 256 or num_heads > 65535 or tokens > 65535:
        raise ValueError("rope dimensions exceed grid or head_dim <= 256 limit")
    return num_heads, tokens, 1


def build_rope(*, target: str = "gfx942", wgsize: int = 64) -> KernelDef:
    """Build native `rope_f32` kernel for x/out `[T, H, D]` and cos/sin `[T, D/2]`."""
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    args = Args(
        x="ptr",
        cos="ptr",
        sin="ptr",
        out="ptr",
        num_heads="u32",
        head_dim="u32",
    )

    def body(b: Builder) -> None:
        x_ptr, cos_ptr, sin_ptr, out_ptr, num_heads, head_dim = b.load_args()
        assert b.wgid_x is not None and b.wgid_y is not None

        def row_base(name: str, ptr, row_idx, pitch):
            lo, hi = b.s(f"{name}_lo"), b.s(f"{name}_hi")
            base = b.s(f"{name}_base", dwords=2, align=2)
            b.emit(O.s_mul_i32(lo, row_idx, pitch))
            b.emit(O.s_mul_hi_u32(hi, row_idx, pitch))
            b.emit(O.s_add_u32(base.slice(0, 1), ptr.slice(0, 1), lo))
            b.emit(O.s_addc_u32(base.slice(1, 1), ptr.slice(1, 1), hi))
            return base

        half_dim = head_dim >> 1
        head_bytes = head_dim << 2
        half_bytes = half_dim << 2
        flat_row = b.s("flat_row")
        b.emit(O.s_mul_i32(flat_row, b.wgid_y, num_heads))
        b.emit(O.s_add_u32(flat_row, flat_row, b.wgid_x))

        rx = b.make_buffer_rsrc("rx", row_base("x_row", x_ptr, flat_row, head_bytes), head_bytes)
        ro = b.make_buffer_rsrc("ro", row_base("o_row", out_ptr, flat_row, head_bytes), head_bytes)
        rc = b.make_buffer_rsrc("rc", row_base("c_row", cos_ptr, b.wgid_y, half_bytes), half_bytes)
        rs = b.make_buffer_rsrc("rs", row_base("s_row", sin_ptr, b.wgid_y, half_bytes), half_bytes)

        p = b.V.u32(b.tid_x)
        left = b.s("left")
        b.emit(O.s_sub_u32(left, half_dim, 1))
        lbl = b.label(".L_rope_loop")
        with b.lanes(p < half_dim, skip_if_empty=True):
            off0 = p << 2
            off1 = off0 + half_bytes
            x0, x1, cv, sv = b.V.f32(), b.V.f32(), b.V.f32(), b.V.f32()
            b.emit(O.buffer_load(x0, off0, rx))
            b.emit(O.buffer_load(x1, off1, rx))
            b.emit(O.buffer_load(cv, off0, rc))
            b.emit(O.buffer_load(sv, off0, rs))
            b.wait(x0, x1, cv, sv)
            t0, t1 = b.V.f32(), b.V.f32()
            b.emit(O.v_mul_f32(t0, x0, cv))
            b.emit(O.v_mul_f32(t1, x1, sv))
            y0 = t0 - t1
            u0, u1 = b.V.f32(), b.V.f32()
            b.emit(O.v_mul_f32(u0, x0, sv))
            b.emit(O.v_mul_f32(u1, x1, cv))
            y1 = u0 + u1
            b.emit(O.buffer_store(y0, off0, ro))
            b.emit(O.buffer_store(y1, off1, ro))
        b.emit(O.v_add_u32(p, wgsize, p))
        b.emit(O.s_sub_u32(left, left, wgsize))
        b.emit("s_cbranch_scc0", srcs=[lbl])

        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        "rope_f32",
        args,
        body,
        wgsize=wgsize,
        target=target,
        workgroup_ids=(True, True, False),
    )
