"""Row-wise FP32 RMSNorm: y = x * rsqrt(mean(x^2) + eps) * weight."""

from __future__ import annotations

from mica.dsl import Args, Builder, KernelDef, cdiv
from mica.ops import O
from mica.primitives import wave_reduce_sum


def rmsnorm_grid(rows: int, hidden: int, *, wgsize: int = 256) -> tuple[int, int, int]:
    """One workgroup per row; validate positive dimensions and 32-bit byte sizes."""
    if rows <= 0 or hidden <= 0:
        raise ValueError("rmsnorm requires positive rows and hidden")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    # A padded lane must reach MUBUF suppression without wrapping back into the row.
    if rows > 65535 or hidden >= 1 << 30 or cdiv(hidden, wgsize) * wgsize > 1 << 30:
        raise ValueError("rmsnorm dimensions exceed grid or 32-bit row offset limits")
    return rows, 1, 1


def build_rmsnorm(*, target: str = "gfx942", wgsize: int = 256) -> KernelDef:
    """Build native `rmsnorm_f32` kernel supporting arbitrary positive `hidden`."""
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    args = Args(
        x="ptr",
        weight="ptr",
        y="ptr",
        rows="u32",
        hidden="u32",
        eps="f32",
    )

    def body(b: Builder) -> None:
        x_ptr, w_ptr, y_ptr, _rows, hidden, eps = b.load_args()
        assert b.wgid_x is not None

        def row_base(name: str, ptr, row_idx, pitch):
            lo, hi = b.s(f"{name}_lo"), b.s(f"{name}_hi")
            base = b.s(f"{name}_base", dwords=2, align=2)
            b.emit(O.s_mul_i32(lo, row_idx, pitch))
            b.emit(O.s_mul_hi_u32(hi, row_idx, pitch))
            b.emit(O.s_add_u32(base.slice(0, 1), ptr.slice(0, 1), lo))
            b.emit(O.s_addc_u32(base.slice(1, 1), ptr.slice(1, 1), hi))
            return base

        row_bytes = hidden << 2
        rx = b.make_buffer_rsrc("rx", row_base("x_row", x_ptr, b.wgid_x, row_bytes), row_bytes)
        rw = b.make_buffer_rsrc("rw", w_ptr, row_bytes)
        ry = b.make_buffer_rsrc("ry", row_base("y_row", y_ptr, b.wgid_x, row_bytes), row_bytes)

        # Pass 1: accumulate per-lane sum of squares. Out-of-bounds lanes zero-fill via MUBUF.
        slot = b.tid_x << 2
        addr = b.V.u32(slot)
        acc = b.V.f32(0.0)
        left = b.s("left_p1")
        b.emit(O.s_sub_u32(left, row_bytes, 1))
        lbl1 = b.label(".L_rms_sum")
        xv = b.V.f32()
        b.emit(O.buffer_load(xv, addr, rx))
        b.wait(xv)
        b.emit(O.v_fma_f32(acc, xv, xv, acc))
        b.emit(O.v_add_u32(addr, wgsize * 4, addr))
        b.emit(O.s_sub_u32(left, left, wgsize * 4))
        b.emit("s_cbranch_scc0", srcs=[lbl1])

        wave_sum = wave_reduce_sum(b, acc)
        if wgsize > 64:
            n_waves = wgsize // 64
            shared = b.alloc_lds("wave_sums", n_waves * 4)
            wave_v = b.tid_x >> 6
            lane_v = b.tid_x & 63
            with b.lanes(lane_v.eq(0), skip_if_empty=True):
                b.ds_write(wave_v << 2, wave_sum, shared, bytes_width=4)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            zero = b.V.u32(0)
            total = b.V.f32(0.0)
            for w_idx in range(n_waves):
                part = b.V.f32()
                b.ds_read(part, zero, shared, bytes_width=4, offset=w_idx * 4)
                b.wait(part)
                b.emit(O.v_add_f32(total, total, part))
        else:
            total = wave_sum

        hidden_f = b.V.f32()
        b.emit(O.v_cvt_f32_u32(hidden_f, hidden))
        inv_h = b.V.f32()
        b.emit(O.v_rcp_f32(inv_h, hidden_f))
        mean_sq = b.V.f32()
        b.emit(O.v_fma_f32(mean_sq, total, inv_h, eps))
        inv_rms = b.V.f32()
        b.emit(O.v_rsq_f32(inv_rms, mean_sq))

        # Pass 2: normalize and scale by weight.
        addr2 = b.V.u32(slot)
        left2 = b.s("left_p2")
        b.emit(O.s_sub_u32(left2, row_bytes, 1))
        lbl2 = b.label(".L_rms_scale")
        x2 = b.V.f32()
        w2 = b.V.f32()
        b.emit(O.buffer_load(x2, addr2, rx))
        b.emit(O.buffer_load(w2, addr2, rw))
        b.wait(x2, w2)
        scaled = b.V.f32()
        b.emit(O.v_mul_f32(scaled, x2, inv_rms))
        b.emit(O.v_mul_f32(scaled, scaled, w2))
        b.emit(O.buffer_store(scaled, addr2, ry))
        b.emit(O.v_add_u32(addr2, wgsize * 4, addr2))
        b.emit(O.s_sub_u32(left2, left2, wgsize * 4))
        b.emit("s_cbranch_scc0", srcs=[lbl2])

        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef("rmsnorm_f32", args, body, wgsize=wgsize, target=target)
