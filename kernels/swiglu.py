"""Fused FP32 SwiGLU activation: out = (gate * sigmoid(gate)) * up."""

from __future__ import annotations

import math

from mica.dsl import Args, Builder, KernelDef, cdiv
from mica.ops import O

_NEG_LOG2E = -math.log2(math.e)


def swiglu_grid(n: int, *, wgsize: int = 256) -> tuple[int, int, int]:
    """Validate element count and return 1-D launch grid."""
    if n <= 0:
        raise ValueError("swiglu requires positive n")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    if n >= 1 << 30 or cdiv(n, wgsize) * wgsize > 1 << 30:
        raise ValueError("swiglu n exceeds 32-bit byte size limit")
    return cdiv(n, wgsize), 1, 1


def build_swiglu(*, target: str = "gfx942", wgsize: int = 256) -> KernelDef:
    """Build native `swiglu_f32` kernel computing silu(gate) * up."""
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    args = Args(gate="ptr", up="ptr", out="ptr", n="u32")

    def body(b: Builder) -> None:
        gate_p, up_p, out_p, n = b.load_args()
        assert b.wgid_x is not None
        n_bytes = n << 2
        rg = b.make_buffer_rsrc("rg", gate_p, n_bytes)
        ru = b.make_buffer_rsrc("ru", up_p, n_bytes)
        ro = b.make_buffer_rsrc("ro", out_p, n_bytes)

        idx = (b.wgid_x * wgsize) + b.tid_x
        with b.lanes(idx < n, skip_if_empty=True):
            off = idx << 2
            g = b.V.f32()
            u = b.V.f32()
            b.emit(O.buffer_load(g, off, rg))
            b.emit(O.buffer_load(u, off, ru))
            b.wait(g, u)
            neg_log2e = b.V.f32(_NEG_LOG2E)
            t = b.V.f32()
            b.emit(O.v_mul_f32(t, g, neg_log2e))
            e = b.V.f32()
            b.emit(O.v_exp_f32(e, t))
            denom = e + 1.0
            sig = b.V.f32()
            b.emit(O.v_rcp_f32(sig, denom))
            silu = b.V.f32()
            b.emit(O.v_mul_f32(silu, g, sig))
            res = b.V.f32()
            b.emit(O.v_mul_f32(res, silu, u))
            b.emit(O.buffer_store(res, off, ro))
            b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef("swiglu_f32", args, body, wgsize=wgsize, target=target)
