"""CDNA4 projection with packed E2M1 inputs and per-32-element E8M0 scales."""

import torch
from torch import Tensor
from torch.nn.functional import pad

from inference_bench._launch import arch_for, launch
from kernels.gemm_v5_tiled import GemmV5Config, build_gemm_v5_tiled, gemm_v5_grid


def _layout(x, w, sx, sw):
    if any(t.device != x.device or t.dtype != torch.uint8 for t in (x, w, sx, sw)):
        raise ValueError("packed inputs and scales must be uint8 on the same device")
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("expected packed X[M,K/2] and W[N,K/2]")
    m, width = x.shape
    n = w.shape[0]
    if min(m, n, width) <= 0 or width % 64:
        raise ValueError("expected positive dimensions and K divisible by 128")
    if sx.shape != (m, width // 16) or sw.shape != (n, width // 16):
        raise ValueError("expected one E8M0 scale per 32 elements of each row")
    return m, n, width


@torch.library.custom_op("mica::mxfp4_linear", mutates_args=(), device_types=("cpu", "cuda"))
def mxfp4_linear(x: Tensor, w: Tensor, sx: Tensor, sw: Tensor) -> Tensor:
    """Return FP32 X @ W.T. The low nibble holds the even K index."""
    m, n, width = _layout(x, w, sx, sw)
    cfg = GemmV5Config(tile_m=64, tile_n=64, tile_k=128, input_dtype="mxfp4",
                       target=arch_for(x, cpu="gfx950"))
    pm, pn = m + (-m) % cfg.tile_m, n + (-n) % cfg.tile_n
    grid = gemm_v5_grid(pm, pn, width * 2, cfg)

    def rows(t, count, fill=0):
        extra = count - t.shape[0]
        return pad(t, (0, 0, 0, extra), value=fill).contiguous() if extra else t.contiguous()

    out = x.new_empty((pm, pn), dtype=torch.float32)
    args = (rows(x, pm), rows(w, pn), rows(sx, pm, 127), rows(sw, pn, 127),
            out, pm, pn, width // 64, width)
    launch(build_gemm_v5_tiled, grid, args, cfg=cfg)
    return out[:m, :n].contiguous()


@mxfp4_linear.register_fake
def _fake_mxfp4(x: Tensor, w: Tensor, sx: Tensor, sw: Tensor) -> Tensor:
    m, n, _ = _layout(x, w, sx, sw)
    return x.new_empty((m, n), dtype=torch.float32)
