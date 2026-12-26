"""Zero-graph-break PyTorch `torch.library.custom_op` bindings for MICA inference kernels.

CPU tensors execute emitted code objects on MICA's Wave64 emulator.
ROCm tensors launch on the current HIP stream.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import torch
from torch import Tensor

from inference_bench.grouped import grouped_linear, moe
from inference_bench.linear import linear
from inference_bench.mxfp4 import mxfp4_linear
from inference_bench.paged import paged_attention
from kernels.flash_attention import (
    FlashAttnMfmaConfig,
    build_flash_attention_mfma,
    flash_attention_mfma_grid,
)
from kernels.rmsnorm import build_rmsnorm, rmsnorm_grid
from kernels.swiglu import build_swiglu, swiglu_grid
from mica import compile as mica_compile
from mica.emu import emulate_co
from mica.runtime import HipModule, pack_kernargs


def _arch_for(tensor: Tensor) -> str:
    if not tensor.is_cuda:
        return "gfx942"
    if not torch.version.hip:
        raise RuntimeError("ROCm PyTorch is required for GPU execution")
    return torch.cuda.get_device_properties(tensor.device).gcnArchName.split(":")[0]


def _to_emu_array(tensor: Tensor) -> np.ndarray:
    c = tensor.contiguous()
    return c.view(torch.int16).numpy() if c.dtype == torch.bfloat16 else c.numpy()


@cache
def _flash_attn_binary(head_dim: int, causal: bool, gqa_ratio: int, double_buffer: bool, arch: str):
    cfg = FlashAttnMfmaConfig(
        head_dim=head_dim,
        causal=causal,
        gqa_ratio=gqa_ratio,
        double_buffer=double_buffer,
        target=arch,
    )
    kdef = build_flash_attention_mfma(cfg)
    ck = mica_compile(kdef)
    return cfg, ck.emit_co(), ck.name, kdef.wgsize, kdef.build_ir()["args"]


@cache
def _flash_attn_module(head_dim: int, causal: bool, gqa_ratio: int, double_buffer: bool, arch: str, device):
    _, image, name, wg, _ = _flash_attn_binary(head_dim, causal, gqa_ratio, double_buffer, arch)
    return HipModule(image, name, wg)


@cache
def _rmsnorm_binary(arch: str):
    kdef = build_rmsnorm(target=arch)
    ck = mica_compile(kdef)
    return ck.emit_co(), ck.name, kdef.wgsize, kdef.build_ir()["args"]


@cache
def _rmsnorm_module(arch: str, device):
    image, name, wg, _ = _rmsnorm_binary(arch)
    return HipModule(image, name, wg)


@cache
def _swiglu_binary(arch: str):
    kdef = build_swiglu(target=arch)
    ck = mica_compile(kdef)
    return ck.emit_co(), ck.name, kdef.wgsize, kdef.build_ir()["args"]


@cache
def _swiglu_module(arch: str, device):
    image, name, wg, _ = _swiglu_binary(arch)
    return HipModule(image, name, wg)


def _check_flash_attention(q: Tensor, k: Tensor, v: Tensor) -> tuple[int, int]:
    if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError("flash_attention expects 3D [BH,S,D] or 4D [B,H,S,D] tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must share device")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("flash_attention requires BF16 inputs")
    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise ValueError("inference custom op requires requires_grad=False")
    head_dim = int(q.shape[-1])
    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128, got {head_dim}")
    torch._check(k.shape[-1] == head_dim and v.shape[-1] == head_dim, lambda: "head_dim mismatch")
    torch._check(k.shape[-2] == v.shape[-2], lambda: "k/v sequence length mismatch")
    torch._check(q.shape[-2] >= 1 and k.shape[-2] >= 1, lambda: "sequence lengths must be positive")
    if q.ndim == 4:
        torch._check(q.shape[0] == k.shape[0] and q.shape[0] == v.shape[0], lambda: "batch size mismatch")
        hq, hkv = int(q.shape[1]), int(k.shape[1])
        torch._check(k.shape[1] == v.shape[1], lambda: "k/v head count mismatch")
    else:
        hq, hkv = int(q.shape[0]), int(k.shape[0])
        torch._check(k.shape[0] == v.shape[0], lambda: "k/v batch_heads mismatch")
    if hkv < 1 or hq < hkv or hq % hkv != 0:
        raise ValueError(f"head count {hq} must be a positive multiple of kv heads {hkv}")
    gqa = hq // hkv
    if gqa & (gqa - 1):
        raise ValueError(f"gqa_ratio must be a power of 2, got {gqa}")
    return head_dim, gqa


def _attention_scale(q: Tensor, scale: float | None) -> float:
    if scale is not None:
        return scale
    if q.ndim == 0 or q.shape[-1] == 0:
        raise ValueError("flash_attention requires a positive head dimension")
    return 1.0 / math.sqrt(q.shape[-1])


def flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    scale: float | None = None,
    double_buffer: bool = True,
) -> Tensor:
    """BF16 FlashAttention-2 with FP32 output. Only None selects 1 / sqrt(head_dim)."""
    # Capture the scale in the graph so cached calls cannot inherit an older schema default.
    return _flash_attention(q, k, v, causal, _attention_scale(q, scale), double_buffer)


@torch.library.custom_op("mica::flash_attention", mutates_args=(), device_types=("cpu", "cuda"))
def _flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    scale: float | None = None,
    double_buffer: bool = True,
) -> Tensor:
    head_dim, gqa_ratio = _check_flash_attention(q, k, v)
    orig_shape = q.shape
    sq, skv = int(q.shape[-2]), int(k.shape[-2])
    q3 = q.contiguous().reshape(-1, sq, head_dim)
    k3 = k.contiguous().reshape(-1, skv, head_dim)
    v3 = v.contiguous().reshape(-1, skv, head_dim)
    bh = int(q3.shape[0])
    out = q.new_empty((bh, sq, head_dim), dtype=torch.float32)
    eff_scale = _attention_scale(q, scale)

    arch = _arch_for(q)
    cfg, image, name, _, specs = _flash_attn_binary(head_dim, causal, gqa_ratio, double_buffer, arch)
    grid = flash_attention_mfma_grid(bh, sq, skv, cfg)

    if q.is_cuda:
        with torch.cuda.device(q.device):
            values = dict(
                zip(
                    (s["name"] for s in specs),
                    (q3, k3, v3, out, sq, skv, np.float32(eff_scale)),
                    strict=True,
                )
            )
            stream = torch.cuda.current_stream()
            _flash_attn_module(head_dim, causal, gqa_ratio, double_buffer, arch, q.device).launch(
                grid, pack_kernargs(specs, values), stream=stream.cuda_stream
            )
    else:
        emulate_co(
            image,
            symbol=name,
            grid=grid,
            args=(_to_emu_array(q3), _to_emu_array(k3), _to_emu_array(v3), out.numpy(), sq, skv, np.float32(eff_scale)),
        )
    return out.reshape(orig_shape)


@_flash_attention.register_fake
def _fake_flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    scale: float | None = None,
    double_buffer: bool = True,
) -> Tensor:
    _check_flash_attention(q, k, v)
    return q.new_empty(q.shape, dtype=torch.float32)


def _check_rmsnorm(x: Tensor, weight: Tensor) -> None:
    if x.ndim < 1 or weight.ndim != 1:
        raise ValueError("rmsnorm expects x[..., hidden] and weight[hidden]")
    if x.device != weight.device or x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("rmsnorm requires FP32 tensors on the same device")
    if x.requires_grad or weight.requires_grad:
        raise ValueError("inference custom op requires requires_grad=False")
    torch._check(x.shape[-1] == weight.shape[0], lambda: "hidden dimension mismatch")
    torch._check(x.shape[-1] >= 1, lambda: "hidden must be positive")


@torch.library.custom_op("mica::rmsnorm", mutates_args=(), device_types=("cpu", "cuda"))
def rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Row-wise FP32 RMSNorm using MICA's native `rmsnorm_f32` kernel."""
    _check_rmsnorm(x, weight)
    orig_shape = x.shape
    hidden = int(x.shape[-1])
    x2 = x.contiguous().reshape(-1, hidden)
    w1 = weight.contiguous()
    rows = int(x2.shape[0])
    out = x.new_empty((rows, hidden), dtype=torch.float32)
    grid = rmsnorm_grid(rows, hidden)
    arch = _arch_for(x)
    image, name, _, specs = _rmsnorm_binary(arch)
    if x.is_cuda:
        with torch.cuda.device(x.device):
            values = dict(zip((s["name"] for s in specs), (x2, w1, out, rows, hidden, np.float32(eps)), strict=True))
            stream = torch.cuda.current_stream()
            _rmsnorm_module(arch, x.device).launch(grid, pack_kernargs(specs, values), stream=stream.cuda_stream)
    else:
        emulate_co(image, symbol=name, grid=grid, args=(x2.numpy(), w1.numpy(), out.numpy(), rows, hidden, np.float32(eps)))
    return out.reshape(orig_shape)


@rmsnorm.register_fake
def _fake_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    _check_rmsnorm(x, weight)
    return x.new_empty(x.shape, dtype=torch.float32)


def _check_swiglu(gate: Tensor, up: Tensor) -> None:
    if gate.device != up.device or gate.dtype != torch.float32 or up.dtype != torch.float32:
        raise ValueError("swiglu requires FP32 tensors on the same device")
    if gate.requires_grad or up.requires_grad:
        raise ValueError("inference custom op requires requires_grad=False")
    torch._check(gate.shape == up.shape, lambda: "gate and up shapes must match")
    torch._check(gate.numel() >= 1, lambda: "swiglu requires nonempty tensors")


@torch.library.custom_op("mica::swiglu", mutates_args=(), device_types=("cpu", "cuda"))
def swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Fused FP32 SwiGLU (`silu(gate) * up`) using MICA's native `swiglu_f32` kernel."""
    _check_swiglu(gate, up)
    g1 = gate.contiguous().reshape(-1)
    u1 = up.contiguous().reshape(-1)
    n = int(g1.numel())
    out = gate.new_empty((n,), dtype=torch.float32)
    grid = swiglu_grid(n)
    arch = _arch_for(gate)
    image, name, _, specs = _swiglu_binary(arch)
    if gate.is_cuda:
        with torch.cuda.device(gate.device):
            values = dict(zip((s["name"] for s in specs), (g1, u1, out, n), strict=True))
            stream = torch.cuda.current_stream()
            _swiglu_module(arch, gate.device).launch(grid, pack_kernargs(specs, values), stream=stream.cuda_stream)
    else:
        emulate_co(image, symbol=name, grid=grid, args=(g1.numpy(), u1.numpy(), out.numpy(), n))
    return out.reshape(gate.shape)


@swiglu.register_fake
def _fake_swiglu(gate: Tensor, up: Tensor) -> Tensor:
    _check_swiglu(gate, up)
    return gate.new_empty(gate.shape, dtype=torch.float32)


__all__ = ["flash_attention", "grouped_linear", "linear", "moe", "mxfp4_linear", "paged_attention", "rmsnorm", "swiglu"]
