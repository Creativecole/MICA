"""BF16 expert routing and tiled grouped projection. Packing uses PyTorch."""

import torch
from torch import Tensor
from torch.nn.functional import pad

from inference_bench._launch import arch_for, launch
from kernels.gemm_v5_tiled import GemmV5Config, build_gemm_v5_grouped, gemm_v5_grid, gemm_v5_grouped_plan
from kernels.moe_topk_router import build_moe_topk_router, moe_router_grid
from kernels.swiglu import build_swiglu, swiglu_grid


def _check(x, weights, ids):
    if x.ndim != 2 or weights.ndim != 3 or ids.shape != (x.shape[0],):
        raise ValueError("expected X[T,K], weights[E,N,K] and expert_ids[T]")
    if not 1 <= weights.shape[0] <= 64 or weights.shape[2] != x.shape[1] or min(*x.shape, weights.shape[1]) <= 0:
        raise ValueError("expected positive dimensions, matching K and 1..64 experts")
    if x.dtype != torch.bfloat16 or weights.dtype != x.dtype or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected BF16 activations and weights with integer expert IDs")
    if any(t.device != x.device or t.requires_grad for t in (x, weights, ids)):
        raise ValueError("inference tensors must share device")


def _pack(ids, experts, cfg):
    # Stable sorting preserves the route order inside each tile. Return the inverse
    # mapping including padding so the second projection can reuse the first layout.
    ordered, order = ids.long().sort(stable=True)
    if ordered[0] < 0 or ordered[-1] >= experts:
        raise ValueError("expert ID outside weight bank")
    sizes = torch.bincount(ordered, minlength=experts).tolist()
    plan = gemm_v5_grouped_plan(sizes, cfg.tile_n, cfg.tile_k, cfg)
    tiles = torch.tensor(plan["tile_experts"], device=ids.device, dtype=torch.int32)
    counts = torch.tensor(sizes, device=ids.device)
    starts = torch.tensor(plan["row_offsets"][:-1], device=ids.device)
    gaps = starts - (counts.cumsum(0) - counts)
    slots = torch.empty_like(order)
    slots[order] = torch.arange(len(ids), device=ids.device) + gaps[ordered]
    return tiles, slots


def _project(x, weights, tiles, cfg):
    m, k = x.shape
    n = weights.shape[1]
    pn, pk = n + (-n) % cfg.tile_n, k + (-k) % cfg.tile_k
    grid = gemm_v5_grid(m, pn, pk, cfg)
    a = pad(x, (0, pk - k)).contiguous() if pk != k else x.contiguous()
    b = pad(weights, (0, pk - k, 0, pn - n)) if (pn, pk) != (n, k) else weights
    out = x.new_empty((m, pn), dtype=torch.float32)
    launch(build_gemm_v5_grouped, grid, (a, b.contiguous(), out, tiles, m, pn, pk // cfg.tile_k, pk * 2), cfg=cfg)
    return out[:, :n]


def _config(x):
    return GemmV5Config(tile_m=32, tile_n=64, target=arch_for(x))


@torch.library.custom_op("mica::grouped_linear", mutates_args=(), device_types=("cpu", "cuda"))
def grouped_linear(x: Tensor, weights: Tensor, expert_ids: Tensor) -> Tensor:
    """Return FP32 y[t] = weights[expert_ids[t]] @ x[t]."""
    _check(x, weights, expert_ids)
    cfg = _config(x)
    tiles, slots = _pack(expert_ids, weights.shape[0], cfg)
    packed = x.new_zeros((tiles.numel() * cfg.tile_m, x.shape[1]))
    packed[slots] = x
    return _project(packed, weights, tiles, cfg)[slots]


@grouped_linear.register_fake
def _fake_grouped(x: Tensor, weights: Tensor, expert_ids: Tensor) -> Tensor:
    _check(x, weights, expert_ids)
    return x.new_empty((x.shape[0], weights.shape[1]), dtype=torch.float32)


def _check_moe(x, logits, gate_up, down, top_k):
    if x.ndim != 2 or logits.ndim != 2 or gate_up.ndim != 3 or down.ndim != 3:
        raise ValueError("expected X[T,K], logits[T,E], gate_up[E,2F,K], down[E,K,F]")
    e, k, f = down.shape
    if f <= 0 or x.shape[1] != k or gate_up.shape != (e, 2 * f, k) or logits.shape != (x.shape[0], e):
        raise ValueError("incompatible MoE dimensions")
    if not 1 <= top_k <= min(8, e) or not 1 <= e <= 64 or not 1 <= x.shape[0] <= 65535 or k <= 0:
        raise ValueError("invalid token, expert or top_k count")
    if logits.dtype != torch.float32 or any(t.dtype != torch.bfloat16 for t in (x, gate_up, down)):
        raise ValueError("expected FP32 logits and BF16 activations and weights")
    if any(t.device != x.device or t.requires_grad for t in (x, logits, gate_up, down)):
        raise ValueError("inference tensors must share device")


@torch.library.custom_op("mica::moe", mutates_args=(), device_types=("cpu", "cuda"))
def moe(x: Tensor, logits: Tensor, gate_up: Tensor, down: Tensor, top_k: int = 2) -> Tensor:
    """Renormalized top-k MoE. gate_up[E,2F,K] stores gate rows before up rows."""
    _check_moe(x, logits, gate_up, down, top_k)
    tokens, experts = logits.shape
    cfg = _config(x)
    probs = logits.new_empty((tokens, top_k))
    ids = probs.new_empty(probs.shape, dtype=torch.int32)
    launch(build_moe_topk_router, moe_router_grid(tokens, experts, top_k=top_k),
           (logits.contiguous(), probs, ids, tokens, experts), top_k=top_k, target=cfg.target)
    tiles, slots = _pack(ids.flatten(), experts, cfg)
    packed = x.new_zeros((tiles.numel() * cfg.tile_m, x.shape[1]))
    packed[slots] = x.repeat_interleave(top_k, dim=0)
    gate, up = _project(packed, gate_up, tiles, cfg).chunk(2, dim=-1)
    hidden = gate.new_empty(gate.shape)
    launch(build_swiglu, swiglu_grid(gate.numel()),
           (gate.contiguous(), up.contiguous(), hidden, gate.numel()), target=cfg.target)
    y = _project(hidden.to(torch.bfloat16), down, tiles, cfg)[slots].view(tokens, top_k, -1)
    return (y * probs.unsqueeze(-1)).sum(1)


@moe.register_fake
def _fake_moe(x: Tensor, logits: Tensor, gate_up: Tensor, down: Tensor, top_k: int = 2) -> Tensor:
    _check_moe(x, logits, gate_up, down, top_k)
    return x.new_empty(x.shape, dtype=torch.float32)
