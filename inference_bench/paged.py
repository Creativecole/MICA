"""PyTorch inference entry for native paged decode and its optional merge."""

import numpy as np
import torch
from torch import Tensor

from kernels.paged_attention import build_paged_attention, build_paged_attention_merge, paged_attention_grid
from inference_bench._launch import arch_for, launch

_DTYPES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}


def _layout(q, k, v, table, lengths, split_kv):
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape or table.ndim != 2:
        raise ValueError("expected Q[S,H,D], K/V[P,Hkv,B,D], table[S,L]")
    if any(x.device != q.device or x.requires_grad for x in (q, k, v, table, lengths)):
        raise ValueError("paged_attention requires inference tensors on one device")
    if q.dtype not in _DTYPES or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q, K and V must share FP32, FP16 or BF16 dtype")
    if table.dtype != torch.int32 or lengths.dtype != torch.int32:
        raise ValueError("block_tables and context_lens must be int32")
    s, h, d = q.shape
    pages, kv, block, width = k.shape
    if width != d or not kv or table.shape[0] != s or lengths.shape != (s,):
        raise ValueError("incompatible head dimension or sequence count")
    if split_kv not in ("auto", "1", "2", "4", "8", "16"):
        raise ValueError("split_kv must be auto, 1, 2, 4, 8 or 16")
    paged_attention_grid(s, h, int(d), num_kv_heads=kv, num_blocks=pages, max_blocks=table.shape[1],
                         block_size=int(block), gqa_ratio=int(h // kv))
    return s, h, d, kv, block


def _splits(length, block, rows):
    # Aim for at least 256 tokens per partition and up to 256 independent waves.
    n = 1
    while n < 16 and rows * n < 256 and length >= 2 * n * max(256, block):
        n *= 2
    return n


def _normalize_split_kv(split_kv: int | str) -> str:
    if isinstance(split_kv, str):
        return split_kv
    if isinstance(split_kv, bool):
        raise ValueError("split_kv must be auto, 1, 2, 4, 8 or 16")
    # Explicit equality guards allow `torch.compile(..., dynamic=True)` to trace SymInt values
    # without calling `str(SymInt)`.
    for n, label in ((1, "1"), (2, "2"), (4, "4"), (8, "8"), (16, "16")):
        if split_kv == n:
            return label
    raise ValueError("split_kv must be auto, 1, 2, 4, 8 or 16")


def paged_attention(
    q: Tensor, k_cache: Tensor, v_cache: Tensor, block_tables: Tensor, context_lens: Tensor,
    *, scale: float | None = None, split_kv: int | str = "auto",
) -> Tensor:
    """Decode Q[S,H,D] against K/V[P,Hkv,B,D] into FP32, with D=64 or 128.

    Table and lengths are int32. Only live page indices are checked. Automatic
    partitioning uses the longest sequence and a target of 256 active waves.
    Length and page checks synchronize with the host on HIP.
    """
    return _paged_attention(
        q, k_cache, v_cache, block_tables, context_lens, scale, _normalize_split_kv(split_kv)
    )


@torch.library.custom_op("mica::paged_attention", mutates_args=(), device_types=("cpu", "cuda"))
def _paged_attention(
    q: Tensor, k_cache: Tensor, v_cache: Tensor, block_tables: Tensor, context_lens: Tensor,
    scale: float | None = None, split_kv: str = "auto",
) -> Tensor:
    s, h, d, kv, block = _layout(q, k_cache, v_cache, block_tables, context_lens, split_kv)
    pages = block_tables.shape[1]
    lengths = context_lens.to(torch.int64)
    active = torch.arange(pages, device=q.device) * block < lengths[:, None]
    bad = (block_tables < 0) | (block_tables >= k_cache.shape[0])
    if ((lengths < 0) | (lengths > pages * block)).any() or (active & bad).any():
        raise ValueError("context length or active page index outside cache")
    splits = _splits(int(lengths.max()), block, s * h) if split_kv == "auto" else int(split_kv)
    arch = arch_for(q)
    out = q.new_empty(q.shape, dtype=torch.float32)
    scratch = out if splits == 1 else out.new_empty((s, h, splits, d + 2))
    tensors = tuple(x.contiguous() for x in (q, k_cache, v_cache, block_tables, context_lens))
    alpha = np.float32(d ** -0.5 if scale is None else scale)
    launch(build_paged_attention, (h, s, splits), (*tensors, scratch, h, kv, pages, alpha),
           target=arch, head_dim=d, dtype=_DTYPES[q.dtype], block_size=block, gqa_ratio=h // kv, split_kv=splits)
    if splits > 1:
        launch(build_paged_attention_merge, (h, s, 1), (scratch, out, h),
               target=arch, head_dim=d, split_kv=splits)
    return out


@_paged_attention.register_fake
def _fake_paged_attention(
    q: Tensor, k_cache: Tensor, v_cache: Tensor, block_tables: Tensor, context_lens: Tensor,
    scale: float | None = None, split_kv: str = "auto",
) -> Tensor:
    _layout(q, k_cache, v_cache, block_tables, context_lens, split_kv)
    return q.new_empty(q.shape, dtype=torch.float32)
