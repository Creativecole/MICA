"""One registry of launch contracts and the parameters each verifier actually consumes."""

from __future__ import annotations

from typing import Any, Callable

from mica.address.contracts import gemm, operators
from mica.address.model import KernelVerifyContext
from mica.verify_artifact import ensure_repo_on_syspath


_CONTRACTS: dict[str, tuple[Callable[..., KernelVerifyContext], tuple[str, ...]]] = {
    "vadd": (operators.vadd, ("wgsize",)),
    "gemm_v1": (gemm.gemm_v1, ("wgsize", "k_unroll")),
    "gemm_v2": (gemm.gemm_v2, ()),
    "gemm_v3": (gemm.gemm_v3, ()),
    "decode_gemv": (operators.decode_gemv, ("wgsize", "unroll", "dtype")),
    "swiglu": (operators.swiglu, ("wgsize",)),
    "moe_topk_router": (operators.moe_topk_router, ()),
    "gemm_v4": (gemm.gemm_v4, ()),
    "flash_attention": (operators.flash_attention, ("head_dim", "causal")),
    "flash_attention_mfma": (
        operators.flash_attention_mfma,
        ("head_dim", "causal", "gqa_ratio", "double_buffer"),
    ),
    "rope": (operators.rope, ()),
    "rmsnorm": (operators.rmsnorm, ("wgsize",)),
    "paged_attention": (
        operators.paged_attention,
        ("gqa_ratio", "block_size", "head_dim", "dtype", "use_dpp", "page_loop", "split_kv", "merge"),
    ),
    "gemm_v5": (gemm.gemm_v5, ("cfg", "grouped")),
    "gemm_mxfp4": (gemm.gemm_mxfp4, ()),
    "splitk_reduce": (gemm.splitk_reduce, ("wgsize",)),
    "gemm_v5_splitk_reduce": (lambda z3, **kw: gemm.splitk_reduce(z3, v5=True, **kw), ("wgsize",)),
}
SUPPORTED_KERNELS = tuple(_CONTRACTS)
SUPPORTED_TARGETS: tuple[str, ...] = ("gfx942", "gfx950")


def _build_kernel_context(
    z3: Any,
    kernel_key: str,
    *,
    target: str,
    **overrides: Any,
) -> KernelVerifyContext:
    contract = _CONTRACTS.get(kernel_key)
    if contract is None:
        raise ValueError(f"unsupported kernel_key {kernel_key!r}, expected one of {SUPPORTED_KERNELS}")
    build, allowed = contract
    supplied = {key: value for key, value in overrides.items() if value is not None}
    if unsupported := supplied.keys() - set(allowed):
        raise ValueError(f"{kernel_key} has no address contract for {', '.join(sorted(unsupported))}")
    ensure_repo_on_syspath()
    return build(z3, target=target, **supplied)
