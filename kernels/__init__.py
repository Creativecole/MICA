"""CDNA 3/4 kernel examples progressing from naive global loads to LLM operators and MXFP4 GEMM."""

from kernels.flash_attention import (
    FlashAttnMfmaConfig,
    build_flash_attention,
    build_flash_attention_mfma,
    flash_attention_grid,
    flash_attention_mfma_grid,
)
from kernels.gemm_v4_fp8_splitk import (
    build_gemm_fp8_splitk,
    build_gemm_mxfp4_cdna4,
    build_splitk_reduce,
    gemm_fp8_splitk_grid,
    gemm_mxfp4_grid,
    splitk_reduce_grid,
)
from kernels.gemm_v5_tiled import (
    GEMM_V5_PRESETS,
    GemmV5Config,
    build_gemm_v5_grouped,
    build_gemm_v5_splitk_reduce,
    build_gemm_v5_streamk,
    build_gemm_v5_streamk_fixup,
    build_gemm_v5_tiled,
    gemm_v5_grid,
    gemm_v5_grouped_plan,
    gemm_v5_reduce_grid,
    gemm_v5_streamk_plan,
)
from kernels.moe_topk_router import build_moe_topk_router, moe_router_grid
from kernels.paged_attention import build_paged_attention, build_paged_attention_merge, paged_attention_grid
from kernels.rmsnorm import build_rmsnorm, rmsnorm_grid
from kernels.rope import build_rope, rope_grid
from kernels.swiglu import build_swiglu, swiglu_grid

__all__ = [
    "FlashAttnMfmaConfig",
    "GEMM_V5_PRESETS",
    "GemmV5Config",
    "build_flash_attention",
    "build_flash_attention_mfma",
    "build_gemm_fp8_splitk",
    "build_gemm_mxfp4_cdna4",
    "build_gemm_v5_grouped",
    "build_gemm_v5_splitk_reduce",
    "build_gemm_v5_streamk",
    "build_gemm_v5_streamk_fixup",
    "build_gemm_v5_tiled",
    "build_moe_topk_router",
    "build_paged_attention",
    "build_paged_attention_merge",
    "build_rmsnorm",
    "build_rope",
    "build_splitk_reduce",
    "build_swiglu",
    "flash_attention_grid",
    "flash_attention_mfma_grid",
    "gemm_fp8_splitk_grid",
    "gemm_mxfp4_grid",
    "gemm_v5_grid",
    "gemm_v5_grouped_plan",
    "gemm_v5_reduce_grid",
    "gemm_v5_streamk_plan",
    "moe_router_grid",
    "paged_attention_grid",
    "rmsnorm_grid",
    "rope_grid",
    "splitk_reduce_grid",
    "swiglu_grid",
]
