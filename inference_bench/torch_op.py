"""Batch-aware PyTorch linear/GEMM operator dispatcher bridging `cdna-kit` kernels into
LLM inference engines (Prefill compute-bound GEMM vs Decode memory-bound GEMV).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cdna_kit.compiler import CompiledKernel, compile
from kernels.decode_gemv import build_decode_gemv
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db


@dataclass
class DispatchDecision:
    """Selected compiled kernel and regime classification for a given batch shape `(M, N, K)`."""

    kernel: CompiledKernel
    regime: str  # "decode_memory_bound" or "prefill_compute_bound"
    batch_invariant: bool
    grid: tuple[int, int, int]


class LinearDispatcher:
    """Dispatches linear projections across compiled CDNA `.co` kernels by batch size `M`.

    Supports two execution policies:
    - `batch_invariant=False` (default high-throughput): switches from streaming `decode_gemv`
      at small batch (`M <= decode_threshold`) to ping-pong MFMA `gemm_v3_swizzle_db` at large M.
    - `batch_invariant=True` (deterministic LLM inference): forces the same fixed-reduction
      kernel and tiling order regardless of batch size so floating-point summation order never
      changes under continuous batching.
    """

    def __init__(
        self,
        *,
        target: str = "gfx942",
        decode_threshold: int = 16,
        batch_invariant: bool = False,
    ) -> None:
        self.target = target
        self.decode_threshold = decode_threshold
        self.batch_invariant = batch_invariant
        self._decode_kern = compile(build_decode_gemv(target=target))
        self._prefill_kern = compile(build_gemm_v3_swizzle_db(target=target))

    def select(self, m: int, n: int, k: int) -> DispatchDecision:
        """Selects the kernel and launch grid for a `(M, K) @ (K, N)` projection."""
        if not self.batch_invariant and m <= self.decode_threshold:
            grid = (n, 1, 1)
            return DispatchDecision(
                kernel=self._decode_kern,
                regime="decode_memory_bound",
                batch_invariant=False,
                grid=grid,
            )
        tile_m, tile_n = 128, 128
        grid = ((m + tile_m - 1) // tile_m, (n + tile_n - 1) // tile_n, 1)
        return DispatchDecision(
            kernel=self._prefill_kern,
            regime="prefill_compute_bound",
            batch_invariant=self.batch_invariant,
            grid=grid,
        )

    def summarize_sweep(self, n: int = 4096, k: int = 4096, batches: tuple[int, ...] = (1, 4, 16, 64, 512, 4096)) -> list[dict[str, Any]]:
        """Summarizes kernel selection and arithmetic intensity across typical LLM batch sizes."""
        rows = []
        for m in batches:
            dec = self.select(m, n, k)
            flops = 2.0 * m * n * k
            bytes_bf16 = 2.0 * (m * k + k * n + m * n)
            rows.append(
                {
                    "M": m,
                    "N": n,
                    "K": k,
                    "AI_flop_per_byte": round(flops / bytes_bf16, 2),
                    "regime": dec.regime,
                    "kernel": dec.kernel.name,
                    "grid": dec.grid,
                    "wgs_per_cu": dec.kernel.manifest["residency"]["wgs_per_cu"],
                    "occupancy_pct": round(dec.kernel.manifest["residency"]["occupancy_pct"], 1),
                }
            )
        return rows
