"""Batch-aware PyTorch linear/GEMM operator dispatcher bridging `mica` kernels into
LLM inference engines (Prefill compute-bound GEMM vs Decode memory-bound GEMV).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mica.compiler import CompiledKernel, compile
from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.gemm_v5_tiled import GEMM_V5_PRESETS, build_gemm_v5_tiled, gemm_v5_grid


@dataclass
class DispatchDecision:
    """Selected compiled kernel and regime classification for a given batch shape `(M, N, K)`."""

    kernel: CompiledKernel
    regime: str  # "decode_memory_bound" or "prefill_compute_bound"
    batch_invariant: bool
    grid: tuple[int, int, int]
    padded_shape: tuple[int, int, int] | None = None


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
            grid = decode_grid(m, n, k)
            return DispatchDecision(
                kernel=self._decode_kern,
                regime="decode_memory_bound",
                batch_invariant=False,
                grid=grid,
            )
        # This offline planner reports the required backing shape. The caller
        # must zero-pad both inputs and crop the FP32 output after execution.
        padded = tuple((dim + 127) // 128 * 128 for dim in (m, n, k))
        grid = gemm_v3_grid(*padded)
        return DispatchDecision(
            kernel=self._prefill_kern,
            regime="prefill_compute_bound",
            batch_invariant=self.batch_invariant,
            padded_shape=padded,
            grid=grid,
        )

    def summarize_sweep(self, n: int = 4096, k: int = 4096, batches: tuple[int, ...] = (1, 4, 16, 64, 512, 4096)) -> list[dict[str, Any]]:
        """Summarizes kernel selection and arithmetic intensity across typical LLM batch sizes."""
        rows = []
        for m in batches:
            dec = self.select(m, n, k)
            flops = 2.0 * m * n * k
            input_bytes = 4 if dec.regime == "decode_memory_bound" else 2
            tensor_bytes = input_bytes * (m * k + k * n) + 4 * m * n
            rows.append(
                {
                    "M": m,
                    "N": n,
                    "K": k,
                    "AI_flop_per_byte": round(flops / tensor_bytes, 2),
                    "regime": dec.regime,
                    "kernel": dec.kernel.name,
                    "grid": dec.grid,
                    "padded_shape": dec.padded_shape,
                    "wgs_per_cu": dec.kernel.manifest["residency"]["wgs_per_cu"],
                    "occupancy_pct": round(dec.kernel.manifest["residency"]["occupancy_pct"], 1),
                }
            )
        return rows


class GemmV5Dispatcher:
    """Selects across `decode_gemv` and GEMM v5 presets (`32x128`, `64x128`, `128x128`, `128x256`)."""

    def __init__(self, *, target: str = "gfx942", decode_threshold: int = 16) -> None:
        if target not in ("gfx942", "gfx950"):
            raise ValueError(f"unsupported target {target!r}")
        self.target = target
        self.decode_threshold = decode_threshold
        self._kernels: dict[str, CompiledKernel] = {}

    def select(self, m: int, n: int, k: int) -> DispatchDecision:
        if m <= self.decode_threshold:
            grid = decode_grid(m, n, k)
            if "decode" not in self._kernels:
                self._kernels["decode"] = compile(build_decode_gemv(target=self.target))
            return DispatchDecision(
                kernel=self._kernels["decode"],
                regime="decode_memory_bound",
                batch_invariant=False,
                grid=grid,
            )
        if m <= 32:
            chosen = "cdna4_32x128_k64" if self.target == "gfx950" else "skinny_32x128"
        elif m <= 64:
            chosen = "cdna4_64x128_k64" if self.target == "gfx950" else "mid_64x128"
        elif self.target == "gfx950":
            chosen = "cdna4_128x256_k64"
        elif m <= 256:
            chosen = "balanced_128x128"
        else:
            chosen = "pingpong_128x256"
        cfg = GEMM_V5_PRESETS[chosen]
        padded = (
            (m + cfg.tile_m - 1) // cfg.tile_m * cfg.tile_m,
            (n + cfg.tile_n - 1) // cfg.tile_n * cfg.tile_n,
            (k + cfg.tile_k - 1) // cfg.tile_k * cfg.tile_k,
        )
        grid = gemm_v5_grid(*padded, cfg)
        if chosen not in self._kernels:
            self._kernels[chosen] = compile(build_gemm_v5_tiled(cfg), verify_waits=True)
        return DispatchDecision(
            kernel=self._kernels[chosen],
            regime="prefill_compute_bound",
            batch_invariant=False,
            grid=grid,
            padded_shape=padded,
        )
