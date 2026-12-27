"""Tile geometry, resource budgets, launch dimensions and presets."""

from __future__ import annotations

from dataclasses import dataclass

from mica.dsl import cdiv


_VALID_EPILOGUES = ("none", "bias", "bias_relu", "bias_silu", "bias_gelu")
_VALID_OUT_DTYPES = ("fp32", "bf16")


@dataclass(frozen=True)
class GemmV5Config:
    """Configuration for one parameterized GEMM v5 kernel (`A @ B.T`)."""

    tile_m: int = 128
    tile_n: int = 128
    tile_k: int = 64
    waves_m: int = 2
    waves_n: int = 2
    split_k: int = 1
    double_buffer: bool = True
    pingpong: bool = False
    xcd_swizzle: tuple[int, int] | None = None
    epilogue: str = "none"
    out_dtype: str = "fp32"
    target: str = "gfx942"
    input_dtype: str = "bf16"

    def __post_init__(self) -> None:
        for field in ("tile_m", "tile_n", "tile_k", "waves_m", "waves_n", "split_k"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a positive integer, got {value!r}")
        if self.xcd_swizzle is not None and (
            not isinstance(self.xcd_swizzle, tuple) or len(self.xcd_swizzle) != 2
            or any(type(x) is not int or x <= 0 for x in self.xcd_swizzle)
        ):
            raise ValueError("xcd_swizzle must be a pair of positive grid dimensions")
        if self.target not in ("gfx942", "gfx950"):
            raise ValueError(f"unsupported target {self.target!r}")
        if self.tile_m not in (32, 64, 128, 256):
            raise ValueError(f"tile_m must be in (32, 64, 128, 256), got {self.tile_m}")
        if self.tile_n not in (64, 128, 256):
            raise ValueError(f"tile_n must be in (64, 128, 256), got {self.tile_n}")
        steps = {"bf16": (32, 64), "fp8": (64, 128), "mxfp4": (128,)}
        if self.input_dtype not in steps:
            raise ValueError(f"unsupported input_dtype {self.input_dtype!r}")
        if self.input_dtype == "mxfp4" and self.target != "gfx950":
            raise ValueError("MXFP4 requires gfx950")
        if self.tile_k not in steps[self.input_dtype]:
            raise ValueError(f"tile_k must be in {steps[self.input_dtype]} for {self.input_dtype}")
        total_waves = self.waves_m * self.waves_n
        if total_waves not in (4, 8):
            raise ValueError(f"waves_m * waves_n must be 4 or 8, got {total_waves}")
        if self.tile_m % (self.waves_m * 16) != 0 or self.tile_n % (self.waves_n * 16) != 0:
            raise ValueError(
                f"tile ({self.tile_m}, {self.tile_n}) not divisible by wave grid "
                f"({self.waves_m * 16}, {self.waves_n * 16})"
            )
        if self.tile_m % self.rows_per_chunk or self.tile_n % self.rows_per_chunk:
            raise ValueError(
                f"tile_m and tile_n must be multiples of {self.rows_per_chunk} rows "
                f"for full 16-byte loads with {self.wgsize} threads and tile_k={self.tile_k}"
            )
        if self.epilogue not in _VALID_EPILOGUES:
            raise ValueError(f"epilogue must be in {_VALID_EPILOGUES}, got {self.epilogue!r}")
        if self.out_dtype not in _VALID_OUT_DTYPES:
            raise ValueError(f"out_dtype must be in {_VALID_OUT_DTYPES}, got {self.out_dtype!r}")
        if self.split_k > 1 and (self.epilogue != "none" or self.out_dtype != "fp32"):
            raise ValueError(
                "split_k > 1 emits FP32 partial planes; apply epilogue and BF16 conversion "
                "in build_gemm_v5_splitk_reduce"
            )
        lds_bytes = self.lds_bytes
        lds_limit = 160 * 1024 if self.target == "gfx950" else 64 * 1024
        if lds_bytes > lds_limit:
            raise ValueError(f"LDS footprint {lds_bytes} B exceeds {self.target} limit {lds_limit} B")
        if self.agprs_per_wave > 128:
            raise ValueError(f"AGPRs per wave {self.agprs_per_wave} exceeds budget 128")
        if self.pingpong and total_waves != 8:
            raise ValueError("pingpong scheduling requires 8 waves (2 waves/SIMD)")

    @property
    def wgsize(self) -> int:
        return self.waves_m * self.waves_n * 64

    @property
    def row_bytes(self) -> int:
        if self.input_dtype == "mxfp4":
            return self.tile_k // 2
        return self.tile_k * 2 if self.input_dtype == "bf16" else self.tile_k

    @property
    def threads_per_row(self) -> int:
        return self.row_bytes // 16

    @property
    def mfma_op(self) -> str:
        if self.input_dtype == "mxfp4":
            return "v_mfma_scale_f32_16x16x128_f8f6f4"
        if self.input_dtype == "fp8":
            return "v_mfma_f32_16x16x32_fp8_fp8"
        return "v_mfma_f32_16x16x32_bf16" if self.use_wide_mfma else "v_mfma_f32_16x16x16_bf16"

    @property
    def rows_per_chunk(self) -> int:
        return self.wgsize // self.threads_per_row

    @property
    def stages(self) -> int:
        return 2 if self.double_buffer else 1

    @property
    def stage_a_bytes(self) -> int:
        return self.tile_m * self.row_bytes

    @property
    def stage_b_bytes(self) -> int:
        return self.tile_n * self.row_bytes

    @property
    def lds_bytes(self) -> int:
        return self.stages * (self.stage_a_bytes + self.stage_b_bytes)

    @property
    def m_sub(self) -> int:
        return self.tile_m // (self.waves_m * 16)

    @property
    def n_sub(self) -> int:
        return self.tile_n // (self.waves_n * 16)

    @property
    def agprs_per_wave(self) -> int:
        return 4 * self.m_sub * self.n_sub

    @property
    def use_wide_mfma(self) -> bool:
        return self.input_dtype == "mxfp4" or (self.input_dtype == "bf16" and self.target == "gfx950" and self.tile_k == 64)

    @property
    def name(self) -> str:
        parts = [
            f"gemm_v5_{self.tile_m}x{self.tile_n}x{self.tile_k}",
            f"w{self.waves_m}x{self.waves_n}",
        ]
        if self.input_dtype != "bf16":
            parts.append(self.input_dtype)
        if self.split_k > 1:
            parts.append(f"sk{self.split_k}")
        if self.pingpong:
            parts.append("pp")
        if self.split_k == 1 and self.epilogue != "none":
            parts.append(self.epilogue)
        if self.split_k == 1 and self.out_dtype != "fp32":
            parts.append(self.out_dtype)
        return "_".join(parts)


GEMM_V5_PRESETS: dict[str, GemmV5Config] = {
    "skinny_32x128": GemmV5Config(tile_m=32, tile_n=128, tile_k=64, waves_m=2, waves_n=2, double_buffer=True),
    "mid_64x128": GemmV5Config(tile_m=64, tile_n=128, tile_k=64, waves_m=2, waves_n=2, double_buffer=True),
    "balanced_128x128": GemmV5Config(tile_m=128, tile_n=128, tile_k=64, waves_m=2, waves_n=2, double_buffer=True),
    "pingpong_128x256": GemmV5Config(
        tile_m=128, tile_n=256, tile_k=32, waves_m=2, waves_n=4, double_buffer=True, pingpong=True
    ),
    "pingpong_256x128": GemmV5Config(
        tile_m=256, tile_n=128, tile_k=32, waves_m=4, waves_n=2, double_buffer=True, pingpong=True
    ),
    "cdna4_32x128_k64": GemmV5Config(tile_m=32, tile_n=128, target="gfx950"),
    "cdna4_64x128_k64": GemmV5Config(tile_m=64, tile_n=128, target="gfx950"),
    "cdna4_128x256_k64": GemmV5Config(
        tile_m=128,
        tile_n=256,
        tile_k=64,
        waves_m=2,
        waves_n=4,
        double_buffer=True,
        pingpong=True,
        target="gfx950",
    ),
}


def gemm_v5_grid(m: int, n: int, k: int, cfg: GemmV5Config) -> tuple[int, int, int]:
    """Validate dimensions and return `(grid_x, grid_y, grid_z)` for GEMM v5."""
    if min(m, n, k) <= 0:
        raise ValueError("M, N, K must be positive")
    if m % cfg.tile_m or n % cfg.tile_n:
        raise ValueError(f"M={m}, N={n} must be multiples of tile ({cfg.tile_m}, {cfg.tile_n})")
    k_step = cfg.tile_k * cfg.split_k
    if k % k_step:
        raise ValueError(f"K={k} must be a multiple of tile_k * split_k ({k_step})")
    gx, gy, gz = n // cfg.tile_n, m // cfg.tile_m, cfg.split_k
    if cfg.xcd_swizzle is not None and (gx, gy) != cfg.xcd_swizzle:
        raise ValueError(f"grid {(gx, gy)} does not match xcd_swizzle={cfg.xcd_swizzle}")
    if gy > 65535 or gz > 65535:
        raise ValueError("grid Y or Z exceeds 65535")
    out_elem = 2 if (cfg.split_k == 1 and cfg.out_dtype == "bf16") else 4
    c_bytes = m * n * out_elem * cfg.split_k
    stride = k // cfg.tile_k * cfg.row_bytes
    if max(m * stride, n * stride, c_bytes) >= (1 << 32):
        raise ValueError("tensor size exceeds 32-bit buffer descriptor limit")
    if max(stride, n * out_elem) >= (1 << 23):
        raise ValueError("stride exceeds signed 24-bit multiply range")
    return gx, gy, gz


def gemm_v5_reduce_grid(m: int, n: int, *, split_k: int = 1, wgsize: int = 256) -> tuple[int, int, int]:
    """Return 1-D launch grid for `build_gemm_v5_splitk_reduce`."""
    if min(m, n, split_k) <= 0:
        raise ValueError("M, N and split_k must be positive")
    if m * n * split_k * 4 >= 1 << 32:
        raise ValueError("partial planes exceed the 32-bit descriptor limit")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    if n % 2 != 0:
        raise ValueError("N must be even for BF16/FP32 vectorized reduction")
    return cdiv(m * n, wgsize), 1, 1
