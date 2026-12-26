"""Parameterized CDNA 3/4 BF16 GEMM v5 generator with vectorized 16B loads,
conflict-free XOR-swizzled LDS, 8-wave ping-pong scheduling, Split-K, XCD swizzle,
and fused bias/activation/BF16 epilogues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mica.dsl import Args, Builder, KernelDef, Val, cdiv
from mica.ops import O
from mica.primitives import xcd_swizzle_2d

_LOG2E = math.log2(math.e)
_NEG_LOG2E = -_LOG2E
_GELU_K0 = math.sqrt(2.0 / math.pi)
_GELU_K1 = 0.044715
_GELU_TWO_LOG2E = 2.0 * _LOG2E

_VALID_EPILOGUES = ("none", "bias", "bias_relu", "bias_silu", "bias_gelu")
_VALID_OUT_DTYPES = ("fp32", "bf16")


@dataclass(frozen=True)
class GemmV5Config:
    """Configuration for one parameterized BF16 GEMM v5 kernel (`A @ B.T`)."""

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
        if self.tile_k not in (32, 64):
            raise ValueError(f"tile_k must be in (32, 64), got {self.tile_k}")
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
    def threads_per_row(self) -> int:
        """Each lane loads eight contiguous BF16 elements."""
        return self.tile_k // 8

    @property
    def rows_per_chunk(self) -> int:
        return self.wgsize // self.threads_per_row

    @property
    def stages(self) -> int:
        return 2 if self.double_buffer else 1

    @property
    def stage_a_bytes(self) -> int:
        return self.tile_m * self.tile_k * 2

    @property
    def stage_b_bytes(self) -> int:
        return self.tile_n * self.tile_k * 2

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
        return self.target == "gfx950" and self.tile_k == 64

    @property
    def name(self) -> str:
        parts = [
            f"gemm_v5_{self.tile_m}x{self.tile_n}x{self.tile_k}",
            f"w{self.waves_m}x{self.waves_n}",
        ]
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
    if max(m * k * 2, n * k * 2, c_bytes) >= (1 << 32):
        raise ValueError("tensor size exceeds 32-bit buffer descriptor limit")
    if max(k * 2, n * out_elem) >= (1 << 23):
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


def _activation_consts(b: Builder, epilogue: str) -> dict[str, Val]:
    """Hoist FP32 activation constants once before the epilogue tile loop."""
    if epilogue == "bias_silu":
        return {"neg_log2e": b.V.f32(_NEG_LOG2E)}
    if epilogue == "bias_gelu":
        return {
            "k0": b.V.f32(_GELU_K0),
            "k1": b.V.f32(_GELU_K1),
            "two_l2e": b.V.f32(_GELU_TWO_LOG2E),
        }
    return {}


def _emit_activation(
    b: Builder,
    val: Val,
    epilogue: str,
    *,
    consts: dict[str, Val] | None = None,
) -> Val:
    """Apply fused activation (`bias_relu`, `bias_silu`, `bias_gelu`) in FP32."""
    if epilogue in ("none", "bias"):
        return val
    if epilogue == "bias_relu":
        out = b.V.f32()
        b.emit(O.v_max_f32(out, val, 0.0))
        return out
    if epilogue == "bias_silu":
        neg_log2e = consts["neg_log2e"] if consts and "neg_log2e" in consts else b.V.f32(_NEG_LOG2E)
        t = b.V.f32()
        b.emit(O.v_mul_f32(t, val, neg_log2e))
        e = b.V.f32()
        b.emit(O.v_exp_f32(e, t))
        denom = e + 1.0
        sig = b.V.f32()
        b.emit(O.v_rcp_f32(sig, denom))
        out = b.V.f32()
        b.emit(O.v_mul_f32(out, val, sig))
        return out
    if epilogue == "bias_gelu":
        # tanh GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        # tanh(z) = 1 - 2 * rcp(exp2(2 * log2(e) * z) + 1)
        x2 = b.V.f32()
        b.emit(O.v_mul_f32(x2, val, val))
        k1 = consts["k1"] if consts and "k1" in consts else b.V.f32(_GELU_K1)
        t1 = b.V.f32()
        b.emit(O.v_mul_f32(t1, k1, x2))
        t2 = t1 + 1.0
        t3 = b.V.f32()
        b.emit(O.v_mul_f32(t3, val, t2))
        k0 = consts["k0"] if consts and "k0" in consts else b.V.f32(_GELU_K0)
        z = b.V.f32()
        b.emit(O.v_mul_f32(z, k0, t3))
        two_l2e = consts["two_l2e"] if consts and "two_l2e" in consts else b.V.f32(_GELU_TWO_LOG2E)
        scaled = b.V.f32()
        b.emit(O.v_mul_f32(scaled, two_l2e, z))
        ez = b.V.f32()
        b.emit(O.v_exp_f32(ez, scaled))
        denom = ez + 1.0
        rcp_d = b.V.f32()
        b.emit(O.v_rcp_f32(rcp_d, denom))
        # 1 + tanh(z) = 2 - 2 * rcp(exp2(2z*log2e) + 1) -> 0.5 * x * (1 + tanh) = x * (1 - rcp)
        one_minus = b.V.f32()
        b.emit(O.v_sub_f32(one_minus, 1.0, rcp_d))
        out = b.V.f32()
        b.emit(O.v_mul_f32(out, val, one_minus))
        return out
    raise ValueError(f"unsupported epilogue {epilogue!r}")


def _f32_to_bf16_rne(
    b: Builder,
    val: Val,
    *,
    mask_abs: Val | None = None,
    exp_inf: Val | None = None,
) -> Val:
    """Round-to-nearest-even FP32 -> low 16 bits of BF16 (as u32), preserving quiet NaNs."""
    lsb = b.V.u32()
    b.emit(O.v_lshrrev_b32(lsb, 16, val))
    lsb_bit = b.V.u32()
    b.emit(O.v_and_b32(lsb_bit, 1, lsb))
    bias = b.V.u32()
    b.emit(O.v_add_u32(bias, 0x7FFF, lsb_bit))
    rounded = b.V.u32()
    b.emit(O.v_add_u32(rounded, val, bias))
    bf = b.V.u32()
    b.emit(O.v_lshrrev_b32(bf, 16, rounded))
    abs_bits = b.V.u32()
    b.emit(O.v_and_b32(abs_bits, mask_abs if mask_abs is not None else 0x7FFF_FFFF, val))
    qnan = b.V.u32()
    b.emit(O.v_or_b32(qnan, 0x0040, lsb))
    return b.select(abs_bits > (exp_inf if exp_inf is not None else 0x7F80_0000), qnan, bf)


def _emit_ds_read_with_base(b: Builder, dst: Val, vaddr: Val, region, *, bytes_width: int, sub_off: int) -> None:
    """Keep DS immediate offset well under the 16-bit 65535 byte hardware limit."""
    total = region.offset + sub_off
    if total < 65536:
        b.emit(O.ds_read(dst, vaddr, region, bytes_width=bytes_width, offset=total))
    else:
        shifted = b.V.u32()
        b.emit(O.v_add_u32(shifted, region.offset, vaddr))
        b.emit(O.ds_read(dst, shifted, region, bytes_width=bytes_width, offset=sub_off))


def _emit_ds_write_with_base(
    b: Builder,
    vaddr: Val,
    src: Val,
    region,
    *,
    bytes_width: int,
    sub_off: int,
    byte_range: tuple[int, int] | None = None,
) -> None:
    """Keep DS immediate offset well under the 16-bit 65535 byte hardware limit."""
    total = region.offset + sub_off
    if total < 65536:
        b.emit(O.ds_write(vaddr, src, region, bytes_width=bytes_width, offset=total, byte_range=byte_range))
    else:
        shifted = b.V.u32()
        b.emit(O.v_add_u32(shifted, region.offset, vaddr))
        b.emit(O.ds_write(shifted, src, region, bytes_width=bytes_width, offset=sub_off, byte_range=byte_range))


def build_gemm_v5_tiled(cfg: GemmV5Config) -> KernelDef:
    """Build a parameterized BF16 `A @ B.T` GEMM v5 kernel from `GemmV5Config`."""
    has_bias = cfg.split_k == 1 and cfg.epilogue != "none"
    if has_bias:
        args = Args(a="ptr", b="ptr", c="ptr", bias="ptr", m="u32", n="u32", k_tiles="u32", stride_bytes="u32")
    else:
        args = Args(a="ptr", b="ptr", c="ptr", m="u32", n="u32", k_tiles="u32", stride_bytes="u32")

    def body(b: Builder) -> None:
        def scalar(name, op, *src):
            dst = b.s(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        def vector(name, op, *src):
            dst = b.v(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        stages = [
            (b.alloc_lds(f"a{s}", cfg.stage_a_bytes), b.alloc_lds(f"b{s}", cfg.stage_b_bytes))
            for s in range(cfg.stages)
        ]

        if has_bias:
            a, wt, c, bias_p, m, n, k_tiles, stride = (
                b.load_arg(name) for name in ("a", "b", "c", "bias", "m", "n", "k_tiles", "stride_bytes")
            )
            b.wait(a, wt, c, bias_p, m, n, k_tiles, stride)
        else:
            bias_p = None
            a, wt, c, m, n, k_tiles, stride = (
                b.load_arg(name) for name in ("a", "b", "c", "m", "n", "k_tiles", "stride_bytes")
            )
            b.wait(a, wt, c, m, n, k_tiles, stride)

        assert b.wgid_x is not None and b.wgid_y is not None
        wg_x, wg_y = b.wgid_x, b.wgid_y
        if cfg.xcd_swizzle is not None:
            gx_s, gy_s = cfg.xcd_swizzle
            wg_x, wg_y = xcd_swizzle_2d(b, wg_x, wg_y, gx=gx_s, gy=gy_s)

        ra = b.make_buffer_rsrc("ra", a, scalar("size_a", "s_mul_i32", m, stride))
        rb = b.make_buffer_rsrc("rb", wt, scalar("size_b", "s_mul_i32", n, stride))
        out_elem_shift = 1 if (cfg.split_k == 1 and cfg.out_dtype == "bf16") else 2
        pitch = scalar("pitch", "s_lshl_b32", n, out_elem_shift)
        plane_bytes = scalar("plane_bytes", "s_mul_i32", m, pitch)
        if cfg.split_k > 1:
            assert b.wgid_z is not None
            total_c = scalar("total_c", "s_mul_i32", plane_bytes, cfg.split_k)
            rc = b.make_buffer_rsrc("rc", c, total_c)
            c_plane_off = scalar("c_plane_off", "s_mul_i32", b.wgid_z, plane_bytes)
            k_slice_bytes = scalar("k_slice_bytes", "s_mul_i32", k_tiles, cfg.tile_k * 2)
            k_base = scalar("k_base", "s_mul_i32", b.wgid_z, k_slice_bytes)
        else:
            rc = b.make_buffer_rsrc("rc", c, plane_bytes)
            c_plane_off = scalar("c_plane_off", "s_mov_b32", 0)
            k_base = scalar("k_base", "s_mov_b32", 0)
        rbias = b.make_buffer_rsrc("rbias", bias_p, scalar("bias_bytes", "s_lshl_b32", n, 2)) if has_bias else None

        # Wave grid coordinates.
        wave_v = vector("wave_v", "v_lshrrev_b32", 6, b.tid_x)
        wave_s = scalar("wave_s", "v_readfirstlane_b32", wave_v)
        # Map waves in row-major (waves_m x waves_n): wm = wave // waves_n, wn = wave % waves_n.
        wn_shift = cfg.waves_n.bit_length() - 1
        wm_s = scalar("wm_s", "s_lshr_b32", wave_s, wn_shift)
        wn_s = scalar("wn_s", "s_and_b32", wave_s, cfg.waves_n - 1)
        wm_v = vector("wm_v", "v_lshrrev_b32", wn_shift, wave_v)
        wn_v = vector("wn_v", "v_and_b32", cfg.waves_n - 1, wave_v)

        # Global -> register -> LDS geometry: 16B (8 BF16) per lane.
        row_bytes = cfg.tile_k * 2
        threads_per_row = cfg.threads_per_row
        col_shift = threads_per_row.bit_length() - 1
        rows_per_chunk = cfg.rows_per_chunk
        a_chunks = cfg.tile_m // rows_per_chunk
        b_chunks = cfg.tile_n // rows_per_chunk

        col16 = vector("col16", "v_and_b32", threads_per_row - 1, b.tid_x)
        row_ld = vector("row_ld", "v_lshrrev_b32", col_shift, b.tid_x)
        col_byte_g = vector("col_byte_g", "v_lshlrev_b32", 4, col16)
        row_byte_g = vector("row_byte_g", "v_mul_i32_i24", stride, row_ld)
        local_g = vector("local_g", "v_add_u32", row_byte_g, col_byte_g)

        a_tile_bytes = scalar("a_tile_bytes", "s_mul_i32", stride, cfg.tile_m)
        b_tile_bytes = scalar("b_tile_bytes", "s_mul_i32", stride, cfg.tile_n)
        a_base_g = scalar("a_base_g", "s_mul_i32", wg_y, a_tile_bytes)
        b_base_g = scalar("b_base_g", "s_mul_i32", wg_x, b_tile_bytes)
        a_origin_g = vector("a_origin_g", "v_add_u32", a_base_g, local_g)
        b_origin_g = vector("b_origin_g", "v_add_u32", b_base_g, local_g)
        chunk_stride_g = scalar("chunk_stride_g", "s_mul_i32", stride, rows_per_chunk)
        chunk_bytes_lds = rows_per_chunk * row_bytes

        # Precompute swizzled LDS write and read addresses directly from tid_x (`v0`).
        j = vector("j", "v_and_b32", 15, b.tid_x)
        group = vector("group", "v_lshrrev_b32", 4, b.tid_x)
        g = vector("g", "v_and_b32", 3, group)

        if cfg.use_wide_mfma:
            # gfx950 tile_k=64: 16B swizzle XOR col16 with (row >> 1) & 7.
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, row_half_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", 7, row_ld)
            col_lds_w = vector("col_lds_w", "v_lshlrev_b32", 4, col_swz_w)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w)
            lds_waddr1 = None

            # Read address for sub=0 (16B chunks, 2 sub-steps per K=64).
            j_half = vector("j_half", "v_lshrrev_b32", 1, j)
            j_swz = vector("j_swz", "v_and_b32", 7, j_half)
            chunk_r = vector("chunk_r", "v_xor_b32", g, j_swz)
            row_lds_r = vector("row_lds_r", "v_lshlrev_b32", 7, j)
            col_lds_r = vector("col_lds_r", "v_lshlrev_b32", 4, chunk_r)
            lds_frag = vector("lds_frag", "v_add_u32", row_lds_r, col_lds_r)
            sub_steps = 2
            sub_xor_step = 64  # sub=1 flips bit 2 of col16 -> byte bit 6
            read_width = 16
            mfma_op = "v_mfma_f32_16x16x32_bf16"
        elif cfg.tile_k == 64:
            # tile_k=64 (128 B/row): 8B XOR swizzle mapped to single 16B ds_write_b128 by
            # swapping the two 8B halves in registers on odd rows (zero mid-stage barrier).
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_ld)
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, row_half_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", 7, row_ld)
            col_lds_w = vector("col_lds_w", "v_lshlrev_b32", 4, col_swz_w)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w)
            lds_waddr1 = None

            chunk_r = vector("chunk_r", "v_xor_b32", j, g)
            row_lds_r = vector("row_lds_r", "v_lshlrev_b32", 7, j)
            col_lds_r = vector("col_lds_r", "v_lshlrev_b32", 3, chunk_r)
            lds_frag = vector("lds_frag", "v_add_u32", row_lds_r, col_lds_r)
            sub_steps = 4
            sub_xor_step = 32
            read_width = 8
            mfma_op = "v_mfma_f32_16x16x16_bf16"
        else:
            # tile_k=32 (64 B/row): 8B XOR swizzle mapped to single 16B ds_write_b128 by
            # swapping the two 8B halves in registers when (row >> 1) is odd.
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_half_ld)
            row_q_ld = vector("row_q_ld", "v_lshrrev_b32", 2, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 3, row_q_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", 6, row_ld)
            col_lds_w = vector("col_lds_w", "v_lshlrev_b32", 4, col_swz_w)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w)
            lds_waddr1 = None

            j_half = vector("j_half", "v_lshrrev_b32", 1, j)
            j_swz = vector("j_swz", "v_and_b32", 7, j_half)
            chunk_r = vector("chunk_r", "v_xor_b32", g, j_swz)
            row_lds_r = vector("row_lds_r", "v_lshlrev_b32", 6, j)
            col_lds_r = vector("col_lds_r", "v_lshlrev_b32", 3, chunk_r)
            lds_frag = vector("lds_frag", "v_add_u32", row_lds_r, col_lds_r)
            sub_steps = 2
            sub_xor_step = 32
            read_width = 8
            mfma_op = "v_mfma_f32_16x16x16_bf16"

        # Wave-specific read base offsets in LDS.
        wave_m_rows = cfg.m_sub * 16
        wave_n_rows = cfg.n_sub * 16
        a_wave_off_s = scalar("a_wave_off", "s_mul_i32", wm_s, wave_m_rows * row_bytes)
        b_wave_off_s = scalar("b_wave_off", "s_mul_i32", wn_s, wave_n_rows * row_bytes)
        a_sub_stride = 16 * row_bytes
        b_sub_stride = 16 * row_bytes

        # Initialize accumulators.
        acc = [[b.a(f"acc_{r}_{i}", dwords=4, align=4) for i in range(cfg.n_sub)] for r in range(cfg.m_sub)]
        for stripe in acc:
            for tile in stripe:
                for t in range(4):
                    b.emit(O.v_accvgpr_write_b32(tile.slice(t, 1), 0))

        # Global load helpers (reusable 4-dword buffers for low register pressure).
        def issue_global_loads(soff, tag):
            a_bufs = [b.v(f"la_{tag}_{i}", dwords=4, align=4) for i in range(a_chunks)]
            b_bufs = [b.v(f"lb_{tag}_{i}", dwords=4, align=4) for i in range(b_chunks)]
            addr = a_origin_g
            for i, buf in enumerate(a_bufs):
                if i:
                    addr = vector(f"ag_{tag}_{i}", "v_add_u32", chunk_stride_g, addr)
                b.emit(O.buffer_load(buf, addr, ra, dwords=4, soffset=soff))
            addr = b_origin_g
            for i, buf in enumerate(b_bufs):
                if i:
                    addr = vector(f"bg_{tag}_{i}", "v_add_u32", chunk_stride_g, addr)
                b.emit(O.buffer_load(buf, addr, rb, dwords=4, soffset=soff))
            return a_bufs, b_bufs

        def _swap_and_write_b128(buf, region, sub_off):
            if cfg.use_wide_mfma:
                _emit_ds_write_with_base(
                    b, lds_waddr0, buf, region, bytes_width=16, sub_off=sub_off,
                    byte_range=(sub_off, sub_off + chunk_bytes_lds),
                )
                return
            wbuf = b.v(f"sw_{region.name}_{sub_off}", dwords=4, align=4)
            b.emit(O.v_cndmask_b32(wbuf.slice(0, 1), buf.slice(0, 1), buf.slice(2, 1), "vcc"))
            b.emit(O.v_cndmask_b32(wbuf.slice(1, 1), buf.slice(1, 1), buf.slice(3, 1), "vcc"))
            b.emit(O.v_cndmask_b32(wbuf.slice(2, 1), buf.slice(2, 1), buf.slice(0, 1), "vcc"))
            b.emit(O.v_cndmask_b32(wbuf.slice(3, 1), buf.slice(3, 1), buf.slice(1, 1), "vcc"))
            _emit_ds_write_with_base(
                b, lds_waddr0, wbuf, region, bytes_width=16, sub_off=sub_off,
                byte_range=(sub_off, sub_off + chunk_bytes_lds),
            )

        def write_lds_stage(stage, a_bufs, b_bufs):
            la, lb = stages[stage]
            if not cfg.use_wide_mfma:
                b.emit("v_cmp_ne_u32", dsts=["vcc"], srcs=[0, swap_flag])
            for i, buf in enumerate(a_bufs):
                _swap_and_write_b128(buf, la, i * chunk_bytes_lds)
            for i, buf in enumerate(b_bufs):
                _swap_and_write_b128(buf, lb, i * chunk_bytes_lds)

        # Double-buffer LDS fragment reads across `sub_steps` so next sub-tile's ds_read
        # overlaps with current sub-tile's MFMA issue (when unified VGPR budget permits).
        frag_dwords = read_width // 4
        use_ds_db = sub_steps >= 2 and (cfg.agprs_per_wave + 2 * (cfg.m_sub + cfg.n_sub) * frag_dwords + 80 <= 256)

        def compute_stage(stage, tag):
            la, lb = stages[stage]
            if use_ds_db:
                def issue_sub(sub, bank_tag):
                    pos = vector(f"pos_{tag}_{sub}", "v_xor_b32", sub * sub_xor_step, lds_frag) if sub else lds_frag
                    a_pos = vector(f"apos_{tag}_{sub}", "v_add_u32", a_wave_off_s, pos)
                    b_pos = vector(f"bpos_{tag}_{sub}", "v_add_u32", b_wave_off_s, pos)
                    xs = [b.v(f"x_{bank_tag}_{r}", dwords=frag_dwords, align=frag_dwords) for r in range(cfg.m_sub)]
                    ys = [b.v(f"y_{bank_tag}_{i}", dwords=frag_dwords, align=frag_dwords) for i in range(cfg.n_sub)]
                    for r, x in enumerate(xs):
                        _emit_ds_read_with_base(b, x, a_pos, la, bytes_width=read_width, sub_off=r * a_sub_stride)
                    for i, y in enumerate(ys):
                        _emit_ds_read_with_base(b, y, b_pos, lb, bytes_width=read_width, sub_off=i * b_sub_stride)
                    return xs, ys

                banks = [issue_sub(0, f"{tag}_b0")]
                for sub in range(sub_steps):
                    if sub + 1 < sub_steps:
                        banks.append(issue_sub(sub + 1, f"{tag}_b{sub + 1}"))
                    xs, ys = banks[sub]
                    if cfg.pingpong:
                        b.emit(O.s_setprio(1))
                    for i, y in enumerate(ys):
                        if i == 0:
                            b.wait(*xs, y)
                        else:
                            b.wait(y)
                        for r, x in enumerate(xs):
                            tile = acc[r][i]
                            b.mfma(mfma_op, tile, x, y, tile)
                    if cfg.pingpong:
                        b.emit(O.s_setprio(0))
                return

            for sub in range(sub_steps):
                pos = vector(f"pos_{tag}_{sub}", "v_xor_b32", sub * sub_xor_step, lds_frag) if sub else lds_frag
                a_pos = vector(f"apos_{tag}_{sub}", "v_add_u32", a_wave_off_s, pos)
                b_pos = vector(f"bpos_{tag}_{sub}", "v_add_u32", b_wave_off_s, pos)
                xs = [b.v(f"x_{tag}_{sub}_{r}", dwords=frag_dwords, align=frag_dwords) for r in range(cfg.m_sub)]
                ys = [b.v(f"y_{tag}_{sub}_{i}", dwords=frag_dwords, align=frag_dwords) for i in range(cfg.n_sub)]
                for r, x in enumerate(xs):
                    _emit_ds_read_with_base(b, x, a_pos, la, bytes_width=read_width, sub_off=r * a_sub_stride)
                for i, y in enumerate(ys):
                    _emit_ds_read_with_base(b, y, b_pos, lb, bytes_width=read_width, sub_off=i * b_sub_stride)
                if cfg.pingpong:
                    b.emit(O.s_setprio(1))
                for i, y in enumerate(ys):
                    if i == 0:
                        b.wait(*xs, y)
                    else:
                        b.wait(y)
                    for r, x in enumerate(xs):
                        tile = acc[r][i]
                        b.mfma(mfma_op, tile, x, y, tile)
                if cfg.pingpong:
                    b.emit(O.s_setprio(0))

        k_off = scalar("k_off", "s_mov_b32", k_base)
        k_left = scalar("k_left", "s_sub_u32", k_tiles, 1)

        if cfg.double_buffer:
            # Prime stage 0.
            ab, bb = issue_global_loads(k_off, "p0")
            b.wait(*ab, *bb)
            write_lds_stage(0, ab, bb)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])

            if cfg.pingpong:
                # Stagger upper 4 waves (waves 4..7) one barrier phase behind waves 0..3 so
                # the two wave halves alternate MFMA (prio 1) against VMEM issue and disjoint
                # LDS writes across the 3-slot loop without adding internal loop branches.
                with b.lanes(wave_v >= 4, skip_if_empty=True):
                    b.barrier()

            # Check whether k_tiles == 1 (jump straight to drain).
            b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
            b.emit("s_cbranch_scc1", srcs=[".L_v5_drain0"])

            loop_lbl = b.label(".L_v5_loop")
            if cfg.pingpong:
                # Slot A: global prefetch (prio 0) -> barrier -> Slot B: MFMA stage 0 (prio 1)
                # -> barrier -> Slot C: wait VMEM + write stage 1 + lgkmcnt(0) -> barrier.
                ab_n, bb_n = issue_global_loads(k_off, "nx")
                b.barrier()
                compute_stage(0, "c0")
                b.barrier()
                b.wait(*ab_n, *bb_n)
                write_lds_stage(1, ab_n, bb_n)
                b.wait_queue("lgkmcnt", 0)
                b.barrier()
            else:
                # Stage 0 and 1 are disjoint; the prior post-write barrier already retired all
                # readers of stage 1 before entering this step.
                ab_n, bb_n = issue_global_loads(k_off, "nx")
                compute_stage(0, "c0")
                b.wait(*ab_n, *bb_n)
                write_lds_stage(1, ab_n, bb_n)
                b.wait_queue("lgkmcnt", 0)
                b.barrier()
            b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
            b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
            b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
            b.emit("s_cbranch_scc1", srcs=[".L_v5_drain1"])

            if cfg.pingpong:
                ab_p, bb_p = issue_global_loads(k_off, "pv")
                b.barrier()
                compute_stage(1, "c1")
                b.barrier()
                b.wait(*ab_p, *bb_p)
                write_lds_stage(0, ab_p, bb_p)
                b.wait_queue("lgkmcnt", 0)
                b.barrier()
            else:
                ab_p, bb_p = issue_global_loads(k_off, "pv")
                compute_stage(1, "c1")
                b.wait(*ab_p, *bb_p)
                write_lds_stage(0, ab_p, bb_p)
                b.wait_queue("lgkmcnt", 0)
                b.barrier()
            b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
            b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
            b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
            b.emit("s_cbranch_scc0", srcs=[loop_lbl])

            b.label(".L_v5_drain0")
            if cfg.pingpong:
                # Un-stagger waves 0..3 so waves 4..7 finish writing stage 0 before drain compute.
                with b.lanes(wave_v < 4, skip_if_empty=True):
                    b.barrier()
            compute_stage(0, "d0")
            b.emit("s_branch", srcs=[".L_v5_epi"])

            b.label(".L_v5_drain1")
            if cfg.pingpong:
                # Un-stagger waves 0..3 so waves 4..7 finish writing stage 1 before drain compute.
                with b.lanes(wave_v < 4, skip_if_empty=True):
                    b.barrier()
            compute_stage(1, "d1")
            b.label(".L_v5_epi")
        else:
            loop_lbl = b.label(".L_v5_sb")
            ab, bb = issue_global_loads(k_off, "sb")
            b.wait(*ab, *bb)
            write_lds_stage(0, ab, bb)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            compute_stage(0, "csb")
            b.barrier()
            b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
            b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
            b.emit("s_cbranch_scc0", srcs=[loop_lbl])

        # Epilogue: C[row, col] where row = wg_y*tile_m + wm*wave_m + r*16 + 4*g + t,
        # col = wg_x*tile_n + wn*wave_n + i*16 + j.
        wg_row0 = scalar("wg_row0", "s_mul_i32", wg_y, cfg.tile_m)
        wm_row0 = scalar("wm_row0", "s_mul_i32", wm_s, wave_m_rows)
        row_origin_s = scalar("row_origin_s", "s_add_u32", wg_row0, wm_row0)
        row_origin_bytes_s = scalar("row_origin_bytes_s", "s_mul_i32", row_origin_s, pitch)

        wg_col0 = scalar("wg_col0", "s_mul_i32", wg_x, cfg.tile_n)
        wn_col0 = scalar("wn_col0", "s_mul_i32", wn_s, wave_n_rows)
        col_origin_s = scalar("col_origin_s", "s_add_u32", wg_col0, wn_col0)

        # Load bias once per N subtile if fused epilogue is enabled.
        biases: list[Val | None] = [None] * cfg.n_sub
        if has_bias and rbias is not None:
            bias_base_byte = vector("bias_base_byte", "v_lshlrev_b32", 2, j)
            col_orig_b = scalar("col_orig_b", "s_lshl_b32", col_origin_s, 2)
            bias_col_v = vector("bias_col_v", "v_add_u32", col_orig_b, bias_base_byte)
            for i in range(cfg.n_sub):
                bv = b.V.f32()
                b.emit(O.buffer_load(bv, bias_col_v, rbias, offset=i * 64))
                biases[i] = bv
            b.wait(*[bv for bv in biases if bv is not None])

        c_base_s = scalar("c_base_s", "s_add_u32", c_plane_off, row_origin_bytes_s)
        col_origin_bytes_s = scalar("col_origin_bytes_s", "s_lshl_b32", col_origin_s, out_elem_shift)
        c_base_s = scalar("c_base_s2", "s_add_u32", c_base_s, col_origin_bytes_s)

        g4 = vector("g4", "v_lshlrev_b32", 2, g)
        row_off_v = vector("row_off_v", "v_mul_i32_i24", pitch, g4)
        col_off_v = vector("col_off_v", "v_lshlrev_b32", out_elem_shift, j)
        c_first = vector("c_first", "v_add_u32", row_off_v, col_off_v)
        c_first = vector("c_first2", "v_add_u32", c_base_s, c_first)
        stripe_pitch = scalar("stripe_pitch", "s_lshl_b32", pitch, 4)

        is_bf16 = cfg.split_k == 1 and cfg.out_dtype == "bf16"
        act_consts = _activation_consts(b, cfg.epilogue) if cfg.split_k == 1 else {}
        if is_bf16:
            # Partner lane `tid ^ 1` byte address for ds_bpermute_b32 packing.
            partner = vector("partner", "v_xor_b32", 1, b.tid_x)
            partner_addr = vector("partner_addr", "v_lshlrev_b32", 2, partner)
            even_lane = vector("even_lane", "v_and_b32", 1, b.tid_x)
            bf16_mask_abs = b.V.u32(0x7FFF_FFFF)
            bf16_exp_inf = b.V.u32(0x7F80_0000)

        for r, stripe in enumerate(acc):
            out = c_first if r == 0 else vector(f"c_row_{r}", "v_add_u32", stripe_pitch, out_r_base)  # noqa: F821
            out_r_base = out
            for t in range(4):
                if t:
                    out = vector(f"out_{r}_{t}", "v_add_u32", pitch, out)
                if is_bf16:
                    row_lo: list[Val] = []
                    row_hi: list[Val] = []
                    for i, tile in enumerate(stripe):
                        val = vector(f"cval_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                        if has_bias and biases[i] is not None:
                            tmp = b.V.f32()
                            b.emit(O.v_add_f32(tmp, val, biases[i]))
                            val = tmp
                        if cfg.split_k == 1 and cfg.epilogue != "none":
                            val = _emit_activation(b, val, cfg.epilogue, consts=act_consts)
                        lo_bf = _f32_to_bf16_rne(b, val, mask_abs=bf16_mask_abs, exp_inf=bf16_exp_inf)
                        hi_src = b.V.u32()
                        b.emit(O.ds_bpermute_b32(hi_src, partner_addr, lo_bf))
                        row_lo.append(lo_bf)
                        row_hi.append(hi_src)
                    b.wait_queue("lgkmcnt", 0)
                    packed_row: list[Val] = []
                    for lo_bf, hi_src in zip(row_lo, row_hi):
                        hi_shift = b.V.u32()
                        b.emit(O.v_lshlrev_b32(hi_shift, 16, hi_src))
                        packed = b.V.u32()
                        b.emit(O.v_or_b32(packed, lo_bf, hi_shift))
                        packed_row.append(packed)
                    # Mask EXEC once per row so odd lanes never issue stores (safe even when C >= 2 GiB).
                    with b.lanes(even_lane.eq(0), skip_if_empty=False):
                        for i, packed in enumerate(packed_row):
                            b.emit(O.buffer_store(packed, out, rc, offset=i * 32))
                else:
                    for i, tile in enumerate(stripe):
                        val = vector(f"cval_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                        if has_bias and biases[i] is not None:
                            tmp = b.V.f32()
                            b.emit(O.v_add_f32(tmp, val, biases[i]))
                            val = tmp
                        if cfg.split_k == 1 and cfg.epilogue != "none":
                            val = _emit_activation(b, val, cfg.epilogue, consts=act_consts)
                        b.emit(O.buffer_store(val, out, rc, offset=i * 64))

        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(
        cfg.name,
        args,
        body,
        wgsize=cfg.wgsize,
        target=cfg.target,
        workgroup_ids=(True, True, cfg.split_k > 1),
        meta={
            "tile": (cfg.tile_m, cfg.tile_n, cfg.tile_k),
            "waves": (cfg.waves_m, cfg.waves_n),
            "split_k": cfg.split_k,
            "double_buffer": cfg.double_buffer,
            "pingpong": cfg.pingpong,
            "epilogue": cfg.epilogue,
            "out_dtype": cfg.out_dtype,
            "lds_bytes": cfg.lds_bytes,
            "wide_mfma": cfg.use_wide_mfma,
        },
    )


def build_gemm_v5_splitk_reduce(
    *,
    epilogue: str = "none",
    out_dtype: str = "fp32",
    target: str = "gfx942",
    wgsize: int = 256,
) -> KernelDef:
    """Reduce `split_k` FP32 partial planes with optional fused bias/activation and BF16 output."""
    if epilogue not in _VALID_EPILOGUES:
        raise ValueError(f"epilogue must be in {_VALID_EPILOGUES}, got {epilogue!r}")
    if out_dtype not in _VALID_OUT_DTYPES:
        raise ValueError(f"out_dtype must be in {_VALID_OUT_DTYPES}, got {out_dtype!r}")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    has_bias = epilogue != "none"
    if has_bias:
        args = Args(partials="ptr", bias="ptr", out="ptr", m="u32", n="u32", split_k="u32")
    else:
        args = Args(partials="ptr", out="ptr", m="u32", n="u32", split_k="u32")

    def body(b: Builder) -> None:
        if has_bias:
            partials_p, bias_p, out_p, m, n, split_k = b.load_args()
            b.wait(partials_p, bias_p, out_p, m, n, split_k)
        else:
            bias_p = None
            partials_p, out_p, m, n, split_k = b.load_args()
            b.wait(partials_p, out_p, m, n, split_k)

        assert b.wgid_x is not None
        mn = m * n
        plane_bytes = mn << 2
        total_p_bytes = plane_bytes * split_k
        rp = b.make_buffer_rsrc("rp", partials_p, total_p_bytes)
        out_shift = 1 if out_dtype == "bf16" else 2
        ro = b.make_buffer_rsrc("ro", out_p, mn << out_shift)
        rbias = b.make_buffer_rsrc("rbias", bias_p, n << 2) if has_bias else None

        idx = (b.wgid_x * wgsize) + b.tid_x
        with b.lanes(idx < mn, skip_if_empty=True):
            base_off = idx << 2
            acc = b.V.f32(0.0)
            s_off = b.s("s_off")
            b.emit(O.s_mov_b32(s_off, 0))
            left = b.s("sk_left")
            # s_cbranch_scc0 repeats until subtraction borrows, including the zero iteration.
            b.emit(O.s_sub_u32(left, split_k, 1))
            lbl = b.label(".L_v5_sk_red")
            v = b.V.f32()
            b.emit(O.buffer_load(v, base_off, rp, soffset=s_off))
            b.wait(v)
            b.emit(O.v_add_f32(acc, acc, v))
            b.emit(O.s_add_u32(s_off, s_off, plane_bytes))
            b.emit(O.s_sub_u32(left, left, 1))
            b.emit("s_cbranch_scc0", srcs=[lbl])

            if has_bias and rbias is not None:
                # Exact col = idx % n for all u32 idx < 2^30 and n >= 1:
                # fast bitmask for power-of-two n, else exact scalar (wgid_x * wgsize) % n
                # combined with exact tid_x % n (tid_x < wgsize <= 1024).
                col_mask = n - 1
                is_pow2_s = b.s("is_pow2")
                b.emit(O.s_and_b32(is_pow2_s, n, col_mask))
                col = b.V.u32()
                b.emit(O.v_and_b32(col, col_mask, idx))
                b.emit("s_cmp_eq_u32", srcs=[is_pow2_s, 0])
                b.emit("s_cbranch_scc1", srcs=[".L_bias_load"])

                base_idx = b.s("base_idx")
                b.emit(O.s_mul_i32(base_idx, b.wgid_x, wgsize))
                base_rem = b.s("base_rem")
                b.emit(O.s_mov_b32(base_rem, 0))
                bit_i = b.s("div_bit")
                b.emit(O.s_mov_b32(bit_i, 31))
                div_lbl = b.label(".L_base_mod")
                bit_val = b.s("div_bv")
                b.emit(O.s_lshr_b32(bit_val, base_idx, bit_i))
                b.emit(O.s_and_b32(bit_val, bit_val, 1))
                b.emit(O.s_lshl_b32(base_rem, base_rem, 1))
                b.emit(O.s_or_b32(base_rem, base_rem, bit_val))
                sub_rem = b.s("sub_rem")
                b.emit(O.s_sub_u32(sub_rem, base_rem, n))
                # s_sub_u32 sets SCC=1 on borrow (base_rem < n), SCC=0 otherwise.
                b.emit("s_cselect_b32", dsts=[base_rem], srcs=[base_rem, sub_rem])
                b.emit(O.s_sub_u32(bit_i, bit_i, 1))
                b.emit("s_cbranch_scc0", srcs=[div_lbl])

                tid_rem = b.V.u32()
                b.emit(O.v_mov_b32(tid_rem, b.tid_x))
                b.emit("s_cmp_ge_u32", srcs=[n, wgsize])
                b.emit("s_cbranch_scc1", srcs=[".L_tid_mod_done"])
                # Both tid_x < wgsize <= 1024 and n < 1024 are exact in FP32; +/-1 fixup is exact.
                n_f = b.V.f32()
                tid_f = b.V.f32()
                b.emit(O.v_cvt_f32_u32(n_f, n))
                b.emit(O.v_cvt_f32_u32(tid_f, b.tid_x))
                inv_n = b.V.f32()
                b.emit(O.v_rcp_f32(inv_n, n_f))
                qf = b.V.f32()
                b.emit(O.v_mul_f32(qf, tid_f, inv_n))
                q = b.V.u32()
                b.emit("v_cvt_u32_f32", dsts=[q], srcs=[qf])
                prod = b.V.u32()
                b.emit(O.v_mul_lo_u32(prod, q, n))
                b.emit("v_cmp_gt_u32", dsts=["vcc"], srcs=[prod, b.tid_x])
                q_dec = b.V.u32()
                b.emit(O.v_sub_u32(q_dec, q, 1))
                b.emit(O.v_cndmask_b32(q, q, q_dec, "vcc"))
                b.emit(O.v_mul_lo_u32(prod, q, n))
                b.emit(O.v_sub_u32(tid_rem, b.tid_x, prod))
                b.emit("v_cmp_ge_u32", dsts=["vcc"], srcs=[tid_rem, n])
                tr_sub = b.V.u32()
                b.emit(O.v_sub_u32(tr_sub, tid_rem, n))
                b.emit(O.v_cndmask_b32(tid_rem, tid_rem, tr_sub, "vcc"))

                b.label(".L_tid_mod_done")
                b.emit(O.v_add_u32(col, base_rem, tid_rem))
                b.emit("v_cmp_ge_u32", dsts=["vcc"], srcs=[col, n])
                col_sub = b.V.u32()
                b.emit(O.v_sub_u32(col_sub, col, n))
                b.emit(O.v_cndmask_b32(col, col, col_sub, "vcc"))

                b.label(".L_bias_load")
                bv = b.V.f32()
                b.emit(O.buffer_load(bv, col << 2, rbias))
                b.wait(bv)
                b.emit(O.v_add_f32(acc, acc, bv))

            acc = _emit_activation(b, acc, epilogue)
            if out_dtype == "bf16":
                lo_bf = _f32_to_bf16_rne(b, acc)
                partner = b.V.u32()
                b.emit(O.v_xor_b32(partner, 1, b.tid_x))
                partner_addr = b.V.u32()
                b.emit(O.v_lshlrev_b32(partner_addr, 2, partner))
                hi_bf = b.V.u32()
                b.emit(O.ds_bpermute_b32(hi_bf, partner_addr, lo_bf))
                b.wait_queue("lgkmcnt", 0)
                hi_sh = b.V.u32()
                b.emit(O.v_lshlrev_b32(hi_sh, 16, hi_bf))
                packed = b.V.u32()
                b.emit(O.v_or_b32(packed, lo_bf, hi_sh))
                even = b.V.u32()
                b.emit(O.v_and_b32(even, 1, b.tid_x))
                with b.lanes(even.eq(0), skip_if_empty=False):
                    b.emit(O.buffer_store(packed, idx << 1, ro))
            else:
                b.emit(O.buffer_store(acc, base_off, ro))
            b.wait_queue("vmcnt", 0)
        b.endpgm()

    parts = ["gemm_v5_splitk_reduce"]
    if epilogue != "none":
        parts.append(epilogue)
    if out_dtype != "fp32":
        parts.append(out_dtype)
    return KernelDef("_".join(parts), args, body, wgsize=wgsize, target=target)


def gemm_v5_streamk_plan(
    m: int,
    n: int,
    k: int,
    cfg: GemmV5Config,
    num_ctas: int,
) -> dict[str, object]:
    """Build a deterministic, atomic-free Stream-K work schedule across `num_ctas` CTAs.

    Returns numpy `uint32` tables (`cta_offsets`, `work_desc`, `fixup_desc`) plus counts
    (`num_partials`, `num_split_tiles`, `num_ctas`). Partial slices for every split tile
    are ordered by ascending `k_start` so fixup reduction is batch-invariant.
    """
    import numpy as np

    if min(m, n, k, num_ctas) <= 0:
        raise ValueError("m, n, k, and num_ctas must be positive")
    if m % cfg.tile_m or n % cfg.tile_n or k % cfg.tile_k:
        raise ValueError("m, n, k must be multiples of (tile_m, tile_n, tile_k)")
    if max(m * k * 2, n * k * 2, m * n * 4) >= (1 << 32):
        raise ValueError("tensor size exceeds 32-bit buffer descriptor limit")
    if max(k * 2, n * 4) >= (1 << 23):
        raise ValueError("stride exceeds signed 24-bit multiply range")
    tiles_m = m // cfg.tile_m
    tiles_n = n // cfg.tile_n
    k_tiles = k // cfg.tile_k
    total_tiles = tiles_m * tiles_n
    if total_tiles > 0xFFFF_FFFF or tiles_m > 0xFFFF or tiles_n > 0xFFFF:
        raise ValueError("tile grid exceeds 16-bit packed descriptor limits")
    total_iters = total_tiles * k_tiles

    base = total_iters // num_ctas
    rem = total_iters % num_ctas

    cta_offsets: list[int] = []
    raw_segs: list[tuple[int, int, int, int]] = []  # (tile_packed, k_start, k_len, seg_idx)
    by_tile: dict[int, list[int]] = {}
    cursor = 0
    for cid in range(num_ctas):
        span = base + (1 if cid < rem else 0)
        c_start = cursor
        c_end = cursor + span
        cursor = c_end
        seg_start = len(raw_segs)
        pos = c_start
        while pos < c_end:
            tile_idx = pos // k_tiles
            k_start = pos % k_tiles
            tile_end = (tile_idx + 1) * k_tiles
            k_end = min(c_end, tile_end) - (tile_idx * k_tiles)
            k_len = k_end - k_start
            ty = tile_idx // tiles_n
            tx = tile_idx % tiles_n
            packed = (ty << 16) | tx
            seg_idx = len(raw_segs)
            raw_segs.append((packed, k_start, k_len, seg_idx))
            by_tile.setdefault(packed, []).append(seg_idx)
            pos += k_len
        cta_offsets.extend([seg_start, len(raw_segs) - seg_start])

    work_desc: list[int] = [0] * (len(raw_segs) * 4)
    fixup_desc: list[int] = []
    next_slot = 0
    for packed in sorted(by_tile.keys()):
        segs = sorted(by_tile[packed], key=lambda si: raw_segs[si][1])
        if len(segs) == 1 and raw_segs[segs[0]][1] == 0 and raw_segs[segs[0]][2] == k_tiles:
            si = segs[0]
            _, ks, kl, _ = raw_segs[si]
            work_desc[si * 4 : si * 4 + 4] = [packed, ks, kl, 0xFFFF_FFFF]
        else:
            first_slot = next_slot
            for si in segs:
                _, ks, kl, _ = raw_segs[si]
                work_desc[si * 4 : si * 4 + 4] = [packed, ks, kl, next_slot]
                next_slot += 1
            fixup_desc.extend([packed, first_slot, len(segs), 0])

    num_partials = next_slot
    num_split_tiles = len(fixup_desc) // 4
    if num_partials * cfg.tile_m * cfg.tile_n * 4 >= (1 << 32):
        raise ValueError("Stream-K partial buffer exceeds 32-bit descriptor limit")
    return {
        "cta_offsets": np.asarray(cta_offsets, dtype=np.uint32),
        "work_desc": np.asarray(work_desc if work_desc else [0, 0, 0, 0], dtype=np.uint32),
        "fixup_desc": np.asarray(fixup_desc if fixup_desc else [0, 0, 0, 0], dtype=np.uint32),
        "num_segs": len(raw_segs),
        "num_partials": num_partials,
        "num_split_tiles": num_split_tiles,
        "num_ctas": num_ctas,
    }


def build_gemm_v5_streamk(cfg: GemmV5Config) -> KernelDef:
    """Build a persistent table-driven Stream-K BF16 GEMM v5 kernel (atomic-free, deterministic).

    Launch with `grid = (num_ctas, 1, 1)` using tables produced by [`gemm_v5_streamk_plan`].
    Full tiles write directly to `c` (FP32); split tiles write FP32 partial slices to
    `partials` for [`build_gemm_v5_streamk_fixup`].
    """
    args = Args(
        a="ptr",
        b="ptr",
        c="ptr",
        partials="ptr",
        cta_offsets="ptr",
        work_desc="ptr",
        m="u32",
        n="u32",
        num_ctas="u32",
        stride_bytes="u32",
        num_partials="u32",
        num_segs="u32",
    )

    def body(b: Builder) -> None:
        def scalar(name, op, *src):
            dst = b.s(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        def vector(name, op, *src):
            dst = b.v(name)
            b.emit(op, dsts=[dst], srcs=list(src))
            return dst

        la = b.alloc_lds("sk_a", cfg.stage_a_bytes)
        lb = b.alloc_lds("sk_b", cfg.stage_b_bytes)

        (a, wt, c, partials_p, cta_off_p, work_p, m, n, num_ctas, stride, num_partials, num_segs) = (
            b.load_arg(name)
            for name in (
                "a", "b", "c", "partials", "cta_offsets", "work_desc",
                "m", "n", "num_ctas", "stride_bytes", "num_partials", "num_segs",
            )
        )
        b.wait(a, wt, c, partials_p, cta_off_p, work_p, m, n, num_ctas, stride, num_partials, num_segs)

        assert b.wgid_x is not None
        cid = b.wgid_x
        rco = b.make_buffer_rsrc("rco", cta_off_p, scalar("rco_b", "s_lshl_b32", num_ctas, 3))
        rwd = b.make_buffer_rsrc("rwd", work_p, scalar("rwd_b", "s_lshl_b32", num_segs, 4))
        ra = b.make_buffer_rsrc("ra", a, scalar("size_a", "s_mul_i32", m, stride))
        rb = b.make_buffer_rsrc("rb", wt, scalar("size_b", "s_mul_i32", n, stride))
        pitch = scalar("pitch", "s_lshl_b32", n, 2)
        rc = b.make_buffer_rsrc("rc", c, scalar("size_c", "s_mul_i32", m, pitch))
        tile_elems = cfg.tile_m * cfg.tile_n
        tile_bytes = tile_elems * 4
        safe_partials = scalar("safe_p", "s_max_u32", num_partials, 1)
        rp = b.make_buffer_rsrc("rp", partials_p, scalar("size_p", "s_mul_i32", safe_partials, tile_bytes))

        # Load (seg_start, seg_count) for this CTA from cta_offsets[cid*2 ..].
        seg_off = scalar("seg_off", "s_lshl_b32", cid, 3)
        seg_start = b.s("seg_start")
        seg_count = b.s("seg_count")
        seg_pair_off = scalar("seg_off_hi", "s_add_u32", seg_off, 4)
        b.emit("s_buffer_load_dword", dsts=[seg_start], srcs=[rco, seg_off])
        b.emit("s_buffer_load_dword", dsts=[seg_count], srcs=[rco, seg_pair_off])
        b.emit("s_waitcnt", mods=[{"WaitCnt": {"counter": "lgkmcnt", "value": 0}}])

        b.emit("s_cmp_eq_u32", srcs=[seg_count, 0])
        b.emit("s_cbranch_scc1", srcs=[".L_sk_exit"])

        wave_v = vector("wave_v", "v_lshrrev_b32", 6, b.tid_x)
        wave_s = scalar("wave_s", "v_readfirstlane_b32", wave_v)
        wn_shift = cfg.waves_n.bit_length() - 1
        wm_s = scalar("wm_s", "s_lshr_b32", wave_s, wn_shift)
        wn_s = scalar("wn_s", "s_and_b32", wave_s, cfg.waves_n - 1)

        row_bytes = cfg.tile_k * 2
        threads_per_row = cfg.threads_per_row
        col_shift = threads_per_row.bit_length() - 1
        rows_per_chunk = cfg.rows_per_chunk
        a_chunks = cfg.tile_m // rows_per_chunk
        b_chunks = cfg.tile_n // rows_per_chunk

        col16 = vector("col16", "v_and_b32", threads_per_row - 1, b.tid_x)
        row_ld = vector("row_ld", "v_lshrrev_b32", col_shift, b.tid_x)
        col_byte_g = vector("col_byte_g", "v_lshlrev_b32", 4, col16)
        row_byte_g = vector("row_byte_g", "v_mul_i32_i24", stride, row_ld)
        local_g = vector("local_g", "v_add_u32", row_byte_g, col_byte_g)
        chunk_stride_g = scalar("chunk_stride_g", "s_mul_i32", stride, rows_per_chunk)
        chunk_bytes_lds = rows_per_chunk * row_bytes

        j = vector("j", "v_and_b32", 15, b.tid_x)
        group = vector("group", "v_lshrrev_b32", 4, b.tid_x)
        g = vector("g", "v_and_b32", 3, group)

        if cfg.use_wide_mfma:
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, row_half_ld)
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            lds_waddr = vector("lds_waddr", "v_add_u32", vector("rw", "v_lshlrev_b32", 7, row_ld), vector("cw", "v_lshlrev_b32", 4, col_swz_w))
            swap_flag = None
            j_swz = vector("j_swz", "v_and_b32", 7, vector("jh", "v_lshrrev_b32", 1, j))
            lds_frag = vector("lds_frag", "v_add_u32", vector("rr", "v_lshlrev_b32", 7, j), vector("cr", "v_lshlrev_b32", 4, vector("xr", "v_xor_b32", g, j_swz)))
            sub_steps, sub_xor_step, read_width, mfma_op = 2, 64, 16, "v_mfma_f32_16x16x32_bf16"
        elif cfg.tile_k == 64:
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, vector("rh", "v_lshrrev_b32", 1, row_ld))
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            lds_waddr = vector("lds_waddr", "v_add_u32", vector("rw", "v_lshlrev_b32", 7, row_ld), vector("cw", "v_lshlrev_b32", 4, col_swz_w))
            lds_frag = vector("lds_frag", "v_add_u32", vector("rr", "v_lshlrev_b32", 7, j), vector("cr", "v_lshlrev_b32", 3, vector("xr", "v_xor_b32", j, g)))
            sub_steps, sub_xor_step, read_width, mfma_op = 4, 32, 8, "v_mfma_f32_16x16x16_bf16"
        else:
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            swap_flag = vector("swap_flag", "v_and_b32", 1, row_half_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 3, vector("rq", "v_lshrrev_b32", 2, row_ld))
            col_swz_w = vector("col_swz_w", "v_xor_b32", col16, row_swz_ld)
            lds_waddr = vector("lds_waddr", "v_add_u32", vector("rw", "v_lshlrev_b32", 6, row_ld), vector("cw", "v_lshlrev_b32", 4, col_swz_w))
            j_swz = vector("j_swz", "v_and_b32", 7, vector("jh", "v_lshrrev_b32", 1, j))
            lds_frag = vector("lds_frag", "v_add_u32", vector("rr", "v_lshlrev_b32", 6, j), vector("cr", "v_lshlrev_b32", 3, vector("xr", "v_xor_b32", g, j_swz)))
            sub_steps, sub_xor_step, read_width, mfma_op = 2, 32, 8, "v_mfma_f32_16x16x16_bf16"

        wave_m_rows = cfg.m_sub * 16
        wave_n_rows = cfg.n_sub * 16
        a_wave_off_s = scalar("a_wave_off", "s_mul_i32", wm_s, wave_m_rows * row_bytes)
        b_wave_off_s = scalar("b_wave_off", "s_mul_i32", wn_s, wave_n_rows * row_bytes)
        a_tile_bytes = scalar("a_tile_bytes", "s_mul_i32", stride, cfg.tile_m)
        b_tile_bytes = scalar("b_tile_bytes", "s_mul_i32", stride, cfg.tile_n)
        g4 = vector("g4", "v_lshlrev_b32", 2, g)
        row_off_c = vector("row_off_c", "v_mul_i32_i24", pitch, g4)
        col_off_c = vector("col_off_c", "v_lshlrev_b32", 2, j)
        c_local = vector("c_local", "v_add_u32", row_off_c, col_off_c)
        p_pitch = cfg.tile_n * 4
        p_row_off = vector("p_row_off", "v_mul_i32_i24", p_pitch, g4)
        p_local = vector("p_local", "v_add_u32", p_row_off, col_off_c)
        wm_row0 = scalar("wm_row0", "s_mul_i32", wm_s, wave_m_rows)
        wn_col0 = scalar("wn_col0", "s_mul_i32", wn_s, wave_n_rows)
        p_wave_off = scalar("p_wave_off", "s_add_u32", scalar("pwo0", "s_mul_i32", wm_row0, p_pitch), scalar("pwo1", "s_lshl_b32", wn_col0, 2))
        stripe_pitch = scalar("stripe_pitch", "s_lshl_b32", pitch, 4)

        seg_idx = scalar("seg_idx", "s_mov_b32", seg_start)
        seg_loop = b.label(".L_sk_seg")
        wd_off = scalar("wd_off", "s_lshl_b32", seg_idx, 4)
        packed = b.s("packed")
        k_start = b.s("k_start")
        k_len = b.s("k_len")
        dst_slot = b.s("dst_slot")
        b.emit("s_buffer_load_dword", dsts=[packed], srcs=[rwd, wd_off])
        b.emit("s_buffer_load_dword", dsts=[k_start], srcs=[rwd, scalar("wd4", "s_add_u32", wd_off, 4)])
        b.emit("s_buffer_load_dword", dsts=[k_len], srcs=[rwd, scalar("wd8", "s_add_u32", wd_off, 8)])
        b.emit("s_buffer_load_dword", dsts=[dst_slot], srcs=[rwd, scalar("wd12", "s_add_u32", wd_off, 12)])
        b.emit("s_waitcnt", mods=[{"WaitCnt": {"counter": "lgkmcnt", "value": 0}}])

        ty = scalar("ty", "s_lshr_b32", packed, 16)
        tx = scalar("tx", "s_and_b32", packed, 0xFFFF)
        a_origin_g = vector("a_origin_g", "v_add_u32", scalar("ag0", "s_mul_i32", ty, a_tile_bytes), local_g)
        b_origin_g = vector("b_origin_g", "v_add_u32", scalar("bg0", "s_mul_i32", tx, b_tile_bytes), local_g)

        acc = [[b.a(f"acc_{r}_{i}", dwords=4, align=4) for i in range(cfg.n_sub)] for r in range(cfg.m_sub)]
        for stripe in acc:
            for tile in stripe:
                for t in range(4):
                    b.emit(O.v_accvgpr_write_b32(tile.slice(t, 1), 0))

        k_off = scalar("k_off", "s_mul_i32", k_start, row_bytes)
        k_left = scalar("k_left", "s_mov_b32", k_len)
        k_loop = b.label(".L_sk_k")
        a_bufs = [b.v(f"la_{i}", dwords=4, align=4) for i in range(a_chunks)]
        b_bufs = [b.v(f"lb_{i}", dwords=4, align=4) for i in range(b_chunks)]
        addr = a_origin_g
        for i, buf in enumerate(a_bufs):
            if i:
                addr = vector(f"ag_{i}", "v_add_u32", chunk_stride_g, addr)
            b.emit(O.buffer_load(buf, addr, ra, dwords=4, soffset=k_off))
        addr = b_origin_g
        for i, buf in enumerate(b_bufs):
            if i:
                addr = vector(f"bg_{i}", "v_add_u32", chunk_stride_g, addr)
            b.emit(O.buffer_load(buf, addr, rb, dwords=4, soffset=k_off))
        b.wait(*a_bufs, *b_bufs)

        if swap_flag is not None:
            b.emit("v_cmp_ne_u32", dsts=["vcc"], srcs=[0, swap_flag])
        for i, buf in enumerate(a_bufs):
            sub_off = i * chunk_bytes_lds
            if swap_flag is not None:
                wb = b.v(f"swa_{i}", dwords=4, align=4)
                b.emit(O.v_cndmask_b32(wb.slice(0, 1), buf.slice(0, 1), buf.slice(2, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(1, 1), buf.slice(1, 1), buf.slice(3, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(2, 1), buf.slice(2, 1), buf.slice(0, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(3, 1), buf.slice(3, 1), buf.slice(1, 1), "vcc"))
                _emit_ds_write_with_base(b, lds_waddr, wb, la, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
            else:
                _emit_ds_write_with_base(b, lds_waddr, buf, la, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
        for i, buf in enumerate(b_bufs):
            sub_off = i * chunk_bytes_lds
            if swap_flag is not None:
                wb = b.v(f"swb_{i}", dwords=4, align=4)
                b.emit(O.v_cndmask_b32(wb.slice(0, 1), buf.slice(0, 1), buf.slice(2, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(1, 1), buf.slice(1, 1), buf.slice(3, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(2, 1), buf.slice(2, 1), buf.slice(0, 1), "vcc"))
                b.emit(O.v_cndmask_b32(wb.slice(3, 1), buf.slice(3, 1), buf.slice(1, 1), "vcc"))
                _emit_ds_write_with_base(b, lds_waddr, wb, lb, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
            else:
                _emit_ds_write_with_base(b, lds_waddr, buf, lb, bytes_width=16, sub_off=sub_off, byte_range=(sub_off, sub_off + chunk_bytes_lds))
        b.wait_queue("lgkmcnt", 0)
        b.barrier()

        frag_dwords = read_width // 4
        for sub in range(sub_steps):
            pos = vector(f"pos_{sub}", "v_xor_b32", sub * sub_xor_step, lds_frag) if sub else lds_frag
            a_pos = vector(f"apos_{sub}", "v_add_u32", a_wave_off_s, pos)
            b_pos = vector(f"bpos_{sub}", "v_add_u32", b_wave_off_s, pos)
            xs = [b.v(f"x_{sub}_{r}", dwords=frag_dwords, align=frag_dwords) for r in range(cfg.m_sub)]
            ys = [b.v(f"y_{sub}_{i}", dwords=frag_dwords, align=frag_dwords) for i in range(cfg.n_sub)]
            for r, x in enumerate(xs):
                _emit_ds_read_with_base(b, x, a_pos, la, bytes_width=read_width, sub_off=r * 16 * row_bytes)
            for i, y in enumerate(ys):
                _emit_ds_read_with_base(b, y, b_pos, lb, bytes_width=read_width, sub_off=i * 16 * row_bytes)
            for i, y in enumerate(ys):
                if i == 0:
                    b.wait(*xs, y)
                else:
                    b.wait(y)
                for r, x in enumerate(xs):
                    b.mfma(mfma_op, acc[r][i], x, y, acc[r][i])
        b.barrier()
        b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
        b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
        b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
        b.emit("s_cbranch_scc0", srcs=[k_loop])

        # Store full tile directly to C if dst_slot == 0xFFFFFFFF, else to partials[dst_slot].
        b.emit("s_cmp_eq_u32", srcs=[dst_slot, 0xFFFF_FFFF])
        b.emit("s_cbranch_scc0", srcs=[".L_sk_store_partial"])

        row0 = scalar("c_row0", "s_add_u32", scalar("cr0a", "s_mul_i32", ty, cfg.tile_m), wm_row0)
        col0 = scalar("c_col0", "s_add_u32", scalar("cc0a", "s_mul_i32", tx, cfg.tile_n), wn_col0)
        c_base_s = scalar("c_base_s", "s_add_u32", scalar("cb0", "s_mul_i32", row0, pitch), scalar("cb1", "s_lshl_b32", col0, 2))
        c_first = vector("c_first", "v_add_u32", c_base_s, c_local)
        for r, stripe in enumerate(acc):
            out = c_first if r == 0 else vector(f"cr_{r}", "v_add_u32", stripe_pitch, out_r_base)  # noqa: F821
            out_r_base = out
            for t in range(4):
                if t:
                    out = vector(f"co_{r}_{t}", "v_add_u32", pitch, out)
                for i, tile in enumerate(stripe):
                    val = vector(f"cv_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                    b.emit(O.buffer_store(val, out, rc, offset=i * 64))
        b.wait_queue("vmcnt", 0)
        b.emit("s_branch", srcs=[".L_sk_next_seg"])

        b.label(".L_sk_store_partial")
        p_base_s = scalar("p_base_s", "s_add_u32", scalar("pb0", "s_mul_i32", dst_slot, tile_bytes), p_wave_off)
        p_first = vector("p_first", "v_add_u32", p_base_s, p_local)
        for r, stripe in enumerate(acc):
            pout = p_first if r == 0 else vector(f"pr_{r}", "v_add_u32", 16 * p_pitch, pout_r_base)  # noqa: F821
            pout_r_base = pout
            for t in range(4):
                if t:
                    pout = vector(f"po_{r}_{t}", "v_add_u32", p_pitch, pout)
                for i, tile in enumerate(stripe):
                    val = vector(f"pv_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                    b.emit(O.buffer_store(val, pout, rp, offset=i * 64))
        b.wait_queue("vmcnt", 0)

        b.label(".L_sk_next_seg")
        b.emit("s_add_u32", dsts=[seg_idx], srcs=[seg_idx, 1])
        b.emit("s_sub_u32", dsts=[seg_count], srcs=[seg_count, 1])
        b.emit("s_cmp_eq_u32", srcs=[seg_count, 0])
        b.emit("s_cbranch_scc0", srcs=[seg_loop])

        b.label(".L_sk_exit")
        b.endpgm()

    return KernelDef(
        f"gemm_v5_streamk_{cfg.tile_m}x{cfg.tile_n}x{cfg.tile_k}_w{cfg.waves_m}x{cfg.waves_n}",
        args,
        body,
        wgsize=cfg.wgsize,
        target=cfg.target,
        workgroup_ids=(True, False, False),
        meta={"tile": (cfg.tile_m, cfg.tile_n, cfg.tile_k), "stream_k": True},
    )


def build_gemm_v5_streamk_fixup(
    tile_m: int,
    tile_n: int,
    *,
    epilogue: str = "none",
    out_dtype: str = "fp32",
    target: str = "gfx942",
    wgsize: int = 256,
) -> KernelDef:
    """Deterministically reduce Stream-K partial tiles in ascending `k_start` order into `out`."""
    if epilogue not in _VALID_EPILOGUES:
        raise ValueError(f"epilogue must be in {_VALID_EPILOGUES}, got {epilogue!r}")
    if out_dtype not in _VALID_OUT_DTYPES:
        raise ValueError(f"out_dtype must be in {_VALID_OUT_DTYPES}, got {out_dtype!r}")
    if tile_m <= 0 or tile_n <= 0 or (tile_n & (tile_n - 1)) != 0:
        raise ValueError("tile_m must be positive and tile_n must be a positive power of 2")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    has_bias = epilogue != "none"
    if has_bias:
        args = Args(
            partials="ptr", bias="ptr", out="ptr", fixup_desc="ptr",
            m="u32", n="u32", num_partials="u32", num_split_tiles="u32",
        )
    else:
        args = Args(
            partials="ptr", out="ptr", fixup_desc="ptr",
            m="u32", n="u32", num_partials="u32", num_split_tiles="u32",
        )

    def body(b: Builder) -> None:
        if has_bias:
            partials_p, bias_p, out_p, fdesc_p, m, n, num_partials, num_split = b.load_args()
            b.wait(partials_p, bias_p, out_p, fdesc_p, m, n, num_partials, num_split)
        else:
            bias_p = None
            partials_p, out_p, fdesc_p, m, n, num_partials, num_split = b.load_args()
            b.wait(partials_p, out_p, fdesc_p, m, n, num_partials, num_split)

        assert b.wgid_x is not None
        tile_elems = tile_m * tile_n
        tile_bytes = tile_elems * 4
        safe_p = b.s("safe_p")
        b.emit("s_max_u32", dsts=[safe_p], srcs=[num_partials, 1])
        rp = b.make_buffer_rsrc("rp", partials_p, safe_p * tile_bytes)
        out_shift = 1 if out_dtype == "bf16" else 2
        ro = b.make_buffer_rsrc("ro", out_p, (m * n) << out_shift)
        rfd = b.make_buffer_rsrc("rfd", fdesc_p, num_split << 4)
        rbias = b.make_buffer_rsrc("rbias", bias_p, n << 2) if has_bias else None

        foff = b.wgid_x << 4
        packed = b.s("packed")
        first_slot = b.s("first_slot")
        slot_count = b.s("slot_count")
        b.emit("s_buffer_load_dword", dsts=[packed], srcs=[rfd, foff])
        b.emit("s_buffer_load_dword", dsts=[first_slot], srcs=[rfd, foff + 4])
        b.emit("s_buffer_load_dword", dsts=[slot_count], srcs=[rfd, foff + 8])
        b.emit("s_waitcnt", mods=[{"WaitCnt": {"counter": "lgkmcnt", "value": 0}}])
        b.emit("s_cmp_eq_u32", srcs=[slot_count, 0])
        b.emit("s_cbranch_scc1", srcs=[".L_fx_done"])

        ty = b.s("ty")
        tx = b.s("tx")
        b.emit(O.s_lshr_b32(ty, packed, 16))
        b.emit(O.s_and_b32(tx, packed, 0xFFFF))
        row_base = ty * tile_m
        col_base = tx * tile_n
        p_base = first_slot * tile_bytes

        # Runtime loop over all tile_m * tile_n elements in steps of wgsize (low VGPR pressure).
        tn_shift = tile_n.bit_length() - 1
        base_elem = b.s("base_elem")
        b.emit(O.s_mov_b32(base_elem, 0))
        elem_loop = b.label(".L_fx_loop")
        local_idx = b.V.u32()
        b.emit(O.v_add_u32(local_idx, base_elem, b.tid_x))
        with b.lanes(local_idx < tile_elems, skip_if_empty=True):
            lr = b.V.u32()
            lc = b.V.u32()
            b.emit(O.v_lshrrev_b32(lr, tn_shift, local_idx))
            b.emit(O.v_and_b32(lc, tile_n - 1, local_idx))
            acc = b.V.f32(0.0)
            soff = b.s("fx_so")
            b.emit(O.s_mov_b32(soff, p_base))
            rem = b.s("fx_rm")
            b.emit(O.s_mov_b32(rem, slot_count))
            ll = b.label(".L_fx_red")
            pv = b.V.f32()
            b.emit(O.buffer_load(pv, local_idx << 2, rp, soffset=soff))
            b.wait(pv)
            b.emit(O.v_add_f32(acc, acc, pv))
            b.emit(O.s_add_u32(soff, soff, tile_bytes))
            b.emit(O.s_sub_u32(rem, rem, 1))
            b.emit("s_cmp_eq_u32", srcs=[rem, 0])
            b.emit("s_cbranch_scc0", srcs=[ll])

            col = b.V.u32()
            b.emit(O.v_add_u32(col, col_base, lc))
            if has_bias and rbias is not None:
                bv = b.V.f32()
                b.emit(O.buffer_load(bv, col << 2, rbias))
                b.wait(bv)
                b.emit(O.v_add_f32(acc, acc, bv))
            acc = _emit_activation(b, acc, epilogue)

            row = b.V.u32()
            b.emit(O.v_add_u32(row, row_base, lr))
            lin = b.V.u32()
            b.emit(O.v_mul_lo_u32(lin, row, n))
            b.emit(O.v_add_u32(lin, lin, col))
            if out_dtype == "bf16":
                lo_bf = _f32_to_bf16_rne(b, acc)
                partner = b.V.u32()
                b.emit(O.v_xor_b32(partner, 1, b.tid_x))
                partner_addr = b.V.u32()
                b.emit(O.v_lshlrev_b32(partner_addr, 2, partner))
                hi_bf = b.V.u32()
                b.emit(O.ds_bpermute_b32(hi_bf, partner_addr, lo_bf))
                b.wait_queue("lgkmcnt", 0)
                hi_sh = b.V.u32()
                b.emit(O.v_lshlrev_b32(hi_sh, 16, hi_bf))
                packed_bf = b.V.u32()
                b.emit(O.v_or_b32(packed_bf, lo_bf, hi_sh))
                even = b.V.u32()
                b.emit(O.v_and_b32(even, 1, b.tid_x))
                with b.lanes(even.eq(0), skip_if_empty=False):
                    b.emit(O.buffer_store(packed_bf, lin << 1, ro))
            else:
                b.emit(O.buffer_store(acc, lin << 2, ro))
            b.wait_queue("vmcnt", 0)
        b.emit(O.s_add_u32(base_elem, base_elem, wgsize))
        b.emit("s_cmp_lt_u32", srcs=[base_elem, tile_elems])
        b.emit("s_cbranch_scc1", srcs=[elem_loop])
        b.label(".L_fx_done")
        b.endpgm()

    parts = ["gemm_v5_streamk_fixup"]
    if epilogue != "none":
        parts.append(epilogue)
    if out_dtype != "fp32":
        parts.append(out_dtype)
    return KernelDef("_".join(parts), args, body, wgsize=wgsize, target=target)
