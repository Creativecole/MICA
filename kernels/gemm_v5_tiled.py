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
        if self.split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {self.split_k}")
        if self.epilogue not in _VALID_EPILOGUES:
            raise ValueError(f"epilogue must be in {_VALID_EPILOGUES}, got {self.epilogue!r}")
        if self.out_dtype not in _VALID_OUT_DTYPES:
            raise ValueError(f"out_dtype must be in {_VALID_OUT_DTYPES}, got {self.out_dtype!r}")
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
    if gy > 65535 or gz > 65535:
        raise ValueError("grid Y or Z exceeds 65535")
    out_elem = 2 if (cfg.split_k == 1 and cfg.out_dtype == "bf16") else 4
    c_bytes = m * n * out_elem * cfg.split_k
    if max(m * k * 2, n * k * 2, c_bytes) >= (1 << 32):
        raise ValueError("tensor size exceeds 32-bit buffer descriptor limit")
    if max(k * 2, n) >= (1 << 23):
        raise ValueError("stride exceeds signed 24-bit multiply range")
    return gx, gy, gz


def gemm_v5_reduce_grid(m: int, n: int, *, wgsize: int = 256) -> tuple[int, int, int]:
    """Return 1-D launch grid for `build_gemm_v5_splitk_reduce`."""
    if m <= 0 or n <= 0:
        raise ValueError("M and N must be positive")
    if n % 2 != 0:
        raise ValueError("N must be even for BF16/FP32 vectorized reduction")
    return cdiv(m * n, wgsize), 1, 1


def _emit_activation(b: Builder, val: Val, epilogue: str) -> Val:
    """Apply fused activation (`bias_relu`, `bias_silu`, `bias_gelu`) in FP32."""
    if epilogue in ("none", "bias"):
        return val
    if epilogue == "bias_relu":
        out = b.V.f32()
        b.emit(O.v_max_f32(out, val, 0.0))
        return out
    if epilogue == "bias_silu":
        neg_log2e = b.V.f32(_NEG_LOG2E)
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
        k1 = b.V.f32(_GELU_K1)
        t1 = b.V.f32()
        b.emit(O.v_mul_f32(t1, k1, x2))
        t2 = t1 + 1.0
        t3 = b.V.f32()
        b.emit(O.v_mul_f32(t3, val, t2))
        k0 = b.V.f32(_GELU_K0)
        z = b.V.f32()
        b.emit(O.v_mul_f32(z, k0, t3))
        two_l2e = b.V.f32(_GELU_TWO_LOG2E)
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


def _f32_to_bf16_rne(b: Builder, val: Val) -> Val:
    """Round-to-nearest-even FP32 -> low 16 bits of BF16 (as u32)."""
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
    return bf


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
        threads_per_row = row_bytes // 16  # 8 for K=64, 4 for K=32
        col_shift = threads_per_row.bit_length() - 1
        rows_per_chunk = cfg.wgsize // threads_per_row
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
            # tile_k=64 (128 B/row): 8B swizzle XOR col8 with row & 15.
            col8_0 = vector("col8_0", "v_lshlrev_b32", 1, col16)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 15, row_ld)
            col_swz_w0 = vector("col_swz_w0", "v_xor_b32", col8_0, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", 7, row_ld)
            col_lds_w0 = vector("col_lds_w0", "v_lshlrev_b32", 3, col_swz_w0)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w0)
            lds_waddr1 = vector("lds_waddr1", "v_xor_b32", 8, lds_waddr0)

            chunk_r = vector("chunk_r", "v_xor_b32", j, g)
            row_lds_r = vector("row_lds_r", "v_lshlrev_b32", 7, j)
            col_lds_r = vector("col_lds_r", "v_lshlrev_b32", 3, chunk_r)
            lds_frag = vector("lds_frag", "v_add_u32", row_lds_r, col_lds_r)
            sub_steps = 4
            sub_xor_step = 32
            read_width = 8
            mfma_op = "v_mfma_f32_16x16x16_bf16"
        else:
            # tile_k=32 (64 B/row): 8B swizzle XOR col8 with (row >> 1) & 7.
            col8_0 = vector("col8_0", "v_lshlrev_b32", 1, col16)
            row_half_ld = vector("row_half_ld", "v_lshrrev_b32", 1, row_ld)
            row_swz_ld = vector("row_swz_ld", "v_and_b32", 7, row_half_ld)
            col_swz_w0 = vector("col_swz_w0", "v_xor_b32", col8_0, row_swz_ld)
            row_lds_w = vector("row_lds_w", "v_lshlrev_b32", 6, row_ld)
            col_lds_w0 = vector("col_lds_w0", "v_lshlrev_b32", 3, col_swz_w0)
            lds_waddr0 = vector("lds_waddr0", "v_add_u32", row_lds_w, col_lds_w0)
            lds_waddr1 = vector("lds_waddr1", "v_xor_b32", 8, lds_waddr0)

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

        def write_lds_stage(stage, a_bufs, b_bufs):
            la, lb = stages[stage]
            if cfg.use_wide_mfma:
                for i, buf in enumerate(a_bufs):
                    sub_off = i * chunk_bytes_lds
                    _emit_ds_write_with_base(
                        b, lds_waddr0, buf, la, bytes_width=16, sub_off=sub_off,
                        byte_range=(sub_off, sub_off + chunk_bytes_lds),
                    )
                for i, buf in enumerate(b_bufs):
                    sub_off = i * chunk_bytes_lds
                    _emit_ds_write_with_base(
                        b, lds_waddr0, buf, lb, bytes_width=16, sub_off=sub_off,
                        byte_range=(sub_off, sub_off + chunk_bytes_lds),
                    )
            else:
                # Two-phase 8B writes satisfy cross-wavefront LdsRace checks while keeping
                # 1-way conflict-free 8B XOR swizzling on both 32-bank and 64-bank targets.
                assert lds_waddr1 is not None
                for i, buf in enumerate(a_bufs):
                    sub_off = i * chunk_bytes_lds
                    _emit_ds_write_with_base(
                        b, lds_waddr0, buf.slice(0, 2), la, bytes_width=8, sub_off=sub_off,
                        byte_range=(sub_off, sub_off + chunk_bytes_lds),
                    )
                for i, buf in enumerate(b_bufs):
                    sub_off = i * chunk_bytes_lds
                    _emit_ds_write_with_base(
                        b, lds_waddr0, buf.slice(0, 2), lb, bytes_width=8, sub_off=sub_off,
                        byte_range=(sub_off, sub_off + chunk_bytes_lds),
                    )
                b.wait_queue("lgkmcnt", 0)
                b.barrier()
                for i, buf in enumerate(a_bufs):
                    sub_off = i * chunk_bytes_lds
                    _emit_ds_write_with_base(
                        b, lds_waddr1, buf.slice(2, 2), la, bytes_width=8, sub_off=sub_off,
                        byte_range=(sub_off, sub_off + chunk_bytes_lds),
                    )
                for i, buf in enumerate(b_bufs):
                    sub_off = i * chunk_bytes_lds
                    _emit_ds_write_with_base(
                        b, lds_waddr1, buf.slice(2, 2), lb, bytes_width=8, sub_off=sub_off,
                        byte_range=(sub_off, sub_off + chunk_bytes_lds),
                    )

        def compute_stage(stage, tag):
            la, lb = stages[stage]
            frag_dwords = read_width // 4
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

            # Check whether k_tiles == 1 (jump straight to drain).
            b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
            b.emit("s_cbranch_scc1", srcs=[".L_v5_drain0"])

            cur_stage = 0
            # Ping-pong loop: prefetch next K tile into VGPRs while computing current LDS stage.
            loop_lbl = b.label(".L_v5_loop")
            if cfg.pingpong:
                # Stagger upper/lower half of 8 waves via barrier phase hint.
                pass
            ab_n, bb_n = issue_global_loads(k_off, "nx")
            compute_stage(cur_stage, "c0")
            b.wait(*ab_n, *bb_n)
            b.barrier()
            write_lds_stage(1, ab_n, bb_n)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
            b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
            b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
            b.emit("s_cbranch_scc1", srcs=[".L_v5_drain1"])

            ab_p, bb_p = issue_global_loads(k_off, "pv")
            compute_stage(1, "c1")
            b.wait(*ab_p, *bb_p)
            b.barrier()
            write_lds_stage(0, ab_p, bb_p)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
            b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
            b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
            b.emit("s_cbranch_scc0", srcs=[loop_lbl])

            b.label(".L_v5_drain0")
            compute_stage(0, "d0")
            b.emit("s_branch", srcs=[".L_v5_epi"])

            b.label(".L_v5_drain1")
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
        if is_bf16:
            # Partner lane `tid ^ 1` byte address for ds_bpermute_b32 packing.
            partner = vector("partner", "v_xor_b32", 1, b.tid_x)
            partner_addr = vector("partner_addr", "v_lshlrev_b32", 2, partner)
            even_lane = vector("even_lane", "v_and_b32", 1, b.tid_x)
            b.emit("v_cmp_eq_u32", dsts=["vcc"], srcs=[0, even_lane])
            oob_v = b.V.u32(0x7FFF_FFFF)

        for r, stripe in enumerate(acc):
            out = c_first if r == 0 else vector(f"c_row_{r}", "v_add_u32", stripe_pitch, out_r_base)  # noqa: F821
            out_r_base = out
            for t in range(4):
                if t:
                    out = vector(f"out_{r}_{t}", "v_add_u32", pitch, out)
                for i, tile in enumerate(stripe):
                    val = vector(f"cval_{r}_{t}_{i}", "v_accvgpr_read_b32", tile.slice(t, 1))
                    if has_bias and biases[i] is not None:
                        tmp = b.V.f32()
                        b.emit(O.v_add_f32(tmp, val, biases[i]))
                        val = tmp
                    if cfg.split_k == 1 and cfg.epilogue != "none":
                        val = _emit_activation(b, val, cfg.epilogue)
                    if is_bf16:
                        lo_bf = _f32_to_bf16_rne(b, val)
                        hi_src = b.V.u32()
                        b.emit(O.ds_bpermute_b32(hi_src, partner_addr, lo_bf))
                        b.wait_queue("lgkmcnt", 0)
                        hi_shift = b.V.u32()
                        b.emit(O.v_lshlrev_b32(hi_shift, 16, hi_src))
                        packed = b.V.u32()
                        b.emit(O.v_or_b32(packed, lo_bf, hi_shift))
                        # Only even lanes store the packed 32-bit pair (odd lanes get OOB offset).
                        store_off = b.V.u32()
                        b.emit(O.v_cndmask_b32(store_off, oob_v, out, "vcc"))
                        b.emit(O.buffer_store(packed, store_off, rc, offset=i * 32))
                    else:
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
            b.emit(O.s_mov_b32(left, split_k))
            lbl = b.label(".L_v5_sk_red")
            v = b.V.f32()
            b.emit(O.buffer_load(v, base_off, rp, soffset=s_off))
            b.wait(v)
            b.emit(O.v_add_f32(acc, acc, v))
            b.emit(O.s_add_u32(s_off, s_off, plane_bytes))
            b.emit(O.s_sub_u32(left, left, 1))
            b.emit("s_cbranch_scc0", srcs=[lbl])

            if has_bias and rbias is not None:
                # col = idx % n (since n is power-of-two/general, compute integer modulo via u32 mul-free loop or f32 rcp)
                col_mask = n - 1
                is_pow2_s = b.s("is_pow2")
                b.emit(O.s_and_b32(is_pow2_s, n, col_mask))
                col = b.V.u32()
                b.emit(O.v_and_b32(col, col_mask, idx))
                # Note: general non-pow2 fallback via float rcp estimate + correction.
                b.emit("s_cmp_eq_u32", srcs=[is_pow2_s, 0])
                b.emit("s_cbranch_scc1", srcs=[".L_bias_load"])
                n_f = b.V.f32()
                idx_f = b.V.f32()
                b.emit(O.v_cvt_f32_u32(n_f, n))
                b.emit(O.v_cvt_f32_u32(idx_f, idx))
                inv_n = b.V.f32()
                b.emit(O.v_rcp_f32(inv_n, n_f))
                qf = b.V.f32()
                b.emit(O.v_mul_f32(qf, idx_f, inv_n))
                q = b.V.u32()
                b.emit("v_cvt_u32_f32", dsts=[q], srcs=[qf])
                prod = b.V.u32()
                b.emit(O.v_mul_lo_u32(prod, q, n))
                # Adjust q by -1 if prod > idx, +1 if idx - prod >= n.
                b.emit("v_cmp_gt_u32", dsts=["vcc"], srcs=[prod, idx])
                q_dec = b.V.u32()
                b.emit(O.v_sub_u32(q_dec, q, 1))
                b.emit(O.v_cndmask_b32(q, q, q_dec, "vcc"))
                b.emit(O.v_mul_lo_u32(prod, q, n))
                b.emit(O.v_sub_u32(col, idx, prod))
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
                b.emit("v_cmp_eq_u32", dsts=["vcc"], srcs=[0, even])
                oob_v = b.V.u32(0x7FFF_FFFF)
                out_off = b.V.u32()
                b.emit(O.v_cndmask_b32(out_off, oob_v, idx << 1, "vcc"))
                b.emit(O.buffer_store(packed, out_off, ro))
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
