"""Hardware-exact CDNA 3/4 matrix atoms (`MFMAAtom`) and 2D cooperative copy helpers (`CooperativeCopy2D`).

Every method emits explicit MICA instructions and returns register handles without
inserting hidden waits, barriers, reordering, or implicit register spills.
"""

from __future__ import annotations

from dataclasses import dataclass

from mica.dsl import Builder, Val, ValSlice
from mica.ops import O
from mica.tile import BufferView, LdsTile


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@dataclass(frozen=True)
class MfmaCoords:
    """Per-lane coordinates for one CDNA Wave64 MFMA instruction."""

    lane: Val
    row: Val          # lane % M (0..15 for 16x16, 0..31 for 32x32)
    group: Val        # lane // M (0..3 for 16x16, 0..1 for 32x32)
    k_off_bytes: Val  # group * a_dwords * 4 (A/B K-slice byte offset per lane)
    acc_row0: Val     # group * 4 (starting output row inside the M-tile for 16x16, or 0..1 block for 32x32)


@dataclass(frozen=True)
class MFMAAtom:
    """CDNA 3/4 Wave64 Matrix FMA instruction metadata and fragment helpers."""

    mnemonic: str
    m: int
    n: int
    k: int
    a_dwords: int
    b_dwords: int
    acc_dwords: int
    elem_bytes: int | float
    targets: tuple[str, ...] = ("gfx942", "gfx950")
    scaled: bool = False

    def __post_init__(self) -> None:
        if self.m not in (16, 32) or self.n != self.m:
            raise ValueError(f"unsupported MFMA shape ({self.m}, {self.n}, {self.k})")
        if self.a_dwords <= 0 or self.b_dwords <= 0 or self.acc_dwords <= 0:
            raise ValueError("MFMA fragment dword counts must be positive")

    @property
    def a_bytes(self) -> int:
        return self.a_dwords * 4

    @property
    def b_bytes(self) -> int:
        return self.b_dwords * 4

    @property
    def k_bytes(self) -> int:
        return int(self.k * self.elem_bytes)

    @classmethod
    def for_target(cls, dtype: str = "bf16", *, target: str = "gfx942", m: int = 16) -> MFMAAtom:
        """Select the native CDNA MFMA atom for `(dtype, target, m)`."""
        t = target.lower()
        d = dtype.lower()
        if d == "bf16" and m == 16:
            return MFMA_16X16X32_BF16 if t == "gfx950" else MFMA_16X16X16_BF16
        if d == "bf16" and m == 32:
            return MFMA_32X32X16_BF16 if t == "gfx950" else MFMA_32X32X8_BF16
        if d == "fp8" and m == 16:
            return MFMA_16X16X32_FP8
        if d == "fp4" and m == 16:
            if t != "gfx950":
                raise ValueError("MXFP4 MFMA requires target='gfx950'")
            return MFMA_16X16X128_FP4
        raise ValueError(f"unsupported MFMA selection dtype={dtype!r}, target={target!r}, m={m}")

    def lane_coords(self, b: Builder, *, lane: Val | None = None, prefix: str = "mfma") -> MfmaCoords:
        """Emit explicit lane-to-tile coordinates (`row`, `group`, `k_off_bytes`, `acc_row0`)."""
        if lane is None:
            lane = b.v(f"{prefix}_lane")
            b.emit(O.v_and_b32(lane, 63, b.tid_x))
        m_mask = self.m - 1
        m_shift = self.m.bit_length() - 1
        row = b.v(f"{prefix}_row")
        group = b.v(f"{prefix}_grp")
        b.emit(O.v_and_b32(row, m_mask, lane))
        b.emit(O.v_lshrrev_b32(group, m_shift, lane))

        k_off = b.v(f"{prefix}_koff")
        if _is_pow2(self.a_bytes):
            b.emit(O.v_lshlrev_b32(k_off, self.a_bytes.bit_length() - 1, group))
        else:
            b.emit(O.v_mul_u32_u24(k_off, self.a_bytes, group))

        acc_row0 = b.v(f"{prefix}_acc0")
        b.emit(O.v_lshlrev_b32(acc_row0, 2, group))
        return MfmaCoords(lane=lane, row=row, group=group, k_off_bytes=k_off, acc_row0=acc_row0)

    def alloc_acc(self, b: Builder, name: str = "acc", *, file: str = "V", zero: bool = True) -> Val:
        """Allocate an aligned accumulator register tuple (`file='V'` or `'A'`) and optionally zero it."""
        f = file.upper()
        if f == "V":
            reg = b.v(name, dwords=self.acc_dwords, align=4)
            if zero:
                for i in range(self.acc_dwords):
                    b.emit(O.v_mov_b32(reg.slice(i, 1), 0))
            return reg
        if f == "A":
            reg = b.a(name, dwords=self.acc_dwords, align=4)
            if zero:
                for i in range(self.acc_dwords):
                    b.emit("v_accvgpr_write_b32", dsts=[reg.slice(i, 1)], srcs=[0])
            return reg
        raise ValueError(f"MFMA accumulator file must be 'V' or 'A', got {file!r}")

    def emit(
        self,
        b: Builder,
        acc: Val,
        a_frag: Val | ValSlice,
        b_frag: Val | ValSlice,
        c: Val | int | None = None,
        *,
        scale_a: Val | ValSlice | None = None,
        scale_b: Val | ValSlice | None = None,
        comment: str | None = None,
    ) -> None:
        """Validate fragment widths and target compatibility, then emit the MFMA instruction."""
        if b.target not in self.targets:
            raise ValueError(f"{self.mnemonic} requires target in {self.targets}, got {b.target!r}")
        if acc.dwords != self.acc_dwords:
            raise ValueError(f"{self.mnemonic} expects {self.acc_dwords}-dword acc, got {acc.dwords}")
        if a_frag.dwords != self.a_dwords:
            raise ValueError(f"{self.mnemonic} expects {self.a_dwords}-dword A frag, got {a_frag.dwords}")
        if b_frag.dwords != self.b_dwords:
            raise ValueError(f"{self.mnemonic} expects {self.b_dwords}-dword B frag, got {b_frag.dwords}")
        if self.scaled:
            if scale_a is None or scale_b is None:
                raise ValueError(f"{self.mnemonic} requires scale_a and scale_b operands")
            b.emit(
                O.mfma_scale_mxfp4_16x16x128(
                    acc, a_frag, b_frag, scale_a, scale_b, c=c, comment=comment
                )
            )
        else:
            if scale_a is not None or scale_b is not None:
                raise ValueError(f"{self.mnemonic} does not accept scale_a/scale_b operands")
            b.mfma(self.mnemonic, acc, a_frag, b_frag, c, comment=comment)


MFMA_16X16X16_BF16 = MFMAAtom(
    "v_mfma_f32_16x16x16_bf16", 16, 16, 16, a_dwords=2, b_dwords=2, acc_dwords=4, elem_bytes=2, targets=("gfx942", "gfx950")
)
MFMA_16X16X32_BF16 = MFMAAtom(
    "v_mfma_f32_16x16x32_bf16", 16, 16, 32, a_dwords=4, b_dwords=4, acc_dwords=4, elem_bytes=2, targets=("gfx950",)
)
MFMA_32X32X8_BF16 = MFMAAtom(
    "v_mfma_f32_32x32x8_bf16", 32, 32, 8, a_dwords=2, b_dwords=2, acc_dwords=16, elem_bytes=2, targets=("gfx942", "gfx950")
)
MFMA_32X32X16_BF16 = MFMAAtom(
    "v_mfma_f32_32x32x16_bf16", 32, 32, 16, a_dwords=4, b_dwords=4, acc_dwords=16, elem_bytes=2, targets=("gfx950",)
)
MFMA_16X16X32_FP8 = MFMAAtom(
    "v_mfma_f32_16x16x32_fp8_fp8", 16, 16, 32, a_dwords=2, b_dwords=2, acc_dwords=4, elem_bytes=1, targets=("gfx942", "gfx950")
)
MFMA_16X16X128_FP4 = MFMAAtom(
    "v_mfma_scale_f32_16x16x128_f8f6f4",
    16,
    16,
    128,
    a_dwords=4,
    b_dwords=4,
    acc_dwords=4,
    elem_bytes=0.5,
    targets=("gfx950",),
    scaled=True,
)


@dataclass(frozen=True)
class CopyCoords:
    """Thread-level 2D cooperative copy geometry emitted by [`CooperativeCopy2D`]."""

    row0: Val
    col_bytes: Val
    rows_per_chunk: int
    chunks: int
    load_bytes: int


@dataclass(frozen=True)
class CooperativeCopy2D:
    """Validated workgroup-wide 2D tile copy geometry (`global -> VGPR -> LDS`).

    Checks exact divisibility at construction time so partial/zero-chunk configurations
    fail immediately rather than silently skipping rows.
    """

    tile_rows: int
    tile_cols_bytes: int
    wgsize: int = 256
    load_bytes: int = 16

    def __post_init__(self) -> None:
        if self.tile_rows <= 0 or self.tile_cols_bytes <= 0:
            raise ValueError(f"tile_rows and tile_cols_bytes must be positive, got {(self.tile_rows, self.tile_cols_bytes)}")
        if self.load_bytes not in (4, 8, 16):
            raise ValueError(f"load_bytes must be 4, 8, or 16, got {self.load_bytes}")
        if self.wgsize <= 0 or self.wgsize % 64 != 0:
            raise ValueError(f"wgsize must be a positive multiple of 64, got {self.wgsize}")
        if self.tile_cols_bytes % self.load_bytes != 0:
            raise ValueError(f"tile_cols_bytes={self.tile_cols_bytes} not divisible by load_bytes={self.load_bytes}")
        tpr = self.tile_cols_bytes // self.load_bytes
        if not _is_pow2(tpr):
            raise ValueError(f"threads_per_row={tpr} must be a power of two")
        if self.wgsize % tpr != 0:
            raise ValueError(f"wgsize={self.wgsize} not divisible by threads_per_row={tpr}")
        rpc = self.wgsize // tpr
        if self.tile_rows % rpc != 0:
            raise ValueError(
                f"tile_rows={self.tile_rows} must be a positive multiple of rows_per_chunk={rpc}"
            )

    @property
    def threads_per_row(self) -> int:
        return self.tile_cols_bytes // self.load_bytes

    @property
    def rows_per_chunk(self) -> int:
        return self.wgsize // self.threads_per_row

    @property
    def chunks(self) -> int:
        return self.tile_rows // self.rows_per_chunk

    @property
    def load_dwords(self) -> int:
        return self.load_bytes // 4

    def thread_coords(self, b: Builder, *, tid: Val | None = None, prefix: str = "cp") -> CopyCoords:
        """Emit `(row0, col_bytes)` for each thread in the workgroup."""
        src_tid = b.tid_x if tid is None else tid
        tpr = self.threads_per_row
        tpr_shift = tpr.bit_length() - 1
        load_shift = self.load_bytes.bit_length() - 1
        row0 = b.v(f"{prefix}_row0")
        col_t = b.v(f"{prefix}_colt")
        col_b = b.v(f"{prefix}_colb")
        b.emit(O.v_lshrrev_b32(row0, tpr_shift, src_tid))
        b.emit(O.v_and_b32(col_t, tpr - 1, src_tid))
        b.emit(O.v_lshlrev_b32(col_b, load_shift, col_t))
        return CopyCoords(
            row0=row0,
            col_bytes=col_b,
            rows_per_chunk=self.rows_per_chunk,
            chunks=self.chunks,
            load_bytes=self.load_bytes,
        )

    def load_global_to_regs(
        self,
        b: Builder,
        view: BufferView,
        coords: CopyCoords,
        *,
        row_base: Val | int = 0,
        col_base_bytes: Val | int = 0,
        soffset: Val | int = 0,
        tag: str = "g2r",
    ) -> list[Val]:
        """Issue all `chunks` global `buffer_load_*` ops into VGPR tuples (caller emits `b.wait`)."""
        regs: list[Val] = []
        base_row = coords.row0 if (isinstance(row_base, int) and row_base == 0) else (coords.row0 + row_base)
        base_col = (
            coords.col_bytes
            if (isinstance(col_base_bytes, int) and col_base_bytes == 0)
            else (coords.col_bytes + col_base_bytes)
        )
        const_stride = view.row_stride_bytes if isinstance(view.row_stride_bytes, int) else None
        base_expr = view.addr_expr(base_row, base_col) if const_stride is not None else None
        for ch in range(self.chunks):
            dst = b.v(f"{tag}_{ch}", dwords=self.load_dwords, align=self.load_dwords)
            if base_expr is not None and const_stride is not None:
                view.load(
                    dst,
                    base_expr + (ch * self.rows_per_chunk * const_stride),
                    dwords=self.load_dwords,
                    soffset=soffset,
                )
            else:
                r = base_row if ch == 0 else (base_row + ch * self.rows_per_chunk)
                view.load_2d(dst, r, base_col, dwords=self.load_dwords, soffset=soffset)
            regs.append(dst)
        return regs

    def store_regs_to_lds(
        self,
        b: Builder,
        tile: LdsTile,
        coords: CopyCoords,
        regs: list[Val],
        *,
        stage: int = 0,
    ) -> None:
        """Store `regs` produced by `load_global_to_regs` into `tile` at `stage`."""
        if len(regs) != self.chunks:
            raise ValueError(f"expected {self.chunks} register chunks, got {len(regs)}")
        sw = tile.swizzle
        chunk_bytes = self.rows_per_chunk * tile.row_stride
        can_fold = sw is None or (chunk_bytes % (1 << max(sw.shift + sw.bits, sw.base + sw.bits)) == 0)
        range_safe = sw is None or (chunk_bytes % (1 << (sw.base + sw.bits)) == 0)
        if can_fold:
            ptr = tile.pointer(coords.row0, coords.col_bytes, stage=stage)
            for ch, reg in enumerate(regs):
                br = (ch * chunk_bytes, (ch + 1) * chunk_bytes) if range_safe else None
                tile.write(
                    ptr.at(ch * self.rows_per_chunk, 0),
                    reg,
                    stage=stage,
                    bytes_width=self.load_bytes,
                    byte_range=br,
                )
        else:
            for ch, reg in enumerate(regs):
                r = coords.row0 if ch == 0 else (coords.row0 + ch * self.rows_per_chunk)
                br = (ch * chunk_bytes, (ch + 1) * chunk_bytes) if range_safe else None
                tile.write_2d(
                    r,
                    coords.col_bytes,
                    reg,
                    stage=stage,
                    bytes_width=self.load_bytes,
                    byte_range=br,
                )


__all__ = [
    "CooperativeCopy2D",
    "CopyCoords",
    "MFMAAtom",
    "MFMA_16X16X16_BF16",
    "MFMA_16X16X32_BF16",
    "MFMA_16X16X32_FP8",
    "MFMA_16X16X128_FP4",
    "MFMA_32X32X8_BF16",
    "MFMA_32X32X16_BF16",
    "MfmaCoords",
]
