"""Thin 2D global (`BufferView`) and shared (`LdsTile`) address/transfer abstractions.

Emits explicit CDNA instructions (`b.ptr_offset`, `b.make_buffer_rsrc`, bit-exact
`Swizzle` XOR math, `buffer_load`/`store`, and `ds_read`/`write`) without hidden waits,
hidden barriers, implicit reordering, or implicit register spills.
"""

from __future__ import annotations

from dataclasses import dataclass

from mica.dsl import Builder, LdsRegion, Val, ValSlice
from mica.layout import Layout, Swizzle, SwizzledLayout
from mica.ops import O


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _split_hw_offset(b: Builder, vaddr: Val, const_offset: int, max_imm: int) -> tuple[Val, int]:
    """Fold `const_offset` into hardware immediate `[0, max_imm]`, spilling overflow into `v_add_u32`."""
    if const_offset < 0:
        raise ValueError(f"effective byte offset must be non-negative, got {const_offset}")
    if const_offset <= max_imm:
        return vaddr, const_offset
    rem = const_offset & max_imm
    hi = const_offset - rem
    return _v_op(b, "v_add_u32", hi, vaddr), rem


def _swizzle_period(sw: Swizzle) -> int:
    return 1 << max(sw.shift + sw.bits, sw.base + sw.bits)


@dataclass(frozen=True)
class AddrExpr:
    """Lazy VGPR byte-address expression `base + const_offset` for hardware `offset:` folding."""

    b: Builder
    base: Val
    const_offset: int = 0

    def __add__(self, delta: int | Val) -> AddrExpr:
        if isinstance(delta, bool):
            raise TypeError("AddrExpr offset cannot be bool")
        if isinstance(delta, int):
            return AddrExpr(self.b, self.base, self.const_offset + delta)
        if isinstance(delta, Val):
            return AddrExpr(self.b, _v_op(self.b, "v_add_u32", delta, self.base), self.const_offset)
        return NotImplemented

    def __radd__(self, delta: int) -> AddrExpr:
        if isinstance(delta, bool):
            raise TypeError("AddrExpr offset cannot be bool")
        if isinstance(delta, int):
            return AddrExpr(self.b, self.base, self.const_offset + delta)
        return NotImplemented

    def __sub__(self, delta: int) -> AddrExpr:
        if isinstance(delta, bool):
            raise TypeError("AddrExpr offset cannot be bool")
        if isinstance(delta, int):
            return AddrExpr(self.b, self.base, self.const_offset - delta)
        return NotImplemented

    def materialize(self, *, name: str | None = None) -> Val:
        """Emit an explicit VGPR value for `base + const_offset`."""
        if self.const_offset == 0:
            if name is None:
                return self.base
            return _v_op(self.b, "v_mov_b32", self.base, name=name)
        return _v_op(self.b, "v_add_u32", self.const_offset, self.base, name=name)


@dataclass(frozen=True)
class LdsPointer:
    """Lazy stage-relative LDS pointer with constant `(dr, dc_bytes)` folding into `ds_* offset:`."""

    tile: LdsTile
    base: Val
    stage: int = 0
    const_offset: int = 0

    def at(self, dr: int = 0, dc_bytes: int = 0) -> LdsPointer:
        """Advance pointer by `(dr, dc_bytes)` with zero emitted ALU when swizzle-safe."""
        if isinstance(dr, bool) or isinstance(dc_bytes, bool):
            raise TypeError("LdsPointer.at offsets cannot be bool")
        delta = dr * self.tile.row_stride + dc_bytes
        sw = self.tile.swizzle
        if sw is not None and delta != 0:
            period = _swizzle_period(sw)
            if delta % period != 0:
                raise ValueError(
                    f"LdsPointer.at({dr}, {dc_bytes}) byte delta {delta} crosses swizzle {sw} "
                    f"(must be a multiple of {period}); recompute tile.addr(...)"
                )
        new_off = self.const_offset + delta
        if new_off < 0:
            raise ValueError(f"LdsPointer byte offset must be non-negative, got {new_off}")
        return LdsPointer(self.tile, self.base, stage=self.stage, const_offset=new_off)

    def __add__(self, delta: int) -> LdsPointer:
        if isinstance(delta, bool) or not isinstance(delta, int):
            return NotImplemented
        return self.at(0, delta)

    def with_stage(self, stage: int) -> LdsPointer:
        return LdsPointer(self.tile, self.base, stage=stage, const_offset=self.const_offset)


def _v_op(b: Builder, op: str, *srcs: Val | ValSlice | int, name: str | None = None) -> Val:
    dst = b.v(name) if name is not None else b.V.u32()
    b.emit(op, dsts=[dst], srcs=list(srcs))
    return dst


def _s_mul_bytes(b: Builder, count: Val | int, stride: Val | int, tag: str) -> Val | int:
    if isinstance(count, int) and isinstance(stride, int):
        return count * stride
    if isinstance(stride, int) and _is_pow2(stride):
        shift = stride.bit_length() - 1
        if shift == 0:
            return count
        dst = b.s(tag)
        b.emit("s_lshl_b32", dsts=[dst], srcs=[count, shift])
        return dst
    if isinstance(count, int) and _is_pow2(count):
        shift = count.bit_length() - 1
        if shift == 0:
            return stride
        dst = b.s(tag)
        b.emit("s_lshl_b32", dsts=[dst], srcs=[stride, shift])
        return dst
    dst = b.s(tag)
    b.emit("s_mul_i32", dsts=[dst], srcs=[count, stride])
    return dst


def _v_row_col_addr(
    b: Builder,
    row: Val | int,
    row_stride_bytes: Val | int,
    col_bytes: Val | int = 0,
    *,
    name: str | None = None,
) -> Val:
    """Emit explicit 32-bit byte offset `row * row_stride_bytes + col_bytes` in a VGPR."""
    row_off: Val | int | None
    if isinstance(row, int) and row == 0:
        row_off = None
    elif isinstance(row, int) and isinstance(row_stride_bytes, int):
        row_off = row * row_stride_bytes
    elif isinstance(row_stride_bytes, int):
        if row_stride_bytes == 1:
            row_off = row
        elif _is_pow2(row_stride_bytes):
            shift = row_stride_bytes.bit_length() - 1
            row_off = _v_op(b, "v_lshlrev_b32", shift, row)
        else:
            # The row may exceed 24 bits. VOP3 needs non-inline strides in a register.
            stride = row_stride_bytes if row_stride_bytes <= 64 else _v_op(b, "v_mov_b32", row_stride_bytes)
            row_off = _v_op(b, "v_mul_lo_u32", row, stride)
    else:
        if isinstance(row, int):
            row_v = _v_op(b, "v_mov_b32", row)
            row_off = _v_op(b, "v_mul_lo_u32", row_v, row_stride_bytes)
        else:
            row_off = _v_op(b, "v_mul_lo_u32", row, row_stride_bytes)

    if isinstance(col_bytes, int) and col_bytes == 0:
        if row_off is None:
            return _v_op(b, "v_mov_b32", 0, name=name)
        if isinstance(row_off, int):
            return _v_op(b, "v_mov_b32", row_off, name=name)
        if name is not None:
            return _v_op(b, "v_mov_b32", row_off, name=name)
        return row_off

    if row_off is None:
        if isinstance(col_bytes, int):
            return _v_op(b, "v_mov_b32", col_bytes, name=name)
        if name is not None:
            return _v_op(b, "v_mov_b32", col_bytes, name=name)
        return col_bytes

    # VOP2 `v_add_u32` requires src1 to be a VGPR; place any int/SGPR operand in src0.
    if isinstance(row_off, int) and isinstance(col_bytes, int):
        return _v_op(b, "v_mov_b32", row_off + col_bytes, name=name)
    if isinstance(col_bytes, int) or (isinstance(col_bytes, Val) and col_bytes.file == "S"):
        if isinstance(row_off, int):
            row_off = _v_op(b, "v_mov_b32", row_off)
        return _v_op(b, "v_add_u32", col_bytes, row_off, name=name)
    return _v_op(b, "v_add_u32", row_off, col_bytes, name=name)


class BufferView:
    """Thin 2D global memory view backed by a CDNA MUBUF resource descriptor (`s[4]`).

    Emits explicit buffer resource setup, 64-bit slice addressing, and `buffer_load`/
    `buffer_store` ops. Callers retain full control over `b.wait(...)` and `b.barrier()`.
    """

    def __init__(
        self,
        b: Builder,
        rsrc: Val,
        row_stride_bytes: Val | int,
        *,
        base_ptr: Val,
        num_records: Val | int,
        tag: str = "buf",
    ) -> None:
        if isinstance(row_stride_bytes, int) and row_stride_bytes <= 0:
            raise ValueError(f"row_stride_bytes must be positive, got {row_stride_bytes}")
        self._b = b
        self.rsrc = rsrc
        self.row_stride_bytes = row_stride_bytes
        self.base_ptr = base_ptr
        self.num_records = num_records
        self.tag = tag

    @classmethod
    def from_2d(
        cls,
        b: Builder,
        ptr: Val,
        rows: Val | int,
        row_stride_bytes: Val | int,
        *,
        tag: str = "buf",
    ) -> BufferView:
        """Bind a 2D global matrix `[rows, row_stride_bytes]` to a buffer resource."""
        if isinstance(rows, int) and rows <= 0:
            raise ValueError(f"rows must be positive, got {rows}")
        if isinstance(row_stride_bytes, int) and row_stride_bytes <= 0:
            raise ValueError(f"row_stride_bytes must be positive, got {row_stride_bytes}")
        num_records = _s_mul_bytes(b, rows, row_stride_bytes, f"{tag}_bytes")
        rsrc = b.make_buffer_rsrc(tag, ptr, num_records)
        return cls(b, rsrc, row_stride_bytes, base_ptr=ptr, num_records=num_records, tag=tag)

    @classmethod
    def from_3d_slice(
        cls,
        b: Builder,
        ptr: Val,
        slice_idx: Val | int,
        rows: Val | int,
        row_stride_bytes: Val | int,
        *,
        tag: str = "buf",
    ) -> BufferView:
        """Slice `[slice_idx, :, :]` via exact 64-bit `b.ptr_offset` and bind a buffer resource."""
        if isinstance(rows, int) and rows <= 0:
            raise ValueError(f"rows must be positive, got {rows}")
        if isinstance(row_stride_bytes, int) and row_stride_bytes <= 0:
            raise ValueError(f"row_stride_bytes must be positive, got {row_stride_bytes}")
        slice_bytes = _s_mul_bytes(b, rows, row_stride_bytes, f"{tag}_slice_bytes")
        slice_ptr = b.ptr_offset(ptr, slice_idx, slice_bytes, tag=f"{tag}_ptr")
        rsrc = b.make_buffer_rsrc(tag, slice_ptr, slice_bytes)
        return cls(b, rsrc, row_stride_bytes, base_ptr=slice_ptr, num_records=slice_bytes, tag=tag)

    def addr(self, row: Val | int, col_bytes: Val | int = 0, *, name: str | None = None) -> Val:
        """Compute explicit 32-bit VGPR byte offset `row * row_stride_bytes + col_bytes`."""
        return _v_row_col_addr(self._b, row, self.row_stride_bytes, col_bytes, name=name)

    def addr_expr(
        self,
        row: Val | int,
        col_bytes: Val | int = 0,
        *,
        const_offset: int = 0,
        name: str | None = None,
    ) -> AddrExpr:
        """Build a lazy [`AddrExpr`] that folds constant byte deltas into MUBUF `offset:`."""
        if isinstance(col_bytes, int) and not isinstance(col_bytes, bool) and col_bytes >= 0:
            if isinstance(row, int) and isinstance(self.row_stride_bytes, int):
                base = _v_op(self._b, "v_mov_b32", 0, name=name)
                return AddrExpr(self._b, base, row * self.row_stride_bytes + col_bytes + const_offset)
            base = _v_row_col_addr(self._b, row, self.row_stride_bytes, 0, name=name)
            return AddrExpr(self._b, base, col_bytes + const_offset)
        base = _v_row_col_addr(self._b, row, self.row_stride_bytes, col_bytes, name=name)
        return AddrExpr(self._b, base, const_offset)

    def _resolve_vaddr(self, vaddr: Val | AddrExpr, offset: int) -> tuple[Val, int]:
        if isinstance(vaddr, AddrExpr):
            return _split_hw_offset(self._b, vaddr.base, vaddr.const_offset + offset, 0xFFF)
        return _split_hw_offset(self._b, vaddr, offset, 0xFFF)

    def load(
        self,
        dst: Val | ValSlice,
        vaddr: Val | AddrExpr,
        *,
        dwords: int = 4,
        offset: int = 0,
        soffset: Val | int = 0,
        comment: str | None = None,
    ) -> None:
        """Emit an explicit `buffer_load_*` using a VGPR or lazy [`AddrExpr`] byte address."""
        eff_vaddr, eff_offset = self._resolve_vaddr(vaddr, offset)
        self._b.emit(
            O.buffer_load(
                dst,
                eff_vaddr,
                self.rsrc,
                dwords=dwords,
                offset=eff_offset,
                soffset=soffset,
                comment=comment,
            )
        )

    def store(
        self,
        src: Val | ValSlice,
        vaddr: Val | AddrExpr,
        *,
        dwords: int = 4,
        offset: int = 0,
        soffset: Val | int = 0,
        comment: str | None = None,
    ) -> None:
        """Emit an explicit `buffer_store_*` using a VGPR or lazy [`AddrExpr`] byte address."""
        eff_vaddr, eff_offset = self._resolve_vaddr(vaddr, offset)
        self._b.emit(
            O.buffer_store(
                src,
                eff_vaddr,
                self.rsrc,
                dwords=dwords,
                offset=eff_offset,
                soffset=soffset,
                comment=comment,
            )
        )

    def load_2d(
        self,
        dst: Val | ValSlice,
        row: Val | int,
        col_bytes: Val | int = 0,
        *,
        dwords: int = 4,
        offset: int = 0,
        soffset: Val | int = 0,
        comment: str | None = None,
    ) -> Val:
        """Compute 2D byte address and emit `buffer_load_*`; returns the VGPR address."""
        vaddr = self.addr(row, col_bytes)
        self.load(dst, vaddr, dwords=dwords, offset=offset, soffset=soffset, comment=comment)
        return vaddr

    def store_2d(
        self,
        src: Val | ValSlice,
        row: Val | int,
        col_bytes: Val | int = 0,
        *,
        dwords: int = 4,
        offset: int = 0,
        soffset: Val | int = 0,
        comment: str | None = None,
    ) -> Val:
        """Compute 2D byte address and emit `buffer_store_*`; returns the VGPR address."""
        vaddr = self.addr(row, col_bytes)
        self.store(src, vaddr, dwords=dwords, offset=offset, soffset=soffset, comment=comment)
        return vaddr


class LdsTile:
    """Thin 2D shared-memory tile with explicit padding or Lean-verified XOR [`Swizzle`].

    Allocates one or more contiguous [`LdsRegion`] stages and automatically adds each
    stage's `region.offset` on `read`/`write` while keeping waits and barriers explicit.
    """

    def __init__(
        self,
        b: Builder,
        name: str,
        rows: int,
        row_bytes: int,
        *,
        pad_bytes: int = 0,
        swizzle: Swizzle | None = None,
        align: int = 16,
        stages: int = 1,
    ) -> None:
        if rows <= 0 or row_bytes <= 0:
            raise ValueError(f"rows and row_bytes must be positive, got {(rows, row_bytes)}")
        if pad_bytes < 0:
            raise ValueError(f"pad_bytes must be non-negative, got {pad_bytes}")
        if stages < 1:
            raise ValueError(f"stages must be >= 1, got {stages}")
        if align < 4 or not _is_pow2(align):
            raise ValueError(f"align must be a power of two >= 4, got {align}")

        active_swizzle = swizzle if (swizzle is not None and swizzle.bits > 0) else None
        if active_swizzle is not None and pad_bytes != 0:
            raise ValueError("LdsTile cannot combine pad_bytes > 0 with a non-trivial Swizzle")

        self._b = b
        self.name = name
        self.rows = rows
        self.row_bytes = row_bytes
        self.pad_bytes = pad_bytes
        self.row_stride = row_bytes + pad_bytes
        self.swizzle = active_swizzle
        self.stages = stages

        if active_swizzle is not None:
            if _is_pow2(row_bytes) and active_swizzle.base + active_swizzle.bits <= row_bytes.bit_length() - 1:
                self.stage_bytes = rows * row_bytes
            else:
                self.stage_bytes = SwizzledLayout(
                    Layout.row_major(rows, row_bytes), active_swizzle, elem_bytes=1
                ).bytes_required()
        else:
            self.stage_bytes = rows * self.row_stride

        if stages > 1:
            with b.lds_struct(align=align):
                self._regions = tuple(
                    b.alloc_lds(f"{name}_s{i}", self.stage_bytes, align=align)
                    for i in range(stages)
                )
        else:
            self._regions = (b.alloc_lds(name, self.stage_bytes, align=align),)

    @property
    def regions(self) -> tuple[LdsRegion, ...]:
        return self._regions

    def region(self, stage: int = 0) -> LdsRegion:
        return self._regions[stage % len(self._regions)]

    def addr(self, row: Val | int, col_bytes: Val | int = 0, *, name: str | None = None) -> Val:
        """Compute explicit stage-relative LDS byte offset (with XOR swizzle if configured)."""
        sw = self.swizzle
        raw = _v_row_col_addr(
            self._b, row, self.row_stride, col_bytes, name=None if sw is not None else name
        )
        if sw is None:
            return raw
        mask = (1 << sw.bits) - 1
        shifted = raw if sw.shift == 0 else _v_op(self._b, "v_lshrrev_b32", sw.shift, raw)
        masked = _v_op(self._b, "v_and_b32", mask, shifted)
        term = masked if sw.base == 0 else _v_op(self._b, "v_lshlrev_b32", sw.base, masked)
        return _v_op(self._b, "v_xor_b32", raw, term, name=name)

    def pointer(
        self,
        row: Val | int,
        col_bytes: Val | int = 0,
        *,
        stage: int = 0,
        const_offset: int = 0,
        name: str | None = None,
    ) -> LdsPointer:
        """Build a lazy [`LdsPointer`] for `stage` supporting constant `.at(dr, dc_bytes)` folding."""
        if (
            self.swizzle is None
            and isinstance(col_bytes, int)
            and not isinstance(col_bytes, bool)
            and col_bytes >= 0
        ):
            base = self.addr(row, 0, name=name)
            return LdsPointer(self, base, stage=stage, const_offset=col_bytes + const_offset)
        base = self.addr(row, col_bytes, name=name)
        return LdsPointer(self, base, stage=stage, const_offset=const_offset)

    def _resolve_ds(
        self,
        vaddr: Val | AddrExpr | LdsPointer,
        stage: int | None,
        offset: int,
    ) -> tuple[LdsRegion, Val, int]:
        if isinstance(vaddr, LdsPointer):
            if vaddr.tile is not self:
                raise ValueError(
                    f"LdsPointer belongs to tile {vaddr.tile.name!r}, not {self.name!r}"
                )
            eff_stage = vaddr.stage if stage is None else stage
            base = vaddr.base
            extra = vaddr.const_offset
        elif isinstance(vaddr, AddrExpr):
            eff_stage = 0 if stage is None else stage
            base = vaddr.base
            extra = vaddr.const_offset
        else:
            eff_stage = 0 if stage is None else stage
            base = vaddr
            extra = 0
        reg = self.region(eff_stage)
        eff_vaddr, eff_offset = _split_hw_offset(self._b, base, reg.offset + extra + offset, 0xFFFF)
        return reg, eff_vaddr, eff_offset

    def write(
        self,
        vaddr: Val | AddrExpr | LdsPointer,
        src: Val | ValSlice,
        *,
        stage: int | None = None,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emit `ds_write_*` targeting `stage`, automatically folding `region.offset` and lazy offsets."""
        reg, eff_vaddr, eff_offset = self._resolve_ds(vaddr, stage, offset)
        self._b.emit(
            O.ds_write(
                eff_vaddr,
                src,
                reg,
                bytes_width=bytes_width,
                offset=eff_offset,
                byte_range=byte_range,
                comment=comment,
            )
        )

    def read(
        self,
        dst: Val | ValSlice,
        vaddr: Val | AddrExpr | LdsPointer,
        *,
        stage: int | None = None,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emit `ds_read_*` targeting `stage`, automatically folding `region.offset` and lazy offsets."""
        reg, eff_vaddr, eff_offset = self._resolve_ds(vaddr, stage, offset)
        self._b.emit(
            O.ds_read(
                dst,
                eff_vaddr,
                reg,
                bytes_width=bytes_width,
                offset=eff_offset,
                byte_range=byte_range,
                comment=comment,
            )
        )

    def write_2d(
        self,
        row: Val | int,
        col_bytes: Val | int,
        src: Val | ValSlice,
        *,
        stage: int = 0,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> Val:
        """Compute stage-relative LDS address and emit `ds_write_*`; returns the VGPR address."""
        vaddr = self.addr(row, col_bytes)
        self.write(
            vaddr,
            src,
            stage=stage,
            bytes_width=bytes_width,
            offset=offset,
            byte_range=byte_range,
            comment=comment,
        )
        return vaddr

    def read_2d(
        self,
        dst: Val | ValSlice,
        row: Val | int,
        col_bytes: Val | int,
        *,
        stage: int = 0,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> Val:
        """Compute stage-relative LDS address and emit `ds_read_*`; returns the VGPR address."""
        vaddr = self.addr(row, col_bytes)
        self.read(
            dst,
            vaddr,
            stage=stage,
            bytes_width=bytes_width,
            offset=offset,
            byte_range=byte_range,
            comment=comment,
        )
        return vaddr


__all__ = ["AddrExpr", "BufferView", "LdsPointer", "LdsTile"]
