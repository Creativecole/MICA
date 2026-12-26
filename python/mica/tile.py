"""Thin 2D global (`BufferView`) and shared (`LdsTile`) address/transfer abstractions.

Emits explicit CDNA instructions (`b.ptr_offset`, `b.make_buffer_rsrc`, bit-exact
`Swizzle` XOR math, `buffer_load`/`store`, and `ds_read`/`write`) without hidden waits,
hidden barriers, implicit reordering, or implicit register spills.
"""

from __future__ import annotations

from mica.dsl import Builder, LdsRegion, Val, ValSlice
from mica.layout import Layout, Swizzle, SwizzledLayout
from mica.ops import O


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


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

    def load(
        self,
        dst: Val | ValSlice,
        vaddr: Val,
        *,
        dwords: int = 4,
        offset: int = 0,
        soffset: Val | int = 0,
        comment: str | None = None,
    ) -> None:
        """Emit an explicit `buffer_load_*` using a precomputed VGPR byte address."""
        self._b.emit(
            O.buffer_load(
                dst,
                vaddr,
                self.rsrc,
                dwords=dwords,
                offset=offset,
                soffset=soffset,
                comment=comment,
            )
        )

    def store(
        self,
        src: Val | ValSlice,
        vaddr: Val,
        *,
        dwords: int = 4,
        offset: int = 0,
        soffset: Val | int = 0,
        comment: str | None = None,
    ) -> None:
        """Emit an explicit `buffer_store_*` using a precomputed VGPR byte address."""
        self._b.emit(
            O.buffer_store(
                src,
                vaddr,
                self.rsrc,
                dwords=dwords,
                offset=offset,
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

        self._regions = tuple(
            b.alloc_lds(f"{name}_s{i}" if stages > 1 else name, self.stage_bytes, align=align)
            for i in range(stages)
        )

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

    def _ds_addr(self, vaddr: Val, offset: int) -> tuple[Val, int]:
        # DS has a 16-bit byte immediate even on targets with larger LDS.
        if offset > 0xFFFF:
            vaddr = _v_op(self._b, "v_add_u32", offset & ~0xFFFF, vaddr)
            offset &= 0xFFFF
        return vaddr, offset

    def write(
        self,
        vaddr: Val,
        src: Val | ValSlice,
        *,
        stage: int = 0,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emit `ds_write_*` targeting `stage`, automatically adding `region.offset`."""
        reg = self.region(stage)
        vaddr, offset = self._ds_addr(vaddr, reg.offset + offset)
        self._b.emit(
            O.ds_write(
                vaddr,
                src,
                reg,
                bytes_width=bytes_width,
                offset=offset,
                byte_range=byte_range,
                comment=comment,
            )
        )

    def read(
        self,
        dst: Val | ValSlice,
        vaddr: Val,
        *,
        stage: int = 0,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emit `ds_read_*` targeting `stage`, automatically adding `region.offset`."""
        reg = self.region(stage)
        vaddr, offset = self._ds_addr(vaddr, reg.offset + offset)
        self._b.emit(
            O.ds_read(
                dst,
                vaddr,
                reg,
                bytes_width=bytes_width,
                offset=offset,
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


__all__ = ["BufferView", "LdsTile"]
