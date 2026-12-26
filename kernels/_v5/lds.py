"""LDS transfers shared by dense and persistent schedules."""

from __future__ import annotations

from mica.dsl import Builder, Val
from mica.ops import O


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
