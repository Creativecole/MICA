"""Tests for thin 2D `BufferView` and `LdsTile` DSL abstractions."""

from __future__ import annotations

import numpy as np
import pytest

from mica import (
    Args,
    BufferView,
    Builder,
    KernelDef,
    Layout,
    LdsTile,
    O,
    Swizzle,
    SwizzledLayout,
    analyze_binary,
    audit_code_object,
    compile,
    roundtrip_co,
)
from mica.verify_regalloc import validate_compiled_regalloc


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_lds_tile_swizzle_matches_layout_algebra_bit_exact(target: str) -> None:
    """`LdsTile.addr` emitted on Wave64 must match Lean-checked `SwizzledLayout.byte_offset`."""
    swz = Swizzle(bits=3, base=4, shift=7)  # 8x8 16B chunks inside 128 B rows
    ref_layout = SwizzledLayout(Layout.row_major(16, 128), swz, elem_bytes=1)

    def body(b: Builder) -> None:
        out_ptr, = b.load_args()
        out_view = BufferView.from_2d(b, out_ptr, 16, 16 * 4, tag="out")
        tile = LdsTile(b, "swz", rows=16, row_bytes=128, swizzle=swz, stages=2)
        assert tile.stage_bytes == 16 * 128
        assert len(tile.regions) == 2

        row = b.V.u32()
        col_chunk = b.V.u32()
        col_b = b.V.u32()
        b.emit(O.v_lshrrev_b32(row, 4, b.tid_x))
        b.emit(O.v_and_b32(col_chunk, 15, b.tid_x))
        b.emit(O.v_lshlrev_b32(col_b, 3, col_chunk))  # 8B steps across 128 B row

        lds_addr = tile.addr(row, col_b, name="lds_addr")
        out_col = b.V.u32()
        b.emit(O.v_lshlrev_b32(out_col, 2, col_chunk))
        out_view.store_2d(lds_addr, row, out_col, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    kdef = KernelDef("test_tile_swz_addr", Args(out="ptr"), body, wgsize=256, target=target)
    ck = compile(kdef)
    co = ck.emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co
    assert validate_compiled_regalloc(ck)["status"] == "CHECKED"

    out = np.zeros((16, 16), dtype=np.uint32)
    ck.emulate(grid=(1, 1, 1), args=(out,), check_async=True)
    expected = np.array(
        [[ref_layout.byte_offset(r, c * 8) for c in range(16)] for r in range(16)],
        dtype=np.uint32,
    )
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("use_swizzle", [True, False])
def test_buffer_view_3d_slice_and_lds_tile_transpose_conflict_free(
    target: str, use_swizzle: bool
) -> None:
    """Tiled 3D-sliced 16x16 FP32 transpose using `BufferView.from_3d_slice` + `LdsTile`."""
    # 16 rows x 64 B/row: XOR bits 2..5 with row bits 0..3 (`Swizzle(4, 2, 6)`) or +4 B pad.
    swz = Swizzle(bits=4, base=2, shift=6) if use_swizzle else None
    pad = 0 if use_swizzle else 4

    def body(b: Builder) -> None:
        src_ptr, dst_ptr, rows = b.load_args()
        assert b.wgid_x is not None
        src_view = BufferView.from_3d_slice(b, src_ptr, b.wgid_x, rows, 64, tag="src")
        dst_view = BufferView.from_3d_slice(b, dst_ptr, b.wgid_x, rows, 64, tag="dst")
        tile = LdsTile(b, "xpose", rows=16, row_bytes=64, pad_bytes=pad, swizzle=swz, stages=2)

        row = b.V.u32()
        col = b.V.u32()
        col_b = b.V.u32()
        row_b = b.V.u32()
        b.emit(O.v_lshrrev_b32(row, 4, b.tid_x))
        b.emit(O.v_and_b32(col, 15, b.tid_x))
        b.emit(O.v_lshlrev_b32(col_b, 2, col))
        b.emit(O.v_lshlrev_b32(row_b, 2, row))

        # Load stage 1 (verifying non-zero `region.offset` handling) then read transposed.
        val = b.V.f32()
        src_view.load_2d(val, row, col_b, dwords=1)
        b.wait(val)
        tile.write_2d(row, col_b, val, stage=1, bytes_width=4)
        b.wait_queue("lgkmcnt", 0)
        b.barrier()

        tval = b.V.f32()
        tile.read_2d(tval, col, row_b, stage=1, bytes_width=4)
        b.wait(tval)
        dst_view.store_2d(tval, row, col_b, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    kdef = KernelDef(
        f"tile_xpose_{'swz' if use_swizzle else 'pad'}",
        Args(src="ptr", dst="ptr", rows="u32"),
        body,
        wgsize=256,
        target=target,
        workgroup_ids=(True, False, False),
    )
    ck = compile(kdef)
    co = ck.emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co
    assert all(f["severity"] != "Error" for r in audit_code_object(co, target_hint=target) for f in r["findings"])
    assert validate_compiled_regalloc(ck)["status"] == "CHECKED"

    lds = analyze_binary(co)["metrics"]["lds_conflicts"]
    assert lds["total_ds_ops"] == 2
    assert lds["unanalyzed_ds_ops"] == 0
    if use_swizzle:
        assert lds["conflicted_ops"] == 0
        assert lds["max_way_conflict"] == 1
    else:
        assert lds["max_way_conflict"] >= 2

    rng = np.random.default_rng(42)
    src = rng.standard_normal((3, 16, 16)).astype(np.float32)
    dst = np.zeros_like(src)
    ck.emulate(grid=(3, 1, 1), args=(src, dst, 16), check_async=True, async_schedules=2)
    np.testing.assert_array_equal(dst, np.swapaxes(src, 1, 2))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("stride", [12, 132])
def test_buffer_view_dynamic_row_crosses_u24_boundary(target: str, stride: int) -> None:
    first = (1 << 24) - 32

    def body(b: Builder) -> None:
        ptr, = b.load_args()
        # Store the offsets themselves so the test needs only 64 output words.
        matrix = BufferView.from_2d(b, ptr, first + 64, stride, tag="matrix")
        out = BufferView.from_2d(b, ptr, 64, 4, tag="out")
        row = b.V.u32()
        b.emit(O.v_add_u32(row, first, b.tid_x))
        out.store_2d(matrix.addr(row, 4), b.tid_x, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    ck = compile(KernelDef("wide_row", Args(out="ptr"), body, wgsize=64, target=target))
    ck.emit_co()
    out = np.zeros(64, dtype=np.uint32)
    ck.emulate(grid=(1, 1, 1), args=(out,), check_async=True)
    np.testing.assert_array_equal(out, (first + np.arange(64)) * stride + 4)


@pytest.mark.parametrize("offset", [0, 16])
def test_lds_tile_large_stage_does_not_alias_first_stage(offset: int) -> None:
    def body(b: Builder) -> None:
        ptr, = b.load_args()
        out = BufferView.from_2d(b, ptr, 64, 8)
        tile = LdsTile(b, "large", rows=512, row_bytes=128, stages=2)
        addr = tile.addr(b.tid_x)
        other = b.V.u32()
        b.emit(O.v_add_u32(other, 1, b.tid_x))
        tile.write(addr, b.tid_x, stage=0, bytes_width=4)
        tile.write(addr, other, stage=1, bytes_width=4, offset=offset)
        b.wait_queue("lgkmcnt", 0)
        for stage in (0, 1):
            value = b.V.u32()
            # Fold the column into the VGPR on read to check the write immediate independently.
            read_addr = tile.addr(b.tid_x, offset) if stage else addr
            tile.read(value, read_addr, stage=stage, bytes_width=4)
            b.wait(value)
            out.store_2d(value, b.tid_x, stage * 4, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    ck = compile(KernelDef("large_stage", Args(out="ptr"), body, wgsize=64, target="gfx950"))
    co = ck.emit_co()
    assert roundtrip_co(co, target="gfx950").rebuilt == co
    out = np.zeros((64, 2), dtype=np.uint32)
    ck.emulate(grid=(1, 1, 1), args=(out,), check_async=True)
    np.testing.assert_array_equal(out, np.arange(64)[:, None] + [0, 1])


def test_tile_view_validation_guards() -> None:
    def bad_body(b: Builder) -> None:
        with pytest.raises(ValueError, match="combine pad_bytes"):
            LdsTile(b, "bad", rows=16, row_bytes=64, pad_bytes=4, swizzle=Swizzle(3, 2, 6))
        with pytest.raises(ValueError, match="stages"):
            LdsTile(b, "bad2", rows=16, row_bytes=64, stages=0)
        p, = b.load_args()
        with pytest.raises(ValueError, match="row_stride_bytes"):
            BufferView.from_2d(b, p, 16, 0)
        b.endpgm()

    KernelDef("bad_guard", Args(p="ptr"), bad_body, wgsize=64).build_ir()
