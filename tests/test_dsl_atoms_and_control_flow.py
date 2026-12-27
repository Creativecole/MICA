"""End-to-end tests for MICA DSL ergonomics:

- Structured scalar control flow (`b.when`/`elif_`/`otherwise`, `b.for_range`, `b.exit_when`)
- Scoped LDS `b.lds_union()` / `b.lds_struct()` with epoch-aware `LdsRace` verification
- Lazy `AddrExpr` & `LdsPointer` constant hardware `offset:` folding and swizzle checks
- Hardware-exact `MFMAAtom` + `CooperativeCopy2D` + `interleave` authoring BF16 GEMM
"""

from __future__ import annotations

import numpy as np
import pytest

from mica import (
    Args,
    BufferView,
    CompileError,
    CooperativeCopy2D,
    KernelDef,
    LdsTile,
    MFMAAtom,
    MFMA_16X16X32_BF16,
    O,
    Swizzle,
    analyze_lds_banks,
    audit_code_object,
    compile,
    interleave,
    roundtrip_co,
)
from mica.dsl import Builder
from mica.verify_regalloc import validate_compiled_regalloc

TARGETS = ("gfx942", "gfx950")


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def _bf16_u16_to_f32(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("target", TARGETS)
def test_when_elif_otherwise_nested_and_exit_when(target: str) -> None:
    """Tests `b.when` / `elif_` (direct & lambda) / `otherwise`, nesting, and `b.exit_when`."""
    args = Args(out="ptr", mode="u32", flag="u32")

    def body(b: Builder) -> None:
        out_p = b.load_arg("out")
        mode = b.load_arg("mode")
        flag = b.load_arg("flag")
        b.wait(out_p, mode, flag)

        out_view = BufferView.from_2d(b, out_p, rows=1, row_stride_bytes=256, tag="out")
        res = b.V.u32(0)

        # Early exit: leaves out untouched when mode == 99.
        b.exit_when(mode.eq(99), ".L_early_exit")

        with b.when(mode.eq(0)):
            with b.when(flag.eq(1)):
                b.emit(O.v_mov_b32(res, 11))
            with b.otherwise():
                b.emit(O.v_mov_b32(res, 10))
        with b.elif_(mode.eq(1)):
            b.emit(O.v_mov_b32(res, 20))
        with b.elif_(lambda: (mode + 1).eq(3)):
            b.emit(O.v_mov_b32(res, 30))
        with b.otherwise():
            b.emit(O.v_mov_b32(res, 40))

        lane_b = b.V.u32()
        b.emit(O.v_lshlrev_b32(lane_b, 2, b.tid_x))
        out_view.store(res, lane_b, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.label(".L_early_exit")
        b.endpgm()

    k = compile(KernelDef("test_when_chain", args, body, wgsize=64, target=target))
    co = k.emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co
    assert not [f for r in audit_code_object(co, target_hint=target) for f in r["findings"] if f["severity"] == "Error"]
    assert validate_compiled_regalloc(k)["status"] == "CHECKED"

    cases = [
        (0, 0, 10),
        (0, 1, 11),
        (1, 0, 20),
        (2, 0, 30),
        (7, 1, 40),
        (99, 0, 777),
    ]
    for mode_v, flag_v, expected in cases:
        out = np.full(64, 777, dtype=np.uint32)
        k.emulate(grid=(1, 1, 1), args=[out, mode_v, flag_v])
        assert np.all(out == expected), f"target={target} mode={mode_v} flag={flag_v} got {out[0]}"


@pytest.mark.parametrize("target", TARGETS)
def test_for_range_break_continue_and_skip_zero(target: str) -> None:
    """Tests `b.for_range` induction index, `continue_when`, `break_when`, and `skip_zero`."""
    args = Args(out="ptr", n="u32", skip_i="u32", stop_i="u32")

    def body(b: Builder) -> None:
        out_p = b.load_arg("out")
        n = b.load_arg("n")
        skip_i = b.load_arg("skip_i")
        stop_i = b.load_arg("stop_i")
        b.wait(out_p, n, skip_i, stop_i)

        out_view = BufferView.from_2d(b, out_p, rows=1, row_stride_bytes=256, tag="out")
        acc = b.S.u32(0)

        with b.for_range(n, start=0, step=1, skip_zero=True, name="sum") as loop:
            loop.break_when(loop.i.eq(stop_i))
            loop.continue_when(loop.i.eq(skip_i))
            b.emit("s_add_u32", dsts=[acc], srcs=[acc, loop.i])

        v_acc = b.V.u32()
        b.emit(O.v_mov_b32(v_acc, acc))
        lane_b = b.V.u32()
        b.emit(O.v_lshlrev_b32(lane_b, 2, b.tid_x))
        out_view.store(v_acc, lane_b, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    k = compile(KernelDef("test_for_range", args, body, wgsize=64, target=target))
    co = k.emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co
    assert validate_compiled_regalloc(k)["status"] == "CHECKED"

    for n_v, skip_v, stop_v, expected in [
        (0, 99, 99, 0),
        (5, 99, 99, 10),
        (10, 3, 7, 18),  # 0+1+2+4+5+6
        (10, 0, 1, 0),
    ]:
        out = np.zeros(64, dtype=np.uint32)
        k.emulate(grid=(1, 1, 1), args=[out, n_v, skip_v, stop_v])
        assert np.all(out == expected), f"n={n_v} skip={skip_v} stop={stop_v} got {out[0]}"


@pytest.mark.parametrize("target", TARGETS)
def test_lds_union_memory_reuse_and_epoch_race_detection(target: str) -> None:
    """Verifies `b.lds_union()` / `b.lds_struct()` byte reuse and cross-arm `LdsRace` checks."""
    args = Args(inp="ptr", out="ptr")

    def build_union_kernel(*, with_barrier: bool) -> KernelDef:
        def body(b: Builder) -> None:
            inp_p = b.load_arg("inp")
            out_p = b.load_arg("out")
            b.wait(inp_p, out_p)

            in_v = BufferView.from_2d(b, inp_p, rows=1, row_stride_bytes=512, tag="in")
            out_v = BufferView.from_2d(b, out_p, rows=1, row_stride_bytes=512, tag="out")

            with b.lds_union(align=16):
                # Multi-stage LdsTile inside union uses `lds_struct` so stages are sequential:
                # stage 0: [0, 1024), stage 1: [1024, 2048) -> arm size = 2048 B.
                tile_a = LdsTile(b, "tile_a", rows=16, row_bytes=64, stages=2)
                # Second arm overlaps [0, 2048) -> total LDS stays 2048 B (not 4096 B).
                tile_epi = LdsTile(b, "tile_epi", rows=16, row_bytes=128, stages=1)

            assert tile_a.region(0).offset == 0
            assert tile_a.region(1).offset == 1024
            assert tile_epi.region(0).offset == 0

            byte_off = b.V.u32()
            b.emit(O.v_lshlrev_b32(byte_off, 2, b.tid_x))
            val = b.V.u32()
            in_v.load(val, byte_off, dwords=1)
            b.wait(val)

            # Epoch 1: write tile_a stage 0, sync, read back from neighbor lane.
            tile_a.write(byte_off, val, stage=0, bytes_width=4)
            b.wait_queue("lgkmcnt", 0)
            if with_barrier:
                b.barrier()

            # Epoch 2: reuse overlapping tile_epi (race if barrier omitted!).
            read_v = b.V.u32()
            tile_epi.read(read_v, byte_off, stage=0, bytes_width=4)
            b.wait_queue("lgkmcnt", 0)
            if with_barrier:
                b.barrier()

            out_v.store(read_v, byte_off, dwords=1)
            b.wait_queue("vmcnt", 0)
            b.endpgm()

        return KernelDef(
            f"test_lds_union_{'ok' if with_barrier else 'race'}",
            args,
            body,
            wgsize=128,
            target=target,
        )

    # 1. Valid barrier-separated union compiles with reused 2048 B LDS and passes async replay.
    ok_def = build_union_kernel(with_barrier=True)
    ir = ok_def.build_ir()
    assert ir["lds_bytes"] == 2048
    k = compile(ok_def)
    assert k.manifest["lds_bytes"] == 2048
    co = k.emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co

    inp = np.arange(128, dtype=np.uint32) * 3 + 7
    out = np.zeros(128, dtype=np.uint32)
    k.emulate(grid=(1, 1, 1), args=[inp, out], check_async=True)
    np.testing.assert_array_equal(out, inp)

    # 2. Missing barrier across overlapping union arms MUST be rejected with LdsRace.
    with pytest.raises(CompileError, match="LdsRace|LDS race"):
        compile(build_union_kernel(with_barrier=False))

    # 3. Disjoint sub-regions inside `lds_struct` inside `lds_union` compile without barrier.
    def disjoint_body(b: Builder) -> None:
        inp_p = b.load_arg("inp")
        out_p = b.load_arg("out")
        b.wait(inp_p, out_p)
        in_v = BufferView.from_2d(b, inp_p, rows=1, row_stride_bytes=512, tag="in")
        out_v = BufferView.from_2d(b, out_p, rows=1, row_stride_bytes=512, tag="out")
        with b.lds_union():
            with b.lds_struct():
                r0 = b.alloc_lds("r0", 512)
                r1 = b.alloc_lds("r1", 512)
        assert r0.offset == 0 and r1.offset == 512
        byte_off = b.V.u32()
        b.emit(O.v_lshlrev_b32(byte_off, 2, b.tid_x))
        val = b.V.u32()
        in_v.load(val, byte_off, dwords=1)
        b.wait(val)
        b.emit(O.ds_write(byte_off, val, r0, bytes_width=4, offset=r0.offset))
        b.emit(O.ds_write(byte_off, val, r1, bytes_width=4, offset=r1.offset))
        b.wait_queue("lgkmcnt", 0)
        b.barrier()
        got = b.V.u32()
        b.emit(O.ds_read(got, byte_off, r1, bytes_width=4, offset=r1.offset))
        b.wait_queue("lgkmcnt", 0)
        out_v.store(got, byte_off, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    k_dis = compile(KernelDef("test_lds_struct_disjoint", args, disjoint_body, wgsize=128, target=target))
    assert k_dis.manifest["lds_bytes"] == 1024


@pytest.mark.parametrize("target", TARGETS)
def test_addr_expr_and_lds_pointer_offset_folding(target: str) -> None:
    """Verifies constant `offset:` folding on `AddrExpr` and `LdsPointer`, plus swizzle guards."""
    args = Args(inp="ptr", out="ptr")

    def body(b: Builder) -> None:
        inp_p = b.load_arg("inp")
        out_p = b.load_arg("out")
        b.wait(inp_p, out_p)

        # Row stride = 256 B (64 u32s). 20 rows -> 5120 B (tests both <= 4095 and > 4095 spill).
        in_v = BufferView.from_2d(b, inp_p, rows=20, row_stride_bytes=256, tag="in")
        out_v = BufferView.from_2d(b, out_p, rows=1, row_stride_bytes=256, tag="out")

        lane_b = b.V.u32()
        b.emit(O.v_lshlrev_b32(lane_b, 2, b.tid_x))
        base_ptr = in_v.addr_expr(0, lane_b)
        v0 = b.V.u32()
        v1 = b.V.u32()
        v2 = b.V.u32()
        # Folds directly into MUBUF `offset:256` and `offset:512`; +4096 spills cleanly into `v_add_u32`.
        in_v.load(v0, base_ptr + 256, dwords=1)
        in_v.load(v1, base_ptr + 512, dwords=1)
        in_v.load(v2, base_ptr + 4096, dwords=1)
        b.wait(v0, v1, v2)

        tile = LdsTile(b, "buf", rows=4, row_bytes=256)
        lptr = tile.pointer(0, lane_b)
        tile.write(lptr.at(1, 0), v0, bytes_width=4)
        tile.write(lptr.at(2, 0), v1, bytes_width=4)
        b.wait_queue("lgkmcnt", 0)
        b.barrier()

        r0 = b.V.u32()
        r1 = b.V.u32()
        tile.read(r0, lptr.at(1, 0), bytes_width=4)
        tile.read(r1, lptr.at(2, 0), bytes_width=4)
        b.wait_queue("lgkmcnt", 0)

        s01 = b.V.u32()
        s012 = b.V.u32()
        b.emit(O.v_add_u32(s01, r0, r1))
        b.emit(O.v_add_u32(s012, s01, v2))
        out_v.store(s012, lane_b, dwords=1)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    k = compile(KernelDef("test_addr_folding", args, body, wgsize=64, target=target))
    assert "offset:256" in k.asm
    assert "offset:512" in k.asm
    co = k.emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co

    inp = np.arange(20 * 64, dtype=np.uint32).reshape(20, 64)
    out = np.zeros(64, dtype=np.uint32)
    k.emulate(grid=(1, 1, 1), args=[inp, out], check_async=True)
    np.testing.assert_array_equal(out, inp[1] + inp[2] + inp[16])

    # Swizzle guard checks on LdsPointer.at():
    b_sw = Builder("sw_check", Args(), target=target, wgsize=64)
    sw_tile = LdsTile(b_sw, "sw", rows=32, row_bytes=64, swizzle=Swizzle(bits=3, base=4, shift=7))
    other_tile = LdsTile(b_sw, "other", rows=4, row_bytes=64)
    p = sw_tile.pointer(b_sw.tid_x, 0)
    # 16 rows * 64 B = 1024 B = swizzle period (1 << 10) -> allowed!
    assert p.at(16, 0).const_offset == 1024
    # 1 row * 64 B = 64 B breaks swizzle period -> ValueError!
    with pytest.raises(ValueError, match="crosses swizzle"):
        p.at(1, 0)
    with pytest.raises(ValueError, match="belongs to tile"):
        other_tile.read(b_sw.V.u32(), p, bytes_width=4)


@pytest.mark.parametrize("target", TARGETS)
def test_bf16_gemm_authored_with_mfma_atom_and_cooperative_copy(target: str) -> None:
    """End-to-end 64x64x64 BF16 GEMM (`C = A @ B.T`) authored with MFMAAtom + CooperativeCopy2D."""
    tile_m, tile_n, tile_k = 64, 64, 32
    wgsize = 256  # 4 waves (2x2), each wave computes 32x32 via 2x2 MFMA 16x16 tiles.
    atom = MFMAAtom.for_target("bf16", target=target, m=16)
    k_substeps = tile_k // atom.k
    assert k_substeps == (2 if target == "gfx942" else 1)

    copy_a = CooperativeCopy2D(tile_rows=tile_m, tile_cols_bytes=tile_k * 2, wgsize=wgsize, load_bytes=8)
    copy_b = CooperativeCopy2D(tile_rows=tile_n, tile_cols_bytes=tile_k * 2, wgsize=wgsize, load_bytes=8)
    assert copy_a.chunks == 2 and copy_b.chunks == 2

    args = Args(A="ptr", B="ptr", C="ptr", K="u32")
    # 64 B row = 16 banks (row&1 selects bank half 0/16):
    # - gfx942 ds_read_b64  (16 lanes/phase): Swizzle(3, 3, 7) gives 1-way across all 16 rows.
    # - gfx950 ds_read_b128 (8 lanes/phase):  Swizzle(2, 4, 7) gives 1-way across all 8 rows.
    lds_swizzle = Swizzle(bits=3, base=3, shift=7) if target == "gfx942" else Swizzle(bits=2, base=4, shift=7)

    def body(b: Builder) -> None:
        a_p = b.load_arg("A")
        b_p = b.load_arg("B")
        c_p = b.load_arg("C")
        k_dim = b.load_arg("K")
        b.wait(a_p, b_p, c_p, k_dim)

        k_bytes_s = b.S.u32()
        b.emit("s_lshl_b32", dsts=[k_bytes_s], srcs=[k_dim, 1])
        k_tiles = b.S.u32()
        b.emit("s_lshr_b32", dsts=[k_tiles], srcs=[k_dim, 5])  # K // 32

        a_view = BufferView.from_2d(b, a_p, rows=tile_m, row_stride_bytes=k_bytes_s, tag="A")
        b_view = BufferView.from_2d(b, b_p, rows=tile_n, row_stride_bytes=k_bytes_s, tag="B")
        c_view = BufferView.from_2d(b, c_p, rows=tile_m, row_stride_bytes=tile_n * 4, tag="C")

        tile_a = LdsTile(b, "la", rows=tile_m, row_bytes=tile_k * 2, swizzle=lds_swizzle)
        tile_b = LdsTile(b, "lb", rows=tile_n, row_bytes=tile_k * 2, swizzle=lds_swizzle)

        cp = copy_a.thread_coords(b, prefix="cp")
        wave_id = b.V.u32()
        b.emit(O.v_lshrrev_b32(wave_id, 6, b.tid_x))
        wm = b.V.u32()
        wn = b.V.u32()
        b.emit(O.v_lshrrev_b32(wm, 1, wave_id))  # 0 or 1 -> 32 rows each
        b.emit(O.v_and_b32(wn, 1, wave_id))      # 0 or 1 -> 32 cols each
        wm_off = b.V.u32()
        wn_off = b.V.u32()
        b.emit(O.v_lshlrev_b32(wm_off, 5, wm))   # wm * 32
        b.emit(O.v_lshlrev_b32(wn_off, 5, wn))   # wn * 32

        mc = atom.lane_coords(b, prefix="m")
        accs = [[atom.alloc_acc(b, f"acc_{r}_{c}", file="A", zero=True) for c in range(2)] for r in range(2)]

        # Precompute wave-local A/B LDS addresses per (subtile, k_substep).
        a_lds_addrs = []
        b_lds_addrs = []
        for sub in range(k_substeps):
            sub_k_b = sub * atom.k_bytes
            a_col = mc.k_off_bytes if sub_k_b == 0 else (mc.k_off_bytes + sub_k_b)
            a_sub = [tile_a.addr(wm_off + mc.row + r * 16, a_col) for r in range(2)]
            b_sub = [tile_b.addr(wn_off + mc.row + c * 16, a_col) for c in range(2)]
            a_lds_addrs.append(a_sub)
            b_lds_addrs.append(b_sub)

        with b.for_range(k_tiles, start=0, step=tile_k * 2, name="k") as kloop:
            a_regs = copy_a.load_global_to_regs(b, a_view, cp, col_base_bytes=0, soffset=kloop.i, tag="ga")
            b_regs = copy_b.load_global_to_regs(b, b_view, cp, col_base_bytes=0, soffset=kloop.i, tag="gb")
            b.wait(*a_regs, *b_regs)

            copy_a.store_regs_to_lds(b, tile_a, cp, a_regs)
            copy_b.store_regs_to_lds(b, tile_b, cp, b_regs)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()

            for sub in range(k_substeps):
                a_frags = [b.v(f"af_{sub}_{r}", dwords=atom.a_dwords, align=atom.a_dwords) for r in range(2)]
                b_frags = [b.v(f"bf_{sub}_{c}", dwords=atom.b_dwords, align=atom.b_dwords) for c in range(2)]
                interleave(
                    [
                        lambda idx=idx: tile_a.read(a_frags[idx], a_lds_addrs[sub][idx], bytes_width=atom.a_bytes)
                        for idx in range(2)
                    ],
                    [
                        lambda idx=idx: tile_b.read(b_frags[idx], b_lds_addrs[sub][idx], bytes_width=atom.b_bytes)
                        for idx in range(2)
                    ],
                )
                b.wait_queue("lgkmcnt", 0)

                for r in range(2):
                    for c in range(2):
                        atom.emit(b, accs[r][c], a_frags[r], b_frags[c])

            b.barrier()

        # Store 2x2 MFMA tiles (C[row = wm*32 + r*16 + 4*g + t, col = wn*32 + c*16 + lane%16]).
        for r in range(2):
            for t in range(4):
                out_row = wm_off + mc.acc_row0 + (r * 16 + t)
                for c in range(2):
                    out_col_b = (wn_off + mc.row + c * 16) << 2
                    val = b.V.f32()
                    b.emit("v_accvgpr_read_b32", dsts=[val], srcs=[accs[r][c].slice(t, 1)])
                    c_view.store_2d(val, out_row, out_col_b, dwords=1)

        b.wait_queue("vmcnt", 0)
        b.endpgm()

    k = compile(KernelDef(f"dsl_gemm_bf16_{target}", args, body, wgsize=wgsize, target=target))
    co = k.emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co
    assert not [f for r in audit_code_object(co, target_hint=target) for f in r["findings"] if f["severity"] == "Error"]
    assert validate_compiled_regalloc(k)["status"] == "CHECKED"

    # Verify the Swizzle(2, 4, 6) LDS layout produces zero bank conflicts across Wave64 MFMA reads!
    lane_offs = [lds_swizzle((lane % 16) * (tile_k * 2) + (lane // 16) * atom.a_bytes) for lane in range(64)]
    bank_rep = analyze_lds_banks(lane_offs, access_bytes=atom.a_bytes)
    assert bank_rep.conflict_free and bank_rep.max_way_conflict == 1, f"expected conflict-free swizzled LDS, got {bank_rep}"

    rng = np.random.default_rng(42)
    a_f32 = rng.uniform(-1.0, 1.0, size=(tile_m, 64)).astype(np.float32)
    b_f32 = rng.uniform(-1.0, 1.0, size=(tile_n, 64)).astype(np.float32)
    a_bf16 = _f32_to_bf16_u16(a_f32)
    b_bf16 = _f32_to_bf16_u16(b_f32)
    ref = _bf16_u16_to_f32(a_bf16) @ _bf16_u16_to_f32(b_bf16).T
    out = np.zeros((tile_m, tile_n), dtype=np.float32)

    k.emulate(grid=(1, 1, 1), args=[a_bf16, b_bf16, out, 64], check_async=True)
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_atoms_copy_interleave_and_control_flow_validation() -> None:
    """Tests construction-time geometry, target, fragment width, and `elif_` guard checks."""
    # Zero-chunk CooperativeCopy2D must fail immediately at construction.
    with pytest.raises(ValueError, match="multiple of rows_per_chunk"):
        CooperativeCopy2D(tile_rows=32, tile_cols_bytes=64, wgsize=256, load_bytes=16)

    # Target incompatibility check on MFMAAtom.emit.
    b942 = Builder("bad_mfma", Args(), target="gfx942", wgsize=64)
    acc = b942.a("acc", dwords=4, align=4)
    a4 = b942.v("a4", dwords=4, align=4)
    b4 = b942.v("b4", dwords=4, align=4)
    with pytest.raises(ValueError, match="requires target"):
        MFMA_16X16X32_BF16.emit(b942, acc, a4, b4)

    # Fragment width mismatch check.
    atom942 = MFMAAtom.for_target("bf16", target="gfx942", m=16)
    with pytest.raises(ValueError, match="expects 2-dword A frag"):
        atom942.emit(b942, acc, a4, b942.v("b2", dwords=2, align=2))

    # interleave helper executes all thunks in evenly interleaved order.
    trace: list[str] = []
    interleave(
        [lambda s=s: trace.append(s) for s in ("a0", "a1", "a2")],
        [lambda s=s: trace.append(s) for s in ("b0",)],
    )
    assert trace == ["a0", "b0", "a1", "a2"]
    trace2: list[int] = []
    interleave([], [lambda x=x: trace2.append(x) for x in (1, 2)])
    assert trace2 == [1, 2]

    # Orphan `elif_` / `otherwise` raises RuntimeError.
    with pytest.raises(RuntimeError, match="must immediately follow"):
        with b942.elif_(b942.S.u32(1).eq(1)):
            pass
    with pytest.raises(RuntimeError, match="must immediately follow"):
        with b942.otherwise():
            pass

    # b.V.f32(1) coerces int to float 1.0, and priority validates `restore` upfront.
    b_f = Builder("f32_init_and_prio", Args(), target="gfx942", wgsize=64)
    v_one = b_f.V.f32(1)
    assert v_one.dtype == "f32"
    assert b_f._instrs[0]["srcs"] == [{"Float": "1.0"}]
    with pytest.raises(ValueError, match="restore level"):
        with b_f.priority(1, restore=4):
            pass

    # MFMA_16X16X128_FP4 has 4-dword A/B fragments, 64-byte K, and requires scale_a/scale_b.
    from mica import MFMA_16X16X128_FP4
    assert MFMA_16X16X128_FP4.a_dwords == 4
    assert MFMA_16X16X128_FP4.b_dwords == 4
    assert MFMA_16X16X128_FP4.k_bytes == 64
    b950 = Builder("fp4_atom", Args(), target="gfx950", wgsize=64)
    acc4 = MFMA_16X16X128_FP4.alloc_acc(b950, "acc", file="A")
    af4 = b950.v("af", dwords=4, align=4)
    bf4 = b950.v("bf", dwords=4, align=4)
    sa = b950.V.u32(127)
    sb = b950.V.u32(127)
    with pytest.raises(ValueError, match="scale_a and scale_b"):
        MFMA_16X16X128_FP4.emit(b950, acc4, af4, bf4)
    MFMA_16X16X128_FP4.emit(b950, acc4, af4, bf4, scale_a=sa, scale_b=sb)
    assert b950._instrs[-1]["mnemonic"] == "v_mfma_scale_f32_16x16x128_f8f6f4"

    # wg_reduce_sum inside lds_union arms allocates distinct region names despite identical cursor offset.
    from mica.primitives import wg_reduce_sum
    b_red = Builder("red_union", Args(), target="gfx942", wgsize=128)
    x = b_red.V.f32(1.0)
    with b_red.lds_union():
        wg_reduce_sum(b_red, x)
        wg_reduce_sum(b_red, x)
    assert len(b_red._lds_regions) == 2
    assert len(set(b_red._lds_regions)) == 2
