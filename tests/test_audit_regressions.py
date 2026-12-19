"""Control-flow, ABI and modeling regressions found by differential testing."""

import struct
from unittest.mock import Mock

import pytest

from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
from mica import (
    Args,
    CompileError,
    KernelDef,
    Layout,
    Swizzle,
    SwizzledLayout,
    audit_asm,
    audit_code_object,
    compile,
    compute_roofline,
)
from mica.audit import main
from mica import runtime
from mica.runtime import pack_kernargs


@pytest.fixture(params=["gfx942", "gfx950"])
def target(request):
    return request.param


def kinds(text, target):
    report = audit_asm(text, target=target)
    assert report["decoded_ok"], report["decode_note"]
    return {f["kind"] for f in report["findings"]}


@pytest.mark.parametrize("builder", [build_gemm_v2_lds_mfma, build_gemm_v3_swizzle_db])
def test_wave_id_dependency(builder, target):
    for pad in (False, True):
        kernel = compile(builder(target=target), insert_hazards=pad)
        for report in (kernel.audit(), audit_code_object(kernel.emit_co())[0]):
            assert report["decoded_ok"]
            missing = any(
                "VALU_WRITE_VGPR_TO_READLANE" in f["message"]
                for f in report["findings"]
            )
            assert missing != pad


def test_readlane_only_on_dependency(target):
    first = "v_lshrrev_b32 v3, 6, v0\n"
    read = "v_readfirstlane_b32_e32 s5, v3"
    assert "Hazard" in kinds(first + read, target)
    assert not kinds(first + "s_nop 0\n" + read, target)
    assert not kinds(first + read.replace("v3", "v1"), target)


@pytest.mark.parametrize("reg", ["v4", "v5"])
def test_mutually_exclusive_loads(target, reg):
    text = f"""v_mov_b32 v4, 0
v_mov_b32 v5, 0
s_cbranch_scc0 .Lother
buffer_load_dword v4, v0, s[8:11], 0 offen
s_branch .Ljoin
.Lother:
buffer_load_dword v5, v0, s[8:11], 0 offen
.Ljoin:
s_waitcnt vmcnt(1)
v_mov_b32 v7, {reg}
s_endpgm"""
    assert "WaitCount" in kinds(text, target)
    assert not kinds(text.replace("vmcnt(1)", "vmcnt(0)"), target)


def test_unordered_smem(target):
    def body(b):
        x, y = b.load_arg("x"), b.load_arg("y")
        b.wait(x)
        b.emit("s_add_u32", dsts=[x], srcs=[x, 1])
        b.wait(y)
        b.endpgm()

    asm = compile(KernelDef("smem", Args(x="u32", y="u32"), body, target=target)).asm
    assert "lgkmcnt(0)" in asm
    assert "WaitCount" in kinds(asm.replace("lgkmcnt(0)", "lgkmcnt(1)", 1), target)


def test_numeric_branch_and_skipped_nop(target):
    text = "s_load_dword s4, s[0:1], 0\ns_branch 0\ns_mov_b32 s5, s4"
    assert "WaitCount" in kinds(text, target)
    assert "WaitCount" in kinds(
        text.replace("s_branch 0", "s_branch 2\ns_load_dword s8, s[0:1], 0"), target
    )
    text = "v_add_u32 v10, v1, v2\ns_branch .Luse\ns_nop 5\n.Luse:\nv_mov_b32_dpp v11, v10 row_shl:1"
    assert "Hazard" in kinds(text, target)
    assert not kinds(text.replace("s_branch .Luse", "s_nop 0"), target)


@pytest.mark.parametrize(
    "line",
    [
        "bad_instruction v0",
        "s_branch .Lmissing",
        "s_branch 1\ns_load_dword s8, s[0:1], 0",
    ],
)
def test_incomplete_strict(tmp_path, line):
    path = tmp_path / "test.s"
    path.write_text(line + "\ns_endpgm\n")
    assert main([str(path), "--strict"]) == 2


def test_high_product_must_reach_carry(target):
    text = "s_mul_i32 s61, s5, s72\ns_mul_hi_u32 s62, s5, s72\ns_add_u32 s24, s61, s24\ns_addc_u32 s25, s62, s25"
    assert not kinds(text, target)
    for broken in [
        text.replace("s62, s5", "s62, s6"),
        text.replace("s25, s62", "s25, 0"),
        text.replace("s_add_u32", "s_mov_b32 s62, 1\ns_add_u32"),
    ]:
        assert "AddrOverflow32" in kinds(broken, target)


def test_barrier_bypass(target):
    def body(b):
        tile = b.alloc_lds("tile", 1024)
        b.ds_write(b.tid_x, b.tid_x, tile, bytes_width=4)
        b.wait_lds(tile)
        b.emit("s_cbranch_scc0", srcs=[".Lread"])
        b.barrier()
        b.label(".Lread")
        b.ds_read(b.v("x"), b.tid_x, tile, bytes_width=4)
        b.endpgm()

    with pytest.raises(CompileError, match="LdsRace"):
        compile(KernelDef("bypass", Args(), body, target=target))


def test_packing_uses_declared_types():
    specs = [s.to_ir() for s in Args(x="f32", n="u32", k="i64").specs]
    assert pack_kernargs(specs, dict(x=1, n=2, k=-1)) == struct.pack("<fIq", 1.0, 2, -1)
    for n in [-1, 1 << 32, 1.0]:
        with pytest.raises((TypeError, ValueError)):
            pack_kernargs(specs, dict(x=1, n=n, k=0))


def test_swizzled_span_and_aliases():
    layout = Layout.row_major(2)
    assert SwizzledLayout(layout, Swizzle(1, 3, 1)).bytes_required() == 12
    with pytest.raises(ValueError):
        Swizzle(1, 1, 1)
    with pytest.raises(ValueError):
        SwizzledLayout(Layout((2,), (0,)), Swizzle(1, 3, 1))


def test_mixed_precision_bytes():
    assert compute_roofline("v3", 128, 128, 128, 1).arithmetic_intensity == 32
    assert (
        compute_roofline("bf16", 128, 128, 128, 1, output_bytes=2).arithmetic_intensity
        == 128 / 3
    )


def test_hip_cleanup(monkeypatch):
    hip = Mock()

    def create(ptr, *args):
        ptr._obj.value = 1
        return 0

    hip.hipModuleLoadData.side_effect = create
    hip.hipModuleGetFunction.side_effect = create
    hip.hipModuleUnload.return_value = hip.hipDeviceSynchronize.return_value = 0
    hip.hipEventCreate.side_effect = [0, 1]
    monkeypatch.setattr(runtime, "_load_hip", lambda: hip)
    with pytest.raises(runtime.HipRuntimeError, match="hipEventCreate"):
        with runtime.HipModule(b"", "test", 64) as module:
            module.time_ms((1, 1, 1), b"", warmup=0)
    module.close()
    hip.hipModuleUnload.assert_called_once()
    hip.hipEventDestroy.assert_called_once()


def test_immediate_wait_and_invalid_counter(target):
    code = "s_load_dword s4, s[0:1], 0\ns_waitcnt 0\ns_mov_b32 s5, s4"
    assert not kinds(code, target)
    assert not audit_asm("s_waitcnt lgkmcnt(16)", target=target)["decoded_ok"]


def test_partial_wait_at_join_in_compiler(target):
    def body(b):
        x, y = b.v("x"), b.v("y")
        b.emit("v_mov_b32", dsts=[x], srcs=[0])
        b.emit("s_cbranch_scc0", srcs=[".Lright"])
        b.emit(
            "buffer_load_dword",
            dsts=[x],
            srcs=[b.tid_x, b.srsrc("r1"), 0],
            mods=[{"Flag": "offen"}],
        )
        b.emit("s_branch", srcs=[".Ljoin"])
        b.label(".Lright")
        b.emit(
            "buffer_load_dword",
            dsts=[y],
            srcs=[b.tid_x, b.srsrc("r2"), 0],
            mods=[{"Flag": "offen"}],
        )
        b.label(".Ljoin")
        b.wait(x)
        b.emit("v_add_u32", dsts=[x], srcs=[1, x])
        b.endpgm()

    kernel = compile(KernelDef("merge", Args(), body, target=target))
    assert "vmcnt(0)" in kernel.asm and "vmcnt(1)" not in kernel.asm
    assert not kinds(kernel.asm, target)
