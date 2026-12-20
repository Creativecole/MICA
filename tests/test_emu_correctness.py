"""CPU regression probes with known results, independent of thin."""

import numpy as np
import pytest

from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from mica import compile, reencode_text, roundtrip_co
from mica.emu import emulate_co
from tools.run_emu_diff import make_case, compare


def probe(body, target="gfx950"):
    k = compile(build_gemm_v2_lds_mfma(target=target))
    listing = roundtrip_co(k.emit_co())
    code = reencode_text(f"// {target}\n.text\n{body}\ns_endpgm")
    assert len(code) <= len(listing.text)
    image = bytearray(listing.rebuilt)
    image[listing.offset:listing.offset + len(code)] = code
    image[listing.offset + len(code):listing.offset + len(listing.text)] = (
        bytes.fromhex("00009fbf") * ((len(listing.text) - len(code)) // 4)
    )
    return bytes(image), k.name


def launch(body, *, target="gfx950", check_async=True, out=None):
    image, symbol = probe(body, target)
    if out is None:
        out = np.zeros(256, np.uint32)
    x = np.arange(256, dtype=np.uint32)
    emulate_co(image, symbol=symbol, grid=(1, 1, 1), args=(x, x, out, 64, 64, 1, 64),
               check_async=check_async)
    return out


HEADER = """s_load_dwordx2 s[4:5], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
s_waitcnt lgkmcnt(0)
v_lshlrev_b32 v1, 2, v0
"""


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("name", ["vadd", "decode_gemv", "gemm_v2", "gemm_v3"])
def test_async_reference_kernels(target, name):
    case = make_case(name, target, 29)
    out = case.output()
    compile(case.kernel).emulate(grid=case.grid, args=(*case.inputs, out, *case.scalars), check_async=True)
    assert compare(out, case.expected)["passed"]


def test_reverse_wave_replay_preserves_host_on_failure():
    # All waves write different data to the same 64 slots.
    body = HEADER + """v_and_b32 v2, 63, v0
v_lshlrev_b32 v1, 2, v2
global_store_dword v1, v0, s[8:9]"""
    out = np.full(256, 42, dtype=np.uint32)
    with pytest.raises(ValueError, match="async replay differs"):
        launch(body, out=out)
    assert (out == 42).all()


@pytest.mark.parametrize("reverse", [False, True])
def test_async_smem_and_vmem_overlap(reverse):
    load = "s_load_dword s10, s[4:5], 0x0"
    store = "global_store_dword v1, v0, s[4:5]"
    a, b, wait = (store, load, "vmcnt") if reverse else (load, store, "lgkmcnt")
    with pytest.raises(ValueError, match="overlaps pending"):
        launch(HEADER + f"{a}\n{b}")
    launch(HEADER + f"{a}\ns_waitcnt {wait}(0)\n{b}")


@pytest.mark.parametrize("reverse", [False, True])
def test_async_ds_dma_alias_and_disjoint_range(reverse):
    dma = "buffer_load_dword v1, s[4:7], 0 offen lds"
    ds = "ds_read_b32 v3, v1"
    setup = HEADER + """s_mov_b32 s6, 0x400
s_mov_b32 s7, 0x20000
s_mov_b32 m0, 0
s_nop 0
"""
    a, b, wait = (dma, ds, "vmcnt") if reverse else (ds, dma, "lgkmcnt")
    with pytest.raises(ValueError, match="overlaps pending"):
        launch(setup + f"{a}\n{b}")
    launch(setup + f"{a}\ns_waitcnt {wait}(0)\n{b}")
    launch(setup.replace("m0, 0", "m0, 0x400") + f"{a}\n{b}")


@pytest.mark.parametrize("fmt,bits,one", [(0, 8, 56), (1, 8, 60), (2, 6, 8), (3, 6, 12), (4, 4, 2)])
@pytest.mark.parametrize("scaled", [False, True])
def test_mx_all_formats(fmt, bits, one, scaled):
    packed = sum(one << (i * bits) for i in range(32))
    regs = "\n".join(f"v_mov_b32 v{4+i}, 0x{(packed >> (32*i)) & 0xffffffff:x}" for i in range(bits))
    src = f"v[4:{3+bits}]"
    op = "v_mfma_scale" if scaled else "v_mfma"
    sel = ", v12, v13 op_sel:[1,0,0] op_sel_hi:[1,1,0]" if scaled else ""
    fmt_mod = f" cbsz:{fmt} blgp:{fmt}" if fmt else ""
    body = HEADER + f"""{regs}
v_mov_b32 v12, 0x80000000
v_mov_b32 v13, 0x810000
s_nop 15
{op}_f32_16x16x128_f8f6f4 v[16:19], {src}, {src}, 0{sel}{fmt_mod}
s_nop 15
global_store_dword v1, v16, s[8:9]"""
    assert (launch(body).view(np.float32) == (1024 if scaled else 128)).all()


@pytest.mark.parametrize("target,one", [("gfx942", 0x40404040), ("gfx950", 0x3c3c3c3c)])
def test_bf8_dot(target, one):
    body = HEADER + f"""v_mov_b32 v2, {one:#x}
v_mov_b32 v3, v2
s_nop 15
v_mfma_f32_16x16x32_bf8_bf8 v[4:7], v[2:3], v[2:3], 0
s_nop 15
global_store_dword v1, v4, s[8:9]"""
    assert (launch(body, target=target).view(np.float32) == 32).all()


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_store_visibility_changes_without_drain(target):
    store = "global_store_dword v1, v0, s[8:9]"
    load = """global_load_dword v3, v1, s[8:9]
s_waitcnt vmcnt(0)
global_store_dword v1, v3, s[8:9]"""
    with pytest.raises(ValueError, match="async replay differs"):
        launch(HEADER + store + "\n" + load, target=target)
    actual = launch(HEADER + store + "\ns_waitcnt vmcnt(0)\n" + load, target=target)
    np.testing.assert_array_equal(actual, np.arange(256))


@pytest.mark.parametrize("byte", range(4))
def test_mx_scale_byte_and_mixed_widths(byte):
    # Six FP6 registers of E2M3 1.0 times four FP4 registers of E2M1 1.0.
    packed = sum(8 << (6*i) for i in range(32))
    setup = [f"v_mov_b32 v{4+i}, 0x{(packed >> (32*i)) & 0xffffffff:x}" for i in range(6)]
    setup.extend(f"v_mov_b32 v{i}, 0x22222222" for i in range(10, 14))
    lo = " op_sel:[1,0,0]" if byte & 1 else ""
    hi = " op_sel_hi:[1,0,0]" if byte & 2 else ""
    body = HEADER + "\n".join(setup) + f"""
v_mov_b32 v14, 0x8281807f
v_mov_b32 v15, 0x7f
s_nop 15
v_mfma_scale_f32_32x32x64_f8f6f4 v[16:31], v[4:9], v[10:13], 0, v14, v15{lo}{hi} cbsz:2 blgp:4
s_nop 15
global_store_dword v1, v16, s[8:9]"""
    assert (launch(body).view(np.float32) == 64 * 2**byte).all()
