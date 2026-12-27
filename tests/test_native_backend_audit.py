"""LLVM 22/24 differential and ELF64 compliance tests for native backend audit fixes."""

import json
import re
import struct
import subprocess

import pytest

from kernels.vadd import build_vadd
from mica import _native, audit_code_object, compile, reencode_text
from test_code_objects import sections
from tests._llvm import mc_command, require_tool


def _llvm_encode(mc: str, target: str, asm: str) -> bytes:
    out = subprocess.check_output(
        [*mc_command(mc, target), "--show-encoding"],
        input=asm + "\n",
        text=True,
    )
    m = re.search(r"encoding:\s*\[([^\]]+)\]", out)
    assert m, f"no encoding found in llvm-mc output for {asm!r}:\n{out}"
    return bytes(int(tok.strip(), 16) for tok in m.group(1).split(","))


def _native_encode(target: str, asm: str) -> bytes:
    # Reuse a valid compiled artifact shell and substitute the single instruction into `.asm`.
    base = compile(build_vadd(target=target))
    artifact = json.loads(base._artifact_json)
    artifact["asm"] = f".text\n\t{asm}\n"
    co = bytes(_native.emit_code_object_bytes(json.dumps(artifact)))
    return sections(co)[".text"][2]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "asm",
    [
        "v_mov_b32_dpp v0, v1 quad_perm:[1,2,3,0] bound_ctrl:0",
        "v_mov_b32_sdwa v0, v1 dst_sel:DWORD src0_sel:WORD_0",
        "v_madmk_f16 v0, v1, 0.5, v2",
        "v_madak_f16 v0, v1, v2, 1.5",
        "v_ceil_f16_e32 v0, 1.5",
        "v_add_f16_e32 v0, 1.5, v1",
        "v_cmp_lt_f16_e32 vcc, 1.5, v1",
        "v_add_co_u32_e32 v0, vcc, v1, v2",
        "v_addc_co_u32_e32 v0, vcc, v1, v2, vcc",
        "v_pk_add_f16 v0, v1, v2 clamp",
        "v_div_scale_f32 v0, s[4:5], -v1, v2, v3 mul:2",
        "v_cvt_sr_fp8_f32 v0, v1, v2 op_sel:[0,0,1]",
        "s_load_dword s4, s[0:1], s2 offset:0",
        "s_endpgm 1",
        "s_mov_b32 ttmp0, src_shared_limit",
        "tbuffer_load_format_x v0, v1, s[4:7], 0 format:[BUF_DATA_FORMAT_INVALID,BUF_NUM_FORMAT_UNORM] offen",
    ],
)
def test_native_encoder_matches_llvm_on_audit_fixes(target, asm):
    mc = require_tool("llvm-mc")
    expected = _llvm_encode(mc, target, asm)
    actual = _native_encode(target, asm)
    assert actual == expected, f"{target} {asm}: native={actual.hex()} llvm={expected.hex()}"
    # Roundtrip check for canonical instructions (excluding non-canonical s_endpgm immediate).
    if asm != "s_endpgm 1":
        decoded = _native.decode_machine_bytes(expected, target)
        assert len(decoded) == 1
        reencoded = reencode_text(f"// {target}\n.text\n\t{decoded[0][2]}\n")
        assert reencoded == expected, f"roundtrip mismatch: {asm} -> {decoded[0][2]}"


def test_gfx950_permlane_swap_fi_matches_llvm():
    mc = require_tool("llvm-mc")
    asm = "v_permlane16_swap_b32 v0, v1 bound_ctrl:0 fi:1"
    expected = _llvm_encode(mc, "gfx950", asm)
    actual = _native_encode("gfx950", asm)
    assert actual == expected
    decoded = _native.decode_machine_bytes(expected, "gfx950")
    assert len(decoded) == 1
    assert reencode_text(f"// gfx950\n.text\n\t{decoded[0][2]}\n") == expected


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_native_elf_passes_llvm_readobj_dynamic_and_notes(target, tmp_path):
    readobj = require_tool("llvm-readobj")
    co_path = tmp_path / f"vadd_{target}.co"
    compile(build_vadd(target=target)).save_co(co_path)
    out = subprocess.check_output(
        [
            readobj,
            "--file-headers",
            "--program-headers",
            "--dynamic-table",
            "--dyn-symbols",
            "--hash-table",
            "--notes",
            str(co_path),
        ],
        text=True,
    )
    assert "Type: SharedObject (0x3)" in out
    assert "Machine: EM_AMDGPU (0xE0)" in out
    assert "PT_PHDR" in out
    assert "PT_DYNAMIC" in out
    assert "PT_NOTE" in out
    assert "STV_PROTECTED" in out
    assert "NT_AMDGPU_METADATA" in out
    assert "amdhsa.kernels:" in out


def test_audit_code_object_unbundles_without_target_hint():
    from array import array
    from mica.emu import emulate_co

    payload = compile(build_vadd(target="gfx942")).emit_co()
    name = b"hipv4-amdgcn-amd-amdhsa--gfx942:xnack-"
    header = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack(
        "<QQQQ", 1, 56 + len(name), len(payload), len(name)
    )
    bundle = header + name + payload
    reports = audit_code_object(bundle)
    assert len(reports) == 1
    assert reports[0]["decoded_ok"]
    assert reports[0]["target"].lower() == "gfx942"

    # emulate_co also auto-unbundles single-target offload bundles.
    x = array("f", [1.0, 2.0, 3.0, 4.0])
    y = array("f", [10.0, 20.0, 30.0, 40.0])
    z = array("f", [0.0, 0.0, 0.0, 0.0])
    emulate_co(bundle, symbol="vadd_f32", grid=(1, 1, 1), args=(x, y, z, 4))
    assert list(z) == [11.0, 22.0, 33.0, 44.0]
