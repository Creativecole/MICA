"""Randomized fuzzing and negative mutation tests for binary rewriting and equivalence."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from mica import (
    audit_code_object,
    compile,
    optimize_binary,
    reencode_text,
    roundtrip_co,
    verify_equivalence,
)
from mica.emu import emulate_co


def _template(target: str) -> bytes:
    return compile(build_gemm_v2_lds_mfma(target=target)).emit_co()


def _splice(tpl: bytes, body: str, target: str) -> bytes:
    rt = roundtrip_co(tpl)
    code = reencode_text(f"// {target}\n.text\n{body}\n")
    assert len(code) <= len(rt.text)
    padded = code + b"\x00\x00\x9f\xbf" * ((len(rt.text) - len(code)) // 4)
    return tpl[: rt.offset] + padded + tpl[rt.offset + len(rt.text) :]


@lru_cache(maxsize=256)
def _instr_len(line: str, target: str) -> int:
    if line.startswith(("s_branch ", "s_cbranch_")):
        return 4
    return len(reencode_text(f"// {target}\n.text\n{line}\n"))


def _build_fuzz_program(rng: np.random.Generator, target: str) -> tuple[str, int]:
    """Generate a deterministic legal Wave64 kernel exercising loads, hazards, waits, and CFG."""
    lines = [
        "s_load_dwordx2 s[4:5], s[0:1], 0x0",
        "s_load_dwordx2 s[6:7], s[0:1], 0x8",
        "s_load_dwordx2 s[8:9], s[0:1], 0x10",
        "s_waitcnt lgkmcnt(0)",
        "s_mov_b32 s12, s4",
        "s_mov_b32 s13, s5",
        "s_mov_b32 s14, 0x400",
        "s_mov_b32 s15, 0x20000",
        "s_mov_b32 s16, s6",
        "s_mov_b32 s17, s7",
        "s_mov_b32 s18, 0x400",
        "s_mov_b32 s19, 0x20000",
        "s_mov_b32 s20, s8",
        "s_mov_b32 s21, s9",
        "s_mov_b32 s22, 0x400",
        "s_mov_b32 s23, 0x20000",
        "v_lshlrev_b32 v1, 2, v0",
        "v_mov_b32 v10, 1",
        "v_mov_b32 v11, 2",
        "v_mov_b32 v12, 3",
    ]
    kind = int(rng.integers(0, 4))
    n_loads = int(rng.integers(2, 4))
    for k in range(n_loads):
        dst = f"v{2 + k}"
        rsrc = "s[12:15]" if k % 2 == 0 else "s[16:19]"
        lines.append(f"buffer_load_dword {dst}, v1, {rsrc}, 0 offen")
    # Independent ALU mixed with oversized s_nop hazards.
    alu_ops = [
        ("v_add_f32", "v13", "v10", "v11"),
        ("v_mul_f32", "v14", "v11", "v12"),
        ("v_add_u32", "v15", "v10", "v12"),
        ("v_xor_b32", "v16", "v11", "v10"),
        ("v_or_b32", "v17", "v10", "v12"),
    ]
    for _ in range(int(rng.integers(1, 5))):
        op, d, a, b = alu_ops[int(rng.integers(0, len(alu_ops)))]
        lines.append(f"{op} {d}, {a}, {b}")
    if kind == 0:
        # Over-strong wait before consuming only oldest load, then drain remaining loads.
        lines.append("s_waitcnt vmcnt(0)")
        lines.append("v_add_f32 v2, v2, v10")
        lines.append("v_add_f32 v3, v3, v11")
        if n_loads >= 3:
            lines.append("v_add_f32 v2, v2, v4")
        lines.append("v_add_f32 v2, v2, v3")
    elif kind == 1:
        # Hazard window with oversized s_nop before DPP and readfirstlane.
        nop_imm = int(rng.integers(1, 6))
        lines.append("s_waitcnt vmcnt(0)")
        lines.append("v_mov_b32 v20, v2")
        lines.append(f"s_nop {nop_imm}")
        lines.append("v_mov_b32_dpp v21, v20 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf")
        lines.append("v_add_f32 v22, v21, v3")
        lines.append("s_nop 2")
        lines.append("v_readfirstlane_b32 s30, v22")
        lines.append("v_add_u32 v2, s30, v22")
    elif kind == 2:
        # Implicit SCC carry chain interleaved with load wait.
        lines.append("s_mov_b32 s26, 64")
        lines.append("s_mov_b32 s27, 0")
        lines.append("s_add_u32 s28, s26, 1")
        lines.append("s_addc_u32 s29, s27, 0")
        lines.append("s_waitcnt vmcnt(0)")
        lines.append("v_add_f32 v2, v2, v3")
        lines.append("v_add_u32 v2, s28, v2")
        lines.append("v_add_u32 v2, s29, v2")
    else:
        # Explicit conditional branch with symmetric/asymmetric waits + disjoint store.
        lines.append("s_mov_b32 s26, 64")
        lines.append("s_cmp_eq_u32 s26, 64")
        lines.append("s_waitcnt vmcnt(0)")
        off_cur = sum(_instr_len(line, target) for line in lines)
        arm0_instr = "v_add_f32 v2, v2, v10"
        arm1_instr = "v_add_f32 v2, v2, v3"
        off_alt = off_cur + 4 + _instr_len(arm0_instr, target) + 4
        off_join = off_alt + _instr_len(arm1_instr, target)
        lbl_alt = f".L{off_alt:x}"
        lbl_join = f".L{off_join:x}"
        lines.append(f"s_cbranch_scc1 {lbl_alt}")
        lines.append(arm0_instr)
        lines.append(f"s_branch {lbl_join}")
        lines.append(f"{lbl_alt}:")
        lines.append(arm1_instr)
        lines.append(f"{lbl_join}:")
        lines.append("s_nop 1")
        lines.append("v_add_f32 v2, v2, v12")

    lines.append("buffer_store_dword v2, v1, s[20:23], 0 offen")
    lines.append("s_waitcnt vmcnt(0)")
    lines.append("s_endpgm")
    return "\n".join(lines), 256


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("seed", range(16))
def test_fuzz_optimize_binary_and_equivalence(target: str, seed: int) -> None:
    rng = np.random.default_rng(1000 + seed + (0 if target == "gfx942" else 500))
    tpl = _template(target)
    body, n = _build_fuzz_program(rng, target)
    orig = _splice(tpl, body, target)
    opt = optimize_binary(orig)
    assert len(opt.rebuilt) == len(orig)
    assert roundtrip_co(opt.rebuilt).rebuilt == opt.rebuilt
    errors = [
        f
        for r in audit_code_object(opt.rebuilt, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert not errors, errors
    eq = verify_equivalence(orig, opt.rebuilt)
    assert eq["verified"] is True

    a = rng.integers(-8, 9, n).astype(np.float32) / 4
    b = rng.integers(-8, 9, n).astype(np.float32) / 4
    out_orig = np.zeros(n, dtype=np.float32)
    out_opt = np.zeros(n, dtype=np.float32)
    emulate_co(orig, symbol="gemm_v2_lds_mfma", grid=(1, 1, 1), args=(a.copy(), b.copy(), out_orig, 64, 64, 1, 64), check_async=True)
    emulate_co(opt.rebuilt, symbol="gemm_v2_lds_mfma", grid=(1, 1, 1), args=(a.copy(), b.copy(), out_opt, 64, 64, 1, 64), check_async=True)
    assert np.array_equal(out_orig.view(np.uint32), out_opt.view(np.uint32))


@pytest.mark.parametrize("orig_body,bad_body", [
    # Inverted RAW
    (
        "buffer_load_dword v1, v0, s[4:7], 0 offen\ns_waitcnt vmcnt(0)\nv_add_f32 v2, v1, v0\ns_endpgm",
        "v_add_f32 v2, v1, v0\nbuffer_load_dword v1, v0, s[4:7], 0 offen\ns_waitcnt vmcnt(0)\ns_endpgm",
    ),
    # Inverted WAR
    (
        "v_add_f32 v2, v1, v0\nv_mov_b32 v1, v3\ns_endpgm",
        "v_mov_b32 v1, v3\nv_add_f32 v2, v1, v0\ns_endpgm",
    ),
    # Inverted WAW
    (
        "v_mov_b32 v1, v2\nv_mov_b32 v1, v3\ns_endpgm",
        "v_mov_b32 v1, v3\nv_mov_b32 v1, v2\ns_endpgm",
    ),
    # Inverted implicit SCC
    (
        "s_add_u32 s8, s4, s5\ns_addc_u32 s9, s6, 0\ns_endpgm",
        "s_addc_u32 s9, s6, 0\ns_add_u32 s8, s4, s5\ns_endpgm",
    ),
    # Inverted implicit VCC
    (
        "v_add_co_u32 v2, v0, v1\nv_addc_co_u32 v3, v0, v1\ns_endpgm",
        "v_addc_co_u32 v3, v0, v1\nv_add_co_u32 v2, v0, v1\ns_endpgm",
    ),
    # Inverted aliasing LDS write/read
    (
        "ds_write_b32 v0, v1\ns_waitcnt lgkmcnt(0)\nds_read_b32 v2, v0\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "ds_read_b32 v2, v0\ns_waitcnt lgkmcnt(0)\nds_write_b32 v0, v1\ns_waitcnt lgkmcnt(0)\ns_endpgm",
    ),
    # Dropped required s_waitcnt
    (
        "buffer_load_dword v1, v0, s[4:7], 0 offen\ns_waitcnt vmcnt(0)\nv_add_f32 v2, v1, v0\ns_endpgm",
        "buffer_load_dword v1, v0, s[4:7], 0 offen\ns_nop 0\nv_add_f32 v2, v1, v0\ns_endpgm",
    ),
    # Shrunk required DPP wait state by 1
    (
        "v_mov_b32 v1, v0\ns_nop 1\nv_mov_b32_dpp v2, v1 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf\ns_endpgm",
        "v_mov_b32 v1, v0\ns_nop 0\nv_mov_b32_dpp v2, v1 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf\ns_endpgm",
    ),
    # Mutated operand register
    (
        "v_add_f32 v2, v1, v0\ns_endpgm",
        "v_add_f32 v3, v1, v0\ns_endpgm",
    ),
    # Dropped instruction
    (
        "v_add_f32 v2, v1, v0\nv_mul_f32 v3, v1, v0\ns_endpgm",
        "v_add_f32 v2, v1, v0\ns_endpgm",
    ),
])
def test_equivalence_verifier_rejects_illegal_mutations(orig_body: str, bad_body: str) -> None:
    tpl = _template("gfx942")
    orig = _splice(tpl, orig_body, "gfx942")
    bad = _splice(tpl, bad_body, "gfx942")
    with pytest.raises(ValueError):
        verify_equivalence(orig, bad)
