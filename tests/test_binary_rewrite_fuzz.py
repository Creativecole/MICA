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


def _build_fuzz_program(rng: np.random.Generator, target: str, seed: int) -> tuple[str, int]:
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
    kind = seed % 8
    n_loads = int(rng.integers(2, 4))
    if kind in (0, 1, 2, 3):
        for k in range(n_loads):
            dst = f"v{2 + k}"
            rsrc = "s[12:15]" if k % 2 == 0 else "s[16:19]"
            lines.append(f"buffer_load_dword {dst}, v1, {rsrc}, 0 offen")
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
    elif kind == 3:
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
    elif kind == 4:
        # Cross-lane LDS shuffle: neighbor read MUST stay ordered after write.
        lines.append("buffer_load_dword v2, v1, s[12:15], 0 offen")
        lines.append("v_xor_b32 v6, 1, v0")
        lines.append("v_lshlrev_b32 v7, 2, v6")
        lines.append("s_waitcnt vmcnt(0)")
        lines.append("ds_write_b32 v1, v2")
        lines.append("s_waitcnt lgkmcnt(0)")
        lines.append("s_barrier")
        lines.append("ds_read_b32 v3, v7")
        lines.append("s_waitcnt lgkmcnt(0)")
        lines.append("v_add_f32 v2, v2, v3")
    elif kind == 5:
        # Stride-aligned LDS accesses (sound cross-lane NoAlias across wave-partitioned slots).
        lines.append("buffer_load_dword v2, v1, s[12:15], 0 offen")
        lines.append("v_lshrrev_b32 v8, 6, v0")
        lines.append("v_lshlrev_b32 v9, 10, v8")
        lines.append("v_and_b32 v10, 63, v0")
        lines.append("v_lshlrev_b32 v5, 4, v10")
        lines.append("v_add_u32 v5, v9, v5")
        lines.append("v_mov_b32 v11, 1")
        lines.append("s_waitcnt vmcnt(0)")
        lines.append("ds_write_b32 v5, v2")
        lines.append("ds_write_b32 v5, v11 offset:4")
        lines.append("s_waitcnt lgkmcnt(0)")
        lines.append("s_barrier")
        lines.append("ds_read_b32 v3, v5 offset:4")
        lines.append("ds_read_b32 v4, v5")
        lines.append("s_waitcnt lgkmcnt(0)")
        lines.append("v_add_f32 v2, v3, v4")
    elif kind == 6:
        # Counted loop with preheader load and loop-invariant wait.
        lines.append("buffer_load_dword v2, v1, s[12:15], 0 offen")
        lines.append("s_mov_b32 s26, 2")
        lines.append("v_mov_b32 v3, v10")
        loop_off = sum(_instr_len(line, target) for line in lines)
        lines.append(f".L{loop_off:x}:")
        lines.append("s_waitcnt vmcnt(0)")
        lines.append("v_add_f32 v3, v3, v2")
        lines.append("s_sub_u32 s26, s26, 1")
        lines.append("s_cmp_lg_u32 s26, 0")
        lines.append(f"s_cbranch_scc1 .L{loop_off:x}")
        lines.append("v_mov_b32 v2, v3")
    else:
        # LDS DMA + barrier double-buffer pattern with M0 hazard padding and per-wave LDS base.
        lines.append("v_lshrrev_b32 v8, 6, v0")
        lines.append("v_lshlrev_b32 v9, 8, v8")
        lines.append("s_nop 0")
        lines.append("v_readfirstlane_b32 s30, v9")
        lines.append("s_mov_b32 m0, s30")
        lines.append("s_nop 4")
        lines.append("buffer_load_dword v2, v1, s[12:15], 0 offen")
        lines.append("buffer_load_dword v3, v1, s[16:19], 0 offen")
        lines.append("buffer_load_dword v1, s[12:15], 0 offen lds")
        lines.append("s_waitcnt vmcnt(0)")
        lines.append("s_barrier")
        lines.append("v_and_b32 v10, 63, v0")
        lines.append("v_lshlrev_b32 v10, 2, v10")
        lines.append("v_add_u32 v11, v9, v10")
        lines.append("ds_read_b32 v4, v11")
        lines.append("s_waitcnt lgkmcnt(0)")
        lines.append("v_add_f32 v2, v2, v3")
        lines.append("v_add_f32 v2, v2, v4")

    lines.append("buffer_store_dword v2, v1, s[20:23], 0 offen")
    lines.append("s_waitcnt vmcnt(0)")
    lines.append("s_endpgm")
    return "\n".join(lines), 256


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("seed", range(24))
def test_fuzz_optimize_binary_and_equivalence(target: str, seed: int) -> None:
    rng = np.random.default_rng(1000 + seed + (0 if target == "gfx942" else 500))
    tpl = _template(target)
    body, n = _build_fuzz_program(rng, target, seed)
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
    # Cross-lane LDS write/read swap with distinct offsets
    (
        "ds_write_b32 v0, v1\ns_waitcnt lgkmcnt(0)\nds_read_b32 v2, v0 offset:4\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "ds_read_b32 v2, v0 offset:4\ns_waitcnt lgkmcnt(0)\nds_write_b32 v0, v1\ns_waitcnt lgkmcnt(0)\ns_endpgm",
    ),
    # Insufficient-stride LDS swap (4 % 4 == 0)
    (
        "v_lshlrev_b32 v1, 2, v0\nds_write_b32 v1, v5\ns_waitcnt lgkmcnt(0)\nds_read_b32 v6, v1 offset:4\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "v_lshlrev_b32 v1, 2, v0\nds_read_b32 v6, v1 offset:4\ns_waitcnt lgkmcnt(0)\nds_write_b32 v1, v5\ns_waitcnt lgkmcnt(0)\ns_endpgm",
    ),
    # Stride-wraparound LDS swap (16 % 16 == 0)
    (
        "v_lshlrev_b32 v1, 4, v0\nds_write_b32 v1, v5\ns_waitcnt lgkmcnt(0)\nds_read_b32 v6, v1 offset:16\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "v_lshlrev_b32 v1, 4, v0\nds_read_b32 v6, v1 offset:16\ns_waitcnt lgkmcnt(0)\nds_write_b32 v1, v5\ns_waitcnt lgkmcnt(0)\ns_endpgm",
    ),
    # EXEC-narrowed aligned LDS swap
    (
        "s_and_saveexec_b64 s[10:11], vcc\nv_lshlrev_b32 v1, 4, v0\nds_write_b32 v1, v5\ns_waitcnt lgkmcnt(0)\nds_read_b32 v6, v1 offset:4\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "s_and_saveexec_b64 s[10:11], vcc\nv_lshlrev_b32 v1, 4, v0\nds_read_b32 v6, v1 offset:4\ns_waitcnt lgkmcnt(0)\nds_write_b32 v1, v5\ns_waitcnt lgkmcnt(0)\ns_endpgm",
    ),
    # Cross-lane global saddr swap
    (
        "global_store_dword v0, v5, s[4:5]\ns_waitcnt vmcnt(0)\nglobal_load_dword v6, v0, s[4:5] offset:4\ns_waitcnt vmcnt(0)\ns_endpgm",
        "global_load_dword v6, v0, s[4:5] offset:4\ns_waitcnt vmcnt(0)\nglobal_store_dword v0, v5, s[4:5]\ns_waitcnt vmcnt(0)\ns_endpgm",
    ),
    # Dropped lgkmcnt(0) before s_barrier after ds_sub_u32
    (
        "ds_sub_u32 v0, v1\ns_waitcnt lgkmcnt(0)\ns_barrier\ns_endpgm",
        "ds_sub_u32 v0, v1\ns_barrier\ns_waitcnt lgkmcnt(0)\ns_endpgm",
    ),
    # Dropped vmcnt(0) between buffer_load and s_store_dword (Global WAR)
    (
        "buffer_load_dword v2, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\ns_store_dword s4, s[12:13], 0x0\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "buffer_load_dword v2, v0, s[8:11], 0 offen\ns_store_dword s4, s[12:13], 0x0\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_endpgm",
    ),
    # Dropped lgkmcnt(0) between s_store_dword and buffer_load_dword (Global RAW)
    (
        "s_store_dword s4, s[8:9], 0x0\ns_waitcnt lgkmcnt(0)\nbuffer_load_dword v2, v0, s[12:15], 0 offen\ns_waitcnt vmcnt(0)\ns_endpgm",
        "s_store_dword s4, s[8:9], 0x0\nbuffer_load_dword v2, v0, s[12:15], 0 offen\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_endpgm",
    ),
    # Dropped vmcnt(0) between buffer_store_dword and non-kernarg s_load_dword (Global RAW)
    (
        "buffer_store_dword v1, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\ns_load_dword s4, s[12:13], 0x0\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "buffer_store_dword v1, v0, s[8:11], 0 offen\ns_load_dword s4, s[12:13], 0x0\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_endpgm",
    ),
    # Dropped lgkmcnt(0) between flat_store_dword and ds_read_b32
    (
        "flat_store_dword v[6:7], v1\ns_waitcnt lgkmcnt(0)\nds_read_b32 v2, v0\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "flat_store_dword v[6:7], v1\nds_read_b32 v2, v0\ns_waitcnt lgkmcnt(0)\ns_endpgm",
    ),
    # Dropped vmcnt(0) between flat_store_dword and buffer_load_dword
    (
        "flat_store_dword v[6:7], v1\ns_waitcnt vmcnt(0)\nbuffer_load_dword v2, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\ns_endpgm",
        "flat_store_dword v[6:7], v1\nbuffer_load_dword v2, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\ns_endpgm",
    ),
    # Dropped vmcnt(0) before buffer_wbl2
    (
        "buffer_store_dword v1, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\nbuffer_wbl2\ns_endpgm",
        "buffer_store_dword v1, v0, s[8:11], 0 offen\nbuffer_wbl2\ns_waitcnt vmcnt(0)\ns_endpgm",
    ),
    # Reordering across s_dcache_wb
    (
        "v_add_f32 v3, v2, v1\ns_dcache_wb\ns_endpgm",
        "s_dcache_wb\nv_add_f32 v3, v2, v1\ns_endpgm",
    ),
    # Dropped vmcnt(0) between ds_write_b32 and flat_load_dword
    (
        "ds_write_b32 v0, v1\ns_waitcnt lgkmcnt(0)\nflat_load_dword v2, v[6:7]\ns_waitcnt vmcnt(0)\ns_endpgm",
        "ds_write_b32 v0, v1\nflat_load_dword v2, v[6:7]\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_endpgm",
    ),
    # Dropped vmcnt(0) between LDS DMA and s_store_dword
    (
        "buffer_load_dword v0, s[8:11], 0 offen lds\ns_waitcnt vmcnt(0)\ns_store_dword s4, s[12:13], 0x0\ns_waitcnt lgkmcnt(0)\ns_endpgm",
        "buffer_load_dword v0, s[8:11], 0 offen lds\ns_store_dword s4, s[12:13], 0x0\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_endpgm",
    ),
    # Modifying s_waitcnt expcnt(0)
    (
        "v_add_f32 v2, v1, v0\ns_waitcnt expcnt(0)\ns_endpgm",
        "v_add_f32 v2, v1, v0\ns_waitcnt expcnt(1)\ns_endpgm",
    ),
])
def test_equivalence_verifier_rejects_illegal_mutations(orig_body: str, bad_body: str) -> None:
    tpl = _template("gfx942")
    orig = _splice(tpl, orig_body, "gfx942")
    bad = _splice(tpl, bad_body, "gfx942")
    with pytest.raises(ValueError):
        verify_equivalence(orig, bad)
