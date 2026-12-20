"""Deterministic property tests for AMDGCN native encode/decode round trips."""

from __future__ import annotations

import random
import struct

import pytest

from kernels.vadd import build_vadd
from mica import compile, reencode_text, roundtrip_co


def _rand_instr(rng: random.Random, target: str) -> str:
    s0, s1, s2 = rng.sample(range(4, 30), 3)
    s_pair = rng.choice(range(4, 28, 2))
    s_quad = rng.choice(range(4, 24, 4))
    v0, v1, v2, v3 = rng.sample(range(0, 60), 4)
    v_pair = rng.choice(range(0, 56, 2))
    v_quad = rng.choice(range(0, 52, 4))
    a_quad = rng.choice(range(0, 48, 4))
    imm = rng.choice([0, 1, 2, 4, 7, 15, 16, 32, 64])
    off = rng.choice([0, 4, 16, 64, 128, 256])
    off_mod = f" offset:{off}" if off else ""

    choices = [
        # SOP1
        f"s_mov_b32 s{s0}, s{s1}",
        f"s_mov_b32 s{s0}, {imm}",
        f"s_mov_b32 m0, s{s0}",
        f"s_mov_b64 s[{s_pair}:{s_pair+1}], exec",
        # SOP2
        f"s_add_u32 s{s0}, s{s1}, s{s2}",
        f"s_addc_u32 s{s0}, s{s1}, {imm}",
        f"s_sub_u32 s{s0}, s{s1}, {imm}",
        f"s_mul_i32 s{s0}, s{s1}, s{s2}",
        f"s_lshl_b32 s{s0}, s{s1}, {rng.randint(1, 8)}",
        # SOPK / SOPC
        f"s_cmp_eq_u32 s{s0}, {imm}",
        f"s_cmp_lt_u32 s{s0}, s{s1}",
        # SOPP
        f"s_nop {rng.randint(0, 15)}",
        f"s_waitcnt vmcnt({rng.randint(0, 14)})",
        f"s_waitcnt lgkmcnt({rng.randint(0, 14)})",
        "s_barrier",
        # SMEM
        f"s_load_dword s{s0}, s[{s_pair}:{s_pair+1}], {hex(off)}",
        f"s_load_dwordx2 s[{s_pair}:{s_pair+1}], s[0:1], {hex(off)}",
        # VOP1
        f"v_mov_b32 v{v0}, v{v1}",
        f"v_mov_b32 v{v0}, s{s0}",
        f"v_cvt_f32_u32 v{v0}, v{v1}",
        f"v_cvt_f32_i32 v{v0}, v{v1}",
        f"v_exp_f32 v{v0}, v{v1}",
        f"v_rcp_f32 v{v0}, v{v1}",
        # VOP2
        f"v_add_f32 v{v0}, v{v1}, v{v2}",
        f"v_sub_f32 v{v0}, v{v1}, v{v2}",
        f"v_mul_f32 v{v0}, v{v1}, v{v2}",
        f"v_max_f32 v{v0}, v{v1}, v{v2}",
        f"v_min_f32 v{v0}, v{v1}, v{v2}",
        f"v_add_u32 v{v0}, s{s0}, v{v1}",
        f"v_sub_u32 v{v0}, v{v1}, v{v2}",
        f"v_xor_b32 v{v0}, {imm}, v{v1}",
        f"v_or_b32 v{v0}, v{v1}, v{v2}",
        f"v_and_b32 v{v0}, {imm}, v{v1}",
        f"v_lshlrev_b32 v{v0}, {rng.randint(1, 8)}, v{v1}",
        f"v_lshrrev_b32 v{v0}, {rng.randint(1, 8)}, v{v1}",
        f"v_mul_u32_u24 v{v0}, v{v1}, v{v2}",
        f"v_fmac_f32 v{v0}, v{v1}, v{v2}",
        # VOP3 / VOP3P
        f"v_fma_f32 v{v0}, v{v1}, v{v2}, v{v3}",
        f"v_max3_f32 v{v0}, v{v1}, v{v2}, v{v3}",
        f"v_mad_u32_u24 v{v0}, v{v1}, v{v2}, v{v3}",
        f"v_add3_u32 v{v0}, v{v1}, v{v2}, v{v3}",
        f"v_lshl_add_u32 v{v0}, v{v1}, {rng.randint(1, 4)}, v{v2}",
        f"v_perm_b32 v{v0}, v{v1}, v{v2}, v{v3}",
        f"v_cvt_pkrtz_f16_f32 v{v0}, v{v1}, v{v2}",
        f"v_readfirstlane_b32 s{s0}, v{v1}",
        f"v_readlane_b32 s{s0}, v{v1}, {rng.randint(0, 63)}",
        f"v_writelane_b32 v{v0}, s{s0}, {rng.randint(0, 63)}",
        # VOPC
        f"v_cmp_eq_u32 vcc, v{v1}, v{v2}",
        f"v_cmp_lt_f32 vcc, v{v1}, v{v2}",
        f"v_cmpx_gt_u32 vcc, {imm}, v{v1}",
        # DPP
        f"v_mov_b32_dpp v{v0}, v{v1} dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf",
        f"v_add_f32_dpp v{v0}, v{v1}, v{v2} dpp_ctrl:0x111 row_mask:0xf bank_mask:0xf",
        f"v_max_f32_dpp v{v0}, v{v1}, v{v2} dpp_ctrl:0x4e row_mask:0xf bank_mask:0xf",
        # SDWA
        f"v_or_b32_sdwa v{v0}, v{v1}, v{v2} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1",
        f"v_lshlrev_b32_sdwa v{v0}, v{v1}, v{v2} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:DWORD",
        # DS
        f"ds_read_b32 v{v0}, v{v1}{off_mod}",
        f"ds_read_b64 v[{v_pair}:{v_pair+1}], v{v1}{off_mod}",
        f"ds_write_b32 v{v1}, v{v0}{off_mod}",
        f"ds_bpermute_b32 v{v0}, v{v1}, v{v2}",
        # MUBUF / GLOBAL
        f"buffer_load_dword v{v0}, v{v1}, s[{s_quad}:{s_quad+3}], 0 offen{off_mod}",
        f"buffer_load_dwordx4 v[{v_quad}:{v_quad+3}], v{v1}, s[{s_quad}:{s_quad+3}], 0 offen{off_mod}",
        f"buffer_store_dword v{v0}, v{v1}, s[{s_quad}:{s_quad+3}], 0 offen{off_mod}",
        f"buffer_load_dword v{v1}, s[{s_quad}:{s_quad+3}], 0 offen lds",
        f"global_load_dword v{v0}, v{v1}, s[{s_pair}:{s_pair+1}]{off_mod}",
        f"global_store_dword v{v1}, v{v0}, s[{s_pair}:{s_pair+1}]{off_mod}",
        # MFMA (common CDNA3/CDNA4)
        f"v_mfma_f32_16x16x16_bf16 a[{a_quad}:{a_quad+3}], v[{v_pair}:{v_pair+1}], v[{v_pair}:{v_pair+1}], a[{a_quad}:{a_quad+3}]",
        f"v_mfma_f32_16x16x16_f16 a[{a_quad}:{a_quad+3}], v[{v_pair}:{v_pair+1}], v[{v_pair}:{v_pair+1}], 0",
        f"v_mfma_f32_16x16x32_fp8_fp8 a[{a_quad}:{a_quad+3}], v[{v_pair}:{v_pair+1}], v[{v_pair}:{v_pair+1}], 0",
    ]
    if target == "gfx950":
        choices.extend(
            [
                f"v_cvt_pk_bf16_f32 v{v0}, v{v1}, v{v2}",
                f"v_dot2_f32_bf16 v{v0}, v{v1}, v{v2}, v{v3}",
                f"v_cvt_scalef32_pk_bf16_fp8 v{v0}, v{v1}, 1.0",
                f"v_mfma_f32_16x16x32_bf16 a[{a_quad}:{a_quad+3}], v[{v_quad}:{v_quad+3}], v[{v_quad}:{v_quad+3}], 0",
                f"v_mfma_f32_16x16x32_f16 a[{a_quad}:{a_quad+3}], v[{v_quad}:{v_quad+3}], v[{v_quad}:{v_quad+3}], 0",
            ]
        )
    return rng.choice(choices)


def _wrap_in_elf(template: bytes, text: bytes) -> bytes:
    """Replace the template ELF .text bytes and section size for strict roundtrip checks."""
    rt = roundtrip_co(template)
    img = bytearray(template)
    if len(text) > len(rt.text):
        raise ValueError("generated text larger than template")
    padded = text + b"\x00\x00\x9f\xbf" * ((len(rt.text) - len(text)) // 4)
    img[rt.offset : rt.offset + len(rt.text)] = padded
    return bytes(img)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_random_programs_codec_roundtrip_idempotent(target: str) -> None:
    rng = random.Random(2026 if target == "gfx942" else 2050)
    # vadd has 152 bytes of .text; compile a larger template so random programs fit comfortably.
    from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma

    template = compile(build_gemm_v2_lds_mfma(target=target)).emit_co()
    for trial in range(60):
        mode = trial % 3  # 0: straight-line, 1: forward branch, 2: backward loop
        count = rng.randint(6, 18)
        instrs = [_rand_instr(rng, target) for _ in range(count)]
        if mode == 0:
            lines = [f"// {target}", ".text", *instrs, "s_endpgm"]
        elif mode == 2:
            branch_at = rng.randint(2, count - 2)
            lines = [
                f"// {target}",
                ".text",
                ".L0:",
                *instrs[: branch_at + 1],
                "s_cbranch_scc1 .L0",
                *instrs[branch_at + 1 :],
                "s_endpgm",
            ]
        else:
            branch_at = rng.randint(2, count - 3)
            skip_end = rng.randint(branch_at + 1, count - 2)
            prefix = instrs[: branch_at + 1]
            skipped = instrs[branch_at + 1 : skip_end + 1]
            tail = instrs[skip_end + 1 :]
            # `s_nop 0` and `s_cbranch_scc0` are both 4 bytes, so placeholder length matches exactly.
            probe = [f"// {target}", ".text", *prefix, "s_nop 0", *skipped, "s_endpgm"]
            target_off = len(reencode_text("\n".join(probe) + "\n")) - 4
            lbl = f".L{target_off:x}"
            lines = [
                f"// {target}",
                ".text",
                *prefix,
                f"s_cbranch_scc0 {lbl}",
                *skipped,
                f"{lbl}:",
                *tail,
                "s_endpgm",
            ]
        listing = "\n".join(lines) + "\n"
        raw = reencode_text(listing)
        assert len(raw) % 4 == 0
        elf = _wrap_in_elf(template, raw)
        rt1 = roundtrip_co(elf)
        assert rt1.target == target
        assert rt1.rebuilt == elf
        # Re-encoding the canonical disassembly must be bit-identical and idempotent.
        raw2 = reencode_text(rt1.assembly)
        assert raw2 == rt1.text
        rt2 = roundtrip_co(_wrap_in_elf(template, raw2))
        assert rt2.text == rt1.text


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_codec_rejects_random_corruptions_and_truncations(target: str) -> None:
    rng = random.Random(99 if target == "gfx942" else 101)
    base = compile(build_vadd(target=target)).emit_co()
    rt = roundtrip_co(base)
    text_len = len(rt.text)

    # Truncated ELF payloads must raise ValueError, never panic.
    for cut in (0, 4, 16, 48, rt.offset + 2):
        with pytest.raises(ValueError):
            roundtrip_co(base[:cut])

    # Out-of-range direct branches and invalid encodings at instruction boundaries must raise ValueError.
    for word, off in (
        (0xBF82FF00, rt.offset),
        (0xBF827FFF, rt.offset),
        (0xFFFFFFFF, rt.offset + text_len - 4),
    ):
        mutated = bytearray(base)
        struct.pack_into("<I", mutated, off, word)
        with pytest.raises(ValueError):
            roundtrip_co(bytes(mutated))
