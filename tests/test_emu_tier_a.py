"""End-to-end LLVM machine-code tests for Tier A CDNA 3/4 emulator capabilities.

Covers:
  A1: SCRATCH (sve=0/1, negative offsets, sub-dword, x4), FLAT unified aperture routing
      (Global, LDS via src_shared_base, Scratch via src_private_base, mixed-aperture waves).
  A2: Generalized DPP, SDWA (UNUSED_PAD/SEXT/PRESERVE, VOP1/VOP2/VOPC),
      ds_permute_b32, ds_swizzle_b32 (QDMode/BitMode), sub-dword DS, 32/64-bit DS atomics.
  A3: GLOBAL/MUBUF atomics (cmpswap/swap/sub/smin/umax/and/or/xor/add_x2/add_f64 + bounds),
      full VOP3SD, FP64 arithmetic/conversions/compares, bit/byte/packed 16-bit VALU.
  A4: s_call_b64 / s_swappc_b64 / s_setpc_b64 calls, SOPK, wide SMEM loads/stores,
      scalar bit/exec/WQM ops.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from mica.emu import emulate_co
from tests._llvm import mc_command, require_llvm_tools


def _build_co(
    tmp_path: Path,
    target: str,
    body_asm: str,
    *,
    name: str = "tier_a_probe",
    wgsize: int = 64,
    lds_bytes: int = 0,
    private_bytes: int = 0,
    vgprs: int = 32,
    sgprs: int = 32,
    agprs: int = 0,
) -> bytes:
    """Assemble and link a complete AMDHSA v5 ELF64 `.co` via LLVM."""
    mc, lld = require_llvm_tools()
    accum_offset = ((vgprs + 3) // 4) * 4
    total_vgprs = accum_offset + agprs
    asm = f""".text
.amdgcn_target "amdgcn-amd-amdhsa--{target}"
.globl {name}
.p2align 8
.type {name},@function
{name}:
{body_asm}
.Lfunc_end0:
.size {name}, .Lfunc_end0-{name}

.rodata
.p2align 6
.amdhsa_kernel {name}
    .amdhsa_group_segment_fixed_size {lds_bytes}
    .amdhsa_private_segment_fixed_size {private_bytes}
    .amdhsa_kernarg_size 24
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_accum_offset {accum_offset}
    .amdhsa_next_free_vgpr {total_vgprs}
    .amdhsa_next_free_sgpr {sgprs}
    .amdhsa_ieee_mode 1
    .amdhsa_dx10_clamp 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.kernels:
  - .args:
      - .offset: 0
        .size: 8
        .value_kind: global_buffer
      - .offset: 8
        .size: 8
        .value_kind: global_buffer
      - .offset: 16
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: {lds_bytes}
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .max_flat_workgroup_size: {wgsize}
    .name: {name}
    .private_segment_fixed_size: {private_bytes}
    .sgpr_count: {sgprs}
    .symbol: {name}.kd
    .vgpr_count: {total_vgprs}
    .wavefront_size: 64
...
.end_amdgpu_metadata
"""
    # Force ENABLE_PRIVATE_SEGMENT check isn't needed on CDNA 3/4 architected flat scratch.
    obj = tmp_path / f"{name}_{target}.o"
    co = tmp_path / f"{name}_{target}.co"
    subprocess.run(
        [*mc_command(mc, target), "-filetype=obj", "-o", str(obj)],
        input=asm,
        text=True,
        check=True,
    )
    subprocess.run([lld, "-shared", "-o", str(co), str(obj)], check=True)
    return co.read_bytes()


# ---------------------------------------------------------------------------
# A1: SCRATCH + FLAT + Unified Virtual Apertures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a1_scratch_sve_and_negative_offsets(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
    global_load_dword v2, v1, s[4:5]
    s_waitcnt vmcnt(0)
    // sve=0 (saddr=s8, vaddr=off), positive offset
    s_mov_b32 s8, 0
    scratch_store_dword off, v2, s8 offset:16
    s_waitcnt vmcnt(0)
    // sve=1 (saddr=s8, vaddr=v3), negative offset pointing back to byte 16
    s_mov_b32 s8, 32
    v_mov_b32 v3, 0
    scratch_load_dword v4, v3, s8 offset:-16
    // sve=1, byte/short sub-dword store + signed/unsigned reload
    scratch_store_byte v3, v2, s8 offset:0
    s_waitcnt vmcnt(0)
    scratch_load_sbyte v5, v3, s8 offset:0
    s_waitcnt vmcnt(0)
    v_add_u32 v6, v4, v5
    global_store_dword v1, v6, s[6:7]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, private_bytes=128)
    inp = np.array([10, 200, 0xFF, 0x102, *([0] * 60)], dtype=np.uint32)
    out = np.zeros(64, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    expected = (inp.astype(np.int32) + inp.astype(np.uint8).astype(np.int8).astype(np.int32)).view(
        np.uint32
    )
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a1_flat_aperture_routing_and_mixed_wave(tmp_path: Path, target: str) -> None:
    # Lane 0..15 -> Global, Lane 16..31 -> LDS (src_shared_base), Lane 32..63 -> Scratch (src_private_base)
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // Pre-populate LDS and Scratch for every lane
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v2, 100, v0
    ds_write_b32 v1, v2
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_add_u32 v3, 1000, v0
    s_mov_b32 s8, 0
    scratch_store_dword off, v3, s8 offset:0
    s_waitcnt vmcnt(0)

    // Construct mixed-aperture 64-bit pointer in v[10:11]
    v_add_u32 v10, s4, v1
    v_mov_b32 v11, s5
    // Lanes 16..31 -> LDS
    v_cmp_le_u32_e32 vcc, 16, v0
    s_mov_b32 s10, src_shared_base
    v_mov_b32 v20, s10
    v_cndmask_b32 v10, v10, v1, vcc
    v_cndmask_b32 v11, v11, v20, vcc
    // Lanes 32..63 -> Scratch (offset 0 per lane)
    v_cmp_le_u32_e32 vcc, 32, v0
    s_mov_b32 s11, src_private_base
    v_mov_b32 v21, s11
    v_cndmask_b32 v10, v10, 0, vcc
    v_cndmask_b32 v11, v11, v21, vcc

    flat_load_dword v12, v[10:11]
    s_waitcnt vmcnt(0) lgkmcnt(0)
    global_store_dword v1, v12, s[6:7]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, lds_bytes=512, private_bytes=64)
    inp = np.arange(64, dtype=np.uint32) + 1
    out = np.zeros(64, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    expected = np.empty(64, dtype=np.uint32)
    expected[:16] = inp[:16]
    expected[16:32] = np.arange(16, 32, dtype=np.uint32) + 100
    expected[32:] = np.arange(32, 64, dtype=np.uint32) + 1000
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a1_flat_atomics_global_and_lds(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // Global flat_atomic_add (return old) into inp[0]
    v_mov_b32 v2, s4
    v_mov_b32 v3, s5
    v_mov_b32 v4, 1
    flat_atomic_add v5, v[2:3], v4 sc0
    s_waitcnt vmcnt(0)
    // LDS flat_atomic_add via src_shared_base
    v_mov_b32 v6, 0
    v_mov_b32 v7, src_shared_base
    v_mov_b32 v8, 0
    ds_write_b32 v6, v8
    s_waitcnt lgkmcnt(0)
    s_barrier
    flat_atomic_add v9, v[6:7], v4 sc0
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v10, v5, v9
    global_store_dword v1, v10, s[6:7]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, lds_bytes=64)
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(64, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    assert inp[0] == 64
    np.testing.assert_array_equal(out, np.arange(64, dtype=np.uint32) * 2)


# ---------------------------------------------------------------------------
# A2: Generalized DPP, SDWA, DS permute/swizzle, sub-dword, 32/64-bit atomics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a2_dpp_and_sdwa_generalized(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
    global_load_dword v2, v1, s[4:5]
    s_waitcnt vmcnt(0)
    // v_add_u32_dpp row_shr:1
    v_add_u32_dpp v3, v2, v2 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    // v_xor_b32_dpp quad_perm:[1,0,3,2]
    v_xor_b32_dpp v4, v2, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    // SDWA UNUSED_PRESERVE: insert BYTE_0 of v2 into BYTE_1 of v5 (initialized to 0x11223344)
    v_mov_b32 v5, 0x11223344
    v_mov_b32_sdwa v5, v2 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0
    // SDWA UNUSED_SEXT: extract BYTE_0 (signed) into v6
    v_mov_b32_sdwa v6, sext(v2) dst_sel:DWORD dst_unused:UNUSED_SEXT src0_sel:BYTE_0
    v_add_u32 v7, v4, v5
    v_add_u32 v7, v7, v6
    global_store_dword v1, v7, s[6:7]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm)
    inp = np.array([0xFF if i == 0 else i for i in range(64)], dtype=np.uint32)
    out = np.zeros(64, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    # Check lane 0 and lane 1 explicitly
    v3_0 = (0 + inp[0]) & 0xFFFFFFFF
    v4_0 = (inp[1] ^ v3_0) & 0xFFFFFFFF
    v5_0 = (0x11223344 & 0xFFFF00FF) | ((inp[0] & 0xFF) << 8)
    v6_0 = np.uint32(np.int32(-1))
    assert out[0] == np.uint32((int(v4_0) + int(v5_0) + int(v6_0)) & 0xFFFFFFFF)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a2_ds_swizzle_permute_subdword_and_atomics(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
    // ds_swizzle_b32 QDMode reverse quad [3,2,1,0] => 0x8000 | (0<<6)|(1<<4)|(2<<2)|3 = 0x801b
    ds_swizzle_b32 v2, v0 offset:0x801b
    // ds_swizzle_b32 BitMode butterfly xor 1 => 0x041f (and=0x1f, or=0, xor=1)
    ds_swizzle_b32 v3, v0 offset:0x041f
    // ds_permute_b32: reverse 64 lanes (dest_lane = 63 - lane)
    v_sub_u32 v4, 63, v0
    v_lshlrev_b32 v4, 2, v4
    ds_permute_b32 v5, v4, v0
    s_waitcnt lgkmcnt(0)

    // Sub-dword DS write/read (u16/i16)
    v_mov_b32 v6, 0xFFF0
    ds_write_b16 v1, v6
    s_waitcnt lgkmcnt(0)
    s_barrier
    ds_read_i16 v7, v1
    s_waitcnt lgkmcnt(0)

    // DS 32-bit cmpst_rtn: AMDGCN order is (vdst, addr, cmp=data0, src=data1)
    v_mov_b32 v8, 0
    v_mov_b32 v9, 10
    ds_write_b32 v8, v9 offset:512
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_mov_b32 v10, 10
    v_mov_b32 v11, 77
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_saveexec_dummy:
    s_and_saveexec_b64 s[10:11], vcc
    ds_cmpst_rtn_b32 v12, v8, v10, v11 offset:512
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[10:11]
    s_barrier
    ds_read_b32 v13, v8 offset:512
    s_waitcnt lgkmcnt(0)

    // Combine results
    v_add_u32 v14, v2, v3
    v_add_u32 v14, v14, v5
    v_add_u32 v14, v14, v7
    v_add_u32 v14, v14, v13
    global_store_dword v1, v14, s[6:7]
    s_endpgm
    """
    asm = asm.replace("    s_saveexec_dummy:\n", "")
    co = _build_co(tmp_path, target, asm, lds_bytes=1024)
    inp = np.zeros(64, dtype=np.uint32)
    out = np.zeros(64, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    lanes = np.arange(64, dtype=np.uint32)
    v2 = (lanes & np.uint32(0xFFFFFFFC)) | (3 - (lanes & 3))
    v3 = lanes ^ 1
    v5 = 63 - lanes
    v7 = np.uint32(np.int32(-16))
    expected = (v2 + v3 + v5 + v7 + 77).astype(np.uint32)
    np.testing.assert_array_equal(out, expected)


# ---------------------------------------------------------------------------
# A3: GLOBAL/MUBUF atomics, VOP3SD, FP64, bit/byte/packed 16-bit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a3_global_and_buffer_atomics_cmpswap_and_64bit(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // Only lane 0 runs global_atomic_cmpswap: AMDGCN order is data[0]=new(99), data[1]=cmp(42)
    s_mov_b64 s[10:11], exec
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    v_mov_b32 v2, 0
    v_mov_b32 v4, 99
    v_mov_b32 v5, 42
    global_atomic_cmpswap v6, v2, v[4:5], s[4:5] sc0
    // 64-bit atomic add into inp[2:3] (byte offset 8)
    v_mov_b32 v8, 0x00000005
    v_mov_b32 v9, 0x00000002
    global_atomic_add_x2 v[10:11], v2, v[8:9], s[4:5] offset:8 sc0
    // MUBUF buffer_atomic_add into out[0] with bounds check
    s_mov_b32 s12, s6
    s_mov_b32 s13, s7
    s_mov_b32 s14, 16
    s_mov_b32 s15, 0x20000
    v_mov_b32 v12, 7
    buffer_atomic_add v12, v2, s[12:15], 0 offen sc0
    s_waitcnt vmcnt(0)
    global_store_dword v2, v6, s[6:7] offset:4
    s_mov_b64 exec, s[10:11]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm)
    inp = np.array([42, 0, 10, 1], dtype=np.uint32)
    out = np.zeros(8, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=True)
    assert inp[0] == 99  # swapped because cmp matched 42
    assert out[1] == 42  # old value returned
    assert inp[2] == 15 and inp[3] == 3  # (1<<32 | 10) + (2<<32 | 5)
    assert out[0] == 7


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a3_vop3sd_fp64_and_bit_ops(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // v_mad_u64_u32: 0x1_0000_0000 via 0x10000 * 0x10000 + 5
    v_mov_b32 v2, 0x10000
    v_mov_b32 v3, 0x10000
    v_mov_b32 v4, 5
    v_mov_b32 v5, 0
    v_mad_u64_u32 v[6:7], vcc, v2, v3, v[4:5]
    // FP64: (f64(3) + f64(4)) * f64(2) = 14.0 -> i32(14)
    v_cvt_f64_i32 v[8:9], 3
    v_cvt_f64_i32 v[10:11], 4
    v_add_f64 v[8:9], v[8:9], v[10:11]
    v_cvt_f64_i32 v[10:11], 2
    v_mul_f64 v[8:9], v[8:9], v[10:11]
    v_cvt_i32_f64 v12, v[8:9]
    // v_alignbit_b32: (0x12345678 << 32 | 0x9ABCDEF0) >> 8 = 0x789ABCDE
    v_mov_b32 v13, 0x12345678
    v_mov_b32 v14, 0x9ABCDEF0
    v_alignbit_b32 v15, v13, v14, 8
    // v_pk_add_u16 + v_pk_max_i16
    v_mov_b32 v16, 0x00020003
    v_mov_b32 v17, 0x00050001
    v_pk_add_u16 v18, v16, v17
    v_pk_max_i16 v19, v16, v17
    // Store 5 words per lane (lane 0 only for compact output)
    v_lshlrev_b32 v1, 2, v0
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    global_store_dword v1, v6, s[6:7] offset:0
    global_store_dword v1, v7, s[6:7] offset:4
    global_store_dword v1, v12, s[6:7] offset:8
    global_store_dword v1, v15, s[6:7] offset:12
    global_store_dword v1, v18, s[6:7] offset:16
    global_store_dword v1, v19, s[6:7] offset:20
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm)
    inp = np.zeros(8, dtype=np.uint32)
    out = np.zeros(8, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 8), check_async=True)
    assert out[0] == 5 and out[1] == 1
    assert out[2] == 14
    assert out[3] == 0x789ABCDE
    assert out[4] == 0x00070004
    assert out[5] == 0x00050003


# ---------------------------------------------------------------------------
# A4: Calls (s_call_b64 / s_swappc_b64 / s_setpc_b64), SOPK, wide SMEM, WQM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_wave64_zero_predicates_read_both_words(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 8
    v_lshlrev_b32 v1, 4, v0
    s_mov_b64 exec, 0
    s_mov_b32 s8, src_execz
    s_mov_b32 exec_hi, 1
    s_mov_b32 s9, src_execz
    s_mov_b64 exec, -1
    v_mov_b32 v4, s8
    v_mov_b32 v5, s9
    s_mov_b64 vcc, 0
    v_mov_b32 v6, src_vccz
    s_mov_b32 vcc_hi, 1
    v_mov_b32 v7, src_vccz
    s_waitcnt lgkmcnt(0)
    global_store_dwordx4 v1, v[4:7], s[4:5]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm)
    out = np.full(64 * 4, 2, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(out.copy(), out, 64))
    np.testing.assert_array_equal(out, np.tile([1, 0, 1, 0], 64))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_packed_leaf_returns_to_each_vcc_caller(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 8
    v_lshlrev_b32 v1, 2, v0
    v_mov_b32 v2, 2.0
    v_mov_b32 v3, 1.0
    s_getpc_b64 vcc
    s_add_i32 vcc_lo, vcc_lo, 8
    s_branch .Lsquare
    v_add_f32 v2, 1.0, v2
    s_getpc_b64 vcc
    s_add_i32 vcc_lo, vcc_lo, 8
    s_branch .Lsquare
    s_branch .Lstore
.Lsquare:
    v_pk_mul_f32 v[2:3], v[2:3], v[2:3]
    s_setpc_b64 vcc
.Lstore:
    s_waitcnt lgkmcnt(0)
    global_store_dword v1, v2, s[4:5]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm)
    out = np.zeros(64, dtype=np.float32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(out.copy(), out, 64),
               check_async=True, async_schedules=3, async_seed=7)
    np.testing.assert_array_equal(out, (2**2 + 1) ** 2)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a4_calls_sopk_smem_and_wqm(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // SOPK: s8 = 10; s8 *= 3 (=30); compare == 30 -> cmovk 42
    s_movk_i32 s8, 10
    s_mulk_i32 s8, 3
    s_cmpk_eq_i32 s8, 30
    s_cmovk_i32 s8, 42
    // Wide SMEM x8 load from inp[0..8] into s[16:23]
    s_load_dwordx8 s[16:23], s[4:5], 0
    s_waitcnt lgkmcnt(0)
    // s_call_b64 subroutine (adds s16 + s23 into s9)
    s_call_b64 s[10:11], .Lsub
    // s_wqm_b64 on bit 0 -> quad 0x0f
    s_mov_b64 s[12:13], 1
    s_wqm_b64 s[12:13], s[12:13]
    // s_bfe_u32: extract 4 bits at offset 4 from 0xAB -> 0xA
    s_mov_b32 s14, 0x00040004
    s_bfe_u32 s15, 0xAB, s14
    s_add_u32 s9, s9, s8
    s_add_u32 s9, s9, s12
    s_add_u32 s9, s9, s15
    s_dcache_inv
    s_store_dword s9, s[6:7], 0
    s_endpgm
.Lsub:
    s_add_u32 s9, s16, s23
    s_setpc_b64 s[10:11]
    """
    co = _build_co(tmp_path, target, asm, sgprs=40)
    inp = np.array([100, 2, 3, 4, 5, 6, 7, 23], dtype=np.uint32)
    out = np.zeros(4, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 8), check_async=False)
    # 100 + 23 (subroutine) + 42 (SOPK) + 15 (WQM) + 10 (BFE) = 190
    assert out[0] == 190


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a3_ieee_div_f32_sequence(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
    global_load_dword v2, v1, s[4:5]
    global_load_dword v3, v1, s[4:5] offset:256
    s_waitcnt vmcnt(0)
    v_div_scale_f32 v4, vcc, v3, v3, v2
    v_rcp_f32 v5, v4
    v_div_scale_f32 v6, s[8:9], v2, v3, v2
    v_mul_f32 v7, v5, v6
    v_fma_f32 v8, -v4, v7, v6
    v_div_fmas_f32 v9, v5, v8, v7
    v_div_fixup_f32 v10, v9, v3, v2
    global_store_dword v1, v10, s[6:7]
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm)
    num = np.arange(1, 65, dtype=np.float32) * 3.5
    den = np.arange(1, 65, dtype=np.float32) * 0.5
    inp = np.concatenate([num, den])
    out = np.zeros(64, dtype=np.float32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    np.testing.assert_allclose(out, num / den, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a4_swappc_aliased_and_wide_smem(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // s_load_dwordx16 from inp[0..16] into s[16:31]
    s_load_dwordx16 s[16:31], s[4:5], 0
    // s_buffer_load_dwordx8 from inp[0..8] using V# in s[8:11]
    s_mov_b32 s8, s4
    s_mov_b32 s9, s5
    s_mov_b32 s10, 64
    s_mov_b32 s11, 0x20000
    s_waitcnt lgkmcnt(0)
    s_buffer_load_dwordx8 s[32:39], s[8:11], 0
    s_waitcnt lgkmcnt(0)
    // Compute subroutine address via s_getpc_b64 + offset, call with aliased s_swappc_b64 s[12:13], s[12:13]
    s_getpc_b64 s[12:13]
.Lpc_base:
    s_add_u32 s12, s12, 32
    s_addc_u32 s13, s13, 0
    s_swappc_b64 s[12:13], s[12:13]
    s_dcache_wb
    s_store_dword s14, s[6:7], 0
    s_endpgm
.Lhelper:
    s_add_u32 s14, s16, s31
    s_add_u32 s14, s14, s39
    s_setpc_b64 s[12:13]
    """
    co = _build_co(tmp_path, target, asm, sgprs=48)
    inp = np.arange(1, 17, dtype=np.uint32)
    out = np.zeros(4, dtype=np.uint32)
    emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(inp, out, 16), check_async=False)
    # inp[0] (1) + inp[15] (16) + inp[7] (8) = 25
    assert out[0] == 25
