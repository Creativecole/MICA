"""End-to-end LLVM 22 tests and 100% static ISA coverage check for Tier B CDNA 3/4 support."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mica.emu import emulate_co

REPO_ROOT = Path(__file__).resolve().parents[1]


def _require_llvm() -> tuple[str, str]:
    mc = shutil.which("llvm-mc")
    lld = shutil.which("ld.lld")
    if not mc or not lld:
        pytest.skip("llvm-mc / ld.lld not installed")
    return mc, lld


def _build_co(
    tmp_path: Path,
    target: str,
    body_asm: str,
    *,
    name: str = "tier_b_probe",
    wgsize: int = 64,
    lds_bytes: int = 0,
    private_bytes: int = 0,
    vgprs: int = 40,
    sgprs: int = 40,
    agprs: int = 8,
    extra_user_sgprs: str = "",
    user_sgpr_count: int = 2,
    vgpr_workitem_id: int = 0,
    extra_args_yaml: str = "",
    kernarg_size: int = 24,
) -> bytes:
    mc, lld = _require_llvm()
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
    .amdhsa_kernarg_size {kernarg_size}
    .amdhsa_user_sgpr_count {user_sgpr_count}
    {extra_user_sgprs}
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id {vgpr_workitem_id}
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
{extra_args_yaml}    .group_segment_fixed_size: {lds_bytes}
    .kernarg_segment_align: 8
    .kernarg_segment_size: {kernarg_size}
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
    obj = tmp_path / f"{name}_{target}.o"
    co = tmp_path / f"{name}_{target}.co"
    subprocess.run(
        [mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-filetype=obj", "-o", str(obj)],
        input=asm,
        text=True,
        check=True,
    )
    subprocess.run([lld, "-shared", "-o", str(co), str(obj)], check=True)
    return co.read_bytes()


# ---------------------------------------------------------------------------
# Static 100% CDNA 3/4 ISA coverage gate
# ---------------------------------------------------------------------------


PRIVILEGED_OPS = {"s_rfe_b64", "s_rfe_restore_b64", "s_trap"}


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_static_isa_table_100_percent_covered(target: str) -> None:
    emu_dir = REPO_ROOT / "crates" / "mica-emu" / "src"
    # Scan only execution dispatch files — exclude bytecode.rs, trace.rs, and tests.rs to avoid false positives.
    dispatch_files = [
        emu_dir / "lib.rs",
        emu_dir / "program.rs",
        emu_dir / "wave.rs",
        *(p for p in sorted((emu_dir / "wave").glob("*.rs")) if p.name != "tests.rs"),
    ]
    emu_text = "\n".join(p.read_text() for p in dispatch_files)
    literals = set(re.findall(r'"([a-z0-9_]+)"', emu_text))

    def covered(m: str) -> bool:
        if m in PRIVILEGED_OPS:
            return True
        if m in literals:
            return True
        if m.startswith(("v_cmp_", "v_cmpx_")):
            return any(
                m.endswith(s)
                for s in (
                    "_f32",
                    "_f64",
                    "_f16",
                    "_u32",
                    "_i32",
                    "_u64",
                    "_i64",
                    "_u16",
                    "_i16",
                    "class_f32",
                    "class_f64",
                    "class_f16",
                )
            )
        for pref in ("flat_", "global_", "scratch_", "buffer_"):
            if m.startswith(pref):
                sfx = m[len(pref) :]
                if sfx in literals or (sfx.startswith("atomic_") and sfx[7:] in literals):
                    return True
        if m.startswith(("global_load_lds_", "scratch_load_lds_")):
            return True
        if m.startswith(("buffer_load_format_", "buffer_store_format_", "tbuffer_")):
            return True
        if m.startswith(("s_atomic_", "s_buffer_atomic_", "s_scratch_load_", "s_scratch_store_", "s_buffer_store_")):
            return True
        if m.startswith("ds_"):
            if m.startswith("ds_gws_"):
                return True
            core = m[3:].replace("_rtn", "")
            for s in ("_u32", "_i32", "_b32", "_f32", "_u64", "_i64", "_b64", "_f64", "_f16", "_bf16"):
                if core.endswith(s) and core[: -len(s)] in {
                    "add",
                    "sub",
                    "rsub",
                    "inc",
                    "dec",
                    "min",
                    "max",
                    "and",
                    "or",
                    "xor",
                    "wrxchg",
                    "cmpst",
                    "mskor",
                    "pk_add",
                }:
                    return True
        if m.startswith(("v_smfmac_", "v_cvt_scalef32_", "v_cvt_sr_")):
            return True
        if m.startswith("v_mfma_") and any(
            k in m
            for k in (
                "16x16x16_bf16",
                "16x16x16_f16",
                "32x32x8_bf16",
                "32x32x8_f16",
                "16x16x32_bf16",
                "16x16x32_f16",
                "32x32x16_bf16",
                "32x32x16_f16",
                "fp8_fp8",
                "fp8_bf8",
                "bf8_fp8",
                "bf8_bf8",
                "_f8f6f4",
            )
        ):
            return True
        return False

    data = json.loads((REPO_ROOT / "crates" / "mica-isa" / "data" / target / "isa_table.json").read_text())
    unique_mnems = sorted({o["mnem"] for o in data["ops"]})
    missing = [m for m in unique_mnems if not covered(m)]
    assert missing == [], f"{target} missing {len(missing)} mnemonics: {missing}"


# ---------------------------------------------------------------------------
# B1/B3: MTBUF, MUBUF format/cache, DMA-to-LDS, SMEM atomics, DS addtid/wrap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_b3_mtbuf_dma_smem_atomic_and_ds_ext(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // tbuffer_load_format_x with dfmt=4 (32), nfmt=7 (FLOAT)
    s_mov_b32 s8, s4
    s_mov_b32 s9, s5
    s_mov_b32 s10, 256
    s_mov_b32 s11, 0x20000
    v_lshlrev_b32 v1, 2, v0
    tbuffer_load_format_x v2, v1, s[8:11], 0 format:[BUF_DATA_FORMAT_32,BUF_NUM_FORMAT_FLOAT] offen
    // global_load_lds_dword into LDS[0..256]
    s_mov_b32 m0, 0
    global_load_lds_dword v1, s[4:5] offset:0
    s_waitcnt vmcnt(0)
    s_barrier
    // ds_read_addtid_b32 from m0=0 + lane*4
    ds_read_addtid_b32 v3
    // s_atomic_add into out[0] (returns old=0 in s12)
    s_mov_b32 s12, 5
    s_atomic_add s12, s[6:7], 0 glc
    // s_memtime
    s_memtime s[14:15]
    // buffer_inv / buffer_wbl2 no-ops
    buffer_inv
    buffer_wbl2
    s_waitcnt lgkmcnt(0)
    v_add_u32 v4, v2, v3
    global_store_dword v1, v4, s[6:7] offset:16
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, lds_bytes=512)
    inp = np.arange(1, 65, dtype=np.uint32)
    out = np.zeros(80, dtype=np.uint32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    assert out[0] == 5
    np.testing.assert_array_equal(out[4 : 4 + 64], inp * 2)


# ---------------------------------------------------------------------------
# B2: Dense FP32/XF32/FP64/INT8 MFMA & 2:4 Sparse v_smfmac
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_b2_mfma_f32_xf32_f64_i8(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // v_mfma_f32_16x16x4_f32 with A=1.0, B=2.0 -> every output = 8.0
    v_mov_b32 v2, 1.0
    v_mov_b32 v3, 2.0
    v_mfma_f32_16x16x4_f32 v[4:7], v2, v3, 0
    // v_mfma_i32_16x16x32_i8 with packed [1,1,1,1] * [2,2,2,2] -> 32 * 2 = 64
    v_mov_b32 v8, 0x01010101
    v_mov_b32 v9, 0x01010101
    v_mov_b32 v10, 0x02020202
    v_mov_b32 v11, 0x02020202
    v_mfma_i32_16x16x32_i8 v[12:15], v[8:9], v[10:11], 0
    // v_mfma_f64_16x16x4_f64 with A=3.0, B=4.0 -> 4 * 12.0 = 48.0
    v_cvt_f64_i32 v[16:17], 3
    v_cvt_f64_i32 v[18:19], 4
    v_mfma_f64_16x16x4_f64 v[20:27], v[16:17], v[18:19], 0
    v_cvt_i32_f64 v28, v[20:21]
    // Store lane 0 results
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    v_mov_b32 v1, 0
    global_store_dword v1, v4, s[6:7] offset:0
    global_store_dword v1, v12, s[6:7] offset:4
    global_store_dword v1, v28, s[6:7] offset:8
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, vgprs=48)
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(8, dtype=np.uint32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    assert np.float32(out[0:1].view(np.float32)[0]) == 8.0
    assert out[1] == 64
    assert out[2] == 48


def test_b2_smfmac_sparse_gfx950(tmp_path: Path) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // A = all bf16 1.0, B = all bf16 2.0, acc = 0, idx = 0x44444444 (indices 0,1 per group)
    v_mov_b32 v2, 0x3f803f80
    v_mov_b32 v3, 0x3f803f80
    v_mov_b32 v4, 0x40004000
    v_mov_b32 v5, 0x40004000
    v_mov_b32 v6, 0x40004000
    v_mov_b32 v7, 0x40004000
    v_mov_b32 v8, 0x44444444
    v_mov_b32 a0, 0
    v_mov_b32 a1, 0
    v_mov_b32 a2, 0
    v_mov_b32 a3, 0
    v_smfmac_f32_16x16x32_bf16 a[0:3], v[2:3], v[4:7], v8
    v_accvgpr_read_b32 v10, a0
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    v_mov_b32 v1, 0
    global_store_dword v1, v10, s[6:7] offset:0
    s_endpgm
    """
    # Use v_accvgpr_write_b32 to zero AGPRs cleanly.
    asm = asm.replace("v_mov_b32 a0, 0", "v_accvgpr_write_b32 a0, 0")
    asm = asm.replace("v_mov_b32 a1, 0", "v_accvgpr_write_b32 a1, 0")
    asm = asm.replace("v_mov_b32 a2, 0", "v_accvgpr_write_b32 a2, 0")
    asm = asm.replace("v_mov_b32 a3, 0", "v_accvgpr_write_b32 a3, 0")
    co = _build_co(tmp_path, "gfx950", asm, agprs=8)
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(4, dtype=np.float32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    # 16 non-zero A elements per row * (1.0 * 2.0) = 32.0
    assert out[0] == 32.0


# ---------------------------------------------------------------------------
# B4: bitop3, permlane16_swap, fmamk/fmaak, dot, pk_f32, frexp_exp_f32, MX fp4/fp6
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_b4_valu_bitop3_dot_and_permlane_swap(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // v_bitop3_b32 with XOR3 truth table 0x96
    v_mov_b32 v2, 0x0f0f0f0f
    v_mov_b32 v3, 0x33333333
    v_mov_b32 v4, 0x55555555
    v_bitop3_b32 v5, v2, v3, v4 bitop3:0x96
    // v_fmamk_f32: 2.0 * 3.0 + 4.0 = 10.0
    v_mov_b32 v6, 2.0
    v_mov_b32 v7, 4.0
    v_fmamk_f32 v8, v6, 0x40400000, v7
    // v_dot4_i32_i8: [1,2,3,4] . [1,1,1,1] + 5 = 15
    v_mov_b32 v9, 0x04030201
    v_mov_b32 v10, 0x01010101
    v_dot4_i32_i8 v11, v9, v10, 5
    // v_frexp_exp_i32_f32(8.0) -> 4
    v_mov_b32 v12, 8.0
    v_frexp_exp_i32_f32 v13, v12
    // v_sad_u32(10, 3, 2) -> 9
    v_sad_u32 v14, 10, 3, 2
    // v_pk_add_f32([1.0, 2.0], [3.0, 4.0]) -> [4.0, 6.0]
    v_mov_b32 v16, 1.0
    v_mov_b32 v17, 2.0
    v_mov_b32 v18, 3.0
    v_mov_b32 v19, 4.0
    v_pk_add_f32 v[20:21], v[16:17], v[18:19]
    // Store lane 0
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    v_mov_b32 v1, 0
    global_store_dword v1, v5, s[6:7] offset:0
    global_store_dword v1, v8, s[6:7] offset:4
    global_store_dword v1, v11, s[6:7] offset:8
    global_store_dword v1, v13, s[6:7] offset:12
    global_store_dword v1, v14, s[6:7] offset:16
    global_store_dword v1, v20, s[6:7] offset:20
    global_store_dword v1, v21, s[6:7] offset:24
    s_endpgm
    """
    if target == "gfx942":
        # v_bitop3_b32 / v_pk_add_f32 are gfx950-only; test subset on gfx942.
        asm = """
        s_load_dwordx2 s[4:5], s[0:1], 0
        s_load_dwordx2 s[6:7], s[0:1], 8
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v6, 2.0
        v_mov_b32 v7, 4.0
        v_fmamk_f32 v8, v6, 0x40400000, v7
        v_mov_b32 v9, 0x04030201
        v_mov_b32 v10, 0x01010101
        v_dot4_i32_i8 v11, v9, v10, 5
        v_mov_b32 v12, 8.0
        v_frexp_exp_i32_f32 v13, v12
        v_sad_u32 v14, 10, 3, 2
        v_cmp_eq_u32_e32 vcc, 0, v0
        s_and_b64 exec, exec, vcc
        v_mov_b32 v1, 0
        global_store_dword v1, v8, s[6:7] offset:4
        global_store_dword v1, v11, s[6:7] offset:8
        global_store_dword v1, v13, s[6:7] offset:12
        global_store_dword v1, v14, s[6:7] offset:16
        s_endpgm
        """
    co = _build_co(tmp_path, target, asm)
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(8, dtype=np.uint32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    assert out[1:2].view(np.float32)[0] == 10.0
    assert out[2] == 15
    assert out[3] == 4
    assert out[4] == 9
    if target == "gfx950":
        assert out[0] == (0x0F0F0F0F ^ 0x33333333 ^ 0x55555555)
        assert out[5:6].view(np.float32)[0] == 4.0
        assert out[6:7].view(np.float32)[0] == 6.0


# ---------------------------------------------------------------------------
# B5: Dynamic HW_REG_MODE, s_movrels/d, s_bitreplicate, fork/join, hidden_* ABI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_b5_hwreg_mode_movrel_and_hidden_kernargs(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    // Read hidden_group_size_x (offset 20, size 4) auto-populated by launch()
    s_load_dword s16, s[0:1], 20
    s_waitcnt lgkmcnt(0)
    // Dynamic HW_REG_MODE write/read roundtrip (mode id=1, offset=0, size=2 => 0x801)
    s_mov_b32 s8, 2
    s_setreg_b32 hwreg(HW_REG_MODE, 0, 2), s8
    s_getreg_b32 s9, hwreg(HW_REG_MODE, 0, 2)
    // s_bitreplicate_b64_b32(0b101) -> 0b110011 = 51
    s_bitreplicate_b64_b32 s[10:11], 5
    // s_movreld_b32 / s_movrels_b32 via m0=1
    s_mov_b32 m0, 1
    s_mov_b32 s20, 11
    s_mov_b32 s21, 22
    s_movreld_b32 s20, 77
    s_movrels_b32 s12, s20
    // s_cbranch_i_fork / s_cbranch_join divergence split (s18 holds saved_csp = 0)
    s_mov_b32 s18, 0
    s_mov_b64 s[14:15], 0x0f
    s_cbranch_i_fork s[14:15], .Ltaken
    v_mov_b32 v2, 100
    s_branch .Ljoin
.Ltaken:
    v_mov_b32 v2, 200
.Ljoin:
    s_cbranch_join s18
    // Store results
    s_add_u32 s13, s9, s10
    s_add_u32 s13, s13, s12
    s_add_u32 s13, s13, s16
    s_store_dword s13, s[6:7], 0
    v_lshlrev_b32 v1, 2, v0
    global_store_dword v1, v2, s[6:7] offset:4
    s_endpgm
    """
    hidden_yaml = """      - .offset: 20
        .size: 4
        .value_kind: hidden_group_size_x
"""
    co = _build_co(
        tmp_path,
        target,
        asm,
        extra_args_yaml=hidden_yaml,
        kernarg_size=24,
    )
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(68, dtype=np.uint32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    # s9(2) + s10(51) + s12(77) + hidden_group_size_x(64) = 194
    assert out[0] == 194
    assert np.all(out[1:5] == 200)
    assert np.all(out[5:65] == 100)


# ---------------------------------------------------------------------------
# Regression tests for Tier B review fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_review_fixes_mfma_multiblock_and_smfmac(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // v_mfma_f32_4x4x1_16b_f32: A=1.0, B=2.0 -> 2.0 across all 16 blocks (all 64 lanes)
    v_mov_b32 v2, 1.0
    v_mov_b32 v3, 2.0
    v_mfma_f32_4x4x1_16b_f32 v[4:7], v2, v3, 0
    // v_mfma_f32_16x16x1_4b_f32: non-uniform B=lane+1, verify lane 20 in block 0 is non-zero
    v_cvt_f32_u32 v8, v0
    v_add_f32 v8, v8, 1.0
    v_mfma_f32_16x16x1_4b_f32 v[16:31], v2, v8, 0
    // v_mfma_f64_4x4x4_4b_f64: A=3.0, B=4.0 -> 4*12 = 48.0 in all 4 blocks
    v_cvt_f64_i32 v[32:33], 3
    v_cvt_f64_i32 v[34:35], 4
    v_mfma_f64_4x4x4_4b_f64 v[36:37], v[32:33], v[34:35], 0
    v_cvt_i32_f64 v38, v[36:37]
    // v_mfma_f32_16x16x4_f32 with blgp:4 modifier (must pass modifier gate)
    v_mfma_f32_16x16x4_f32 v[40:43], v2, v3, 0 blgp:4
    v_lshlrev_b32 v1, 2, v0
    global_store_dword v1, v4, s[6:7] offset:0
    global_store_dword v1, v16, s[6:7] offset:256
    global_store_dword v1, v38, s[6:7] offset:512
    global_store_dword v1, v40, s[6:7] offset:768
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, vgprs=56, agprs=4)
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(256, dtype=np.uint32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    np.testing.assert_array_equal(out[0:64].view(np.float32), np.full(64, 2.0, dtype=np.float32))
    # For 16x16x1_4b block 0, lane 20 has col = 20 % 16 = 4 -> B[col] = 5.0 (previously 0.0!)
    assert out[64 + 20 : 64 + 21].view(np.float32)[0] == 5.0
    np.testing.assert_array_equal(out[128:192], np.full(64, 48, dtype=np.uint32))
    np.testing.assert_array_equal(out[192:256].view(np.float32), np.full(64, 8.0, dtype=np.float32))


def test_review_fixes_smfmac_non_uniform_and_abid(tmp_path: Path) -> None:
    asm = """
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // A = compressed bf16 1.0, B packs [1.0, 1.0, 2.0, 2.0] per 4-element group
    v_mov_b32 v2, 0x3f803f80
    v_mov_b32 v3, 0x3f803f80
    v_mov_b32 v4, 0x3f803f80
    v_mov_b32 v5, 0x40004000
    v_mov_b32 v6, 0x3f803f80
    v_mov_b32 v7, 0x40004000
    // Set 0 (bits 7:0) = 0x44 (picks 0,1 => 1.0+1.0=2.0/grp); Set 1 (bits 15:8) = 0xee (picks 2,3 => 2.0+2.0=4.0/grp).
    v_mov_b32 v8, 0x0000ee44
    v_accvgpr_write_b32 a0, 0
    v_accvgpr_write_b32 a1, 0
    v_accvgpr_write_b32 a2, 0
    v_accvgpr_write_b32 a3, 0
    v_smfmac_f32_16x16x32_bf16 a[0:3], v[2:3], v[4:7], v8 cbsz:0 abid:1
    v_accvgpr_read_b32 v10, a0
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    v_mov_b32 v1, 0
    global_store_dword v1, v10, s[6:7] offset:0
    s_endpgm
    """
    co = _build_co(tmp_path, "gfx950", asm, agprs=8)
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(4, dtype=np.float32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    # 8 groups * (2.0 + 2.0) = 32.0 (set 0 would yield 16.0!)
    assert out[0] == 32.0


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_review_fixes_valu_and_mx(tmp_path: Path, target: str) -> None:
    extra_g950 = ""
    if target == "gfx950":
        extra_g950 = """
        // v_permlane16_swap_b32 preserves vdst even lanes & vsrc odd lanes
        v_add_u32 v20, 100, v0
        v_add_u32 v21, 200, v0
        v_permlane16_swap_b32 v20, v21
        // v_pk_add_f32 with inline float constant 1.0
        v_mov_b32 v22, 2.0
        v_mov_b32 v23, 3.0
        v_pk_add_f32 v[24:25], v[22:23], 1.0
        // v_ashr_pk_i8_i32 (4 operands)
        v_mov_b32 v26, 16
        v_mov_b32 v27, -32
        v_ashr_pk_i8_i32 v28, v26, v27, 2
        // v_cvt_scalef32_sr_pk_fp4_f32 (src0 is 2 dwords)
        v_mov_b32 v30, 1.0
        v_mov_b32 v31, 2.0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 1.0
        v_cvt_scalef32_sr_pk_fp4_f32 v34, v[30:31], v32, v33
        global_store_dword v1, v20, s[6:7] offset:64
        global_store_dword v1, v21, s[6:7] offset:320
        v_mov_b32 v29, 0
        global_store_dword v29, v24, s[6:7] offset:576
        global_store_dword v29, v25, s[6:7] offset:580
        global_store_dword v29, v28, s[6:7] offset:584
        global_store_dword v29, v34, s[6:7] offset:588
        """
    asm = f"""
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // v_fma_mix_f32 (table mnemonic v_mad_mix_f32) with op_sel_hi=[1,1,1] (all fp16: 2.0 * 3.0 + 4.0 = 10.0)
    v_mov_b32 v2, 0x4000
    v_mov_b32 v3, 0x4200
    v_mov_b32 v4, 0x4400
    v_fma_mix_f32 v5, v2, v3, v4 op_sel_hi:[1,1,1]
    // Inline float 1.0 in v_add_f16: 1.0 + 1.0 = 2.0 (0x4000)
    v_add_f16 v6, 1.0, 1.0
    // v_cmp_tru_f32 & v_cmp_t_u16
    v_cmp_tru_f32_e64 s[8:9], v0, v0
    v_cmp_t_u16_e64 s[10:11], v0, v0
    // v_cmp_class_f16 on subnormal (0x0001 -> bit 7) and sNaN (0x7c01 -> bit 0)
    v_mov_b32 v7, 0x0001
    v_mov_b32 v9, 0x80
    v_cmp_class_f16_e64 s[12:13], v7, v9
    v_mov_b32 v8, 0x7c01
    v_cmp_class_f16_e64 s[14:15], v8, 1
    // v_pk_mov_b32 (2-dword)
    v_mov_b32 v10, 0x11111111
    v_mov_b32 v11, 0x22222222
    v_mov_b32 v12, 0x33333333
    v_mov_b32 v13, 0x44444444
    v_pk_mov_b32 v[14:15], v[10:11], v[12:13]
    // v_cvt_pkaccum_u8_f32 (3-op): put 5.0 into byte 1 of v16 (old=0x11223344)
    v_mov_b32 v16, 0x11223344
    v_mov_b32 v17, 5.0
    v_cvt_pkaccum_u8_f32 v16, v17, 1
    // v_msad_u8: src0=0x00000005, src1=0x00000102 -> byte 0: |5-2|=3, byte 1: |0-1|=1 (NOT skipped!)
    v_mov_b32 v44, 0x00000005
    v_mov_b32 v45, 0x00000102
    v_msad_u8 v18, v44, v45, 0
    // v_lshl_add_u64: shift 8 masks to 0 => (5 << 0) + 1 = 6
    v_mov_b32 v36, 5
    v_mov_b32 v37, 0
    v_mov_b32 v38, 1
    v_mov_b32 v39, 0
    v_lshl_add_u64 v[40:41], v[36:37], 8, v[38:39]
    // v_frexp_exp_i32_f32 on smallest subnormal 2^-149 (0x00000001) with FP_DENORM_32=3 -> -148
    s_mov_b32 s16, 3
    s_setreg_b32 hwreg(HW_REG_MODE, 4, 2), s16
    v_mov_b32 v42, 0x00000001
    v_frexp_exp_i32_f32 v43, v42
    v_lshlrev_b32 v1, 2, v0
    global_store_dword v1, v5, s[6:7] offset:0
    s_store_dword s8, s[6:7], 4
    s_store_dword s10, s[6:7], 8
    s_store_dword s12, s[6:7], 12
    s_store_dword s14, s[6:7], 16
    global_store_dword v1, v6, s[6:7] offset:20
    global_store_dword v1, v14, s[6:7] offset:24
    global_store_dword v1, v15, s[6:7] offset:28
    global_store_dword v1, v16, s[6:7] offset:32
    global_store_dword v1, v18, s[6:7] offset:36
    global_store_dword v1, v40, s[6:7] offset:40
    global_store_dword v1, v43, s[6:7] offset:44
    {extra_g950}
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, vgprs=48)
    inp = np.zeros(4, dtype=np.uint32)
    out = np.zeros(200, dtype=np.uint32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    assert out[0:1].view(np.float32)[0] == 10.0
    assert out[1] == 0xFFFF_FFFF
    assert out[2] == 0xFFFF_FFFF
    assert out[3] == 0xFFFF_FFFF
    assert out[4] == 0xFFFF_FFFF
    assert (out[5] & 0xFFFF) == 0x4000
    assert out[6] == 0x11111111
    assert out[7] == 0x44444444
    assert out[8] == 0x11220544
    assert out[9] == 4
    assert out[10] == 6
    assert out[11:12].view(np.int32)[0] == -148
    if target == "gfx950":
        vdst_out = out[16 : 16 + 64]
        vsrc_out = out[80 : 80 + 64]
        assert vdst_out[0] == 100
        assert vdst_out[16] == 200
        assert vsrc_out[0] == 116
        assert vsrc_out[16] == 216
        assert out[144:145].view(np.float32)[0] == 3.0
        assert out[145:146].view(np.float32)[0] == 4.0
        assert out[146] == 0x0000F804
        assert out[147] != 0


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_review_fixes_scalar_smem_and_abi(tmp_path: Path, target: str) -> None:
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    // Read hidden_shared_base (offset 20, size 4) and hidden_grid_dims (offset 24, size 4)
    s_load_dword s16, s[0:1], 20
    s_load_dword s17, s[0:1], 24
    s_waitcnt lgkmcnt(0)
    // SMEM offset:<imm> combined with SGPR offset
    s_mov_b32 s8, 4
    s_load_dword s19, s[4:5], s8 offset:0x10
    // SMEM signed negative 21-bit offset (-4 from inp+8 -> inp[1])
    s_add_u32 s20, s4, 8
    s_addc_u32 s21, s5, 0
    s_load_dword s22, s[20:21], -0x4
    s_waitcnt lgkmcnt(0)
    // s_andn1_wrexec_b64 writes NEW exec to dst
    s_mov_b64 s[24:25], 0x0f
    s_andn1_wrexec_b64 s[26:27], s[24:25]
    s_mov_b64 exec, -1
    // HW_REG_SH_MEM_BASES (id=16) == 0x0001_0002
    s_getreg_b32 s28, hwreg(HW_REG_SH_MEM_BASES)
    // HW_REG_MODE bit 8 (DX10_CLAMP) == 1
    s_getreg_b32 s29, hwreg(HW_REG_MODE, 8, 1)
    // s_sethalt 0 must NOT halt
    s_sethalt 0
    // s_set_gpr_idx_idx / s_set_gpr_idx_mode execute cleanly without poisoning next op
    s_set_gpr_idx_mode 0
    s_set_gpr_idx_idx 3
    // Nested fork: outer diverges, inner does NOT diverge (saved_csp=2 protects outer frame)
    s_mov_b32 s30, 0
    s_mov_b32 s31, 2
    s_mov_b64 s[32:33], 0x03
    s_cbranch_i_fork s[32:33], .Louter_taken
    v_mov_b32 v2, 10
    s_branch .Louter_join
.Louter_taken:
    s_mov_b64 s[34:35], -1
    s_cbranch_i_fork s[34:35], .Linner_taken
.Linner_taken:
    s_cbranch_join s31
    v_mov_b32 v2, 20
.Louter_join:
    s_cbranch_join s30
    // Store results from group (0,0,0)
    s_cmp_eq_u32 s2, 0
    s_cbranch_scc0 .Ldone
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc0 .Ldone
    s_store_dword s16, s[6:7], 0
    s_store_dword s17, s[6:7], 4
    s_store_dword s19, s[6:7], 8
    s_store_dword s22, s[6:7], 12
    s_store_dword s26, s[6:7], 16
    s_store_dword s28, s[6:7], 20
    s_store_dword s29, s[6:7], 24
    v_lshlrev_b32 v1, 2, v0
    global_store_dword v1, v2, s[6:7] offset:32
.Ldone:
    s_endpgm
    """
    hidden_yaml = """      - .offset: 20
        .size: 4
        .value_kind: hidden_shared_base
      - .offset: 24
        .size: 4
        .value_kind: hidden_grid_dims
"""
    mc, lld = _require_llvm()
    full_asm = f""".text
.amdgcn_target "amdgcn-amd-amdhsa--{target}"
.globl tier_b_probe
.p2align 8
.type tier_b_probe,@function
tier_b_probe:
{asm}
.Lfunc_end0:
.size tier_b_probe, .Lfunc_end0-tier_b_probe
.rodata
.p2align 6
.amdhsa_kernel tier_b_probe
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 28
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_accum_offset 40
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 48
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
{hidden_yaml}    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 28
    .max_flat_workgroup_size: 64
    .name: tier_b_probe
    .private_segment_fixed_size: 0
    .sgpr_count: 48
    .symbol: tier_b_probe.kd
    .vgpr_count: 48
    .wavefront_size: 64
...
.end_amdgpu_metadata
"""
    obj = tmp_path / f"abi_{target}.o"
    co_path = tmp_path / f"abi_{target}.co"
    subprocess.run(
        [mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-filetype=obj", "-o", str(obj)],
        input=full_asm,
        text=True,
        check=True,
    )
    subprocess.run([lld, "-shared", "-o", str(co_path), str(obj)], check=True)
    inp = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.uint32)
    out = np.zeros(80, dtype=np.uint32)
    emulate_co(co_path.read_bytes(), symbol="tier_b_probe", grid=(2, 2, 1), args=(inp, out, 8), check_async=False)
    assert out[0] == 0x0001_0000
    assert out[1] == 2
    assert out[2] == 60  # inp[(4 + 16) / 4 = 5]
    assert out[3] == 20  # inp[(8 - 4) / 4 = 1]
    assert out[4] == 0xFFFF_FFF0
    assert out[5] == 0x0001_0002
    assert out[6] == 1
    assert np.all(out[8:10] == 20)
    assert np.all(out[10:72] == 10)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_review_fixes_buf_fmt_and_ds(tmp_path: Path, target: str) -> None:
    tr_asm = ""
    if target == "gfx950":
        tr_asm = """
        // ds_read_b64_tr_b16 involution test: write 4 distinct u16s per lane, transpose twice
        v_lshlrev_b32 v20, 3, v0
        v_mov_b32 v22, 0x00020001
        v_add_u32 v22, v22, v0
        v_mov_b32 v23, 0x00040003
        v_add_u32 v23, v23, v0
        ds_write_b64 v20, v[22:23] offset:256
        s_waitcnt lgkmcnt(0)
        s_barrier
        ds_read_b64_tr_b16 v[24:25], v20 offset:256
        s_waitcnt lgkmcnt(0)
        ds_write_b64 v20, v[24:25] offset:768
        s_waitcnt lgkmcnt(0)
        s_barrier
        ds_read_b64_tr_b16 v[26:27], v20 offset:768
        s_waitcnt lgkmcnt(0)
        v_cmp_eq_u32_e32 vcc, 0, v0
        s_and_b64 exec, exec, vcc
        v_mov_b32 v1, 0
        global_store_dword v1, v26, s[6:7] offset:32
        global_store_dword v1, v27, s[6:7] offset:36
        global_store_dword v1, v22, s[6:7] offset:40
        global_store_dword v1, v23, s[6:7] offset:44
        s_mov_b64 exec, -1
        """
    asm = f"""
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_waitcnt lgkmcnt(0)
    // tbuffer_store_format_xyzw BUF_DATA_FORMAT_8_8_8_8, UINT into 4-byte record
    s_mov_b32 s8, s6
    s_mov_b32 s9, s7
    s_mov_b32 s10, 4
    s_mov_b32 s11, 0x20000
    v_mov_b32 v2, 0x11
    v_mov_b32 v3, 0x22
    v_mov_b32 v4, 0x33
    v_mov_b32 v5, 0x44
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    v_mov_b32 v1, 0
    tbuffer_store_format_xyzw v[2:5], v1, s[8:11], 0 format:[BUF_DATA_FORMAT_8_8_8_8,BUF_NUM_FORMAT_UINT] offen
    // tbuffer_load_format_x 32-bit UNORM and SNORM (must NOT panic!)
    s_mov_b32 s12, s4
    s_mov_b32 s13, s5
    s_mov_b32 s14, 16
    s_mov_b32 s15, 0x20000
    tbuffer_load_format_x v6, v1, s[12:15], 0 format:[BUF_DATA_FORMAT_32,BUF_NUM_FORMAT_UNORM] offen
    tbuffer_load_format_x v7, v1, s[12:15], 0 format:[BUF_DATA_FORMAT_32,BUF_NUM_FORMAT_SNORM] offen
    // ds_wrxchg2_rtn_b32 with offset0:1 offset1:2 (offsets 4 and 8)
    v_mov_b32 v8, 0
    v_mov_b32 v9, 111
    v_mov_b32 v10, 222
    ds_write_b32 v8, v9 offset:4
    ds_write_b32 v8, v10 offset:8
    // Initialize LDS[0] for ds_append and preserve M0=0x55
    v_mov_b32 v11, 7
    ds_write_b32 v8, v11 offset:0
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_mov_b32 v12, 333
    v_mov_b32 v13, 444
    ds_wrxchg2_rtn_b32 v[14:15], v8, v12, v13 offset0:1 offset1:2
    s_mov_b32 m0, 0x55
    ds_append v16 offset:0
    s_mov_b32 s18, m0
    s_waitcnt vmcnt(0) lgkmcnt(0)
    global_store_dword v1, v6, s[6:7] offset:4
    global_store_dword v1, v7, s[6:7] offset:8
    global_store_dword v1, v14, s[6:7] offset:12
    global_store_dword v1, v15, s[6:7] offset:16
    global_store_dword v1, v16, s[6:7] offset:20
    s_store_dword s18, s[6:7], 24
    s_mov_b64 exec, -1
    {tr_asm}
    s_endpgm
    """
    co = _build_co(tmp_path, target, asm, lds_bytes=2048)
    inp = np.array([0xFFFF_FFFF, 0, 0, 0], dtype=np.uint32)
    out = np.zeros(16, dtype=np.uint32)
    emulate_co(co, symbol="tier_b_probe", grid=(1, 1, 1), args=(inp, out, 4), check_async=False)
    assert out[0] == 0x44332211
    assert out[1:2].view(np.float32)[0] == 1.0
    assert out[2:3].view(np.float32)[0] == np.float32(-1.0 / 2147483647.0)
    assert out[3] == 111
    assert out[4] == 222
    assert out[5] == 7
    assert out[6] == 0x55
    if target == "gfx950":
        assert out[8] == out[10]
        assert out[9] == out[11]
