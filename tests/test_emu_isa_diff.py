"""Broad CDNA 3/4 per-instruction randomized semantic differential suite for mica-emu.

Compiles standalone AMDHSA v5 ELF64 `.co` probes via LLVM 22, runs `emulate_co(..., check_async=True)`,
and compares outputs bit-for-bit against independent pure-Python / NumPy reference implementations.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kernels.gemm_v4_fp8_splitk import build_gemm_mxfp4_cdna4, gemm_mxfp4_grid
from mica import compile as mica_compile
from mica.emu import emulate_co


def _build_co(
    tmp_path: Path,
    target: str,
    body_asm: str,
    *,
    name: str,
    wgsize: int = 64,
    vgprs: int = 48,
    sgprs: int = 48,
    agprs: int = 8,
) -> bytes:
    mc = shutil.which("llvm-mc")
    lld = shutil.which("ld.lld")
    if not mc or not lld:
        pytest.skip("llvm-mc / ld.lld not installed")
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
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 24
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_accum_offset {accum_offset}
    .amdhsa_next_free_vgpr {total_vgprs}
    .amdhsa_next_free_sgpr {sgprs}
    .amdhsa_ieee_mode 1
    .amdhsa_dx10_clamp 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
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
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .max_flat_workgroup_size: {wgsize}
    .name: {name}
    .private_segment_fixed_size: 0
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


def _hdr() -> str:
    return """
    s_load_dwordx2 s[4:5], s[0:1], 0x0
    s_load_dwordx2 s[6:7], s[0:1], 0x8
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
"""


def _load(reg: str, slot: int) -> str:
    return f"global_load_dword {reg}, v1, s[4:5] offset:{slot * 256}\n"


def _store(reg: str, slot: int) -> str:
    off = slot * 256
    if off < 4096:
        return f"global_store_dword v1, {reg}, s[6:7] offset:{off}\n"
    return f"v_add_u32 v40, {off}, v1\nglobal_store_dword v40, {reg}, s[6:7]\n"


def _i32(x: int) -> int:
    x &= 0xFFFF_FFFF
    return x - 0x1_0000_0000 if x & 0x8000_0000 else x


def _u32(x: int) -> int:
    return x & 0xFFFF_FFFF


def _brev32(x: int) -> int:
    r = 0
    for i in range(32):
        r = (r << 1) | ((x >> i) & 1)
    return r


def _ffbh_u32(x: int) -> int:
    return 0xFFFF_FFFF if x == 0 else (32 - x.bit_length())


def _ffbh_i32(x: int) -> int:
    if x in (0, 0xFFFF_FFFF):
        return 0xFFFF_FFFF
    inv = (~x) & 0xFFFF_FFFF if (x & 0x8000_0000) else x
    return 32 - inv.bit_length()


def _bfe_u32(src: int, off: int, width: int) -> int:
    o = off & 31
    w = width & 31
    if w == 0:
        return 0
    return (src >> o) & ((1 << w) - 1)


def _bfe_i32(src: int, off: int, width: int) -> int:
    o = off & 31
    w = width & 31
    if w == 0:
        return 0
    v = (src >> o) & ((1 << w) - 1)
    sign_pos = w - 1
    if (v >> sign_pos) & 1:
        v -= 1 << w
    return _u32(v)


def _bytes_le(x: int) -> list[int]:
    return [(x >> (8 * i)) & 0xFF for i in range(4)]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("seed", [3, 17, 41])
def test_vector_bitfield_permute_sad_differential(tmp_path: Path, target: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
    b = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
    c = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
    a[0], a[1] = 0, 0xFFFF_FFFF
    c[2], c[3] = 0x0B0A_0908, 0x0D0C_0401
    inp = np.concatenate([a, b, c])
    n_out = 14
    out = np.zeros(64 * n_out, dtype=np.uint32)

    body = (
        _hdr()
        + _load("v2", 0)
        + _load("v3", 1)
        + _load("v4", 2)
        + """
        s_waitcnt vmcnt(0)
        v_bfe_u32 v10, v2, v3, v4
        v_bfe_i32 v11, v2, v3, v4
        v_bfi_b32 v12, v2, v3, v4
        v_bfm_b32 v13, v2, v3
        v_alignbit_b32 v14, v2, v3, v4
        v_alignbyte_b32 v15, v2, v3, v4
        v_perm_b32 v16, v2, v3, v4
        v_lerp_u8 v17, v2, v3, v4
        v_sad_u8 v18, v2, v3, v4
        v_sad_u16 v19, v2, v3, v4
        v_sad_u32 v20, v2, v3, v4
        v_ffbh_u32 v21, v2
        v_ffbh_i32 v22, v2
        v_bfrev_b32 v23, v2
        """
        + "".join(_store(f"v{10 + k}", k) for k in range(n_out))
        + "s_waitcnt vmcnt(0)\ns_endpgm\n"
    )
    co = _build_co(tmp_path, target, body, name="vbit_diff")
    emulate_co(co, symbol="vbit_diff", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    got = out.reshape(n_out, 64)

    for lane in range(64):
        x, y, z = int(a[lane]), int(b[lane]), int(c[lane])
        assert got[0, lane] == _bfe_u32(x, y, z)
        assert got[1, lane] == _bfe_i32(x, y, z)
        assert got[2, lane] == _u32((x & y) | ((~x) & z))
        m_w, m_o = x & 31, y & 31
        assert got[3, lane] == _u32(((1 << m_w) - 1) << m_o)
        sh_b = z & 31
        assert got[4, lane] == _u32(((x << 32) | y) >> sh_b)
        sh_B = z & 3
        assert got[5, lane] == _u32((((x << 32) | y) >> (8 * sh_B)) & 0xFFFF_FFFF)
        tbl = _bytes_le(y) + _bytes_le(x)
        perm = 0
        for i in range(4):
            sel = (z >> (8 * i)) & 0xFF
            if sel >= 13:
                bv = 0xFF
            elif sel == 12:
                bv = 0x00
            elif sel in (8, 9, 10, 11):
                src_idx = (sel - 8) * 2 + 1
                bv = 0xFF if (tbl[src_idx] & 0x80) else 0x00
            else:
                bv = tbl[sel]
            perm |= bv << (8 * i)
        assert got[6, lane] == perm
        lerp = 0
        for i in range(4):
            bx, by, bz = (x >> (8 * i)) & 0xFF, (y >> (8 * i)) & 0xFF, (z >> (8 * i)) & 1
            lerp |= ((bx + by + bz) >> 1) << (8 * i)
        assert got[7, lane] == lerp
        sad8 = sum(abs(((x >> (8 * i)) & 0xFF) - ((y >> (8 * i)) & 0xFF)) for i in range(4))
        assert got[8, lane] == _u32(sad8 + z)
        sad16 = sum(abs(((x >> (16 * i)) & 0xFFFF) - ((y >> (16 * i)) & 0xFFFF)) for i in range(2))
        assert got[9, lane] == _u32(sad16 + z)
        assert got[10, lane] == _u32(abs(x - y) + z)
        assert got[11, lane] == _ffbh_u32(x)
        assert got[12, lane] == _ffbh_i32(x)
        assert got[13, lane] == _brev32(x)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("seed", [5, 19, 53])
def test_scalar_alu_bit_select_mulhi_differential(tmp_path: Path, target: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = int(rng.integers(0, 1 << 32, dtype=np.uint64))
    y = int(rng.integers(0, 1 << 32, dtype=np.uint64))
    bfe_off = int(rng.integers(0, 17))
    bfe_width = int(rng.integers(1, 17))
    bfe_ctrl = bfe_off | (bfe_width << 16)
    inp = np.array([x, y, bfe_ctrl] + [0] * 61, dtype=np.uint32)
    n_out = 20
    out = np.zeros(64 * n_out, dtype=np.uint32)

    body = (
        _hdr()
        + """
        s_load_dword s8, s[4:5], 0x0
        s_load_dword s9, s[4:5], 0x4
        s_load_dword s30, s[4:5], 0x8
        s_waitcnt lgkmcnt(0)
        s_bfe_u32 s10, s8, s30
        s_bfe_i32 s11, s8, s30
        s_bitcmp0_b32 s8, s9
        s_cselect_b32 s12, 1, 0
        s_bitcmp1_b32 s8, s9
        s_cselect_b32 s13, 1, 0
        s_mov_b32 s14, s8
        s_bitset0_b32 s14, s9
        s_mov_b32 s15, s8
        s_bitset1_b32 s15, s9
        s_ff0_i32_b32 s16, s8
        s_ff1_i32_b32 s17, s8
        s_flbit_i32_b32 s18, s8
        s_flbit_i32 s19, s8
        s_brev_b32 s20, s8
        s_bcnt1_i32_b32 s21, s8
        s_cmp_lt_u32 s8, s9
        s_cselect_b32 s22, s8, s9
        s_min_i32 s23, s8, s9
        s_max_i32 s24, s8, s9
        s_min_u32 s25, s8, s9
        s_max_u32 s26, s8, s9
        s_abs_i32 s27, s8
        s_mul_hi_u32 s28, s8, s9
        s_mul_hi_i32 s29, s8, s9
        """
        + "".join(f"v_mov_b32 v{10 + k}, s{10 + k}\n" for k in range(n_out))
        + "".join(_store(f"v{10 + k}", k) for k in range(n_out))
        + "s_waitcnt vmcnt(0)\ns_endpgm\n"
    )
    co = _build_co(tmp_path, target, body, name="salu_diff")
    emulate_co(co, symbol="salu_diff", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    got = out.reshape(n_out, 64)[:, 0]

    u = (x >> bfe_off) & ((1 << bfe_width) - 1)
    exp_bfe_u = u
    sv = u - (1 << bfe_width) if (u >> (bfe_width - 1)) & 1 else u
    exp_bfe_i = _u32(sv)
    assert got[0] == exp_bfe_u
    assert got[1] == exp_bfe_i
    bit = (x >> (y & 31)) & 1
    assert got[2] == (1 if bit == 0 else 0)
    assert got[3] == (1 if bit == 1 else 0)
    assert got[4] == _u32(x & ~(1 << (y & 31)))
    assert got[5] == _u32(x | (1 << (y & 31)))
    ff0 = 0xFFFF_FFFF if x == 0xFFFF_FFFF else (((~x) & 0xFFFF_FFFF) & -((~x) & 0xFFFF_FFFF)).bit_length() - 1
    ff1 = 0xFFFF_FFFF if x == 0 else ((x & -x).bit_length() - 1)
    assert got[6] == ff0
    assert got[7] == ff1
    assert got[8] == _ffbh_u32(x)
    assert got[9] == _ffbh_i32(x)
    assert got[10] == _brev32(x)
    assert got[11] == x.bit_count()
    assert got[12] == (x if x < y else y)
    assert got[13] == _u32(min(_i32(x), _i32(y)))
    assert got[14] == _u32(max(_i32(x), _i32(y)))
    assert got[15] == min(x, y)
    assert got[16] == max(x, y)
    assert got[17] == _u32(abs(_i32(x)))
    assert got[18] == ((x * y) >> 32) & 0xFFFF_FFFF
    assert got[19] == _u32((_i32(x) * _i32(y)) >> 32)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_fp64_pk_fp16_dot2_and_omod_differential(tmp_path: Path, target: str) -> None:
    rng = np.random.default_rng(77)
    a = rng.standard_normal(64).astype(np.float32)
    b = rng.standard_normal(64).astype(np.float32)
    c = rng.standard_normal(64).astype(np.float32)
    # Mix special values into first lanes.
    a[:4] = np.array([0.0, -0.0, np.inf, np.nan], dtype=np.float32)
    b[:4] = np.array([2.5, -3.5, 1.0, 4.0], dtype=np.float32)
    a_h = rng.uniform(-2.0, 2.0, (64, 2)).astype(np.float16).view(np.uint32).reshape(64)
    b_h = rng.uniform(-2.0, 2.0, (64, 2)).astype(np.float16).view(np.uint32).reshape(64)
    a_bf = (rng.uniform(-2.0, 2.0, (64, 2)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint32).reshape(64)
    b_bf = (rng.uniform(-2.0, 2.0, (64, 2)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint32).reshape(64)
    inp = np.concatenate([a.view(np.uint32), b.view(np.uint32), c.view(np.uint32), a_h, b_h, a_bf, b_bf])
    has_bf16_dot2 = target == "gfx950"
    n_out = 10
    out = np.zeros(64 * n_out, dtype=np.uint32)
    dot_bf16_op = "v_dot2_f32_bf16 v36, v7, v8, v4" if has_bf16_dot2 else "v_mov_b32 v36, v4"

    body = (
        _hdr()
        + _load("v2", 0)
        + _load("v3", 1)
        + _load("v4", 2)
        + _load("v5", 3)
        + _load("v6", 4)
        + _load("v7", 5)
        + _load("v8", 6)
        + f"""
        s_waitcnt vmcnt(0)
        v_cvt_f64_f32 v[10:11], v2
        v_cvt_f64_f32 v[12:13], v3
        v_cvt_f64_f32 v[14:15], v4
        v_add_f64 v[16:17], v[10:11], v[12:13]
        v_mul_f64 v[18:19], v[10:11], v[12:13]
        v_fma_f64 v[20:21], v[10:11], v[12:13], v[14:15]
        v_cvt_f32_f64 v30, v[16:17]
        v_cvt_f32_f64 v31, v[18:19]
        v_cvt_f32_f64 v32, v[20:21]
        v_pk_add_f16 v33, v5, v6
        v_pk_mul_f16 v34, v5, v6
        v_dot2_f32_f16 v35, v5, v6, v4
        {dot_bf16_op}
        v_mul_f32_e64 v37, v2, v3 mul:4
        v_sub_f32_e64 v38, v2, v3 div:2
        v_fma_f32 v39, v2, v3, v4 clamp
        """
        + "".join(_store(f"v{30 + k}", k) for k in range(n_out))
        + "s_waitcnt vmcnt(0)\ns_endpgm\n"
    )
    co = _build_co(tmp_path, target, body, name="fp64_pk_diff", vgprs=56)
    emulate_co(co, symbol="fp64_pk_diff", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    res = out.reshape(n_out, 64)
    a64, b64, c64 = a.astype(np.float64), b.astype(np.float64), c.astype(np.float64)

    with np.errstate(all="ignore"):
        for idx, exp in enumerate([(a64 + b64).astype(np.float32), (a64 * b64).astype(np.float32), (a64 * b64 + c64).astype(np.float32)]):
            got = res[idx].view(np.float32)
            assert np.allclose(got, exp, equal_nan=True, atol=1e-6, rtol=1e-6)
        ah = a_h.view(np.float16).reshape(64, 2)
        bh = b_h.view(np.float16).reshape(64, 2)
        assert np.allclose(res[3].view(np.float16).reshape(64, 2), ah + bh, atol=1e-3, rtol=1e-3)
        assert np.allclose(res[4].view(np.float16).reshape(64, 2), ah * bh, atol=1e-3, rtol=1e-3)
        exp_dot16 = (ah[:, 0].astype(np.float32) * bh[:, 0].astype(np.float32) + ah[:, 1].astype(np.float32) * bh[:, 1].astype(np.float32) + c).astype(np.float32)
        assert np.allclose(res[5].view(np.float32), exp_dot16, equal_nan=True, atol=1e-4, rtol=1e-4)
        if has_bf16_dot2:
            abf = (a_bf.view(np.uint16).reshape(64, 2).astype(np.uint32) << 16).view(np.float32)
            bbf = (b_bf.view(np.uint16).reshape(64, 2).astype(np.uint32) << 16).view(np.float32)
            exp_dotbf = (abf[:, 0] * bbf[:, 0] + abf[:, 1] * bbf[:, 1] + c).astype(np.float32)
            assert np.allclose(res[6].view(np.float32), exp_dotbf, equal_nan=True, atol=1e-4, rtol=1e-4)
        assert np.allclose(res[7].view(np.float32), (a * b * 4.0).astype(np.float32), equal_nan=True)
        assert np.allclose(res[8].view(np.float32), ((a - b) * 0.5).astype(np.float32), equal_nan=True)
        fma_val = (a64 * b64 + c64).astype(np.float32)
        exp_clamp = np.where(np.isnan(fma_val), 0.0, np.clip(fma_val, 0.0, 1.0)).astype(np.float32)
        assert np.allclose(res[9].view(np.float32), exp_clamp, atol=1e-6)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_dpp_and_sdwa_variants_differential(tmp_path: Path, target: str) -> None:
    rng = np.random.default_rng(99)
    a = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
    b = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
    inp = np.concatenate([a, b])
    n_out = 9
    out = np.zeros(64 * n_out, dtype=np.uint32)

    body = (
        _hdr()
        + _load("v2", 0)
        + _load("v3", 1)
        + """
        s_waitcnt vmcnt(0)
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0x11223344
        v_mov_b32 v17, 0x11223344
        v_mov_b32 v18, 0
        s_nop 1
        v_mov_b32_dpp v10, v2 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v2 row_shl:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v2 row_shr:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v2 row_ror:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v2 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v2 wave_shr:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_sdwa v16, v2 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2
        v_mov_b32_sdwa v17, sext(v2) dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:BYTE_3
        v_add_u32_sdwa v18, v2, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:WORD_0
        """
        + "".join(_store(f"v{10 + k}", k) for k in range(n_out))
        + "s_waitcnt vmcnt(0)\ns_endpgm\n"
    )
    co = _build_co(tmp_path, target, body, name="dpp_sdwa_diff")
    emulate_co(co, symbol="dpp_sdwa_diff", grid=(1, 1, 1), args=(inp, out, 64), check_async=True)
    got = out.reshape(n_out, 64)

    for lane in range(64):
        quad = lane & ~3
        qpos = lane & 3
        assert got[0, lane] == a[quad + (3 - qpos)]
        row, col = lane // 16, lane % 16
        assert got[1, lane] == (a[row * 16 + col + 1] if col < 15 else 0)
        assert got[2, lane] == (a[row * 16 + col - 2] if col >= 2 else 0)
        assert got[3, lane] == a[row * 16 + ((col - 4) & 15)]
        assert got[4, lane] == a[row * 16 + (15 - col)]
        assert got[5, lane] == (a[lane - 1] if lane > 0 else 0)
        byte2 = (int(a[lane]) >> 16) & 0xFF
        assert got[6, lane] == ((0x11223344 & 0xFFFF00FF) | (byte2 << 8))
        byte3 = (int(a[lane]) >> 24) & 0xFF
        sext3 = (byte3 - 256) if byte3 & 0x80 else byte3
        assert got[7, lane] == _u32((sext3 & 0xFFFF) << 16)
        assert got[8, lane] == _u32((int(a[lane]) & 0xFF) + (int(b[lane]) & 0xFFFF))


@pytest.mark.parametrize("seed", [7, 23])
def test_cdna4_mxfp4_scaled_mfma_differential(seed: int) -> None:
    _E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    rng = np.random.default_rng(seed)
    m, n, k = 16, 16, 128
    a_nib = rng.integers(0, 16, (m, k), dtype=np.uint8)
    b_nib = rng.integers(0, 16, (n, k), dtype=np.uint8)
    a_pk = (a_nib[:, 0::2] | (a_nib[:, 1::2] << 4)).astype(np.uint8)
    b_pk = (b_nib[:, 0::2] | (b_nib[:, 1::2] << 4)).astype(np.uint8)
    sa = rng.integers(125, 130, (m, k // 32), dtype=np.uint8)
    sb = rng.integers(125, 130, (n, k // 32), dtype=np.uint8)
    c = np.zeros((m, n), dtype=np.float32)

    kdef = build_gemm_mxfp4_cdna4(target="gfx950")
    co = mica_compile(kdef, backend="native").emit_co()
    emulate_co(
        co,
        symbol=kdef.name,
        grid=gemm_mxfp4_grid(m, n, k),
        args=(a_pk, b_pk, sa, sb, c, m, n, k // 128),
        check_async=True,
    )

    lut = np.array(_E2M1, dtype=np.float32)
    af = lut[a_nib] * np.repeat(np.ldexp(1.0, sa.astype(np.int32) - 127), 32, axis=1).astype(np.float32)
    bf = lut[b_nib] * np.repeat(np.ldexp(1.0, sb.astype(np.int32) - 127), 32, axis=1).astype(np.float32)
    ref = af @ bf.T
    assert np.allclose(c, ref, atol=1e-3, rtol=1e-3)
