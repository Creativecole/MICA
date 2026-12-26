"""Per-instruction semantic differential tests and randomized async replay checks for mica-emu."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kernels.flash_attention import build_flash_attention, flash_attention_grid
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.rmsnorm import build_rmsnorm, rmsnorm_grid
from kernels.vadd import build_vadd, vadd_grid
from mica import compile as mica_compile
from mica.emu import emulate_co


def _build_co(
    tmp_path: Path,
    target: str,
    body_asm: str,
    *,
    name: str = "sem_probe",
    wgsize: int = 64,
    lds_bytes: int = 0,
    vgprs: int = 40,
    sgprs: int = 40,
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
    .amdhsa_group_segment_fixed_size {lds_bytes}
    .amdhsa_private_segment_fixed_size 0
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
    .group_segment_fixed_size: {lds_bytes}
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
    s_load_dword s8, s[0:1], 0x10
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
"""


def _store(reg: str, slot: int) -> str:
    return f"global_store_dword v1, {reg}, s[6:7] offset:{slot * 256}\n"


def _load(reg: str, slot: int) -> str:
    return f"global_load_dword {reg}, v1, s[4:5] offset:{slot * 256}\n"


def _same_f32(got: np.ndarray, exp: np.ndarray, *, allow_ulp: int = 0) -> None:
    gb = got.view(np.uint32)
    eb = exp.view(np.uint32)
    both_nan = np.isnan(got) & np.isnan(exp)
    if allow_ulp == 0:
        same = (gb == eb) | both_nan
    else:
        g_ord = np.where((gb & 0x8000_0000) != 0, 0xFFFF_FFFF - gb, gb + 0x8000_0000).astype(np.int64)
        e_ord = np.where((eb & 0x8000_0000) != 0, 0xFFFF_FFFF - eb, eb + 0x8000_0000).astype(np.int64)
        same = (np.abs(g_ord - e_ord) <= allow_ulp) | both_nan
    assert bool(np.all(same)), f"mismatch:\ngot={got[~same][:6]}\nexp={exp[~same][:6]}"


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_fp_boundaries_and_vop3_modifiers(tmp_path: Path, target: str) -> None:
    specials = np.array(
        [
            0.0, -0.0, np.inf, -np.inf, np.nan,
            1e-40, -1e-40, 1.0, -1.0, 2.5, -3.25,
            np.finfo(np.float32).max, -np.finfo(np.float32).max,
            np.finfo(np.float32).tiny, 0.5, 4.0,
        ],
        dtype=np.float32,
    )
    a = np.tile(specials, 4)
    b = np.roll(a, 5)
    c = np.roll(a, 9)
    inp = np.concatenate([a, b, c])
    n_out = 10
    out = np.zeros(64 * n_out, dtype=np.float32)

    body = (
        _hdr()
        + _load("v2", 0)
        + _load("v3", 1)
        + _load("v4", 2)
        + """
        s_waitcnt vmcnt(0)
        v_add_f32 v10, v2, v3
        v_sub_f32 v11, v2, v3
        v_mul_f32 v12, v2, v3
        v_fma_f32 v13, v2, v3, v4
        v_min_f32 v14, v2, v3
        v_max_f32 v15, v2, v3
        v_add_f32_e64 v16, |v2|, -v3 clamp
        v_sqrt_f32 v17, |v2|
        v_cvt_f16_f32 v18, v2
        v_cvt_f32_f16 v18, v18
        v_add_f32_e64 v19, v2, v3 mul:2
        """
        + "".join(_store(f"v{10 + k}", k) for k in range(n_out))
        + "s_waitcnt vmcnt(0)\ns_endpgm\n"
    )
    co = _build_co(tmp_path, target, body, name="fp_bounds")
    emulate_co(co, symbol="fp_bounds", grid=(1, 1, 1), args=(inp, out, 64))
    res = out.reshape(n_out, 64)
    with np.errstate(all="ignore"):
        _same_f32(res[0], (a + b).astype(np.float32))
        _same_f32(res[1], (a - b).astype(np.float32))
        _same_f32(res[2], (a * b).astype(np.float32))
        _same_f32(res[3], (a.astype(np.float64) * b + c).astype(np.float32), allow_ulp=1)
        _same_f32(res[4], np.fmin(a, b).astype(np.float32))
        _same_f32(res[5], np.fmax(a, b).astype(np.float32))
        abs_neg = (np.abs(a) + (-b)).astype(np.float32)
        _same_f32(res[6], np.where(np.isnan(abs_neg), 0.0, np.clip(abs_neg, 0.0, 1.0)).astype(np.float32))
        _same_f32(res[7], np.sqrt(np.abs(a)).astype(np.float32), allow_ulp=2)
        _same_f32(res[8], a.astype(np.float16).astype(np.float32))
        _same_f32(res[9], ((a + b) * np.float32(2.0)).astype(np.float32))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("seed", [11, 29, 73])
def test_random_integer_bitwise_carry_differential(tmp_path: Path, target: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
    b = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
    c = rng.integers(0, 1 << 32, 64, dtype=np.uint64).astype(np.uint32)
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
        v_add_co_u32 v10, vcc, v2, v3
        v_addc_co_u32 v11, vcc, v4, 0, vcc
        v_sub_co_u32 v12, vcc, v2, v3
        v_subb_co_u32 v13, vcc, v4, 0, vcc
        v_mul_lo_u32 v14, v2, v3
        v_mul_hi_u32 v15, v2, v3
        v_mul_hi_i32 v16, v2, v3
        v_lshlrev_b32 v17, v4, v2
        v_lshrrev_b32 v18, v4, v2
        v_ashrrev_i32 v19, v4, v2
        v_med3_u32 v20, v2, v3, v4
        v_med3_i32 v21, v2, v3, v4
        v_bcnt_u32_b32 v22, v2, v3
        v_ffbl_b32 v23, v2
        """
        + "".join(_store(f"v{10 + k}", k) for k in range(n_out))
        + "s_waitcnt vmcnt(0)\ns_endpgm\n"
    )
    co = _build_co(tmp_path, target, body, name="int_diff")
    emulate_co(co, symbol="int_diff", grid=(1, 1, 1), args=(inp, out, 64))
    got = out.reshape(n_out, 64)

    a64, b64, c64 = a.astype(np.uint64), b.astype(np.uint64), c.astype(np.uint64)
    ai64, bi64, ci64 = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64), c.view(np.int32).astype(np.int64)
    sh = (c & 31).astype(np.uint32)
    add_full = a64 + b64
    sub_full = a64 - b64
    carry = (add_full >> 32).astype(np.uint32)
    borrow = (a < b).astype(np.uint32)
    mul_u = a64 * b64
    mul_i = ai64 * bi64
    assert np.array_equal(got[0], add_full.astype(np.uint32))
    assert np.array_equal(got[1], (c + carry).astype(np.uint32))
    assert np.array_equal(got[2], sub_full.astype(np.uint32))
    assert np.array_equal(got[3], (c - borrow).astype(np.uint32))
    assert np.array_equal(got[4], mul_u.astype(np.uint32))
    assert np.array_equal(got[5], (mul_u >> 32).astype(np.uint32))
    assert np.array_equal(got[6], (mul_i >> 32).astype(np.int64).astype(np.uint32))
    assert np.array_equal(got[7], (a << sh).astype(np.uint32))
    assert np.array_equal(got[8], (a >> sh).astype(np.uint32))
    assert np.array_equal(got[9], (a.view(np.int32) >> sh.astype(np.int32)).view(np.uint32))
    assert np.array_equal(got[10], np.median(np.stack([a, b, c]), axis=0).astype(np.uint32))
    assert np.array_equal(got[11], np.median(np.stack([ai64, bi64, ci64]), axis=0).astype(np.int32).view(np.uint32))
    assert np.array_equal(got[12], np.array([int(x).bit_count() + int(y) for x, y in zip(a, b)], dtype=np.uint32))
    ffbl = np.array([((int(x) & -int(x)).bit_length() - 1) if x else 0xFFFF_FFFF for x in a], dtype=np.uint32)
    assert np.array_equal(got[13], ffbl)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_exec_vcc_scc_and_cross_lane_shuffles(tmp_path: Path, target: str) -> None:
    rng = np.random.default_rng(123)
    a = rng.integers(1, 1000, 64, dtype=np.uint32)
    out = np.zeros(64 * 5, dtype=np.uint32)
    body = (
        _hdr()
        + _load("v2", 0)
        + """
        s_waitcnt vmcnt(0)
        v_mov_b32 v10, 0x11111111
        s_mov_b32 s10, 0x55555555
        s_mov_b32 s11, 0x55555555
        s_and_saveexec_b64 s[12:13], s[10:11]
        v_mov_b32 v10, v2
        s_mov_b64 exec, s[12:13]
        // EXEC=0 must leave v10 untouched.
        s_and_saveexec_b64 s[12:13], 0
        v_mov_b32 v10, 0xdeadbeef
        s_mov_b64 exec, s[12:13]
        // Readfirstlane with lowest active lane > 0.
        s_mov_b32 s14, 0xfffffff8
        s_mov_b32 s15, 0xffffffff
        s_and_saveexec_b64 s[12:13], s[14:15]
        s_nop 1
        v_readfirstlane_b32 s16, v2
        s_mov_b64 exec, s[12:13]
        v_mov_b32 v11, s16
        // Scalar carry chain: 0xffffffff + 5 -> lo=4, hi=1.
        s_mov_b32 s18, 0xffffffff
        s_add_u32 s19, s18, 5
        s_addc_u32 s20, 0, 0
        v_mov_b32 v12, s19
        v_add_u32 v12, v12, s20
        // ds_bpermute reverse lane order.
        v_xor_b32 v20, 63, v0
        v_lshlrev_b32 v20, 2, v20
        ds_bpermute_b32 v13, v20, v2
        s_waitcnt lgkmcnt(0)
        // DPP row_shr:1 inside 16-lane rows.
        v_mov_b32 v14, 0
        v_mov_b32 v21, v2
        s_nop 1
        v_mov_b32_dpp v14, v21 row_shr:1 row_mask:0xf bank_mask:0xf
        """
        + "".join(_store(f"v{10 + k}", k) for k in range(5))
        + "s_waitcnt vmcnt(0)\ns_endpgm\n"
    )
    co = _build_co(tmp_path, target, body, name="spec_shuf")
    emulate_co(co, symbol="spec_shuf", grid=(1, 1, 1), args=(a, out, 64))
    got = out.reshape(5, 64)
    even = np.arange(64) % 2 == 0
    assert np.array_equal(got[0], np.where(even, a, 0x11111111).astype(np.uint32))
    assert np.all(got[1] == a[3])
    assert np.all(got[2] == 5)
    assert np.array_equal(got[3], a[::-1])
    exp_dpp = np.zeros(64, dtype=np.uint32)
    for row in range(4):
        for col in range(1, 16):
            exp_dpp[row * 16 + col] = a[row * 16 + col - 1]
    assert np.array_equal(got[4], exp_dpp)


def test_multi_schedule_randomized_async_replay_on_kernels() -> None:
    rng = np.random.default_rng(7)
    # vadd
    x = rng.standard_normal(512).astype(np.float32)
    y = rng.standard_normal(512).astype(np.float32)
    z = np.zeros_like(x)
    k = build_vadd(target="gfx942")
    emulate_co(
        mica_compile(k).emit_co(), symbol=k.name, grid=vadd_grid(512),
        args=(x, y, z, 512), check_async=True, async_schedules=6, async_seed=7,
    )
    assert np.allclose(z, x + y)

    # gemm_v2
    a = rng.integers(-4, 5, (64, 32)).astype(np.float32)
    b = rng.integers(-4, 5, (64, 32)).astype(np.float32)
    c = np.zeros((64, 64), dtype=np.float32)
    k2 = build_gemm_v2_lds_mfma(target="gfx942")
    emulate_co(
        mica_compile(k2).emit_co(), symbol=k2.name, grid=gemm_v2_grid(64, 64, 32),
        args=(a, b, c, 64, 64, 2, 32 * 4), check_async=True, async_schedules=6, async_seed=7,
    )
    assert np.allclose(c, a @ b.T, atol=1e-4)

    # rmsnorm
    rx = rng.standard_normal((2, 256)).astype(np.float32)
    rw = rng.standard_normal(256).astype(np.float32)
    ry = np.zeros_like(rx)
    k3 = build_rmsnorm(target="gfx942")
    emulate_co(
        mica_compile(k3).emit_co(), symbol=k3.name, grid=rmsnorm_grid(2, 256),
        args=(rx, rw, ry, 2, 256, 1e-5), check_async=True, async_schedules=6, async_seed=7,
    )

    # flash_attention
    q = rng.standard_normal((1, 2, 64)).astype(np.float32) * 0.25
    kk = rng.standard_normal((1, 64, 64)).astype(np.float32) * 0.25
    vv = rng.standard_normal((1, 64, 64)).astype(np.float32) * 0.25
    oo = np.zeros_like(q)
    k4 = build_flash_attention(target="gfx942")
    emulate_co(
        mica_compile(k4).emit_co(), symbol=k4.name, grid=flash_attention_grid(1, 2, 64, 64),
        args=(q, kk, vv, oo, 2, 64, 0.125), check_async=True, async_schedules=6, async_seed=7,
    )


def test_randomized_async_replay_catches_racy_multi_wave_kernel(tmp_path: Path) -> None:
    body = """
    s_load_dwordx2 s[6:7], s[0:1], 0x8
    s_waitcnt lgkmcnt(0)
    v_lshrrev_b32 v2, 6, v0
    v_and_b32 v3, 63, v0
    v_cmp_eq_u32 vcc, 0, v3
    s_and_saveexec_b64 s[8:9], vcc
    global_store_dword v3, v2, s[6:7]
    s_waitcnt vmcnt(0)
    s_endpgm
    """
    co = _build_co(tmp_path, "gfx942", body, name="racy_wg", wgsize=256)
    inp = np.zeros(64, dtype=np.uint32)
    out = np.zeros(64, dtype=np.uint32)
    with pytest.raises(ValueError, match="async replay differs"):
        emulate_co(
            co, symbol="racy_wg", grid=(1, 1, 1), args=(inp, out, 64),
            check_async=True, async_schedules=6, async_seed=42,
        )
    assert not out.any()


@pytest.mark.parametrize("check_async", [False, True])
def test_compiled_kernel_seeded_replay_and_limits(check_async):
    kernel = mica_compile(build_vadd(target="gfx942"))
    x = np.arange(64, dtype=np.float32)
    y = x + 3
    z = np.zeros_like(x)
    args = (x, y, z, x.size)
    kernel.emulate(grid=vadd_grid(x.size), args=args, check_async=check_async,
                   async_schedules=64, async_seed=2**64 - 1)
    np.testing.assert_array_equal(z, x + y)
    for key, bad in (("async_schedules", 65), ("async_schedules", -1),
                     ("async_schedules", 0.5), ("async_seed", True),
                     ("async_seed", 2**64), ("async_seed", 1.0)):
        with pytest.raises(ValueError, match=key):
            kernel.emulate(grid=vadd_grid(x.size), args=args, **{key: bad})
