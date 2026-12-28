"""CPU execution tests against native MICA code objects."""

import numpy as np
import pytest

from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.vadd import build_vadd, vadd_grid
from mica import Args, KernelDef, compile, reencode_text, roundtrip_co
from mica.emu import bf16_bits, emulate_co


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_native_scalar_with_pad_suffix(target):
    def body(b):
        value = b.load_arg("row_pad")
        b.wait(value)
        b.endpgm()

    kernel = compile(KernelDef("read_pad", Args(row_pad="u32"), body, wgsize=64, target=target))
    report = kernel.emulate(grid=(1, 1, 1), args=(8,))
    assert report["instructions"]["s_load_dword"] == 1
    with pytest.raises(ValueError, match="expected 1 arguments"):
        kernel.emulate(grid=(1, 1, 1), args=())


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("wgsize", [1, 32, 64, 83, 192, 256, 1024])
def test_grid_tail_and_counts(target, wgsize):
    n = 2 * wgsize + 1
    rng = np.random.default_rng(71)
    x, y = rng.standard_normal((2, n), dtype=np.float32)
    out = np.full(n + 7, -999, dtype=np.float32)
    kernel = compile(build_vadd(target=target, wgsize=wgsize))
    report = kernel.emulate(grid=vadd_grid(n, wgsize), args=(x, y, out, n))
    np.testing.assert_array_equal(out[:n], x + y)
    assert (out[n:] == -999).all()
    assert report["waves"] == 3 * ((wgsize + 63) // 64)
    assert report["instructions"]["v_add_f32"] == report["waves"]
    assert report["loads"] == 2 * n
    assert report["stores"] == n
    assert report["suppressed"] == 3 * (wgsize - 1)


def replace_instruction(image, old, new, *, after=""):
    listing = roundtrip_co(image)
    assert old in listing.assembly
    start = listing.assembly.index(after)
    text = reencode_text(listing.assembly[:start] + listing.assembly[start:].replace(old, new, 1))
    assert len(text) == len(listing.text) and text != listing.text
    return image[:listing.offset] + text + image[listing.offset + len(text):]


def test_saved_machine_code_controls_result(tmp_path):
    kernel = compile(build_vadd())
    image = kernel.save_co(tmp_path / "example.co").read_bytes()
    product = replace_instruction(image, "v_add_f32", "v_mul_f32")
    x = np.array([2, 3, -4], dtype=np.float32)
    y = np.array([7, -5, 3], dtype=np.float32)
    expected = x * y
    report = emulate_co(product, symbol=kernel.name, grid=(1, 1, 1), args=(x, y, x, 3))
    np.testing.assert_array_equal(x, expected)
    assert "v_mul_f32" in report["instructions"]


@pytest.mark.parametrize("old,new,error", [
    ("s_waitcnt vmcnt(0)", "s_nop 0", "read before s_waitcnt"),
    ("s_waitcnt lgkmcnt(0)", "s_nop 0", "read before s_waitcnt"),
    ("v_add_f32 v1, v1, v2", "s_rfe_b64 s[0:1]", "unsupported instruction"),
])
def test_diagnostic_includes_pc(old, new, error):
    kernel = compile(build_vadd())
    image = replace_instruction(kernel.emit_co(), old, new)
    x = np.ones(8, dtype=np.float32)
    with pytest.raises(ValueError, match=r"wave \d+ \+0x.*" + error):
        emulate_co(image, symbol=kernel.name, grid=(1, 1, 1), args=(x, x, x, 8))


def test_failed_execution_does_not_commit_partial_stores():
    kernel = compile(build_vadd())
    x = np.ones(130, dtype=np.float32)
    out = np.zeros(129, dtype=np.float32)
    with pytest.raises(ValueError, match="wave 2.*out of bounds"):
        kernel.emulate(grid=(1, 1, 1), args=(x, x, out, 130))
    assert not out.any()


def test_launch_contract():
    kernel = compile(build_vadd())
    x = np.ones(32, dtype=np.float32)
    with pytest.raises(ValueError, match="expected 4 arguments"):
        kernel.emulate(grid=(1, 1, 1), args=(x,))
    with pytest.raises(ValueError, match="argument 0"):
        kernel.emulate(grid=(1, 1, 1), args=(12, x, x, 32))
    with pytest.raises(ValueError, match="overlapping"):
        kernel.emulate(grid=(1, 1, 1), args=(x[:-1], x[1:], x, 31))
    with pytest.raises(ValueError, match="grid"):
        kernel.emulate(grid=(1, 2, 1), args=(x, x, x, 32))


def test_fp32_flush_and_signed_zero():
    # The last pair has normal inputs but a subnormal difference.
    x = np.array([1, 0x80000001, 0x00800001], dtype=np.uint32)
    y = np.array([0, 0x80000000, 0x80800000], dtype=np.uint32)
    out = np.full(3, 99, dtype=np.uint32)
    compile(build_vadd()).emulate(grid=(1, 1, 1), args=(x, y, out, 3))
    assert out.tolist() == [0, 0x80000000, 0]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("wgsize,unroll,m,n,k", [
    (64, 1, 1, 1, 1),
    (64, 4, 2, 3, 257),
    (192, 3, 2, 5, 577),
    (256, 4, 4, 19, 259),
    (256, 4, 2, 3, 1024),
    (256, 4, 2, 3, 4099),
    (1024, 8, 1, 2, 8193),
])
def test_decode_gemv(target, wgsize, unroll, m, n, k):
    plan = dict(wgsize=wgsize, unroll=unroll)
    kernel = compile(build_decode_gemv(target=target, **plan))
    rng = np.random.default_rng(77)
    x, w = [rng.integers(-4, 5, (r, k)).astype(np.float32) for r in (m, n)]
    out = np.full(m*n + 8, -99999, dtype=np.float32)
    report = kernel.emulate(grid=decode_grid(m, n, k, **plan), args=(x, w, out, n, 4*k))
    np.testing.assert_array_equal(out[:m*n].reshape(m, n), x @ w.T)
    assert (out[m*n:] == -99999).all()
    waves = m*n*(wgsize//64)
    step = wgsize*unroll
    iterations = (k+step-1)//step
    assert report["waves"] == waves
    assert report["instructions"]["s_cbranch_scc0"] == iterations*waves
    assert report["instructions"]["ds_bpermute_b32"] == 6*waves
    assert report["barriers"] == (m*n if wgsize > 64 else 0)
    assert report["loads"] == 2*m*n*k
    assert report["stores"] == m*n
    assert report["suppressed"] == m*n*(2*(iterations*step-k) + wgsize-1)


def test_decode_fp32_reduction_order():
    rng = np.random.default_rng(111)
    k = 2113
    x, w = rng.standard_normal((2, k), dtype=np.float32)
    out = np.zeros(1, dtype=np.float32)
    compile(build_decode_gemv()).emulate(grid=(1, 1, 1), args=(x, w, out, 1, 4*k))
    # Reproduce the lane reduction tree independently of the emitted registers.
    sums = np.zeros((4, 64), dtype=np.float32)
    for block in np.pad(x*w, (0, -k % 256)).reshape(-1, 4, 64):
        sums += block
    for half in (32, 16, 8, 4, 2, 1):
        sums = sums[:, :half] + sums[:, half:]
    expected = sums[0, 0]
    for partial in sums[1:, 0]:
        expected += partial
    assert out[0] == expected


@pytest.mark.parametrize("old,new,error", [
    ("s_barrier", "s_nop 0", "unpublished LDS"),
    ("s_waitcnt vmcnt(6)", "s_waitcnt vmcnt(7)", "read before s_waitcnt"),
    ("s_waitcnt lgkmcnt(0)", "s_nop 0", "read before s_waitcnt"),
    ("offset:768", "offset:1024", "invalid LDS address"),
])
def test_decode_sync_diagnostics(old, new, error):
    kernel = compile(build_decode_gemv())
    after = "ds_bpermute_b32" if "lgkmcnt" in old else ""
    image = replace_instruction(kernel.emit_co(), old, new, after=after)
    x = np.ones(64, dtype=np.float32)
    out = np.zeros(1, dtype=np.float32)
    with pytest.raises(ValueError, match=error):
        emulate_co(image, symbol=kernel.name, grid=(1, 1, 1), args=(x, x, out, 1, 256))
    assert not out.any()


def test_forward_branch_and_repeated_barriers():
    def body(b):
        value = b.s("value")
        b.emit("s_sub_u32", dsts=[value], srcs=[b.wgid_x, 1])
        b.emit("s_cbranch_scc1", srcs=[".L_skip"])
        b.emit("s_nop", srcs=[0])
        b.emit("s_branch", srcs=[".L_end"])
        b.label(".L_skip")
        b.emit("s_nop", srcs=[1])
        b.emit("s_nop", srcs=[2])
        b.label(".L_end")
        b.barrier()
        b.barrier()
        b.endpgm()

    kernel = compile(KernelDef("flow", Args(), body, wgsize=128))
    report = kernel.emulate(grid=(2, 1, 1), args=())
    assert report["barriers"] == 4
    assert report["instructions"]["s_branch"] == 2
    assert report["instructions"]["s_nop"] == 6
    assert report["instructions"]["s_barrier"] == 8


def test_bf16_rounding():
    bits = np.array([
        0, 0x80000000, 0x3F808000, 0x3F818000, 0xBF818001, 0x7F7FFFFF,
        0x7F800000, 0xFF800000, 0x7F800001, 0xFFFFFFFF, 0x00010000,
    ], dtype=np.uint32)
    actual = bf16_bits(bits.view(np.float32))
    assert actual.dtype == np.uint16
    assert actual.tolist() == [
        0, 0x8000, 0x3F80, 0x3F82, 0xBF82, 0x7F80,
        0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 1,
    ]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("version,m,n,k", [
    (2, 64, 64, 32),
    (2, 128, 192, 96),
    (3, 128, 128, 128),
    (3, 256, 384, 384),
])
def test_gemm_code_object(target, version, m, n, k):
    if version == 2:
        build, grid, tile, chunk = build_gemm_v2_lds_mfma, gemm_v2_grid, 64, 32
    else:
        build, grid, tile, chunk = build_gemm_v3_swizzle_db, gemm_v3_grid, 128, 128
    rng = np.random.default_rng(739)
    a, b = [rng.integers(-15, 16, (r, k)).astype(np.float32) / 8 for r in (m, n)]
    out = np.full(m*n + 16, np.nan, dtype=np.float32)
    kernel = compile(build(target=target))
    report = emulate_co(
        kernel.emit_co(), symbol=kernel.name, grid=grid(m, n, k),
        args=(bf16_bits(a), bf16_bits(b), out, m, n, k//chunk, k*2),
    )
    np.testing.assert_array_equal(out[:m*n].reshape(m, n), a @ b.T)
    assert np.isnan(out[m*n:]).all()
    groups = (m//tile)*(n//tile)
    assert report["barriers"] == groups*2*(k//chunk)
    assert report["waves"] == groups*4
    assert report["loads"] == groups*tile*k
    assert report["stores"] == m*n
    assert report["suppressed"] == 0
    assert report["instructions"]["v_mfma_f32_16x16x16_bf16"] == m*n*k//4096


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_gemm_nonexact_bf16_inputs(target):
    rng = np.random.default_rng(401)
    a, b = [bf16_bits(rng.standard_normal((128, 128), dtype=np.float32)) for _ in range(2)]
    x, y = [(v.astype(np.uint32) << 16).view(np.float32) for v in (a, b)]
    expected = np.zeros((128, 128), dtype=np.float32)
    # NumPy reference for eight products sharing an alignment exponent.
    for start in range(0, 128, 8):
        lhs = x[:, None, start:start+8].astype(np.float64)
        rhs = y[None, :, start:start+8].astype(np.float64)
        sums = np.frexp(lhs)[1] + np.frexp(rhs)[1] - 2
        peak = np.where((lhs != 0) & (rhs != 0), sums, -252).max(axis=-1)
        step = np.exp2(peak.astype(float) - 24)
        products = np.trunc((lhs * rhs) / step[..., None]).sum(axis=-1) * step
        if target == "gfx942":
            common = np.maximum(peak + 1, np.where(expected == 0, -127, np.frexp(expected)[1] - 2))
            fine = np.exp2(common.astype(float) - 30)
            products = np.floor(products / fine) * fine
            step = fine * 32
        expected[:] = np.floor(expected / step) * step + products
    out = np.empty_like(expected)
    for build, grid, count in (
        (build_gemm_v2_lds_mfma, gemm_v2_grid, 4),
        (build_gemm_v3_swizzle_db, gemm_v3_grid, 1),
    ):
        out.fill(np.nan)
        compile(build(target=target)).emulate(grid=grid(128, 128, 128), args=(a, b, out, 128, 128, count, 256))
        np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("old,new,error", [
    ("vmcnt(0)", "vmcnt(1)", "pending LDS write at barrier"),
    ("lgkmcnt(7)", "lgkmcnt(8)", "read before s_waitcnt"),
    ("v_accvgpr_write a0, 0", "v_accvgpr_write a1, 0", "undefined register"),
])
def test_gemm_dependencies(old, new, error):
    kernel = compile(build_gemm_v3_swizzle_db())
    image = replace_instruction(kernel.emit_co(), old, new)
    a = np.zeros((128, 128), dtype=np.uint16)
    out = np.full((128, 128), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match=error):
        emulate_co(image, symbol=kernel.name, grid=(1, 1, 1), args=(a, a, out, 128, 128, 1, 256))
    assert np.isnan(out).all()


@pytest.mark.parametrize("target,ways", [("gfx942", 16), ("gfx950", 8)])
def test_lds_stats_follow_actual_gemm_v3_read_addresses(target, ways):
    # Keep the kernel name and metadata fixed while removing the row term
    # from the read-side XOR. Each wave now reads unswizzled columns.
    kernel = compile(build_gemm_v3_swizzle_db(target=target))
    image = kernel.emit_co()
    setup = roundtrip_co(image).assembly.split("v_accvgpr_write", 1)[0]
    xor = next(line.split("//")[0].strip() for line in reversed(setup.splitlines())
               if line.strip().startswith("v_xor_b32 "))
    dst, _, group = xor.split(", ")
    image = replace_instruction(image, xor, f"{dst}, 0, {group}")
    a = np.zeros((128, 128), dtype=np.uint16)
    out = np.zeros((128, 128), dtype=np.float32)
    report = emulate_co(image, symbol=kernel.name, grid=(1, 1, 1), args=(a, a, out, 128, 128, 1, 256))
    reads = [s for s in report["lds"]["by_pc"].values() if s["mnemonic"] == "ds_read_b64"]
    assert reads and all(s["max_way_conflict"] == ways for s in reads)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_large_launch_copies_snapshot_without_changing_unwritten_bytes(target):
    from mica.emu import _prepare_launch

    kernel = compile(build_vadd(target=target))
    x = np.arange(1 << 18, dtype=np.float32)
    output = np.full_like(x, -1)
    args = (x, memoryview(x), output, 256)
    launch, _ = _prepare_launch((1, 1, 1), args)
    assert len(launch.buffers) == 2
    x.fill(7)
    image = kernel.emit_co()
    for check_async in (False, True):
        _, result = launch.run(image, symbol=kernel.name, check_async=check_async)
        assert result[0] == launch.buffers[0]
        y = np.frombuffer(result[1], dtype=np.float32)
        np.testing.assert_array_equal(y[:256], np.arange(256) * 2)
        assert (y[256:] == -1).all() and (output == -1).all()
