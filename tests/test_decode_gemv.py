"""FP32 Decode GEMV launch, reduction and device checks."""

import os
import struct

import numpy as np
import pytest

from inference_bench.torch_op import LinearDispatcher
from kernels import decode_gemv as gemv
from mica import audit_asm, compile
from mica.runtime import HipModule, pack_kernargs


def args_for(kernel, x, w, y, n, k):
    return pack_kernargs(kernel.build_ir()["args"], dict(x=x, w=w, y=y, n=n, row_bytes=k*4))


def test_row_and_grid_boundaries():
    assert gemv.decode_grid(65535, 1, (1 << 30) - 1) == (1, 65535, 1)
    with pytest.raises(ValueError):
        gemv.decode_grid(1, 1, (1 << 30) - 1, wgsize=192, unroll=3)
    with pytest.raises(ValueError):
        gemv.decode_grid(1, 1 << 24, 128)


def test_batched_grid_and_abi():
    assert LinearDispatcher().select(4, 19, 259).grid == (19, 4, 1)
    assert gemv.decode_grid(4, 19, 259) == (19, 4, 1)
    kernel = gemv.build_decode_gemv()
    assert args_for(kernel, 1 << 40, 2, 3, 19, 259) == struct.pack("<QQQII", 1 << 40, 2, 3, 19, 1036)


@pytest.mark.parametrize("shape", [(0, 4, 5), (65536, 1, 1), (1, 0, 1), (1, 1, 0),
                                   (1, 1 << 30, 1), (1, 1, 1 << 30)])
def test_invalid_grid(shape):
    with pytest.raises(ValueError):
        gemv.decode_grid(*shape)


@pytest.mark.parametrize("opts", [dict(wgsize=0), dict(wgsize=96), dict(wgsize=1088),
                                  dict(unroll=0), dict(unroll=9)])
def test_invalid_kernel(opts):
    with pytest.raises(ValueError):
        gemv.build_decode_gemv(**opts)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_wave_reduction(target):
    asm = compile(gemv.build_decode_gemv(target=target)).asm
    assert asm.count("ds_bpermute_b32") == 6
    before, gather = asm.split("ds_bpermute_b32", 1)
    weakened = before + "ds_bpermute_b32" + gather.replace("lgkmcnt(0)", "lgkmcnt(1)", 1)
    findings = audit_asm(weakened, target=target)["findings"]
    assert any(f["kind"] == "WaitCount" for f in findings)
    assert asm.count("buffer_store_dword ") == 1
    assert asm.index("ds_write_b32") < asm.index("s_barrier") < asm.index("ds_read_b32")


@pytest.mark.skipif(not os.getenv("MICA_GPU"), reason="requires MICA_GPU and ROCm")
def test_decode_gpu():
    import torch

    target = os.environ["MICA_GPU"]
    assert torch.version.hip and torch.cuda.is_available()
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == target
    kernel = gemv.build_decode_gemv(target=target)
    module = HipModule.from_compiled(compile(kernel), native=os.getenv("MICA_NATIVE") != "0")
    stream = torch.cuda.current_stream()
    for m, n, k in [(1, 1, 1), (4, 19, 257), (16, 7, 1024), (2, 33, 4099)]:
        x, w = [torch.randint(-3, 4, (r, k), device="cuda").float() for r in (m, n)]
        y = torch.full((m*n + 256,), -99999., device="cuda", dtype=torch.float32)
        args = args_for(kernel, x, w, y, n, k)
        module.launch(gemv.decode_grid(m, n, k), args, stream=stream.cuda_stream)
        stream.synchronize()
        torch.testing.assert_close(y[:m*n].view(m, n), x @ w.T, rtol=0, atol=0)
        assert (y[m*n:] == -99999.).all().item()


def _simulate(asm, args, rows, wgsize, gx, gy):
    """Run emitted instructions over all lanes. Check each valid row element is read once."""
    tid = np.arange(wgsize)
    regs = {"v0": tid, "s2": gx, "s3": gy}
    code = [line.partition("//")[0].replace(",", " ").split()
            for line in asm.split("decode_gemv_stream:\n")[1].split("s_endpgm")[0].splitlines()
            if line.strip()]
    mask = 0xffff_ffff
    loads = {ptr: [] for ptr in rows}
    shared = np.full(wgsize, np.nan, dtype=np.float32)
    published = False
    stores = []
    pc = 0

    def read(name):
        return regs[name] if name in regs else int(name, 0)

    for _ in range(5000):
        if pc == len(code):
            for ptr, indices in loads.items():
                assert sorted(indices) == list(range(rows[ptr].size))
            assert len(stores) == 1
            return stores[0]
        op, *operands = code[pc]
        pc += 1
        if op.endswith(":") or op in ("s_waitcnt", "s_nop"):
            continue
        if op == "s_barrier":
            assert np.isfinite(shared).all()
            published = True
            continue
        dst, *src = operands
        offset = int(src[-1][7:]) if src and src[-1].startswith("offset:") else 0
        if op == "s_load_dwordx2":
            i = int(dst[2:].split(":")[0])
            regs[f"s{i}"], regs[f"s{i+1}"] = struct.unpack_from("<II", args, read(src[1]))
        elif op == "s_load_dword":
            regs[dst], = struct.unpack_from("<I", args, read(src[1]))
        elif op == "s_mov_b32":
            regs[dst] = read(src[0])
        elif op == "v_mov_b32":
            regs[dst] = np.full(wgsize, read(src[0]))
        elif op == "s_cbranch_scc0":
            if not scc:
                pc = code.index([dst + ":"])
        elif op in ("buffer_load_dword", "buffer_store_dword"):
            i = int(src[1][2:].split(":")[0])
            lo, hi, size = (regs[f"s{i+j}"] for j in range(3))
            ptr = lo + (hi << 32)
            assert src[2:4] == ["0", "offen"]
            addr = (read(src[0]) + offset) & mask
            assert np.all(addr % 4 == 0)
            valid = addr < size
            if op == "buffer_load_dword":
                assert size == rows[ptr].size * 4
                idx = addr[valid] // 4
                loads[ptr].extend(idx.tolist())
                regs[dst] = np.zeros(wgsize, dtype=np.float32)
                regs[dst][valid] = rows[ptr][idx]
            else:
                np.testing.assert_array_equal(np.flatnonzero(valid), [0])
                stores.append((ptr + int(addr[0]), read(dst)[0]))
        elif op == "ds_bpermute_b32":
            peer = (read(src[0]) // 4) % 64
            regs[dst] = read(src[1])[(tid // 64)*64 + peer]
        elif op == "ds_write_b32":
            assert not published
            shared[read(dst) // 4] = read(src[0])
        elif op == "ds_read_b32":
            assert published
            regs[dst] = shared[(read(src[0]) + offset) // 4]
        else:
            x, y = map(read, src)
            if op in ("s_add_u32", "s_addc_u32"):
                total = x + y + (op == "s_addc_u32" and scc)
                regs[dst], scc = total & mask, total > mask
            elif op == "s_sub_u32":
                regs[dst], scc = (x-y) & mask, x < y
            elif op == "s_mul_i32":
                regs[dst] = x*y & mask
            elif op == "s_mul_hi_u32":
                regs[dst] = x*y >> 32
            elif op == "s_lshl_b32":
                regs[dst] = x << y & mask
            elif op == "v_lshlrev_b32":
                regs[dst] = y << x
            elif op == "v_xor_b32":
                regs[dst] = x ^ y
            elif op == "v_add_u32":
                regs[dst] = (x+y) & mask
            elif op == "v_add_f32":
                regs[dst] = np.add(x, y, dtype=np.float32)
            elif op == "v_mul_f32":
                regs[dst] = x*y
            else:
                pytest.fail(f"unmodeled instruction {op}")
    pytest.fail("GEMV did not terminate")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("wgsize,unroll,k", [(64, 1, 1), (64, 4, 63), (192, 3, 577),
                                             (256, 4, 1024), (256, 4, 4099), (1024, 8, 8193)])
def test_compiled_dots(target, wgsize, unroll, k):
    kernel = gemv.build_decode_gemv(target=target, wgsize=wgsize, unroll=unroll)
    asm = compile(kernel).asm
    rng = np.random.default_rng(1)
    x, w = [rng.integers(-4, 5, size=k).astype(np.float32) for _ in range(2)]
    pointers = (0x1_ffff_fff0, 0x20_ffff_fff0, 0x200_ffff_fff0)
    n = 1048583
    args = args_for(kernel, *pointers, n, k)
    for gx, gy in [(0, 0), (2, 1), (n-1, 65534)]:
        rows = {pointers[0] + gy*k*4: x, pointers[1] + gx*k*4: w}
        addr, result = _simulate(asm, args, rows, wgsize, gx, gy)
        assert addr == pointers[2] + (gy*n + gx)*4
        assert result == x @ w


def test_bf16_row_bounds():
    assert gemv.decode_grid(1, 1, (1 << 31) - 1, dtype="bf16") == (1, 1, 1)
    with pytest.raises(ValueError):
        gemv.decode_grid(1, 1, 1 << 31, dtype="bf16")
    with pytest.raises(ValueError):
        gemv.decode_grid(1, 1, (1 << 31) - 1, dtype="bf16", wgsize=192, unroll=3)
    with pytest.raises(ValueError, match="dtype"):
        gemv.build_decode_gemv(dtype="fp16")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("wg,unroll", [(64, 1), (256, 4)])
def test_native_bf16_decode_matches_promoted_fp32(target, wg, unroll):
    from mica import optimize_binary, roundtrip_co, verify_equivalence
    from mica.emu import bf16_bits, emulate_co

    opts = dict(wgsize=wg, unroll=unroll)
    fp = compile(gemv.build_decode_gemv(target=target, **opts))
    bf = compile(gemv.build_decode_gemv(target=target, dtype="bf16", **opts))
    assert bf.asm.count("buffer_load_ushort") == 2 * unroll
    image = bf.emit_co()
    assert roundtrip_co(image, target=target).rebuilt == image
    rewritten = optimize_binary(image).rebuilt
    assert verify_equivalence(image, rewritten)["verified"]
    rng = np.random.default_rng(5)
    for k in (1, wg * unroll - 1, wg * unroll, wg * unroll + 3):
        x, w = [bf16_bits(rng.normal(size=(r, k)).astype(np.float32)) for r in (2, 3)]
        a, b = [(v.astype(np.uint32) << 16).view(np.float32) for v in (x, w)]
        grid = gemv.decode_grid(2, 3, k, dtype="bf16", **opts)
        ref = np.full(10, -99999, dtype=np.float32)
        fp.emulate(grid=grid, args=(a, b, ref, 3, k * 4))
        for co in (image, rewritten):
            out = np.full_like(ref, -99999)
            emulate_co(co, symbol=bf.name, grid=grid, args=(x, w, out, 3, k * 2), check_async=True)
            np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
            assert (out[6:] == -99999).all()


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_packed_decode_even_tail_and_reduction(target):
    from mica.emu import bf16_bits, emulate_co
    from mica import optimize_binary, verify_equivalence

    with pytest.raises(ValueError, match="even K"):
        gemv.decode_grid(1, 1, 257, dtype="bf16x2")
    c = compile(gemv.build_decode_gemv(target=target, dtype="bf16x2"))
    assert c.asm.count("ds_bpermute_b32") == 2
    assert ("v_dot2_f32_bf16" in c.asm) == (target == "gfx950")
    raw = c.emit_co()
    opt = optimize_binary(raw).rebuilt
    assert verify_equivalence(raw, opt)["verified"]
    rng = np.random.default_rng(7)
    for k in (2, 2046, 2048, 2050):
        a, b = [bf16_bits(rng.normal(size=(r, k)).astype("f")) for r in (2, 3)]
        x, w = [(v.astype(np.uint32) << 16).view("f") for v in (a, b)]
        for image in (raw, opt):
            out = np.full(7, -9876, dtype="f")
            emulate_co(image, symbol=c.name, grid=gemv.decode_grid(2, 3, k, dtype="bf16x2"),
                       args=(a, b, out, 3, 2*k), check_async=True)
            np.testing.assert_allclose(out[:6].reshape(2, 3), x @ w.T, atol=1e-4, rtol=1e-5)
            assert out[6] == -9876
