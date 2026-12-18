"""FP32 row-major GEMM baseline checks."""

import os
import struct

import pytest

from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from mica import compile
from mica.runtime import HipModule, pack_kernargs


def test_grid_and_abi():
    assert gemm_grid(3, 193, 5, 192) == (2, 3, 1)
    kernel = build_gemm_v1_naive(wgsize=192)
    args = dict(a=1 << 40, b=2, c=3, m=3, n=193, k=5, lda_bytes=32, ldb_bytes=800)
    assert gemm_grid(3, 193, 5, 192, lda_bytes=32, ldb_bytes=800) == (2, 3, 1)
    assert pack_kernargs(kernel.build_ir()["args"], args) == struct.pack(
        "<QQQIIIII4x", *args.values()
    )


@pytest.mark.parametrize("shape", [(0, 2, 3), (1, 0, 1), (1, 1, 0), (1, 1 << 30, 1),
                                   (1, 1024, 1 << 20), (1, (1 << 30) - 1, 1, 192)])
def test_invalid_grid(shape):
    with pytest.raises(ValueError):
        gemm_grid(*shape)


@pytest.mark.parametrize("opts", [dict(lda_bytes=8), dict(ldb_bytes=10), dict(wgsize=0)])
def test_invalid_layout(opts):
    with pytest.raises(ValueError):
        gemm_grid(2, 2, 3, **opts)


@pytest.mark.parametrize("opts", [dict(k_unroll=0), dict(wgsize=1025)])
def test_invalid_builder(opts):
    with pytest.raises(ValueError):
        build_gemm_v1_naive(**opts)


@pytest.mark.skipif(not os.getenv("MICA_GPU"), reason="requires MICA_GPU and ROCm")
def test_gemm_gpu():
    import torch

    target = os.environ["MICA_GPU"]
    assert torch.version.hip and torch.cuda.is_available()
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == target
    kernel = build_gemm_v1_naive(target=target)
    module = HipModule.from_compiled(compile(kernel), native=os.getenv("MICA_NATIVE") == "1")
    stream = torch.cuda.current_stream()
    for m, n, k in [(1, 1, 1), (2, 63, 3), (3, 256, 4), (5, 259, 9)]:
        a = torch.randn(m, k + 2, device="cuda", dtype=torch.float32)
        b = torch.randn(k, n + 3, device="cuda", dtype=torch.float32)
        c = torch.full((m * n + 256,), -99., device="cuda", dtype=torch.float32)
        strides = dict(lda_bytes=a.stride(0) * 4, ldb_bytes=b.stride(0) * 4)
        args = dict(a=a, b=b, c=c, m=m, n=n, k=k, **strides)
        module.launch(gemm_grid(m, n, k, **strides), pack_kernargs(kernel.build_ir()["args"], args),
                      stream=stream.cuda_stream)
        stream.synchronize()
        expected = (a[:, :k].double() @ b[:, :n].double()).float()
        torch.testing.assert_close(c[:m*n].view(m, n), expected, rtol=1e-5, atol=1e-5)
        assert (c[m*n:] == -99.).all().item()


def _run_lane(program, labels, args, memory, gx, gy, lane):
    """Interpret the baseline's scalar control flow and one lane of its vector ops."""
    registers = {"s2": gx, "s3": gy, "v0": lane}
    mask = 0xFFFF_FFFF
    pc = 0
    scc = False

    def read(token):
        return registers[token] if token.startswith(("s", "v")) else int(token, 0)

    for _ in range(1000):
        op, *operands = program[pc]
        pc += 1
        if op == "s_waitcnt":
            continue
        if op in ("s_branch", "s_cbranch_scc1"):
            if op == "s_branch" or scc:
                pc = labels[operands[0]]
            continue
        dst, *src = operands
        if op == "s_load_dwordx2":
            lo = int(dst[2:].split(":")[0])
            registers[f"s{lo}"], registers[f"s{lo+1}"] = struct.unpack_from("<II", args, read(src[1]))
        elif op == "s_load_dword":
            registers[dst], = struct.unpack_from("<I", args, read(src[1]))
        elif op in ("s_mov_b32", "v_mov_b32"):
            registers[dst] = read(src[0])
        elif op in ("buffer_load_dword", "buffer_store_dword"):
            base = int(src[1][2:].split(":")[0])
            low, high, size = (registers[f"s{base+i}"] for i in range(3))
            assert src[2:4] == ["0", "offen"]
            offset = read(src[0])
            addr = (high << 32) + low + offset
            if op == "buffer_store_dword":
                return (addr, read(dst)) if offset < size else None
            registers[dst] = memory[addr] if offset < size else 0
        else:
            x, y = map(read, src)
            if op in ("s_add_u32", "s_addc_u32"):
                total = x + y + (op == "s_addc_u32" and scc)
                registers[dst], scc = total & mask, total > mask
            elif op == "s_sub_u32":
                registers[dst], scc = (x - y) & mask, x < y
            elif op in ("s_mul_i32", "s_mul_hi_u32"):
                registers[dst] = (x * y & mask) if op == "s_mul_i32" else (x * y >> 32)
            elif op == "s_lshl_b32":
                registers[dst] = (x << y) & mask
            elif op == "v_lshlrev_b32":
                registers[dst] = (y << x) & mask
            elif op == "v_add_u32":
                registers[dst] = (x + y) & mask
            elif op == "v_add_f32":
                registers[dst] = x + y
            elif op == "v_mul_f32":
                registers[dst] = x * y
            else:
                pytest.fail(f"unmodeled instruction {op}")
    pytest.fail("GEMM did not reach a store")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("n,k,unroll", [(1, 1, 1), (63, 3, 4), (64, 4, 4), (67, 9, 4)])
def test_compiled_lane_results(target, n, k, unroll):
    import numpy as np

    kernel = build_gemm_v1_naive(target=target, wgsize=64, k_unroll=unroll)
    asm = compile(kernel).asm.split("gemm_v1_naive:\n", 1)[1]
    labels, program = {}, []
    for line in asm.splitlines():
        code = line.split("//")[0].strip()
        if code.endswith(":"):
            labels[code[:-1]] = len(program)
        elif code:
            program.append(code.replace(",", " ").split())
            if code == "s_endpgm":
                break

    # Sparse addresses exercise both high product bits and low-word carry.
    m, lda, ldb = 3, 0x8000_0010, 4 * (n + 2)
    a, b, c = 0x1_FFFF_FFF0, 0x5_0000_0000, 0x6_FFFF_FFFC
    args = struct.pack("<QQQIIIII4x", a, b, c, m, n, k, lda, ldb)
    x = np.arange(m * k, dtype=np.float32).reshape(m, k) - 3
    y = np.arange(k * n, dtype=np.float32).reshape(k, n) % 11 - 5
    memory = {a + i*lda + j*4: x[i, j] for i, j in np.ndindex(x.shape)}
    memory.update({b + i*ldb + j*4: y[i, j] for i, j in np.ndindex(y.shape)})
    memory.update({b + i*ldb + j*4: 0 for i in range(k) for j in (n, n+1)})
    nx, ny, _ = gemm_grid(m, n, k, 64, lda_bytes=lda, ldb_bytes=ldb)
    expected = x @ y
    for gx, gy, lane in np.ndindex(nx, ny, 64):
        result = _run_lane(program, labels, args, memory, gx, gy, lane)
        col = gx * 64 + lane
        if col >= n:
            assert result is None
        else:
            assert result == (c + 4 * (gy * n + col), expected[gy, col])
