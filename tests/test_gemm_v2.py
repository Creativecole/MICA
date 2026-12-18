"""Check the actual register-allocated v2 program, including cross-wave LDS traffic."""

import os

import numpy as np
import pytest

from gemm_sim import simulate
from kernels import gemm_v2_lds_mfma as v2
from mica import compile
from mica.runtime import HipModule, pack_kernargs


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_complete_tile(target):
    asm = compile(v2.build_gemm_v2_lds_mfma(target=target)).asm
    assert asm.count("v_mfma_f32_16x16x16_bf16") == 8
    assert asm.count("buffer_store_dword ") == 16
    assert asm.count("s_barrier") == 2


@pytest.mark.parametrize("arg", ["wgsize", "tile_m", "tile_n", "tile_k"])
def test_reject_unsupported_tile(arg):
    with pytest.raises(ValueError):
        v2.build_gemm_v2_lds_mfma(**{arg: 16})


@pytest.mark.parametrize("shape", [(0, 64, 32), (63, 64, 32), (64, 65, 32),
                                   (64, 64, 48), (64, 64, 0), (32768, 32768, 32),
                                   (64, 65536, 32768), (65536, 64, 32768),
                                   (65536 * 64, 64, 32), (64, 1 << 23, 32),
                                   (64, 64, 1 << 22)])
def test_reject_unsafe_launch(shape):
    with pytest.raises(ValueError):
        v2.gemm_v2_grid(*shape)


def test_largest_full_tile_below_descriptor_limit():
    assert v2.gemm_v2_grid(32768, 32768 - 64, 32) == (511, 512, 1)


def _args(kernel, a, b, c, m, n, k):
    values = dict(a=a, b=b, c=c, m=m, n=n, k_iters=k // 32, stride_bytes=k * 2)
    return pack_kernargs(kernel.build_ir()["args"], values)


@pytest.mark.skipif(not os.getenv("MICA_GPU"), reason="requires MICA_GPU and ROCm")
def test_gemm_v2_gpu():
    import torch

    target = os.environ["MICA_GPU"]
    assert torch.version.hip and torch.cuda.is_available()
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == target
    kernel = v2.build_gemm_v2_lds_mfma(target=target)
    module = HipModule.from_compiled(compile(kernel), native=os.getenv("MICA_NATIVE") == "1")
    stream = torch.cuda.current_stream()
    for m, n, k in [(64, 64, 32), (128, 192, 96)]:
        a, b = [torch.randint(-3, 4, (rows, k), device="cuda").bfloat16() for rows in (m, n)]
        c = torch.full((m*n + 64,), -999., device="cuda", dtype=torch.float32)
        args = _args(kernel, a, b, c, m, n, k)
        module.launch(v2.gemm_v2_grid(m, n, k), args, stream=stream.cuda_stream)
        stream.synchronize()
        torch.testing.assert_close(c[:m*n].view(m, n), a.float() @ b.float().T, rtol=0, atol=0)
        assert (c[m*n:] == -999.).all().item()


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("m,n,k", [(64, 64, 32), (128, 192, 96)])
def test_compiled_workgroups(target, m, n, k):
    kernel = v2.build_gemm_v2_lds_mfma(target=target)
    asm = compile(kernel).asm
    rng = np.random.default_rng(42)
    a, b = [rng.integers(-3, 4, (rows, k)).astype(np.float32) for rows in (m, n)]
    c = np.full(m*n, np.nan, dtype=np.float32)
    addresses = (1 << 40, 2 << 40, 3 << 40)
    args = _args(kernel, *addresses, m, n, k)
    buffers = dict(zip(addresses, (a, b, c)))
    nx, ny, _ = v2.gemm_v2_grid(m, n, k)
    for gx, gy in np.ndindex(nx, ny):
        simulate(asm, args, buffers, gx, gy)
    np.testing.assert_array_equal(c.reshape(m, n), a @ b.T)
