"""Double-buffered BF16 GEMM regression checks."""

import os

import numpy as np
import pytest

from gemm_sim import simulate
from inference_bench.torch_op import LinearDispatcher
from kernels import gemm_v3_swizzle_db as v3
from mica import compile
from mica.runtime import HipModule, pack_kernargs


@pytest.mark.parametrize("banks", [32, 64])
def test_swizzle_beats_plain_rows(banks):
    plain = v3.verify_gemm_lds_swizzle(banks=banks, swizzle=False)
    tiled = v3.verify_gemm_lds_swizzle(banks=banks)
    assert plain.max_way_conflict == (16 if banks == 32 else 8)
    assert tiled.access_bytes == 8 and tiled.phase_lanes == banks // 2
    assert tiled.conflict_free


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_pingpong_schedule(target):
    asm = compile(v3.build_gemm_v3_swizzle_db(target=target)).asm
    asm = "\n".join(line.partition("//")[0] for line in asm.splitlines())
    prologue, rest = asm.split(".L_pingpong:")
    steady, drain = rest.split(".L_drain:")
    assert prologue.count("offen lds") == 32
    assert prologue.index("vmcnt(0)") < prologue.index("s_barrier")
    stages = steady.split("s_barrier")
    assert len(stages) == 3
    for stage in stages[:2]:
        issue, wait = stage.split("vmcnt(0)")
        assert issue.count("offen lds") == 32
        assert issue.count("v_mfma_") == 64
        assert issue.rindex("offen lds") < issue.index("v_mfma_")
        assert issue.index("lgkmcnt(7)") < issue.index("v_mfma_") < issue.index("lgkmcnt(0)")
        assert "vmcnt" not in issue and "ds_read" not in wait
    assert "offen lds" not in drain
    assert drain.count("v_mfma_") == 64
    assert drain.count("buffer_store_dword ") == 64


@pytest.mark.parametrize("shape", [(0,128,128), (129,128,128), (128,64,128),
                                   (128,128,64), (32768,32768,128), (128,128,1 << 22)])
def test_grid_rejects_unsafe_launch(shape):
    with pytest.raises(ValueError):
        v3.gemm_v3_grid(*shape)


def test_dispatch_grid():
    assert v3.gemm_v3_grid(256, 384, 256) == (3, 2, 1)
    dispatcher = LinearDispatcher()
    assert dispatcher.select(256, 384, 256).grid == (3, 2, 1)
    padded = dispatcher.select(33, 257, 192)
    assert padded.padded_shape == (128, 384, 256)
    assert padded.grid == (3, 1, 1)
    with pytest.raises(ValueError):
        dispatcher.select(32768, 32768, 128)


@pytest.mark.parametrize("arg", ["wgsize", "tile_m", "tile_n", "tile_k"])
def test_reject_unsupported_tile(arg):
    with pytest.raises(ValueError):
        v3.build_gemm_v3_swizzle_db(**{arg: 16})


def _args(kernel, a, b, c, m, n, k):
    return pack_kernargs(kernel.build_ir()["args"], dict(
        a=a, b=b, c=c, m=m, n=n, k_pairs=k // 128, stride_bytes=k * 2))


@pytest.mark.skipif(not os.getenv("MICA_GPU"), reason="requires MICA_GPU and ROCm")
def test_gemm_v3_gpu():
    import torch

    target = os.environ["MICA_GPU"]
    assert torch.version.hip and torch.cuda.is_available()
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == target
    kernel = v3.build_gemm_v3_swizzle_db(target=target)
    module = HipModule.from_compiled(compile(kernel), native=os.getenv("MICA_NATIVE") == "1")
    stream = torch.cuda.current_stream()
    for m, n, k in [(128, 128, 128), (256, 384, 384)]:
        a, b = [torch.randint(-3, 4, (rows, k), device="cuda").bfloat16() for rows in (m, n)]
        c = torch.full((m*n + 128,), -999., device="cuda", dtype=torch.float32)
        module.launch(v3.gemm_v3_grid(m, n, k), _args(kernel, a, b, c, m, n, k),
                      stream=stream.cuda_stream)
        stream.synchronize()
        torch.testing.assert_close(c[:m*n].view(m, n), a.float() @ b.float().T, rtol=0, atol=0)
        assert (c[m*n:] == -999.).all().item()


@pytest.mark.parametrize("target,banks", [("gfx942", 32), ("gfx950", 64)])
@pytest.mark.parametrize("m,n,k", [(128, 128, 128), (256, 384, 384)])
def test_full_program(target, banks, m, n, k):
    kernel = v3.build_gemm_v3_swizzle_db(target=target)
    asm = compile(kernel).asm
    rng = np.random.default_rng(7)
    a, b = [rng.integers(-3, 4, (rows, k)).astype(np.float32) for rows in (m, n)]
    c = np.full(m*n, np.nan, dtype=np.float32)
    pointers = (1 << 40, 2 << 40, 3 << 40)
    args = _args(kernel, *pointers, m, n, k)
    buffers = dict(zip(pointers, (a, b, c)))
    nx, ny, _ = v3.gemm_v3_grid(m, n, k)
    for gx, gy in np.ndindex(nx, ny):
        assert simulate(asm, args, buffers, gx, gy, double=True, banks=banks) == k // 64
    np.testing.assert_array_equal(c.reshape(m, n), a @ b.T)
