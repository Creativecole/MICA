"""VADD ABI and arithmetic smoke tests. Set MICA_GPU to enable hardware tests."""

import os
import struct

import pytest

from kernels.vadd import build_vadd, vadd_grid
from mica import compile
from mica.runtime import HipModule, pack_kernargs


@pytest.mark.parametrize("wgsize", [64, 192, 256])
def test_vadd_index_and_abi(wgsize):
    kernel = build_vadd(wgsize=wgsize)
    asm = compile(kernel).asm
    assert vadd_grid(2 * wgsize + 1, wgsize) == (3, 1, 1)
    if wgsize == 192:
        assert "s_mul_i32" in asm and "s2, 192" in asm
    else:
        assert f"s2, {wgsize.bit_length() - 1}" in asm
    args = pack_kernargs(kernel.build_ir()["args"], {"x": 1 << 40, "y": 2, "z": 3, "n": 257})
    assert args == struct.pack("<QQQI4x", 1 << 40, 2, 3, 257)


@pytest.mark.parametrize("wgsize", [0, -1, 1025])
def test_invalid_workgroup(wgsize):
    with pytest.raises(ValueError):
        build_vadd(wgsize=wgsize)


def test_vadd_descriptor_bounds():
    with pytest.raises(ValueError):
        vadd_grid(0)
    with pytest.raises(ValueError):
        vadd_grid(1 << 30)
    assert vadd_grid((1 << 30) - 1) == (1 << 22, 1, 1)
    with pytest.raises(ValueError):
        vadd_grid((1 << 30) - 1, 192)


@pytest.mark.skipif(not os.getenv("MICA_GPU"), reason="set MICA_GPU to the ROCm device architecture")
@pytest.mark.parametrize("wgsize", [192, 256])
def test_vadd_gpu(wgsize):
    import torch

    target = os.environ["MICA_GPU"]
    assert torch.version.hip and torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(":")[0] == target
    torch.cuda.set_device(0)
    kernel = build_vadd(target=target, wgsize=wgsize)
    stream = torch.cuda.current_stream()
    module = HipModule.from_compiled(compile(kernel), native=os.getenv("MICA_NATIVE") == "1")
    for n in [1, 63, wgsize, wgsize + 1, 4099]:
        x, y = [torch.randn(n, device="cuda", dtype=torch.float32) for _ in range(2)]
        z = torch.full((n + wgsize,), -99.0, device="cuda", dtype=torch.float32)
        args = pack_kernargs(kernel.build_ir()["args"], {"x": x, "y": y, "z": z, "n": n})
        module.launch(vadd_grid(n, wgsize), args, stream=stream.cuda_stream)
        stream.synchronize()
        torch.testing.assert_close(z[:n], x + y, rtol=0, atol=0)
        assert (z[n:] == -99.0).all().item()
