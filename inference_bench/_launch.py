"""Cached native kernel launches on the Wave64 emulator or current HIP stream."""

from functools import cache

import torch

from mica import compile
from mica.emu import emulate_co
from mica.runtime import HipModule, pack_kernargs


def arch_for(x, cpu="gfx942"):
    if not x.is_cuda:
        return cpu
    if not torch.version.hip:
        raise RuntimeError("ROCm PyTorch required for GPU execution")
    return torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]


@cache
def _binary(builder, options):
    kernel = builder(**dict(options))
    return compile(kernel).emit_co(), kernel.name, kernel.wgsize, kernel.build_ir()["args"]


@cache
def _module(key, device):
    image, name, wg, _ = _binary(*key)
    return HipModule(image, name, wg)


def _array(x):
    if not isinstance(x, torch.Tensor):
        return x
    return (x.view(torch.int16) if x.dtype == torch.bfloat16 else x).numpy()


def launch(builder, grid, args, **options):
    key = builder, tuple(sorted(options.items()))
    image, name, _, specs = _binary(*key)
    device = args[0].device
    if device.type == "cuda":
        with torch.cuda.device(device):
            values = dict(zip((s["name"] for s in specs), args, strict=True))
            _module(key, device).launch(grid, pack_kernargs(specs, values),
                                        stream=torch.cuda.current_stream().cuda_stream)
    else:
        emulate_co(image, symbol=name, grid=grid, args=tuple(map(_array, args)))
