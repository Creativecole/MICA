"""Estimate dispatch overhead and streaming bandwidth with native ROCm launches."""

import argparse
from dataclasses import asdict
import json
from statistics import median

from kernels.vadd import build_vadd, vadd_grid
from mica import compile
from mica.autotune import GemmCalibration
from mica.runtime import HipModule, pack_kernargs
from tools.mi300x import time_ms
from tools.mi300x_validation import device


def fit(target, clock_mhz, small_us, large_us, elements):
    # A single workgroup approximates the fixed cost of this launch path.
    if large_us <= small_us or elements <= 256:
        raise ValueError("streaming probe must be larger and slower than the launch probe")
    bandwidth = 12 * (elements - 256) / (1000 * (large_us - small_us))
    return GemmCalibration(target, clock_mhz, bandwidth, small_us)


def measure(target, clock_mhz):
    import torch

    device(target)
    kernel = build_vadd(target=target)
    specs = kernel.build_ir()["args"]
    stream = torch.cuda.current_stream()
    size = 1 << 26
    x = torch.ones(size, device="cuda", dtype=torch.float32)
    y = torch.full_like(x, 2)
    z = torch.empty_like(x)
    with HipModule(compile(kernel).emit_co(), kernel.name, kernel.wgsize) as module:
        def probe(n):
            grid = vadd_grid(n)
            args = pack_kernargs(specs, dict(x=x, y=y, z=z, n=n))

            def launch():
                module.launch(grid, args, stream=stream.cuda_stream)

            z.zero_()
            for _ in range(10):
                launch()
            if not torch.all(z[:n] == 3).item():
                raise ValueError("incorrect calibration kernel output")
            return 1000 * median(time_ms(launch) for _ in range(11))

        return fit(target, clock_mhz, probe(256), probe(size), size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("gfx942", "gfx950"), required=True)
    parser.add_argument("--clock-mhz", required=True, type=float, help="observed sustained GPU clock")
    args = parser.parse_args()
    print(json.dumps(asdict(measure(args.target, args.clock_mhz)), indent=2))
