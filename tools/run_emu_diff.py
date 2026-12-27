"""Compare the same native MICA image and input bytes on CPU and optionally ROCm."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.vadd import build_vadd, vadd_grid
from mica import KernelDef, compile
from mica.emu import TraceConfig, bf16_bits, emulate_co, fp8_bits
from mica.runtime import HipModule, pack_kernargs

WIDE_KERNELS = ("gemm_v2_wide", "gemm_v2_fp16_wide")
KERNELS = ("vadd", "decode_gemv", "decode_gemv_bf16", "decode_gemv_bf16x2", "gemm_v2", "gemm_v3", "gemm_v2_fp16", "gemm_v2_fp8")
GUARD = 64


@dataclass
class Case:
    kernel: KernelDef
    grid: tuple[int, int, int]
    inputs: tuple[np.ndarray, np.ndarray]
    scalars: tuple[int, ...]
    expected: np.ndarray

    def output(self) -> np.ndarray:
        # An unwritten element must fail even if the expected value is zero.
        out = np.full(self.expected.size + GUARD, np.nan, dtype=np.float32)
        out[-GUARD:] = -99999
        return out


def make_case(name: str, target: str, seed: int) -> Case:
    rng = np.random.default_rng(seed)

    def data(*shape: int) -> np.ndarray:
        # Exact binary fractions keep every partial sum representable in FP32.
        return rng.integers(-15, 16, shape).astype(np.float32) / 8

    if name == "vadd":
        a, b = data(513), data(513)
        return Case(build_vadd(target=target), vadd_grid(a.size), (a, b), (a.size,), a+b)
    if name in ("decode_gemv", "decode_gemv_bf16", "decode_gemv_bf16x2"):
        m, n, k = 2, 7, 2052 if name.endswith("x2") else 2051
        a, b = data(m, k), data(n, k)
        dtype = name.removeprefix("decode_gemv_") if name != "decode_gemv" else "fp32"
        inputs = (bf16_bits(a), bf16_bits(b)) if dtype != "fp32" else (a, b)
        return Case(build_decode_gemv(target=target, dtype=dtype), decode_grid(m, n, k, dtype=dtype),
                    inputs, (n, inputs[0].strides[0]), a @ b.T)
    m, n, k = 128, 128, 256
    a, b = data(m, k), data(n, k)
    if name == "gemm_v3":
        kernel = build_gemm_v3_swizzle_db(target=target)
        grid = gemm_v3_grid(m, n, k)
        step, dtype = 128, "bf16"
    elif name in KERNELS + WIDE_KERNELS:
        base = name.removesuffix("_wide")
        dtype = base.removeprefix("gemm_v2_") if base != "gemm_v2" else "bf16"
        kernel = build_gemm_v2_lds_mfma(target=target, dtype=dtype, wide=name in WIDE_KERNELS)
        grid = gemm_v2_grid(m, n, k, dtype=dtype)
        step = 64 if dtype == "fp8" else 32
    else:
        raise ValueError(name)

    def pack(x):
        if dtype == "fp8":
            return fp8_bits(x, target)
        return x.astype(np.float16) if dtype == "fp16" else bf16_bits(x)

    inputs = pack(a), pack(b)
    return Case(kernel, grid, inputs, (m, n, k//step, inputs[0].strides[0]), a @ b.T)


def hardware(case: Case, image: bytes, symbol: str, target: str) -> tuple[np.ndarray, dict]:
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch and an AMD GPU are required")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] != target:
        raise RuntimeError(f"expected {target}, found {props.gcnArchName}")
    stream = torch.cuda.current_stream()
    # Transfer BF16 storage as raw signed shorts for older torch versions.
    tensors = [torch.from_numpy(a.view(np.int16) if a.dtype == np.uint16 else a).cuda()
               for a in (*case.inputs, case.output())]
    specs = case.kernel.build_ir()["args"]
    values = dict(zip((s["name"] for s in specs), (*tensors, *case.scalars), strict=True))
    with HipModule(image, symbol, case.kernel.wgsize) as module:
        module.launch(case.grid, pack_kernargs(specs, values), stream=stream.cuda_stream)
        stream.synchronize()
    for source, tensor in zip(case.inputs, tensors[:-1], strict=True):
        if tensor.cpu().numpy().tobytes() != source.tobytes():
            raise ValueError(f"{symbol} GPU launch modified an input")
    return tensors[-1].cpu().numpy(), {"name": props.name, "arch": props.gcnArchName, "hip": torch.version.hip}


def compare(out: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    if out.dtype != np.float32 or out.shape != (expected.size + GUARD,):
        raise ValueError("unexpected output layout")
    actual = out[:-GUARD].reshape(expected.shape)
    bad = np.flatnonzero((actual != expected) | ~np.isfinite(actual))
    guard_ok = bool((out[-GUARD:] == -99999).all())
    result = {"passed": not bad.size and guard_ok, "mismatches": int(bad.size), "guard_ok": guard_ok}
    if bad.size:
        i = int(bad[0])
        result["first"] = {
            "index": list(map(int, np.unravel_index(i, expected.shape))),
            "actual_bits": int(actual.view(np.uint32).flat[i]),
            "expected_bits": int(expected.view(np.uint32).flat[i]),
        }
    return result


def run_case(name: str, target: str, seed: int, *, gpu: bool = False,
             trace: TraceConfig | bool = False, execute=emulate_co) -> dict[str, Any]:
    case = make_case(name, target, seed)
    kernel = compile(case.kernel)
    image = kernel.emit_co()
    out = case.output()
    report = execute(image, symbol=kernel.name, grid=case.grid,
                        args=(*(a.copy() for a in case.inputs), out, *case.scalars), trace=trace)
    cpu = compare(out, case.expected)
    result = dict(kernel=name, target=target, seed=seed, grid=case.grid, symbol=kernel.name,
                  co_sha256=hashlib.sha256(image).hexdigest(),
                  inputs=[dict(shape=a.shape, dtype=str(a.dtype), sha256=hashlib.sha256(a).hexdigest())
                          for a in case.inputs], scalars=case.scalars, output_shape=case.expected.shape,
                  cpu_vs_numpy=cpu,
                  hardware={"status": "NOT_RUN"}, passed=cpu["passed"], report=report)
    if gpu:
        actual, device = hardware(case, image, kernel.name, target)
        reference = compare(actual, case.expected)
        differential = compare(actual, out[:-GUARD].reshape(case.expected.shape))
        passed = reference["passed"] and differential["passed"]
        result["hardware"] = dict(status="PASS" if passed else "FAIL", device=device,
                                  gpu_vs_numpy=reference, gpu_vs_cpu=differential)
        result["passed"] = cpu["passed"] and passed
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("gfx942", "gfx950"), default="gfx942")
    parser.add_argument("--kernel", choices=KERNELS + WIDE_KERNELS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hardware", action="store_true", help="require native ROCm execution")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--check-async", action="store_true", help="replay with deferred stores and reversed wave order")
    parser.add_argument("--group", nargs=2, type=int, default=(0, 0))
    parser.add_argument("--wave", type=int, default=0)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)
    trace = TraceConfig(tuple(args.group), args.wave, args.lane, args.limit) if args.trace else False
    execute = partial(emulate_co, check_async=args.check_async)
    results = []
    for name in (args.kernel,) if args.kernel else KERNELS:
        try:
            results.append(run_case(name, args.target, args.seed, gpu=args.hardware, trace=trace, execute=execute))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            results.append(dict(kernel=name, target=args.target, passed=False, error=str(exc)))
    passed = all(r["passed"] for r in results)
    text = json.dumps(dict(passed=passed, hardware_requested=args.hardware, check_async=args.check_async, results=results),
                      allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
