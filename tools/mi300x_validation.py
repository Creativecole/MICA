"""Validate gfx942 code objects before MI300X profiling."""

from dataclasses import replace
from functools import partial
from hashlib import sha256
import struct

import numpy as np

from kernels.decode_gemv import build_decode_gemv
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
from mica import audit_code_object, compile, optimize_binary, optimize_waits, roundtrip_co, verify_equivalence
from mica.emu import emulate_co
from mica.runtime import HipModule
from tools import run_aiter_kernels as aiter, run_emu_diff as diff

TARGET = "gfx942"


def device(target=TARGET):
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError(f"ROCm PyTorch and a {target} GPU are required")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != target:
        raise RuntimeError(f"expected {target} GPU, found {props.name} ({props.gcnArchName})")
    torch.cuda.set_device(0)
    return dict(name=props.name, arch=props.gcnArchName, torch=torch.__version__, hip=torch.version.hip)


def checked_image(image, target=TARGET):
    listing = roundtrip_co(image, target=target)
    reports = audit_code_object(image, target_hint=target)
    if len(reports) != 1 or not reports[0]["decoded_ok"]:
        raise ValueError(f"expected one fully decoded {target} kernel")
    errors = [f for f in reports[0]["findings"] if f["severity"] == "Error"]
    if errors:
        raise ValueError(f"static audit failed: {errors[0]}")
    return dict(sha256=sha256(image).hexdigest(), instructions=listing.instructions)


def cases(seed, target=TARGET):
    for name in diff.KERNELS:
        case = diff.make_case(name, target, seed)
        yield name, case
        if name == "gemm_v3":
            yield "gemm_v3_plain", replace(case, kernel=build_gemm_v3_swizzle_db(target=target, swizzle=False))
        if name == "decode_gemv":
            yield "decode_eager", replace(case, kernel=build_decode_gemv(target=target, eager_wait=True))
    rng = np.random.default_rng(seed)
    m, n, k = 5, 259, 9
    x, w = [rng.integers(-8, 9, shape).astype(np.float32) / 4 for shape in ((m, k), (k, n))]
    yield "gemm_v1", diff.Case(build_gemm_v1_naive(target=target), gemm_grid(m, n, k),
                               (x, w), (m, n, k, k*4, n*4), x @ w)


def _scheduled_binary(image):
    candidate = optimize_binary(image).rebuilt
    verify_equivalence(image, candidate)
    return candidate


def native(name, case, gpu, *, binary=False, target=TARGET):
    original = compile(case.kernel).emit_co()
    scheduled = compile(case.kernel, schedule=True).emit_co()
    images = {"original": original}
    if scheduled != original:
        images["scheduled"] = scheduled
    if binary:
        images["binary"] = _scheduled_binary(original)
    rows = []
    baseline = None
    for variant, image in images.items():
        info = checked_image(image, target=target)
        out = case.output()
        inputs = tuple(a.copy() for a in case.inputs)
        emulate_co(image, symbol=case.kernel.name, grid=case.grid,
                   args=(*inputs, out, *case.scalars), check_async=True)
        if any(a.tobytes() != b.tobytes() for a, b in zip(inputs, case.inputs, strict=True)):
            raise ValueError(f"{name} modified an input")
        if baseline is None:
            baseline = out.tobytes()
        cpu = diff.compare(out, case.expected)
        if not cpu["passed"] or out.tobytes() != baseline:
            raise ValueError(f"{name} {variant} CPU mismatch: {cpu}")
        hw = {"status": "NOT_RUN"}
        if gpu:
            actual, _ = diff.hardware(case, image, case.kernel.name, target)
            check = diff.compare(actual, case.expected)
            if not check["passed"] or actual.tobytes() != baseline:
                raise ValueError(f"{name} {variant} GPU mismatch: {check}")
            hw = dict(status="PASS", exact_bits=True, gpu_vs_numpy=check)
        rows.append(dict(kernel=name, variant=variant, grid=case.grid, image=info,
                         cpu_vs_numpy=cpu, output_sha256=sha256(baseline).hexdigest(), hardware=hw))
    return rows


def aiter_jobs(cache, seed, target=TARGET):
    def load(path):
        return aiter._load_image(path, cache_dir=cache, download=False)

    if target == "gfx942":
        yield partial(aiter.run_mhc_seam_gates, load(aiter.MHC_FILE), seed)
    for t, dtype, path, symbol in aiter.TOPK_FILES:
        if t == target:
            for renorm in (0, 1):
                yield partial(aiter.run_topksoftmax, load(path), target=t, dtype=dtype,
                              rel_path=path, symbol=symbol, seed=seed, renormalize=renorm)
    for t, dtype, path, symbol in aiter.PA_FILES:
        if t == target:
            yield partial(aiter.run_pa_gqa8, load(path), target=t, dtype=dtype,
                          rel_path=path, symbol=symbol, seed=seed)


def pack_padded(args):
    # Only the five digest-pinned gfx942 images selected above use this ABI.
    # Every pointer and raw u32 has its own zero-padded 16-byte slot.
    buf = bytearray(16 * len(args))
    for i, value in enumerate(args):
        if hasattr(value, "data_ptr"):
            struct.pack_into("<Q", buf, 16*i, value.data_ptr())
        else:
            struct.pack_into("<I", buf, 16*i, value)
    return bytes(buf)


def launch_aiter(image, symbol, grid, args):
    import torch

    values = [torch.from_numpy(a.view(np.uint8)).cuda() if isinstance(a, np.ndarray) else a for a in args]
    stream = torch.cuda.current_stream()
    with HipModule(image, symbol, 256) as module:
        module.launch(grid, pack_padded(values), stream=stream.cuda_stream)
        stream.synchronize()
    for host, tensor in zip(args, values, strict=True):
        if isinstance(host, np.ndarray):
            host.view(np.uint8)[:] = tensor.cpu().numpy()


def aiter_pair(job, gpu, *, schedule_binary=False, target=TARGET):
    rows = []
    baseline = {}
    for variant in ("original", "binary" if schedule_binary else "optimized"):
        info = {}

        def execute(image, *, symbol, grid, args, trace):
            binary = image
            if variant == "binary":
                binary = _scheduled_binary(image)
            elif variant == "optimized":
                binary = optimize_waits(image).rebuilt
            info.update(checked_image(binary, target=target))
            info["changed"] = image != binary
            cpu_args = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)
            report = emulate_co(binary, symbol=symbol, grid=grid, args=cpu_args, check_async=True)
            if gpu:
                launch_aiter(binary, symbol, grid, args)
            else:
                for host, result in zip(args, cpu_args, strict=True):
                    if isinstance(host, np.ndarray):
                        host[:] = result
            for backend, values in (("cpu", cpu_args), ("gpu", args)):
                if backend == "gpu" and not gpu:
                    continue
                digest = aiter._array_hashes(tuple(a for a in values if isinstance(a, np.ndarray)))
                if baseline.setdefault(backend, digest) != digest:
                    raise ValueError(f"{symbol} {backend} rewrite changed buffer bytes")
            return report

        # The pinned runner checks the original digest before calling execute,
        # then checks the returned buffers, guards and input hashes against NumPy.
        result = job(execute=execute)
        if not result["passed"]:
            raise ValueError(f"{result['kernel']} {variant} reference mismatch: {result['cpu_vs_numpy']}")
        rows.append(dict(kernel=result["kernel"], file=result["file"], variant=variant,
                         image=info, reference=result["cpu_vs_numpy"],
                         reference_backend="gpu" if gpu else "cpu",
                         gpu_matches_cpu_bits=baseline["gpu"] == baseline["cpu"] if gpu else None,
                         hardware={"status": "PASS" if gpu else "NOT_RUN"}))
    return rows


def validate(seed, cache=None, gpu=False, *, binary=False, target=TARGET):
    env = (device() if target == TARGET else device(target)) if gpu else None
    case_iter = cases(seed) if target == TARGET else cases(seed, target=target)
    rows = [row for name, case in case_iter for row in native(name, case, gpu, binary=binary, target=target)]
    external = [] if cache is None else [
        row for job in aiter_jobs(cache, seed, target=target) for row in aiter_pair(job, gpu, schedule_binary=binary, target=target)
    ]
    return dict(target=target, device=env, seed=seed, hardware="PASS" if gpu else "NOT_RUN",
                passed=True, results=rows, aiter=external)
