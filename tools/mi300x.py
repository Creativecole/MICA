"""Run hardware differential tests, unprofiled event timing and a separate PMC pass."""

import argparse
import csv
import ctypes as ct
import json
import math
from pathlib import Path
from functools import partial
from mica.roofline import alternating_median_ms, compute_roofline
import subprocess
import sys
from tempfile import mkdtemp

from tools import mi300x_validation as validation

SHAPES = {"decode": (1, 4096, 4096), **dict.fromkeys(("v1", "v2", "plain", "v3"), (1024, 1024, 1024))}
LLM_SHAPES = {
    "decode_8192": (1, 8192, 8192),
    "v3_4096": (4096, 4096, 4096),
    "v3_8192_4096": (4096, 8192, 4096),
}
HIPBLASLT_SHAPES = {
    "lt_32": (32, 4096, 4096),
    "lt_64": (64, 4096, 4096),
    "lt_256": (256, 4096, 4096),
    "lt_1024": (1024, 4096, 4096),
    "lt_4096": (4096, 4096, 4096),
}


def _select_shapes(preset):
    if preset == "default":
        return SHAPES
    if preset == "llm":
        return LLM_SHAPES
    if preset == "hipblaslt":
        return HIPBLASLT_SHAPES
    return {**SHAPES, **LLM_SHAPES}


def _shape_kind(label):
    if label.startswith("decode"):
        return "decode"
    if label.startswith(("v3", "lt_")):
        return "v3"
    return label


def collect_amd_smi():
    try:
        proc = subprocess.run(
            ["amd-smi", "static", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def counters(folder, names, counter):
    samples = {name: [] for name in names}
    normalize = lambda s: s.strip().strip('"').removesuffix(".kd") if s else ""
    for file in folder.rglob("*.csv"):
        with file.open() as stream:
            for row in csv.DictReader(stream):
                name = normalize(row.get("Kernel_Name") or row.get("kernel"))
                if name not in samples:
                    continue
                raw_val = None
                if row.get("Counter_Name") == counter:
                    raw_val = row.get("Counter_Value")
                elif counter in row and row[counter] not in (None, ""):
                    raw_val = row[counter]
                if raw_val is not None:
                    value = float(raw_val)
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("invalid counter sample")
                    samples[name].append(value)
    if any(len(rows) != 1 for rows in samples.values()):
        raise RuntimeError(f"expected one {counter} dispatch per kernel, got {samples}")
    return {name: rows[0] for name, rows in samples.items()}


def time_ms(fn):
    import torch

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(20):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 20


def benchmark(folder, profile, *, shapes="default", binary_opt=False):
    import torch
    from inference_bench.linear import binary, module, prepare
    from mica import optimize_binary, verify_equivalence
    from mica.runtime import HipModule, pack_kernargs

    environment = validation.device()
    selected = _select_shapes(shapes)
    torch.manual_seed(7)
    stream = torch.cuda.current_stream().cuda_stream
    rows = []
    opt_modules = []
    lt_lib = None
    lt_ctx = None
    lt_status = "SKIPPED" if profile else "UNAVAILABLE"
    if not profile:
        lib = folder / "rocblas.so"
        subprocess.run(
            [
                "hipcc",
                "-shared",
                "-fPIC",
                str(Path(__file__).resolve().parents[1] / "inference_bench/rocblas.cpp"),
                "-lrocblas",
                "-o",
                str(lib),
            ],
            check=True,
        )
        blas = ct.CDLL(str(lib.resolve()))
        ptr = ct.c_void_p
        blas.project.argtypes = [ptr, ptr, *([ct.c_int] * 4), ptr, ptr, ptr]
        handle = ptr()
        if blas.rocblas_create_handle(ct.byref(handle)):
            raise RuntimeError("rocblas_create_handle failed")

        # Optionally compile hipBLASLt harness (falls back cleanly if unavailable).
        lt_so = folder / "hipblaslt.so"
        lt_proc = subprocess.run(
            [
                "hipcc",
                "-shared",
                "-fPIC",
                str(Path(__file__).resolve().parents[1] / "inference_bench/hipblaslt.cpp"),
                "-lhipblaslt",
                "-o",
                str(lt_so),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if lt_proc.returncode == 0 and lt_so.exists():
            lt_lib = ct.CDLL(str(lt_so.resolve()))
            lt_lib.lt_create.argtypes = [ct.c_size_t]
            lt_lib.lt_create.restype = ptr
            lt_lib.lt_destroy.argtypes = [ptr]
            lt_lib.lt_project.argtypes = [ptr, ptr, *([ct.c_int] * 5), ptr, ptr, ptr, ptr]
            lt_lib.lt_project.restype = ct.c_int
            lt_ctx = lt_lib.lt_create(32 * 1024 * 1024)
            lt_status = "AVAILABLE" if lt_ctx else "INIT_FAILED"
    try:
        for label, (m, n, k) in selected.items():
            kind = _shape_kind(label)
            bf16 = kind not in ("decode", "v1")
            dtype = torch.bfloat16 if bf16 else torch.float32
            torch.manual_seed(7)
            x, w = [torch.randint(-2, 3, (r, k), device="cuda").to(dtype) for r in (m, n)]
            grid, tensors, scalars = prepare(x, w, kind)
            raw_img, name, wgsize, specs = binary(kind, "gfx942")
            args = pack_kernargs(
                specs, dict(zip((s["name"] for s in specs), (*tensors, *scalars), strict=True))
            )
            kernel = module(kind, "gfx942", x.device)

            def launch():
                kernel.launch(grid, args, stream=stream)

            launch()
            if profile:
                continue
            ref = x.float() @ w.float().T
            torch.testing.assert_close(tensors[-1], ref, atol=0, rtol=0)
            y = torch.empty_like(ref)

            def rocblas():
                status = blas.project(handle, stream, m, n, k, bf16, x.data_ptr(), w.data_ptr(), y.data_ptr())
                if status:
                    raise RuntimeError(f"rocblas_gemm_ex status {status}")

            rocblas()
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
            # PyTorch's standard BF16 mm returns BF16. Keep its output traffic separate.
            wt = w.T
            z = torch.empty((m, n), dtype=dtype, device=x.device)

            def pytorch():
                torch.mm(x, wt, out=z)

            pytorch()
            torch.testing.assert_close(z, ref.to(dtype), atol=0, rtol=0)
            methods = {"mica": launch, "rocblas": rocblas, "torch": pytorch}
            if lt_lib is not None and lt_ctx:
                y_lt = torch.empty_like(ref)
                lt_dtype_mode = 1 if bf16 else 0

                def hipblaslt_run():
                    st = lt_lib.lt_project(
                        lt_ctx, stream, m, n, k, lt_dtype_mode, 0,
                        x.data_ptr(), w.data_ptr(), None, y_lt.data_ptr(),
                    )
                    if st:
                        raise RuntimeError(f"hipblasLtMatmul status {st}")

                hipblaslt_run()
                torch.testing.assert_close(y_lt, ref, atol=0, rtol=0)
                methods["hipblaslt"] = hipblaslt_run
            if binary_opt:
                opt_img = optimize_binary(raw_img).rebuilt
                verify_equivalence(raw_img, opt_img)
                opt_mod = HipModule(opt_img, name, wgsize)
                opt_modules.append(opt_mod)
                out_opt = torch.empty_like(ref)
                opt_args = pack_kernargs(
                    specs,
                    dict(zip((s["name"] for s in specs), (*tensors[:-1], out_opt, *scalars), strict=True)),
                )

                def launch_opt():
                    opt_mod.launch(grid, opt_args, stream=stream)

                launch_opt()
                torch.testing.assert_close(out_opt, ref, atol=0, rtol=0)
                methods["mica_opt"] = launch_opt
            for fn in methods.values():
                for _ in range(25):
                    fn()
            times = alternating_median_ms({lbl: partial(time_ms, fn) for lbl, fn in methods.items()})
            for backend_label, ms in times.items():
                out = z if backend_label == "torch" else y
                point = compute_roofline(
                    backend_label, m, n, k, ms, elem_bytes=x.element_size(), output_bytes=out.element_size()
                )
                rows.append(
                    dict(
                        kind=label,
                        kernel=name,
                        backend=backend_label,
                        m=m,
                        n=n,
                        k=k,
                        dtype=str(dtype),
                        output=str(out.dtype),
                        ms=ms,
                        flop_per_byte=point.arithmetic_intensity,
                        tflops=point.tflops,
                        effective_tb_s=point.effective_bw_gbs / 1000,
                        datasheet_roof_tflops=min(point.arithmetic_intensity * 5.3, 1300 if bf16 else 163.4),
                    )
                )
        torch.cuda.synchronize()
    finally:
        for mod in opt_modules:
            mod.close()
        if not profile:
            if lt_lib is not None and lt_ctx:
                lt_lib.lt_destroy(lt_ctx)
            blas.rocblas_destroy_handle(handle)
    return dict(
        device=environment["name"],
        torch=torch.__version__,
        hip=torch.version.hip,
        hipblaslt=dict(status=lt_status),
        amd_smi=None if profile else collect_amd_smi(),
        rows=rows,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("target/mi300x"))
    parser.add_argument("--counter", default="SQ_LDS_BANK_CONFLICT")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--preflight", action="store_true", help="check gfx942 images on CPU without ROCm")
    modes.add_argument("--validate-only", action="store_true", help="check CPU and MI300X outputs without profiling")
    parser.add_argument("--binary", action="store_true", help="validate binary scheduling before timing")
    parser.add_argument(
        "--shapes",
        choices=("default", "llm", "hipblaslt", "all"),
        default="default",
        help="problem shape suite for timing (llm adds 4096^3 and 4096x8192x4096; hipblaslt sweeps M=32..4096)",
    )
    parser.add_argument("--aiter-cache", type=Path, help="include pinned gfx942 AITER cases from a local cache")
    parser.add_argument("--seed", type=int, default=7, help="validation input seed")
    args = parser.parse_args(argv)
    if args.profile:
        benchmark(None, True, shapes=args.shapes, binary_opt=args.binary)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="run-", dir=args.output)).resolve()
    print(root, flush=True)
    for gpu in ([False] if args.preflight else [False, True]):
        path = root / ("diff.json" if gpu else "preflight.json")
        try:
            report = validation.validate(args.seed, args.aiter_cache, gpu, binary=args.binary)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            path.write_text(json.dumps(dict(passed=False, hardware_requested=gpu, error=str(exc)), indent=2))
            raise SystemExit(f"validation failed: {exc} (see {path})") from exc
        path.write_text(json.dumps(report, allow_nan=False, indent=2))
        print(f"{path.name} passed: {len(report['results'])} native, {len(report['aiter'])} AITER, "
              f"hardware={report['hardware']}", flush=True)
    if args.preflight or args.validate_only:
        return
    result = benchmark(root, False, shapes=args.shapes, binary_opt=args.binary)
    (root / "timing.json").write_text(json.dumps(result, indent=2))
    profile_cmd = [
        "rocprofv3",
        "--pmc",
        args.counter,
        "--output-format",
        "csv",
        "-d",
        str(root),
        "--",
        sys.executable,
        "-m",
        "tools.mi300x",
        "--profile",
        "--shapes",
        args.shapes,
    ]
    if args.binary:
        profile_cmd.append("--binary")
    subprocess.run(profile_cmd, check=True)
    names = {r["kernel"] for r in result["rows"]}
    values = counters(root, names, args.counter)
    for row in result["rows"]:
        row["counter"] = values[row["kernel"]] if row["backend"] == "mica" else None
    result["pmc"] = args.counter
    (root / "roofline.json").write_text(json.dumps(result, indent=2))
    with (root / "roofline.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])


if __name__ == "__main__":
    main()
