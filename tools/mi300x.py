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

from tools import run_emu_diff

SHAPES = {"decode": (1, 4096, 4096), **dict.fromkeys(("v1", "v2", "plain", "v3"), (1024, 1024, 1024))}


def counters(folder, names, counter):
    samples = {name: [] for name in names}
    for file in folder.rglob("*.csv"):
        with file.open() as stream:
            for row in csv.DictReader(stream):
                name = row.get("Kernel_Name")
                if name in samples and row.get("Counter_Name") == counter:
                    value = float(row["Counter_Value"])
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


def benchmark(folder, profile):
    import torch
    from inference_bench.linear import binary, module, prepare
    from mica.runtime import pack_kernargs

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch required")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx942" or "MI300X" not in props.name.upper():
        raise RuntimeError(f"expected MI300X, found {props.name}")
    torch.cuda.set_device(0)
    torch.manual_seed(7)
    stream = torch.cuda.current_stream().cuda_stream
    rows = []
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
    try:
        for kind, (m, n, k) in SHAPES.items():
            bf16 = kind not in ("decode", "v1")
            dtype = torch.bfloat16 if bf16 else torch.float32
            torch.manual_seed(7)
            x, w = [torch.randint(-2, 3, (r, k), device="cuda").to(dtype) for r in (m, n)]
            grid, tensors, scalars = prepare(x, w, kind)
            _, name, _, specs = binary(kind, "gfx942")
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
            for fn in methods.values():
                for _ in range(25):
                    fn()
            times = alternating_median_ms({label: partial(time_ms, fn) for label, fn in methods.items()})
            for label, ms in times.items():
                out = z if label == "torch" else y
                point = compute_roofline(
                    label, m, n, k, ms, elem_bytes=x.element_size(), output_bytes=out.element_size()
                )
                rows.append(
                    dict(
                        kind=kind,
                        kernel=name,
                        backend=label,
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
        if not profile:
            blas.rocblas_destroy_handle(handle)
    return dict(device=props.name, torch=torch.__version__, hip=torch.version.hip, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("target/mi300x"))
    parser.add_argument("--counter", default="SQ_LDS_BANK_CONFLICT")
    parser.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.profile:
        benchmark(None, True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="run-", dir=args.output)).resolve()
    print(root, flush=True)
    if run_emu_diff.main(["--hardware", "-o", str(root / "diff.json")]):
        raise SystemExit("hardware differential failed, see diff.json")
    result = benchmark(root, False)
    (root / "timing.json").write_text(json.dumps(result, indent=2))
    subprocess.run(
        [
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
        ],
        check=True,
    )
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
