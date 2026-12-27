"""Compile-time latency benchmark and SLO checker for native CDNA kernels and large attention variants."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import tomllib
from pathlib import Path
from typing import Callable

from kernels.decode_gemv import build_decode_gemv
from kernels.flash_attention import FlashAttnMfmaConfig, build_flash_attention, build_flash_attention_mfma
from kernels.gemm_v1_naive import build_gemm_v1_naive
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
from kernels.gemm_v4_fp8_splitk import build_gemm_fp8_splitk
from kernels.gemm_v5_tiled import GemmV5Config, build_gemm_v5_tiled
from kernels.moe_topk_router import build_moe_topk_router
from kernels.paged_attention import build_paged_attention
from kernels.rmsnorm import build_rmsnorm
from kernels.rope import build_rope
from kernels.swiglu import build_swiglu
from kernels.vadd import build_vadd
from mica import KernelDef, compile as mica_compile
from tools.rewrite_report import provenance

ROOT = Path(__file__).resolve().parents[1]
BUDGETS_PATH = ROOT / "tests" / "budgets.toml"


def _cases(target: str) -> list[tuple[str, str, Callable[[], KernelDef]]]:
    return [
        ("vadd", "small_ms", lambda: build_vadd(target=target)),
        ("swiglu", "small_ms", lambda: build_swiglu(target=target)),
        ("rope", "medium_ms", lambda: build_rope(target=target)),
        ("gemm_v1", "medium_ms", lambda: build_gemm_v1_naive(target=target)),
        ("rmsnorm", "medium_ms", lambda: build_rmsnorm(target=target)),
        ("decode_gemv", "medium_ms", lambda: build_decode_gemv(target=target)),
        ("flash_attention", "medium_ms", lambda: build_flash_attention(target=target)),
        ("paged_attention", "medium_ms", lambda: build_paged_attention(target=target)),
        ("flash_mfma_128", "large_ms", lambda: build_flash_attention_mfma(
            FlashAttnMfmaConfig(head_dim=128, causal=True, target=target))),
        ("paged_split_128", "medium_ms", lambda: build_paged_attention(
            head_dim=128, split_kv=8, dtype="bf16", target=target)),
        ("gemm_v2", "medium_ms", lambda: build_gemm_v2_lds_mfma(target=target)),
        ("moe_topk_router", "medium_ms", lambda: build_moe_topk_router(target=target)),
        ("gemm_v4", "medium_ms", lambda: build_gemm_fp8_splitk(target=target)),
        ("gemm_v5", "large_ms", lambda: build_gemm_v5_tiled(GemmV5Config(target=target))),
        ("gemm_v3", "large_ms", lambda: build_gemm_v3_swizzle_db(target=target)),
    ]


def _p95(values: list[float]) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(0.95 * (len(s) - 1) + 0.999999)))
    return s[idx]


def run_benchmark(
    target: str,
    samples: int,
    *,
    ci_multiplier: float,
    options: list[str] | None = None,
) -> dict:
    slo = tomllib.loads(BUDGETS_PATH.read_text(encoding="utf-8"))["compile_slo"]
    emit_budget = float(slo["emit_co_ms"]) * ci_multiplier
    mica_compile(build_vadd(target=target)).emit_co()

    rows = []
    all_passed = True
    for name, tier_key, builder in _cases(target):
        py_ms: list[float] = []
        compile_ms: list[float] = []
        emit_ms: list[float] = []
        total_ms: list[float] = []
        passes: dict[str, list[float]] = {}
        asm_lines = 0
        for _ in range(samples):
            t0 = time.perf_counter()
            kdef = builder()
            t1 = time.perf_counter()
            ck = mica_compile(kdef)
            t2 = time.perf_counter()
            ck.emit_co()
            t3 = time.perf_counter()
            py_ms.append((t1 - t0) * 1000.0)
            compile_ms.append((t2 - t1) * 1000.0)
            emit_ms.append((t3 - t2) * 1000.0)
            total_ms.append((t3 - t0) * 1000.0)
            pt = ck.manifest["pass_times_ms"]
            for k, v in pt.items():
                passes.setdefault(k, []).append(float(v))
            asm_lines = len(ck.asm.splitlines())

        budget = float(slo[tier_key]) * ci_multiplier
        med_total = statistics.median(total_ms)
        med_emit = statistics.median(emit_ms)
        ok = med_total <= budget and med_emit <= emit_budget
        all_passed &= ok
        rows.append(
            {
                "kernel": name,
                "tier": tier_key.removesuffix("_ms"),
                "asm_lines": asm_lines,
                "budget_ms": round(budget, 3),
                "emit_budget_ms": round(emit_budget, 3),
                "median_py_ms": round(statistics.median(py_ms), 3),
                "median_compile_ms": round(statistics.median(compile_ms), 3),
                "median_emit_ms": round(med_emit, 3),
                "median_total_ms": round(med_total, 3),
                "p95_total_ms": round(_p95(total_ms), 3),
                "us_per_asm_line": round(med_total * 1000.0 / max(1, asm_lines), 2),
                "pass_median_ms": {k: round(statistics.median(v), 3) for k, v in sorted(passes.items())},
                "passed": ok,
            }
        )

    if options is None:
        options = ["--target", target, "--samples", str(samples)]
        if ci_multiplier != 1.0:
            options.append("--ci")
    return {
        "provenance": provenance("tools.bench_compile", options, None),
        "target": target,
        "samples": samples,
        "multiplier": ci_multiplier,
        "passed": all_passed,
        "results": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark compile + native ELF emission latency against budgets.toml SLOs.")
    parser.add_argument("--target", choices=("gfx942", "gfx950"), default="gfx942")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--check", action="store_true", help="Exit 1 if any kernel exceeds its strict [compile_slo] budget.")
    parser.add_argument("--ci", action="store_true", help="Apply ci_multiplier from tests/budgets.toml.")
    parser.add_argument("-o", "--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args(argv)

    slo = tomllib.loads(BUDGETS_PATH.read_text(encoding="utf-8"))["compile_slo"]
    mult = float(slo["ci_multiplier"]) if args.ci else 1.0
    cli_opts = ["--target", args.target, "--samples", str(max(1, args.samples))]
    if args.ci:
        cli_opts.append("--ci")
    if args.check:
        cli_opts.append("--check")
    report = run_benchmark(args.target, max(1, args.samples), ci_multiplier=mult, options=cli_opts)

    print(
        f"{'kernel':16s} | {'tier':6s} | {'asm':>5s} | {'regalloc':>8s} | {'ver_reg':>8s} | "
        f"{'emit_co':>7s} | {'emit_lim':>8s} | {'median':>7s} | {'p95':>7s} | {'budget':>7s} | status"
    )
    print("-" * 114)
    for r in report["results"]:
        pm = r["pass_median_ms"]
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['kernel']:16s} | {r['tier']:6s} | {r['asm_lines']:5d} | "
            f"{pm.get('regalloc', 0.0):7.2f}m | {pm.get('verify_regalloc', 0.0):7.2f}m | "
            f"{r['median_emit_ms']:6.2f}m | {r['emit_budget_ms']:7.1f}m | {r['median_total_ms']:6.2f}m | "
            f"{r['p95_total_ms']:6.2f}m | {r['budget_ms']:6.1f}m | {status}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if (not args.check or report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
