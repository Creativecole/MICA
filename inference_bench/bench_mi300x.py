"""MI300X (`gfx942`) GEMM Roofline & LLM Batch Sweep benchmark driver.

Run offline (`--dry-run`) on any CPU host to compile all kernels, emit native ELF64 `.co`
binaries, model LDS bank conflicts, run the standalone auditor, and inspect occupancy +
LLM batch dispatch decisions. GPU benchmarking is not implemented.
"""

from __future__ import annotations

import argparse

from mica import audit_code_object, compile, format_audit_markdown
from inference_bench.torch_op import LinearDispatcher
from kernels.decode_gemv import build_decode_gemv
from kernels.gemm_v1_naive import build_gemm_v1_naive
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, verify_gemm_lds_swizzle
from kernels.vadd import build_vadd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="mica MI300X compile, audit, and Roofline benchmark")
    parser.add_argument("--target", default="gfx942", choices=("gfx942", "gfx950"))
    parser.add_argument("--dry-run", action="store_true", help="Compile, emit .co, and audit offline without GPU")
    args = parser.parse_args(argv)

    if not args.dry_run:
        parser.error("GPU benchmarking is not implemented. Use --dry-run for static estimates.")
    print(f"=== MICA Kernel Suite ({args.target}) ===")
    banks = 64 if args.target == "gfx950" else 32
    plain = verify_gemm_lds_swizzle(banks=banks, swizzle=False)
    tiled = verify_gemm_lds_swizzle(banks=banks)
    print(f"Modeled v3 ds_read_b64 ({banks} banks, {tiled.phase_lanes} contiguous lanes/phase) "
          f"plain {plain.max_way_conflict}-way, XOR {tiled.max_way_conflict}-way")

    builders = [
        build_vadd(target=args.target),
        build_gemm_v1_naive(target=args.target),
        build_gemm_v2_lds_mfma(target=args.target),
        build_gemm_v3_swizzle_db(target=args.target),
        build_decode_gemv(target=args.target),
    ]

    audit_reports = []
    for kdef in builders:
        compiled = compile(kdef)
        print(f"  {compiled.summary}")
        co_bytes = compiled.emit_co()
        audit_reports.extend(audit_code_object(co_bytes, target_hint=args.target))

    print("\n=== Standalone ELF64 .co Binary Audit ===")
    print(format_audit_markdown(audit_reports))

    print("\n=== LLM Inference Batch Dispatch Sweep (N=4096, K=4096) ===")
    disp = LinearDispatcher(target=args.target)
    print("| M (Batch) | AI (FLOP/B) | Regime | Selected Kernel | Grid | Padded M,N,K | Occ% |")
    print("|---|---|---|---|---|---|---|")
    for row in disp.summarize_sweep():
        print(
            f"| {row['M']} | {row['AI_flop_per_byte']} | {row['regime']} | "
            f"`{row['kernel']}` | {row['grid']} | {row['padded_shape'] or '-'} | {row['occupancy_pct']}% |"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
