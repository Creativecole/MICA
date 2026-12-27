"""MI300X (`gfx942`) GEMM Roofline & LLM Batch Sweep benchmark driver.

Run offline (`--dry-run`) on any CPU host to compile all kernels, emit native ELF64 `.co`
binaries, model LDS bank conflicts, run the standalone auditor, and inspect occupancy +
LLM batch dispatch decisions. GPU benchmarking is not implemented.
"""

from __future__ import annotations

import argparse

from mica import analyze_binary, audit_code_object, compile, format_audit_markdown, optimize_binary
from mica.autotune import build_gemm_dispatch_table
from inference_bench.torch_op import LinearDispatcher
from kernels.decode_gemv import build_decode_gemv
from kernels.gemm_v1_naive import build_gemm_v1_naive
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, verify_gemm_lds_swizzle
from kernels.gemm_v5_tiled import GEMM_V5_PRESETS, build_gemm_v5_tiled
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
        build_decode_gemv(target=args.target, dtype="bf16"),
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

    print(f"\n=== GEMM v5 Presets Static Comparison ({args.target}, hardware=NOT_RUN) ===")
    print("| Preset | Tile | Waves | LDS (B) | Ins (0->1) | Stall (0->1) | Waves/SIMD | LDS Max-Way |")
    print("|---|---|---|---|---|---|---|---|")
    for pname, cfg in GEMM_V5_PRESETS.items():
        if cfg.target != args.target:
            continue
        co = compile(build_gemm_v5_tiled(cfg), verify_waits=True).emit_co()
        m0 = analyze_binary(co)["metrics"]
        opt = optimize_binary(co)
        m1 = analyze_binary(opt.rebuilt)["metrics"]
        lc = m0["lds_conflicts"]
        print(
            f"| `{pname}` | {cfg.tile_m}x{cfg.tile_n}x{cfg.tile_k} | {cfg.waves_m}x{cfg.waves_n} | "
            f"{cfg.lds_bytes} | {m0['instructions']}->{m1['instructions']} | "
            f"{m0['estimated_stall_cycles']}->{m1['estimated_stall_cycles']} | "
            f"{m0['pressure']['estimated_waves_per_simd']} | {lc['max_way_conflict']}-way |"
        )

    llm_shapes = [(64, 4096, 256)]
    llm_shapes.extend((m, 4096, 4096) for m in (32, 64, 128, 256, 1024, 4096))
    dtab = build_gemm_dispatch_table(llm_shapes, target=args.target, optimize=True)
    print(f"\n=== GEMM v5 Static Dispatch Table ({args.target}, hardware={dtab['hardware']}) ===")
    print("| Shape | Selected Preset | Split-K | Grid | K tiles/split | Est. main cycles | Est. reduce cycles | Workspace (B) |")
    print("|---|---|---|---|---|---|---|---|")
    for skey, info in dtab["shapes"].items():
        print(
            f"| {skey} | `{info['preset']}` | {info['split_k']} | {tuple(info['grid'])} | "
            f"{info['k_tiles_per_split']} | {info['estimated_main_cycles']:.0f} | "
            f"{info['estimated_reduce_cycles']} | {info['workspace_bytes']} |"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
