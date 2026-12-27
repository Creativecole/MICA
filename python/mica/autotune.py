"""Static/CPU/GPU configuration autotuner and Pareto frontier selector for MICA kernels."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


def _ensure_repo_root_on_path() -> None:
    root = Path(__file__).resolve().parents[2]
    if (root / "kernels").is_dir():
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

from mica.binary import verify_equivalence
from mica.compiler import CompileError, CompiledKernel, compile
from mica.roundtrip import analyze_binary, optimize_binary, simulate_perf


@dataclass(frozen=True)
class TuneCandidate:
    """Measured or modeled result for one kernel configuration."""

    config: dict[str, Any]
    target: str
    status: str  # "ok" | "rejected" | "failed"
    error: str | None = None
    instructions: int = 0
    vgprs: int = 0
    agprs: int = 0
    sgprs: int = 0
    lds_bytes: int = 0
    waves_per_simd: int = 0
    occupancy_limiter: str = ""
    estimated_stall_cycles: int = 0
    sim_total_cycles: int = 0
    sim_stall_cycles: int = 0
    sim_ipc: float = 0.0
    load_to_wait_alu_slots: int = 0
    lds_max_way_conflict: int = 0
    lds_conflicted_ops: int = 0
    optimized: bool = False
    equivalence_verified: bool | None = None
    cpu_verified: bool | None = None
    gpu_ms: float | None = None


@dataclass(frozen=True)
class TuneReport:
    """Aggregate report from [`autotune_kernel`]."""

    target: str
    hardware: str  # "NOT_RUN" | "RAN"
    candidates: tuple[TuneCandidate, ...]
    pareto_indices: tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "hardware": self.hardware,
            "pareto_indices": list(self.pareto_indices),
            "candidates": [asdict(c) for c in self.candidates],
        }


def _dominates(a: TuneCandidate, b: TuneCandidate) -> bool:
    """True if `a` is at least as good as `b` on every metric and strictly better on one."""
    if a.gpu_ms is not None and b.gpu_ms is not None:
        return a.gpu_ms < b.gpu_ms
    use_sim = a.sim_total_cycles > 0 and b.sim_total_cycles > 0
    # Prefer conflict-free LDS (<= 1-way) when occupancy and cycle/stall models are also no worse.
    if (
        a.waves_per_simd >= b.waves_per_simd
        and a.estimated_stall_cycles <= b.estimated_stall_cycles
        and (not use_sim or a.sim_total_cycles <= b.sim_total_cycles)
        and a.lds_max_way_conflict <= 1
        and b.lds_max_way_conflict > 1
    ):
        return True
    a_cost = -a.sim_total_cycles if use_sim else -a.estimated_stall_cycles
    b_cost = -b.sim_total_cycles if use_sim else -b.estimated_stall_cycles
    a_key = (
        -a.lds_max_way_conflict,
        a.waves_per_simd,
        a_cost,
        a.load_to_wait_alu_slots,
        -a.estimated_stall_cycles,
        -a.instructions,
    )
    b_key = (
        -b.lds_max_way_conflict,
        b.waves_per_simd,
        b_cost,
        b.load_to_wait_alu_slots,
        -b.estimated_stall_cycles,
        -b.instructions,
    )
    return all(x >= y for x, y in zip(a_key, b_key)) and any(x > y for x, y in zip(a_key, b_key))


def _pareto_front(candidates: list[TuneCandidate]) -> tuple[int, ...]:
    ok_indices = [i for i, c in enumerate(candidates) if c.status == "ok"]
    return tuple(
        i for i in ok_indices if not any(_dominates(candidates[j], candidates[i]) for j in ok_indices if j != i)
    )


def autotune_kernel(
    build_fn: Callable[[dict[str, Any], str], Any],
    configs: list[dict[str, Any]],
    *,
    target: str = "gfx942",
    optimize: bool = False,
    validate_fn: Callable[[CompiledKernel, bytes, dict[str, Any]], bool] | None = None,
    gpu: bool = False,
    gpu_bench_fn: Callable[[CompiledKernel, bytes, dict[str, Any]], float] | None = None,
) -> TuneReport:
    """Evaluate kernel configurations across static occupancy, rewrite, CPU, and optional GPU timing."""
    if gpu and gpu_bench_fn is None:
        raise ValueError("gpu=True requires a gpu_bench_fn callback")
    results: list[TuneCandidate] = []
    for cfg in configs:
        schedule = bool(cfg.get("schedule", False))
        try:
            kdef = build_fn(cfg, target)
            compiled = compile(kdef, schedule=schedule)
            image = compiled.emit_co()
        except (CompileError, ValueError, TypeError) as exc:
            results.append(TuneCandidate(config=dict(cfg), target=target, status="rejected", error=str(exc)))
            continue

        eq_ok: bool | None = None
        did_opt = False
        if optimize or cfg.get("optimize_binary", False):
            try:
                opt = optimize_binary(image)
                eq = verify_equivalence(image, opt.rebuilt)
                eq_ok = bool(eq["verified"])
                if not eq_ok:
                    results.append(
                        TuneCandidate(
                            config=dict(cfg),
                            target=target,
                            status="failed",
                            error="binary equivalence verification failed",
                            optimized=True,
                            equivalence_verified=False,
                        )
                    )
                    continue
                image = opt.rebuilt
                did_opt = True
            except (ValueError, RuntimeError) as exc:
                results.append(
                    TuneCandidate(
                        config=dict(cfg),
                        target=target,
                        status="failed",
                        error=f"optimize_binary: {exc}",
                        optimized=True,
                    )
                )
                continue

        analysis = analyze_binary(image)
        metrics = analysis["metrics"]
        pressure = metrics["pressure"]
        lds_cf = metrics.get("lds_conflicts") or {}
        perf = simulate_perf(image)
        cpu_ok: bool | None = None
        if validate_fn is not None:
            try:
                cpu_ok = bool(validate_fn(compiled, image, cfg))
            except Exception as exc:
                results.append(
                    TuneCandidate(
                        config=dict(cfg),
                        target=target,
                        status="failed",
                        error=f"validate_fn: {exc}",
                        optimized=did_opt,
                        equivalence_verified=eq_ok,
                        cpu_verified=False,
                    )
                )
                continue
            if not cpu_ok:
                results.append(
                    TuneCandidate(
                        config=dict(cfg),
                        target=target,
                        status="failed",
                        error="validation returned False",
                        optimized=did_opt,
                        equivalence_verified=eq_ok,
                        cpu_verified=False,
                    )
                )
                continue

        gpu_ms: float | None = None
        if gpu and gpu_bench_fn is not None:
            try:
                measured = float(gpu_bench_fn(compiled, image, cfg))
                if not math.isfinite(measured) or measured <= 0.0:
                    raise ValueError(f"invalid gpu_ms={measured!r}")
                gpu_ms = measured
            except Exception as exc:
                results.append(
                    TuneCandidate(
                        config=dict(cfg),
                        target=target,
                        status="failed",
                        error=f"gpu_bench_fn: {exc}",
                        optimized=did_opt,
                        equivalence_verified=eq_ok,
                        cpu_verified=cpu_ok,
                    )
                )
                continue

        results.append(
            TuneCandidate(
                config=dict(cfg),
                target=target,
                status="ok",
                instructions=int(metrics["instructions"]),
                vgprs=int(pressure.get("allocated_unified_vgprs") or pressure.get("max_vgpr_index") or 0),
                agprs=int(pressure.get("agpr_count") or pressure.get("max_agpr_index") or 0),
                sgprs=int(pressure.get("allocated_sgprs") or pressure.get("max_sgpr_index") or 0),
                lds_bytes=int(pressure.get("lds_bytes") or 0),
                waves_per_simd=int(pressure["estimated_waves_per_simd"]),
                occupancy_limiter=str(pressure["occupancy_limiter"]),
                estimated_stall_cycles=int(metrics["estimated_stall_cycles"]),
                sim_total_cycles=int(perf["total_cycles"]),
                sim_stall_cycles=int(perf["stall_cycles"]),
                sim_ipc=round(float(perf["ipc_per_simd"]), 4),
                load_to_wait_alu_slots=int(metrics["load_to_wait_alu_slots"]),
                lds_max_way_conflict=int(lds_cf.get("max_way_conflict", 0)),
                lds_conflicted_ops=int(lds_cf.get("conflicted_ops", 0)),
                optimized=did_opt,
                equivalence_verified=eq_ok,
                cpu_verified=cpu_ok,
                gpu_ms=gpu_ms,
            )
        )
    did_gpu = gpu and any(c.gpu_ms is not None for c in results)
    return TuneReport(
        target=target,
        hardware="RAN" if did_gpu else "NOT_RUN",
        candidates=tuple(results),
        pareto_indices=_pareto_front(results),
    )


def gemm_config_space(target: str = "gfx942") -> list[dict[str, Any]]:
    """Return a default configuration sweep across built-in BF16 GEMM kernels."""
    del target
    return [
        {"kernel": "gemm_v2", "swizzle": False, "schedule": False, "optimize_binary": False},
        {"kernel": "gemm_v2", "swizzle": False, "schedule": True, "optimize_binary": False},
        {"kernel": "gemm_v3", "swizzle": False, "schedule": False, "optimize_binary": False},
        {"kernel": "gemm_v3", "swizzle": True, "schedule": False, "optimize_binary": False},
        {"kernel": "gemm_v3", "swizzle": True, "schedule": False, "optimize_binary": True},
    ]


def _build_builtin_gemm(cfg: dict[str, Any], target: str) -> Any:
    _ensure_repo_root_on_path()
    try:
        from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
        from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "built-in GEMM sweeps require a MICA repository checkout containing `kernels/`"
        ) from exc

    if cfg["kernel"] == "gemm_v2":
        return build_gemm_v2_lds_mfma(target=target)
    if cfg["kernel"] == "gemm_v3":
        return build_gemm_v3_swizzle_db(target=target, swizzle=bool(cfg.get("swizzle", True)))
    raise ValueError(f"unknown kernel {cfg['kernel']!r}")


def _validate_builtin_gemm(compiled: CompiledKernel, image: bytes, cfg: dict[str, Any]) -> bool:
    import numpy as np
    _ensure_repo_root_on_path()
    try:
        from kernels.gemm_v2_lds_mfma import gemm_v2_grid
        from kernels.gemm_v3_swizzle_db import gemm_v3_grid
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "built-in GEMM validation requires a MICA repository checkout containing `kernels/`"
        ) from exc
    from mica.emu import bf16_bits, emulate_co

    m, n, k = 128, 128, 128
    rng = np.random.default_rng(7)
    a, b = [rng.integers(-4, 5, (rows, k)).astype(np.float32) / 4 for rows in (m, n)]
    out = np.zeros((m, n), dtype=np.float32)
    grid = gemm_v2_grid(m, n, k) if cfg["kernel"] == "gemm_v2" else gemm_v3_grid(m, n, k)
    step = 32 if cfg["kernel"] == "gemm_v2" else 128
    emulate_co(
        image,
        symbol=compiled.name,
        grid=grid,
        args=(bf16_bits(a), bf16_bits(b), out, m, n, k // step, 2 * k),
        check_async=True,
    )
    return bool(np.array_equal(out, a @ b.T))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("gfx942", "gfx950"), default="gfx942")
    parser.add_argument("--optimize-binary", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = autotune_kernel(
        _build_builtin_gemm,
        gemm_config_space(args.target),
        target=args.target,
        optimize=args.optimize_binary,
        validate_fn=_validate_builtin_gemm if args.validate else None,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"target={report.target} hardware={report.hardware} pareto={list(report.pareto_indices)}")
        for idx, c in enumerate(report.candidates):
            star = "*" if idx in report.pareto_indices else " "
            print(
                f"{star} [{idx}] {c.status:8s} {c.config} instrs={c.instructions} "
                f"occ={c.waves_per_simd}w ({c.occupancy_limiter}) cycles={c.sim_total_cycles} "
                f"ipc={c.sim_ipc:.2f} stall={c.estimated_stall_cycles} "
                f"alu_slots={c.load_to_wait_alu_slots} eq={c.equivalence_verified} cpu={c.cpu_verified}"
            )
    return 0 if any(c.status == "ok" for c in report.candidates) else 1


def build_gemm_dispatch_table(
    shapes: list[tuple[int, int, int]],
    *,
    target: str = "gfx942",
    optimize: bool = True,
    epilogue: str = "none",
    out_dtype: str = "fp32",
) -> dict[str, Any]:
    """Generate a static shape-keyed GEMM v5 dispatch table (tagged `hardware: NOT_RUN`)."""
    from dataclasses import replace

    target = target.strip().lower()
    if target not in ("gfx942", "gfx950"):
        raise ValueError(f"unsupported target {target!r}, expected 'gfx942' or 'gfx950'")

    _ensure_repo_root_on_path()
    try:
        from kernels.gemm_v5_tiled import (
            GEMM_V5_PRESETS,
            build_gemm_v5_splitk_reduce,
            build_gemm_v5_tiled,
            gemm_v5_grid,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "build_gemm_dispatch_table requires a MICA repository checkout containing `kernels/`"
        ) from exc

    cus = 256 if target == "gfx950" else 304
    table: dict[str, Any] = {}
    cache: dict[tuple[str, int], dict[str, Any]] = {}
    reduce_name = build_gemm_v5_splitk_reduce(epilogue=epilogue, out_dtype=out_dtype, target=target).name

    for m, n, k in shapes:
        key = f"{m}x{n}x{k}"
        best_entry: dict[str, Any] | None = None
        best_score = -1.0
        for preset_name, base_cfg in GEMM_V5_PRESETS.items():
            if base_cfg.target != target:
                continue
            if m % base_cfg.tile_m or n % base_cfg.tile_n:
                continue
            base_tiles = (m // base_cfg.tile_m) * (n // base_cfg.tile_n)
            split_choices = [1]
            if base_tiles < cus // 2:
                split_choices.extend([2, 4])
            for sk in split_choices:
                if k % (base_cfg.tile_k * sk):
                    continue
                stage1_epilogue = epilogue if sk == 1 else "none"
                stage1_dtype = out_dtype if sk == 1 else "fp32"
                cfg = replace(base_cfg, split_k=sk, epilogue=stage1_epilogue, out_dtype=stage1_dtype)
                try:
                    grid = gemm_v5_grid(m, n, k, cfg)
                except ValueError:
                    continue
                ckey = (preset_name, sk)
                if ckey not in cache:
                    kdef = build_gemm_v5_tiled(cfg)
                    comp = compile(kdef, verify_waits=True)
                    img = comp.emit_co()
                    eq_ok: bool | None = None
                    if optimize:
                        opt = optimize_binary(img)
                        eq_ok = bool(verify_equivalence(img, opt.rebuilt)["verified"])
                        if not eq_ok:
                            continue
                        img = opt.rebuilt
                    metrics = analyze_binary(img)["metrics"]
                    pressure = metrics["pressure"]
                    lds_cf = metrics.get("lds_conflicts") or {}
                    perf = simulate_perf(img)
                    entry_info: dict[str, Any] = {
                        "kernel": kdef.name,
                        "preset": preset_name,
                        "split_k": sk,
                        "tile": [cfg.tile_m, cfg.tile_n, cfg.tile_k],
                        "waves": [cfg.waves_m, cfg.waves_n],
                        "pingpong": cfg.pingpong,
                        "instructions": int(metrics["instructions"]),
                        "waves_per_simd": int(pressure["estimated_waves_per_simd"]),
                        "estimated_stall_cycles": int(metrics["estimated_stall_cycles"]),
                        "sim_total_cycles": int(perf["total_cycles"]),
                        "sim_stall_cycles": int(perf["stall_cycles"]),
                        "sim_ipc": round(float(perf["ipc_per_simd"]), 4),
                        "lds_bytes": int(pressure.get("lds_bytes", 0)),
                        "lds_max_way_conflict": int(lds_cf.get("max_way_conflict", 0)),
                        "equivalence_verified": eq_ok,
                    }
                    if sk > 1:
                        entry_info["reduce_kernel"] = reduce_name
                    cache[ckey] = entry_info
                info = cache[ckey]
                # Cycle-model score: CU utilization * simulated tile throughput / conflict & split-K overhead.
                total_wgs = grid[0] * grid[1] * grid[2]
                cu_util = min(total_wgs, cus * info["waves_per_simd"]) / cus
                tile_flops = 2.0 * cfg.tile_m * cfg.tile_n * cfg.tile_k
                sim_cyc = max(1, int(info["sim_total_cycles"]))
                conflict_penalty = 1.0 / max(1, info["lds_max_way_conflict"])
                split_penalty = 1.0 if sk == 1 else (0.90 if sk == 2 else 0.80)
                score = cu_util * (tile_flops / sim_cyc) * conflict_penalty * split_penalty
                if score > best_score:
                    best_score = score
                    best_entry = {**info, "grid": list(grid), "score": round(score, 4)}
        if best_entry is not None:
            table[key] = best_entry

    return {
        "target": target,
        "epilogue": epilogue,
        "out_dtype": out_dtype,
        "hardware": "NOT_RUN",
        "shapes": table,
    }


__all__ = [
    "TuneCandidate",
    "TuneReport",
    "autotune_kernel",
    "build_gemm_dispatch_table",
    "gemm_config_space",
]


if __name__ == "__main__":
    raise SystemExit(main())
