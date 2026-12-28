"""Independent binary rewrite verification, optimization, and benchmarking CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from mica import _native
from mica.emu import _prepare_launch
from mica.roundtrip import (
    DEFAULT_PERF_LOOP_ITERS,
    BinaryProfile,
    _optimize_verified,
    _require_complete,
)


def _add_evidence(report: dict, orig_bytes: bytes, cand_bytes: bytes) -> None:
    report["original_sha256"] = hashlib.sha256(orig_bytes).hexdigest()
    report["candidate_sha256"] = hashlib.sha256(cand_bytes).hexdigest()
    report["checks"] = {
        "static_equivalence": "PASS",
        "cpu_differential": "NOT_RUN",
        "reference": "NOT_RUN",
        "hardware": "NOT_RUN",
    }


def verify_equivalence(
    original: bytes,
    candidate: bytes,
    *,
    emulate: dict[str, Any] | None = None,
    case: str | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Independently verify ELF layout, CFG, dependency DAG, waits, and hazards.

    When `emulate={"symbol": ..., "grid": ..., "args": ...}` is provided, both
    images run with check_async on the same private buffer snapshot. A named
    case also checks the reference output, guard and read-only inputs. The
    checks map records which evidence was collected. Hardware is never run here.
    """
    orig_bytes = bytes(original)
    cand_bytes = bytes(candidate)
    report = json.loads(_native.verify_binary_equivalence(orig_bytes, cand_bytes))
    _add_evidence(report, orig_bytes, cand_bytes)
    checks = report["checks"]
    if case is not None:
        if report["kernels_checked"] != 1:
            raise ValueError("named replay requires a single kernel image")
        if emulate is not None:
            raise ValueError("supply either case or emulate")
        _ensure_repo_root()
        try:
            from tools import run_emu_diff as diff_mod
        except ModuleNotFoundError as exc:
            raise RuntimeError("--case requires a MICA checkout with tools/run_emu_diff.py") from exc
        spec = diff_mod.make_case(case, report["target"], seed)
        emulate = {
            "symbol": spec.kernel.name,
            "grid": spec.grid,
            "args": (*spec.inputs, spec.output(), *spec.scalars),
        }
    if emulate is not None:
        launch, _ = _prepare_launch(emulate["grid"], emulate["args"])
        if not launch.buffers:
            raise ValueError("CPU differential check requires at least one buffer")
        options = {
            "symbol": emulate["symbol"],
            "check_async": True,
            "async_schedules": emulate.get("async_schedules", 0),
            "async_seed": emulate.get("async_seed", 0),
        }
        left, original_buffers = launch.run(orig_bytes, **options)
        right, candidate_buffers = launch.run(cand_bytes, **options)
        for i, (a, b) in enumerate(zip(original_buffers, candidate_buffers, strict=True)):
            if a != b:
                raise ValueError(f"CPU differential check failed: bytes differ in buffer {i}")
        checks["cpu_differential"] = "PASS"
        before, after = _dynamic_metrics(left), _dynamic_metrics(right)
        differential = report["cpu_differential"] = {
            "passed": True,
            "exact_bits": True,
            "buffers_compared": len(original_buffers),
            "before_instrs_issued": before["issued_instrs"],
            "after_instrs_issued": after["issued_instrs"],
            "before_waits_issued": before["issued_waits"],
            "after_waits_issued": after["issued_waits"],
            "before": before,
            "after": after,
        }
        if case is not None:
            import numpy as np

            # Equality covers every byte, so one reference comparison checks both runs.
            if tuple(original_buffers[:-1]) != launch.buffers[:-1]:
                raise ValueError(f"{case} modified input buffers")
            check = diff_mod.compare(np.frombuffer(original_buffers[-1], np.float32), spec.expected)
            if not check["passed"]:
                raise ValueError(f"{case} failed CPU reference or guard check: {check}")
            checks["reference"] = "PASS"
            differential.update(case=case, seed=seed, reference_passed=True, inputs_unchanged=True)
    return report


def _ensure_repo_root() -> None:
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)


def _dynamic_metrics(rep: dict[str, Any]) -> dict[str, Any]:
    instrs = rep.get("instructions", {})
    lds = rep.get("lds", {})
    return {
        "issued_instrs": sum(instrs.values()),
        "issued_waits": instrs.get("s_waitcnt", 0),
        "issued_nops": instrs.get("s_nop", 0),
        "lds_conflicted_phases": lds.get("conflicted_phases", 0),
    }


def _gpu_device(target: str) -> dict[str, Any]:
    _ensure_repo_root()
    try:
        from tools import mi300x_validation as val
    except ModuleNotFoundError:
        val = None
    if val is not None and target == val.TARGET:
        return val.device()

    import torch

    version = getattr(torch, "version", None)
    if not getattr(version, "hip", None) or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch and an AMD CDNA GPU are required for --gpu")
    props = torch.cuda.get_device_properties(0)
    gpu_arch = props.gcnArchName.split(":")[0]
    if gpu_arch != target:
        raise RuntimeError(f"GPU arch {gpu_arch} does not match binary target {target}")
    torch.cuda.set_device(0)
    return dict(name=props.name, arch=props.gcnArchName, torch=torch.__version__, hip=version.hip)


def benchmark_binary(
    original: bytes,
    candidate: bytes,
    *,
    case: str | None = None,
    aiter_case: str | None = None,
    aiter_cache: Path | None = None,
    seed: int = 7,
    gpu: bool = False,
    include_timeline: bool = False,
    timeline_loop_iters: int = DEFAULT_PERF_LOOP_ITERS,
    timeline_max_events: int = 4000,
    target: str | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    """Compare static metrics, optional CPU replay counts, and optional GPU timing."""
    orig_bytes = bytes(original)
    cand_bytes = bytes(candidate)
    if case is not None and aiter_case is not None:
        raise ValueError("supply either case or aiter_case")
    equiv = verify_equivalence(orig_bytes, cand_bytes, case=case, seed=seed)
    if aiter_case and equiv["kernels_checked"] != 1:
        raise ValueError("AITER replay requires a single kernel image")
    profiles = {
        side: BinaryProfile(image, target=target, symbol=symbol)
        for side, image in (("before", orig_bytes), ("after", cand_bytes))
    }
    before = profiles["before"].analyze()
    after = profiles["after"].analyze()
    bm, am = before["metrics"], after["metrics"]
    bp, ap = bm["pressure"], am["pressure"]

    stall_before = bm["estimated_stall_cycles"]
    stall_after = am["estimated_stall_cycles"]
    stall_reduction_pct = (
        round(100.0 * (stall_before - stall_after) / stall_before, 2)
        if stall_before > 0
        else 0.0
    )

    deltas = {
        "instructions": am["instructions"] - bm["instructions"],
        "waits": am["waits"] - bm["waits"],
        "nops": am["nops"] - bm["nops"],
        "nop_wait_states": am["nop_wait_states"] - bm["nop_wait_states"],
        "load_to_wait_alu_slots": am["load_to_wait_alu_slots"] - bm["load_to_wait_alu_slots"],
        "estimated_stall_cycles": stall_after - stall_before,
        "stall_reduction_pct": stall_reduction_pct,
        "peak_live_vgprs": ap["peak_live_vgprs"] - bp["peak_live_vgprs"],
        "peak_live_agprs": ap["peak_live_agprs"] - bp["peak_live_agprs"],
        "peak_live_sgprs": ap["peak_live_sgprs"] - bp["peak_live_sgprs"],
        "estimated_waves_per_simd": ap["estimated_waves_per_simd"] - bp["estimated_waves_per_simd"],
    }

    timeline = None
    if include_timeline:
        timeline = {
            side: profile.timeline(loop_iters=timeline_loop_iters, max_events=timeline_max_events)
            for side, profile in profiles.items()
        }
        perf_before = timeline["before"]["summary"]
        perf_after = timeline["after"]["summary"]
    else:
        perf_before = profiles["before"].simulate(loop_iters=timeline_loop_iters)
        perf_after = profiles["after"].simulate(loop_iters=timeline_loop_iters)
    _require_complete(perf_before)
    _require_complete(perf_after)
    bc, ac = perf_before["total_cycles"], perf_after["total_cycles"]
    perf_sim = {
        "calibrated_on_silicon": False,
        "before_cycles": bc,
        "after_cycles": ac,
        "delta_cycles": ac - bc,
        "delta_pct": round(100.0 * (bc - ac) / bc, 2) if bc > 0 else 0.0,
        "before": perf_before,
        "after": perf_after,
    }

    result: dict[str, Any] = {
        "verified": True,
        "target": before["target"],
        "symbol": before["symbol"],
        "equivalence": equiv,
        "before": before,
        "after": after,
        "deltas": deltas,
        "perf_sim": perf_sim,
        "checks": dict(equiv["checks"]),
        "cpu_replay": equiv.get("cpu_differential"),
        "hardware": {"status": "NOT_RUN"},
    }
    if timeline is not None:
        result["perf_timeline"] = timeline

    if aiter_case is not None:
        if aiter_cache is None:
            raise ValueError("--aiter-cache is required with --aiter-case")
        _ensure_repo_root()
        try:
            from tools import run_aiter_kernels as aiter
        except ModuleNotFoundError as exc:
            raise RuntimeError("--aiter-case requires a MICA repository checkout containing `tools/`") from exc
        rows = aiter.replay_rewrites(
            lambda _: cand_bytes, cache_dir=aiter_cache, case=aiter_case,
            image_sha256=equiv["original_sha256"], seed=seed, check_async=True,
        )
        if not all(row["passed"] and row["report"]["exact_bits"] for row in rows):
            raise ValueError(f"AITER CPU replay mismatch for `{aiter_case}`")

        def totals(side: str) -> dict[str, int]:
            metrics = [_dynamic_metrics(row["report"][side]) for row in rows]
            return {key: sum(m[key] for m in metrics) for key in metrics[0]}

        result["checks"].update(cpu_differential="PASS", reference="PASS")
        result["cpu_replay"] = {
            "aiter_case": aiter_case,
            "runs": len(rows),
            "file": rows[0]["file"],
            "reference_passed": True,
            "exact_bits": True,
            "before": totals("before"),
            "after": totals("after"),
        }

    if gpu:
        import numpy as np
        import torch

        env = _gpu_device(before["target"])
        if case is not None:
            _ensure_repo_root()
            from dataclasses import asdict
            from mica.roofline import alternating_median_ms
            from mica.runtime import HipModule, pack_kernargs
            try:
                from tools import run_emu_diff as diff_mod
            except ModuleNotFoundError as exc:
                raise RuntimeError("--case requires a MICA repository checkout containing `tools/`") from exc

            spec = diff_mod.make_case(case, before["target"], seed)
            in_tensors = [torch.from_numpy(a.copy().view(np.uint8)).cuda() for a in spec.inputs]
            out_host_ref = spec.output()
            out_b_gpu = torch.from_numpy(out_host_ref.copy().view(np.uint8)).cuda()
            out_a_gpu = torch.from_numpy(out_host_ref.copy().view(np.uint8)).cuda()
            stream = torch.cuda.current_stream()
            arg_specs = [asdict(a) for a in spec.kernel.args.specs]

            def _pack(out_t):
                return pack_kernargs(
                    arg_specs,
                    {
                        a["name"]: v
                        for a, v in zip(arg_specs, (*in_tensors, out_t, *spec.scalars), strict=True)
                    },
                )

            ka_before = _pack(out_b_gpu)
            ka_after = _pack(out_a_gpu)
            with (
                HipModule(orig_bytes, spec.kernel.name, spec.kernel.wgsize) as m_before,
                HipModule(cand_bytes, spec.kernel.name, spec.kernel.wgsize) as m_after,
            ):
                # Validate both GPU outputs against the NumPy reference and each other before timing.
                m_before.launch(spec.grid, ka_before, stream=stream.cuda_stream)
                m_after.launch(spec.grid, ka_after, stream=stream.cuda_stream)
                stream.synchronize()
                out_b_cpu = out_b_gpu.cpu().numpy().view(out_host_ref.dtype).reshape(out_host_ref.shape)
                out_a_cpu = out_a_gpu.cpu().numpy().view(out_host_ref.dtype).reshape(out_host_ref.shape)
                cmp_b = diff_mod.compare(out_b_cpu, spec.expected)
                cmp_a = diff_mod.compare(out_a_cpu, spec.expected)
                exact_bits = bool(np.array_equal(out_b_cpu.view(np.uint8), out_a_cpu.view(np.uint8)))
                if not cmp_b["passed"] or not cmp_a["passed"] or not exact_bits:
                    raise ValueError(
                        f"GPU correctness check failed for `{case}`: before={cmp_b}, after={cmp_a}, exact={exact_bits}"
                    )

                def _time_module(mod: HipModule, kernargs: bytes) -> float:
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(20):
                        mod.launch(spec.grid, kernargs, stream=stream.cuda_stream)
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) / 20.0

                for mod, ka in ((m_before, ka_before), (m_after, ka_after)):
                    for _ in range(25):
                        mod.launch(spec.grid, ka, stream=stream.cuda_stream)
                stream.synchronize()
                times = alternating_median_ms(
                    {
                        "before": lambda: _time_module(m_before, ka_before),
                        "after": lambda: _time_module(m_after, ka_after),
                    }
                )
            b_ms = times["before"]
            a_ms = times["after"]
            result["checks"]["hardware"] = "PASS"
            result["hardware"] = {
                "status": "PASS",
                "exact_bits": exact_bits,
                "device": env,
                "before_ms": b_ms,
                "after_ms": a_ms,
                "speedup_x": round(b_ms / a_ms, 4) if a_ms > 0 else None,
            }
        elif aiter_case is not None:
            result["hardware"] = {
                "status": "DEVICE_READY",
                "device": env,
                "timing": "USE_TOOLS_MI300X_FOR_AITER",
            }
        else:
            raise ValueError("--gpu requires --case or --aiter-case to supply launch arguments")

    return result


def _format_checks(report: dict[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in report["checks"].items())


def _cmd_optimize(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mica optimize",
        description="Schedule, trim/shrink NOPs, and optimize waits in isolated ELF or bundle kernels.",
    )
    parser.add_argument("original", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--waits-only", action="store_true", help="Skip scheduling and NOP shrinking")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        image = args.original.read_bytes()
        opt, equiv = _optimize_verified(image, waits_only=args.waits_only)
        _add_evidence(equiv, image, opt.rebuilt)
        with args.output.open("xb") as stream:
            stream.write(opt.rebuilt)
        report = {
            "verified": True,
            "target": equiv["target"],
            "checks": equiv["checks"],
            "equivalence": equiv,
            **{k: v for k, v in opt.__dict__.items() if k != "rebuilt"},
        }
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"verified": False, "error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report))
    else:
        print(
            f"PASS {report['target']} optimize: instrs {report['before_instrs']} -> {report['after_instrs']}, "
            f"waits {report['before_waits']} -> {report['after_waits']}, "
            f"sunk={report['instructions_sunk']}, hoisted={report.get('load_slots_hoisted', 0)}, "
            f"nops_removed={report.get('nops_removed', 0)}, nops_shrunk={report.get('nops_shrunk', 0)}"
        )
        print(_format_checks(report))
    return 0


def _cmd_verify_equiv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mica verify --equivalence",
        description="Independently verify binary rewrite equivalence over CFG, deps, and hazards.",
    )
    parser.add_argument("--equivalence", action="store_true", required=True)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--case", default=None, help="Also run CPU replay, reference and guard checks")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        orig_bytes = args.original.read_bytes()
        cand_bytes = args.candidate.read_bytes()
        report = verify_equivalence(orig_bytes, cand_bytes, case=args.case, seed=args.seed)
    except (OSError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"verified": False, "error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report))
    else:
        print(
            f"PASS equivalence ({report['scope']}): "
            f"{report['blocks_checked']} blocks, {report['ops_checked']} ops, "
            f"{report['dep_edges_checked']} dep edges, reordered={report['reordered_ops']}, "
            f"waits {report['waits_before']} -> {report['waits_after']}, "
            f"nops {report['nops_before']} -> {report['nops_after']}"
        )
        print(_format_checks(report))
    return 0


def _cmd_benchmark(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mica benchmark",
        description="Compare static performance proxies, pressure, and optional replay metrics.",
    )
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--case", default=None, help="Run MICA CPU replay case (e.g. gemm_v2)")
    parser.add_argument("--aiter-case", default=None, help="Run pinned AITER CPU replay case")
    parser.add_argument("--aiter-cache", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--target", choices=("gfx942", "gfx950"), help="Select an offload target")
    parser.add_argument("--symbol", help="Select one kernel for static metrics and simulation")
    parser.add_argument("--loop-iters", type=int, default=DEFAULT_PERF_LOOP_ITERS,
                        help="Positive iteration bound per simulated loop backedge")
    parser.add_argument("--timeline-json", type=Path, default=None, help="Write issue/stall timeline JSON")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = benchmark_binary(
            args.original.read_bytes(),
            args.candidate.read_bytes(),
            case=args.case,
            aiter_case=args.aiter_case,
            aiter_cache=args.aiter_cache,
            seed=args.seed,
            gpu=args.gpu,
            include_timeline=args.timeline_json is not None,
            timeline_loop_iters=args.loop_iters,
            target=args.target,
            symbol=args.symbol,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"verified": False, "error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.timeline_json is not None:
        args.timeline_json.parent.mkdir(parents=True, exist_ok=True)
        args.timeline_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(report))
    else:
        bm, am, d = report["before"]["metrics"], report["after"]["metrics"], report["deltas"]
        print(
            f"PASS {report['target']} benchmark: "
            f"instrs {bm['instructions']} -> {am['instructions']} ({d['instructions']:+d}), "
            f"waits {bm['waits']} -> {am['waits']} ({d['waits']:+d}), "
            f"nops {bm['nops']} -> {am['nops']} ({d['nops']:+d}), "
            f"stall_proxy {bm['estimated_stall_cycles']} -> {am['estimated_stall_cycles']} "
            f"({d['stall_reduction_pct']:.2f}% reduction), "
            f"load_alu_slots {bm['load_to_wait_alu_slots']} -> {am['load_to_wait_alu_slots']} "
            f"({d['load_to_wait_alu_slots']:+d}), "
            f"vgpr_peak={am['pressure']['peak_live_vgprs']}, "
            f"occ={am['pressure']['estimated_waves_per_simd']}w/SIMD ({am['pressure']['occupancy_limiter']})"
        )
        print(_format_checks(report))
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0]
    if cmd == "optimize":
        return _cmd_optimize(argv[1:])
    if cmd == "benchmark":
        return _cmd_benchmark(argv[1:])
    return _cmd_verify_equiv(argv[1:])
