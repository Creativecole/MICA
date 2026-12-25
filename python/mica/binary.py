"""Independent binary rewrite verification, optimization, and benchmarking CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from mica import _native
from mica.emu import emulate_co
from mica.roundtrip import analyze_binary, optimize_binary, optimize_waits, simulate_perf


def verify_equivalence(
    original: bytes,
    candidate: bytes,
    *,
    emulate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Independently verify ELF layout, CFG, dependency DAG, waits, and hazards.

    When `emulate={"symbol": ..., "grid": ..., "args": ...}` is provided, both
    images are executed with `check_async=True` and compared bit-for-bit.
    """
    orig_bytes = bytes(original)
    cand_bytes = bytes(candidate)
    report = json.loads(_native.verify_binary_equivalence(orig_bytes, cand_bytes))
    report["original_sha256"] = hashlib.sha256(orig_bytes).hexdigest()
    report["candidate_sha256"] = hashlib.sha256(cand_bytes).hexdigest()
    if emulate is not None:
        import numpy as np

        def _run_copy(image: bytes) -> tuple[list[bytes], dict[str, Any]]:
            args = tuple(
                a.copy() if isinstance(a, np.ndarray) else a for a in emulate["args"]
            )
            rep = emulate_co(
                image,
                symbol=emulate["symbol"],
                grid=emulate["grid"],
                args=args,
                check_async=True,
            )
            snaps = [a.tobytes() for a in args if isinstance(a, np.ndarray)]
            return snaps, rep

        before_snaps, before_rep = _run_copy(orig_bytes)
        after_snaps, after_rep = _run_copy(cand_bytes)
        if before_snaps != after_snaps:
            raise ValueError("CPU differential check failed: output buffer bytes differ")
        report["cpu_differential"] = {
            "passed": True,
            "exact_bits": True,
            "before_instrs_issued": sum(before_rep["instructions"].values()),
            "after_instrs_issued": sum(after_rep["instructions"].values()),
            "before_waits_issued": before_rep["instructions"].get("s_waitcnt", 0),
            "after_waits_issued": after_rep["instructions"].get("s_waitcnt", 0),
        }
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
) -> dict[str, Any]:
    """Compare static metrics, optional CPU replay counts, and optional GPU timing."""
    orig_bytes = bytes(original)
    cand_bytes = bytes(candidate)
    equiv = verify_equivalence(orig_bytes, cand_bytes)
    before = analyze_binary(orig_bytes)
    after = analyze_binary(cand_bytes)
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

    perf_before = simulate_perf(orig_bytes)
    perf_after = simulate_perf(cand_bytes)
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
        "equivalence": equiv,
        "before": before,
        "after": after,
        "deltas": deltas,
        "perf_sim": perf_sim,
        "cpu_replay": None,
        "hardware": {"status": "NOT_RUN"},
    }

    if case is not None:
        _ensure_repo_root()
        try:
            from tools import run_emu_diff as diff_mod
        except ModuleNotFoundError as exc:
            raise RuntimeError("--case requires a MICA repository checkout containing `tools/`") from exc
        import numpy as np

        spec = diff_mod.make_case(case, before["target"], seed)
        out_b = spec.output()
        out_a = spec.output()
        in_b = tuple(a.copy() for a in spec.inputs)
        in_a = tuple(a.copy() for a in spec.inputs)
        rep_b = emulate_co(
            orig_bytes,
            symbol=spec.kernel.name,
            grid=spec.grid,
            args=(*in_b, out_b, *spec.scalars),
            check_async=True,
        )
        rep_a = emulate_co(
            cand_bytes,
            symbol=spec.kernel.name,
            grid=spec.grid,
            args=(*in_a, out_a, *spec.scalars),
            check_async=True,
        )
        for label, inputs, output in (("before", in_b, out_b), ("after", in_a, out_a)):
            if any(x.tobytes() != y.tobytes() for x, y in zip(inputs, spec.inputs, strict=True)):
                raise ValueError(f"{case} {label} modified input buffers")
            check = diff_mod.compare(output, spec.expected)
            if not check["passed"]:
                raise ValueError(f"{case} {label} failed CPU reference or guard check: {check}")
        exact = bool(np.array_equal(out_b.view(np.uint8), out_a.view(np.uint8)))
        if not exact:
            raise ValueError(f"CPU replay mismatch for case `{case}`")
        result["cpu_replay"] = {
            "case": case,
            "reference_passed": True,
            "inputs_unchanged": True,
            "exact_bits": exact,
            "before": _dynamic_metrics(rep_b),
            "after": _dynamic_metrics(rep_a),
        }
    elif aiter_case is not None:
        if aiter_cache is None:
            raise ValueError("--aiter-cache is required with --aiter-case")
        _ensure_repo_root()
        try:
            from tools import run_aiter_kernels as aiter
        except ModuleNotFoundError as exc:
            raise RuntimeError("--aiter-case requires a MICA repository checkout containing `tools/`") from exc
        import numpy as np

        dyn: dict[str, Any] = {"before": None, "after": None}
        snaps: dict[str, list[str]] = {}

        def _exec_for(label: str, image_override: bytes):
            def _exec(image: bytes, *, symbol: str, grid, args, trace):
                rep = emulate_co(
                    image_override,
                    symbol=symbol,
                    grid=grid,
                    args=args,
                    trace=trace,
                    check_async=True,
                )
                snaps[label] = [
                    hashlib.sha256(a.tobytes()).hexdigest()
                    for a in args
                    if isinstance(a, np.ndarray)
                ]
                dyn[label] = _dynamic_metrics(rep)
                return rep

            return _exec

        res_b = aiter.run_suite(
            aiter_case, cache_dir=aiter_cache, seed=seed, execute=_exec_for("before", orig_bytes)
        )
        res_a = aiter.run_suite(
            aiter_case, cache_dir=aiter_cache, seed=seed, execute=_exec_for("after", cand_bytes)
        )
        if not res_b["passed"] or not res_a["passed"] or snaps["before"] != snaps["after"]:
            raise ValueError(f"AITER CPU replay mismatch for `{aiter_case}`")
        result["cpu_replay"] = {
            "aiter_case": aiter_case,
            "exact_bits": True,
            "before": dyn["before"],
            "after": dyn["after"],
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
        opt = optimize_waits(image) if args.waits_only else optimize_binary(image)
        equiv = verify_equivalence(image, opt.rebuilt)
        with args.output.open("xb") as stream:
            stream.write(opt.rebuilt)
        report = {
            "verified": True,
            "target": equiv["target"],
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
    return 0


def _cmd_verify_equiv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mica verify --equivalence",
        description="Independently verify binary rewrite equivalence over CFG, deps, and hazards.",
    )
    parser.add_argument("--equivalence", action="store_true", required=True)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--case", default=None, help="Also run check_async=True CPU diff on MICA case")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        orig_bytes = args.original.read_bytes()
        cand_bytes = args.candidate.read_bytes()
        emu = None
        if args.case is not None:
            _ensure_repo_root()
            from tools import run_emu_diff as diff_mod

            target = analyze_binary(orig_bytes)["target"]
            spec = diff_mod.make_case(args.case, target, args.seed)
            emu = {
                "symbol": spec.kernel.name,
                "grid": spec.grid,
                "args": (*spec.inputs, spec.output(), *spec.scalars),
            }
        report = verify_equivalence(orig_bytes, cand_bytes, emulate=emu)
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
            f"PASS equivalence ({report['scope']}): "
            f"{report['blocks_checked']} blocks, {report['ops_checked']} ops, "
            f"{report['dep_edges_checked']} dep edges, reordered={report['reordered_ops']}, "
            f"waits {report['waits_before']} -> {report['waits_after']}, "
            f"nops {report['nops_before']} -> {report['nops_after']}"
        )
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
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"verified": False, "error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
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
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0]
    if cmd == "optimize":
        return _cmd_optimize(argv[1:])
    if cmd == "benchmark":
        return _cmd_benchmark(argv[1:])
    return _cmd_verify_equiv(argv[1:])
