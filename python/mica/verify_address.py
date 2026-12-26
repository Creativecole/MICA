"""Prove address obligations on compiled physical IR for a registered launch contract."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from mica.address.contracts import SUPPORTED_KERNELS, SUPPORTED_TARGETS, _build_kernel_context
from mica.address.contracts.common import _make_ptr_pair, _make_scalar_sym, _make_tid_sym
from mica.address.control_flow import ControlFlow
from mica.address.machine import CDNASymbolicMachine
from mica.address.model import (
    BufferSpec,
    KernelVerifyContext,
    MemAccessRecord,
    ProofObligation,
    SymVal,
    UnsupportedError,
)
from mica.address.negative import (
    NEGATIVE_CASE_IDS,
    run_negative_address_suite,
    run_negative_case,
    save_negative_counterexamples,
)
from mica.address.obligations import _build_memory_obligations, _verify_bv64_row_bases
from mica.address.replay import replay_address_counterexample
from mica.address.solver import (
    _check_obligations_batch,
    _check_solver,
    _import_z3,
    _merge_status,
    _model_to_int_dict,
)
from mica.verify_artifact import (
    KernelProof,
    ProofSurface,
    kernel_targets,
    build_proof_artifact,
)


VARIANT_WGSIZES = {"vadd": 192, "gemm_v1": 192, "decode_gemv": 64}

TRUSTED_ADDRESS_ASSUMPTIONS: tuple[str, ...] = (
    "Host launches each kernel with grid and arguments satisfying the kernel's grid helper contract.",
    "Device memory allocator places every buffer so base64 + declared_capacity_bytes <= 2^64.",
    "CDNA MUBUF hardware suppresses out-of-bounds lanes with eff_off >= num_records (returns 0 on load, drops store).",
    "CDNA LDS DMA (buffer_load_dword lds) writes to byte address M0 + 4 * (tid_x & 63).",
    "Z3 4.16.0.0 BitVec and integer arithmetic decision procedures are sound.",
)


__all__ = [
    "SUPPORTED_KERNELS", "SUPPORTED_TARGETS", "VARIANT_WGSIZES", "NEGATIVE_CASE_IDS",
    "TRUSTED_ADDRESS_ASSUMPTIONS", "verify_kernel_address_safety", "verify_all_kernels",
    "verify_physical_ir_unsupported_check", "check_preconditions_vacuity",
    "run_negative_address_suite", "run_negative_case", "save_negative_counterexamples",
    "replay_address_counterexample", "CDNASymbolicMachine", "BufferSpec", "KernelVerifyContext",
    "MemAccessRecord", "ProofObligation", "SymVal", "UnsupportedError",
]

_MEMORY_PREFIXES = (
    "buffer_", "tbuffer_", "ds_", "global_", "flat_", "scratch_",
    "s_load_", "s_store_", "s_atomic_", "s_buffer_", "s_scratch_",
)


class _Execution(NamedTuple):
    status: str
    satisfiable: bool | None
    witness: dict[str, int] | None
    properties: list[dict[str, Any]]
    unsupported: list[dict[str, str]]
    counterexamples: list[dict[str, Any]]
    coverage: dict[str, Any]


def _incomplete_coverage(total: int = 0, *, unsupported: int = 0, accesses: int = 0) -> dict[str, Any]:
    return {
        "ir_verified": False, "host_only": False,
        "total_obligations": total, "proved_obligations": 0, "checked_obligations": 0,
        "unsupported_obligations": unsupported, "total_memory_ops": accesses,
        "proved_memory_ops": 0, "masked_or_suppressed_ops": 0, "unmodeled_ops": unsupported,
    }


def _execute_and_verify_program(z3: Any, ctx: KernelVerifyContext, timeout_ms: int) -> _Execution:
    """Require a nonempty domain and account for every memory instruction before solving."""
    witness = None
    for track, constraints in (("integer", ctx.pre_int), ("bit-vector", ctx.pre_bv)):
        if track == "bit-vector" and not constraints:
            continue
        solver = z3.Solver()
        solver.add(*constraints)
        status, model, reason = _check_solver(solver, timeout_ms)
        if status != "SAT":
            vacuous = status == "UNSAT"
            failure = {
                "kind": "vacuous_preconditions" if vacuous else "precondition_check_error",
                "message": f"{track} preconditions {status}" + (f" ({reason})" if reason else ""),
            }
            return _Execution("FAILED" if vacuous else status, False if vacuous else None,
                              None, [], [], [failure], _incomplete_coverage(1))
        if track == "integer":
            witness = _model_to_int_dict(model, ctx.witness_vars_int)

    program = ctx.physical_program
    memory_pcs = {
        pc for pc, ins in enumerate(program["instrs"])
        if ins.get("mnemonic", "").strip().lower().startswith(_MEMORY_PREFIXES)
    }

    def unsupported(entries: list[dict[str, str]]) -> _Execution:
        count = len(entries)
        coverage = _incomplete_coverage(count, unsupported=count, accesses=len(memory_pcs))
        return _Execution("UNSUPPORTED", True, witness, [], entries, [], coverage)

    stage = "unsupported_ir"
    try:
        machine = CDNASymbolicMachine(
            z3, program, kernarg_vals=ctx.kernarg_vals, wgid_vals=ctx.wgid_vals,
            tid_val=ctx.tid_val, tid_bv=ctx.tid_bv, wgsize=int(program["wgsize"]),
            timeout_ms=timeout_ms, buffers=ctx.buffers, smem_value_bindings=ctx.smem_value_bindings,
        )
        flow = ControlFlow(ctx, machine)
        flow.execute()
        # Kernarg reads are checked against the ABI layout in scalar_load.
        covered = machine.kernarg_pcs | {acc.pc for acc in machine.mem_accesses}
        if missing := memory_pcs - covered:
            return unsupported([
                {"id": f"unvisited_mem_pc{pc}", "location": f"pc:{pc}",
                 "reason": "memory op not reached by symbolic executor"}
                for pc in sorted(missing)
            ])
        stage = "unsupported_mem"
        int_obs, bv_obs, counts = _build_memory_obligations(z3, machine, ctx)
    except UnsupportedError as exc:
        return unsupported([{"id": stage, "location": exc.location, "reason": exc.reason}])
    return _discharge(flow, int_obs, bv_obs, counts, witness, timeout_ms)


def _discharge(
    flow: ControlFlow, mem_int_obs: list[ProofObligation], mem_bv_obs: list[ProofObligation],
    mem_counts: dict[str, int], pre_witness: dict[str, int] | None, timeout_ms: int,
) -> _Execution:
    machine, ctx = flow.machine, flow.ctx
    z3 = machine.z3
    all_proved: list[dict[str, Any]] = []
    all_cxs: list[dict[str, Any]] = []
    overall = "PROVED"

    def _combine(st: str, p: list[dict[str, Any]], cx: list[dict[str, Any]]) -> None:
        nonlocal overall
        overall = _merge_status(overall, st)
        all_proved.extend(p)
        all_cxs.extend(cx)

    # (a) BitVec XOR-block lemmas (universal over BV32, no extra preconditions needed).
    if machine.xor_lemma_obligations_bv:
        st, p, cx = _check_obligations_batch(
            z3, [], machine.xor_lemma_obligations_bv, timeout_ms=timeout_ms, witness_vars={}
        )
        _combine(st, p, cx)

    # (b) BitVec tid_x bridge obligations, wave-uniformity (`v_readfirstlane_b32`), LDS bounds, and alignment!
    bv_all = (
        list(machine.tid_bridge_obligations_bv)
        + list(machine.uniformity_obligations_bv)
        + list(mem_bv_obs)
    )
    if bv_all:
        st, p, cx = _check_obligations_batch(
            z3,
            ctx.pre_bv,
            bv_all,
            timeout_ms=timeout_ms,
            witness_vars={"tid_x": ctx.tid_bv},
        )
        _combine(st, p, cx)

    # (c) Pure BitVec(64) carry-chain proofs for 64-bit `row_base` descriptors (`gemm_v1`, `decode_gemv`).
    st64, p64, cx64 = _verify_bv64_row_bases(z3, machine, ctx, timeout_ms)
    _combine(st64, p64, cx64)

    # (d) Exact Int proofs: loop base/exit/step + all MUBUF bounds/nowrap32/mul24/64-bit bounds!
    int_pre_full = list(ctx.pre_int) + list(machine.tid_bridge_constraints_int)
    int_all = flow.obligations + list(mem_int_obs)
    wvars = dict(ctx.witness_vars_int)
    wvars.update(flow.witnesses)
    if int_all:
        st, p, cx = _check_obligations_batch(
            z3,
            int_pre_full,
            int_all,
            timeout_ms=timeout_ms,
            witness_vars=wvars,
        )
        _combine(st, p, cx)

    proved_obs = sum(1 for item in all_proved if item["status"] == "PROVED")
    coverage = {
        "ir_verified": True,
        "host_only": False,
        "total_obligations": len(all_proved),
        "proved_obligations": proved_obs,
        "checked_obligations": 0,
        "unsupported_obligations": 0,
        "total_memory_ops": mem_counts["total_memory_ops"],
        "proved_memory_ops": mem_counts["proved_memory_ops"] if overall == "PROVED" else 0,
        "masked_or_suppressed_ops": mem_counts["masked_or_suppressed_ops"],
        "unmodeled_ops": 0,
    }
    return _Execution(overall, True, pre_witness, all_proved, [], all_cxs, coverage)


def verify_kernel_address_safety(
    kernel_key: str,
    *,
    target: str = "gfx942",
    timeout_ms: int = 15000,
    repo_root: str | Path | None = None,
    proof_artifact_location: str = "",
    **options: Any,
) -> dict[str, Any]:
    """Verifies address safety of a compiled MICA kernel and returns a `mica.proof.v1` artifact."""
    run = KernelProof(ProofSurface.read(repo_root), kernel_key, target.lower())
    return _verify_address(run, timeout_ms=timeout_ms, proof_artifact_location=proof_artifact_location, **options)


def _verify_address(
    run: KernelProof, *, timeout_ms: int, proof_artifact_location: str = "", **options: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    kernel_key, norm_target = run.key, run.target
    if norm_target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported target {norm_target!r}; expected one of {SUPPORTED_TARGETS}")
    if kernel_key not in SUPPORTED_KERNELS:
        raise ValueError(f"unsupported kernel_key {kernel_key!r}; expected one of {SUPPORTED_KERNELS}")

    z3 = _import_z3()
    if z3 is None:
        return build_proof_artifact(
            kind="kernel_address_safety",
            target=norm_target,
            kernel_symbol=kernel_key,
            proof_backend="z3-bitvec",
            status="UNAVAILABLE",
            preconditions=[],
            preconditions_satisfiable=None,
            trusted_assumptions=TRUSTED_ADDRESS_ASSUMPTIONS,
            proved_properties=[],
            unsupported_properties=[],
            counterexamples=[{"kind": "solver_unavailable", "message": "z3-solver is not installed"}],
            proof_artifact_location=proof_artifact_location,
            coverage=_incomplete_coverage(),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            spec_sha256=run.surface.spec,
            verifier_sha256=run.surface.verifier,
            repo_root=run.surface.root,
        )

    ctx = _build_kernel_context(z3, kernel_key, target=norm_target, **options)
    status, pre_sat, pre_witness, proved_props, unsupported_props, counterexamples, coverage = (
        _execute_and_verify_program(z3, ctx, timeout_ms)
    )
    run.compiled = ctx.compiled
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return run.artifact(
        kind="kernel_address_safety",
        proof_backend="z3-bitvec",
        status=status,
        preconditions=ctx.precondition_texts,
        preconditions_satisfiable=pre_sat,
        preconditions_witness=pre_witness,
        trusted_assumptions=TRUSTED_ADDRESS_ASSUMPTIONS,
        proved_properties=proved_props,
        unsupported_properties=unsupported_props,
        counterexamples=counterexamples,
        proof_artifact_location=proof_artifact_location,
        coverage=coverage,
        elapsed_ms=elapsed_ms,
        ir=ctx.physical_program,
        args=ctx.physical_program["args"],
        compile_options=ctx.compile_options,
    )


def verify_all_kernels(
    *,
    targets: Sequence[str] = SUPPORTED_TARGETS,
    kernels: Sequence[str] = SUPPORTED_KERNELS,
    timeout_ms: int = 15000,
    repo_root: str | Path | None = None,
    include_variants: bool = False,
) -> list[dict[str, Any]]:
    """Verifies all requested `(kernel, target)` pairs and returns their `mica.proof.v1` artifacts."""
    results: list[dict[str, Any]] = []
    for target in targets:
        for kernel_key in kernels:
            if target not in kernel_targets(kernel_key):
                continue
            results.append(
                verify_kernel_address_safety(
                    kernel_key,
                    target=target,
                    timeout_ms=timeout_ms,
                    repo_root=repo_root,
                )
            )
            if include_variants and kernel_key in VARIANT_WGSIZES:
                results.append(
                    verify_kernel_address_safety(
                        kernel_key, target=target, wgsize=VARIANT_WGSIZES[kernel_key],
                        timeout_ms=timeout_ms, repo_root=repo_root,
                    )
                )
    return results


def verify_physical_ir_unsupported_check(
    physical_program: Mapping[str, Any],
    *,
    timeout_ms: int = 15000,
) -> dict[str, Any]:
    """Runs the symbolic executor on a raw physical IR program to test fail-closed `UNSUPPORTED` handling."""
    z3 = _import_z3()
    if z3 is None:
        return {"status": "UNAVAILABLE", "reason": "z3-solver is not installed"}
    wg = int(physical_program.get("wgsize", 64))
    tid_sym, tid_bv, _ = _make_tid_sym(z3, wg)
    kernarg_vals: dict[str, tuple[SymVal, SymVal | None]] = {}
    for arg in physical_program.get("args", []):
        name = str(arg["name"])
        if int(arg["size"]) == 8:
            lo, hi, _, _ = _make_ptr_pair(z3, name)
            kernarg_vals[name] = (lo, hi)
        else:
            kernarg_vals[name] = (_make_scalar_sym(z3, name, z3.Int(name)), None)
    wgid_vals = {
        "wgid_x": _make_scalar_sym(z3, "wgid_x", z3.Int("wgid_x")),
        "wgid_y": _make_scalar_sym(z3, "wgid_y", z3.Int("wgid_y")),
        "wgid_z": _make_scalar_sym(z3, "wgid_z", z3.Int("wgid_z")),
    }
    machine = CDNASymbolicMachine(
        z3,
        physical_program,
        kernarg_vals=kernarg_vals,
        wgid_vals=wgid_vals,
        tid_val=tid_sym,
        tid_bv=tid_bv,
        wgsize=wg,
        timeout_ms=timeout_ms,
    )
    try:
        for pc, ins in enumerate(physical_program.get("instrs", [])):
            machine.step(pc, ins, phase="check")
    except UnsupportedError as exc:
        return {"status": "UNSUPPORTED", "location": exc.location, "reason": exc.reason}
    return {"status": "EXECUTED", "mem_accesses": len(machine.mem_accesses)}


def check_preconditions_vacuity(
    constraints_fn: Callable[[Any], Sequence[Any]],
    *,
    timeout_ms: int = 15000,
) -> dict[str, Any]:
    """Checks whether a precondition set is satisfiable; returns FAILED if UNSAT (vacuous)."""
    z3 = _import_z3()
    if z3 is None:
        return {"status": "UNAVAILABLE", "preconditions_satisfiable": None}
    s = z3.Solver()
    s.add(*constraints_fn(z3))
    st, _, reason = _check_solver(s, timeout_ms)
    if st == "SAT":
        return {"status": "SAT", "preconditions_satisfiable": True}
    if st == "UNSAT":
        return {
            "status": "FAILED",
            "preconditions_satisfiable": False,
            "error": "vacuous preconditions (UNSAT)",
        }
    return {"status": st, "preconditions_satisfiable": None, "reason": reason}
