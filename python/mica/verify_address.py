"""Prove address obligations on compiled physical IR for a registered launch contract."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
    build_proof_artifact,
    compute_spec_sha256,
    compute_verifier_sha256,
    default_repo_root,
)


VARIANT_WGSIZES = {"vadd": 192, "gemm_v1": 192, "decode_gemv": 64}

TRUSTED_ADDRESS_ASSUMPTIONS: tuple[str, ...] = (
    "Host launches each kernel with grid and arguments satisfying the kernel's grid helper contract.",
    "Device memory allocator places every buffer so base64 + declared_capacity_bytes <= 2^64.",
    "CDNA MUBUF hardware suppresses out-of-bounds lanes with eff_off >= num_records (returns 0 on load, drops store).",
    "CDNA LDS DMA (buffer_load_dword lds) writes to byte address M0 + 4 * (tid_x & 63).",
    "Z3 4.16.0.0 BitVec and integer arithmetic decision procedures are sound.",
)


def _execute_and_verify_program(
    z3: Any,
    ctx: KernelVerifyContext,
    timeout_ms: int,
) -> tuple[str, bool | None, dict[str, int] | None, list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    """Symbolically executes compiled physical IR (including inductive loops) and discharges all obligations."""
    pp = ctx.physical_program
    instrs: list[dict[str, Any]] = pp["instrs"]

    # 1. Anti-vacuity check on preconditions BEFORE any proof!
    s_vac = z3.Solver()
    s_vac.add(*ctx.pre_int)
    vac_status, vac_model, vac_reason = _check_solver(s_vac, timeout_ms)
    if vac_status == "UNSAT":
        return (
            "FAILED",
            False,
            None,
            [],
            [],
            [{"kind": "vacuous_preconditions", "message": "vacuous preconditions (UNSAT)"}],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
                "total_memory_ops": 0,
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 0,
            },
        )
    if vac_status != "SAT":
        return (
            vac_status,
            None,
            None,
            [],
            [],
            [{"kind": "precondition_check_error", "message": str(vac_reason)}],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
                "total_memory_ops": 0,
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 0,
            },
        )
    pre_witness = _model_to_int_dict(vac_model, ctx.witness_vars_int)

    # Also check BitVec preconditions satisfiability (anti-vacuity on BV track).
    if ctx.pre_bv:
        s_vac_bv = z3.Solver()
        s_vac_bv.add(*ctx.pre_bv)
        vac_bv_st, _, vac_bv_reason = _check_solver(s_vac_bv, timeout_ms)
        if vac_bv_st != "SAT":
            fail_st = "FAILED" if vac_bv_st == "UNSAT" else vac_bv_st
            return (
                fail_st,
                False if vac_bv_st == "UNSAT" else None,
                None,
                [],
                [],
                [{"kind": "vacuous_bv_preconditions", "message": f"BitVec preconditions {vac_bv_st}: {vac_bv_reason}"}],
                {
                    "ir_verified": True,
                    "host_only": False,
                    "total_obligations": 1,
                    "proved_obligations": 0,
                    "checked_obligations": 0,
                    "unsupported_obligations": 0,
                    "total_memory_ops": 0,
                    "proved_memory_ops": 0,
                    "masked_or_suppressed_ops": 0,
                    "unmodeled_ops": 0,
                },
            )

    machine = CDNASymbolicMachine(
        z3,
        pp,
        kernarg_vals=ctx.kernarg_vals,
        wgid_vals=ctx.wgid_vals,
        tid_val=ctx.tid_val,
        tid_bv=ctx.tid_bv,
        wgsize=int(pp["wgsize"]),
        timeout_ms=timeout_ms,
        buffers=ctx.buffers,
        smem_value_bindings=ctx.smem_value_bindings,
    )

    flow = ControlFlow(ctx, machine)
    try:
        flow.execute()
    except UnsupportedError as exc:
        unsupported_entry = {"id": "unsupported_ir", "location": exc.location, "reason": exc.reason}
        return (
            "UNSUPPORTED",
            True,
            pre_witness,
            [],
            [unsupported_entry],
            [],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 1,
                "total_memory_ops": len(machine.mem_accesses),
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 1,
            },
        )

    # 2. Verify EVERY physical memory instruction in `instrs` was actually visited!
    static_mem_pcs = [
        pc
        for pc, ins in enumerate(instrs)
        if str(ins.get("mnemonic", "")).lower().startswith(("buffer_load", "buffer_store", "ds_read", "ds_write", "ds_bpermute"))
    ]
    visited_mem_pcs = {acc.pc for acc in machine.mem_accesses}
    unvisited = [pc for pc in static_mem_pcs if pc not in visited_mem_pcs]
    if unvisited:
        unsupported_entries = [
            {"id": f"unvisited_mem_pc{pc}", "location": f"pc:{pc}", "reason": "memory op not reached by symbolic executor"}
            for pc in unvisited
        ]
        return (
            "UNSUPPORTED",
            True,
            pre_witness,
            [],
            unsupported_entries,
            [],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": len(unvisited),
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": len(unvisited),
                "total_memory_ops": len(static_mem_pcs),
                "proved_memory_ops": len(visited_mem_pcs),
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": len(unvisited),
            },
        )

    # 3. Build all memory obligations from captured physical IR accesses.
    try:
        mem_int_obs, mem_bv_obs, _, mem_counts = _build_memory_obligations(z3, machine, ctx)
    except UnsupportedError as exc:
        return (
            "UNSUPPORTED",
            True,
            pre_witness,
            [],
            [{"id": "unsupported_mem", "location": exc.location, "reason": exc.reason}],
            [],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 1,
                "total_memory_ops": len(static_mem_pcs),
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 1,
            },
        )

    # 4. Discharge ALL obligation groups in Z3!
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
    return overall, True, pre_witness, all_proved, [], all_cxs, coverage


def verify_kernel_address_safety(
    kernel_key: str,
    *,
    target: str = "gfx942",
    timeout_ms: int = 15000,
    repo_root: str | Path | None = None,
    wgsize: int | None = None,
    k_unroll: int | None = None,
    unroll: int | None = None,
    proof_artifact_location: str = "",
) -> dict[str, Any]:
    """Verifies address safety of a compiled MICA kernel and returns a `mica.proof.v1` artifact."""
    t0 = time.perf_counter()
    norm_target = target.lower()
    if norm_target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported target {target!r}; expected one of {SUPPORTED_TARGETS}")
    if kernel_key not in SUPPORTED_KERNELS:
        raise ValueError(f"unsupported kernel_key {kernel_key!r}; expected one of {SUPPORTED_KERNELS}")

    root = Path(repo_root) if repo_root is not None else default_repo_root()
    spec_sha = compute_spec_sha256(root)
    verifier_sha = compute_verifier_sha256(root)

    z3 = _import_z3()
    if z3 is None:
        # Fail closed when Z3 is unavailable — NEVER return PROVED or silently skip!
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
            coverage={
                "ir_verified": False,
                "host_only": False,
                "total_obligations": 0,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
                "total_memory_ops": 0,
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 0,
            },
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            spec_sha256=spec_sha,
            verifier_sha256=verifier_sha,
            repo_root=root,
        )

    ctx = _build_kernel_context(
        z3,
        kernel_key,
        target=norm_target,
        wgsize=wgsize,
        k_unroll=k_unroll,
        unroll=unroll,
    )
    status, pre_sat, pre_witness, proved_props, unsupported_props, counterexamples, coverage = (
        _execute_and_verify_program(z3, ctx, timeout_ms)
    )
    co_bytes = ctx.compiled.emit_co()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return build_proof_artifact(
        kind="kernel_address_safety",
        target=norm_target,
        kernel_symbol=str(ctx.physical_program["name"]),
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
        asm=ctx.compiled.asm,
        co=co_bytes,
        args=ctx.physical_program["args"],
        compile_options=ctx.compile_options,
        spec_sha256=spec_sha,
        verifier_sha256=verifier_sha,
        repo_root=root,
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
