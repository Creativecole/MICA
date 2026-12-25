"""Independent Register Allocation Translation Validation wrapper, Z3 cross-checker,
and mutation-testing harness for MICA compiled kernels.

Delegates core validation to the independent Rust crate `mica-verify` (which has zero
dependency on `mica-passes`) and optionally cross-checks concrete allocations in Z3.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from mica import _native
from mica.compiler import CompiledKernel, compile
from mica.dsl import Args, Builder, KernelDef
from mica.verify_artifact import (
    build_proof_artifact,
    compute_spec_sha256,
    compute_verifier_sha256,
    default_repo_root,
    ensure_repo_on_syspath,
)

SUPPORTED_KERNELS: tuple[str, ...] = (
    "vadd",
    "gemm_v1",
    "gemm_v2",
    "gemm_v3",
    "decode_gemv",
    "gemm_v4",
    "gemm_v5",
    "flash_attention",
    "paged_attention",
    "rmsnorm",
    "rope",
    "swiglu",
    "moe_topk_router",
)

SUPPORTED_TARGETS: tuple[str, ...] = ("gfx942", "gfx950")

TRUSTED_REGALLOC_ASSUMPTIONS: tuple[str, ...] = (
    "Independent Rust validator `crates/mica-verify` (no dependency on `crates/mica-passes`) is sound.",
    "Shared IR schema (`crates/mica-ir`) and CDNA ISA op classification table (`crates/mica-isa`) accurately describe operand roles and hardware limits.",
    "Lean 4 soundness theorems (`Mica.RegAlloc.*`) establish that accepted half-open intervals, bounds, alignment, pinned, physical, async, and rewrite checks imply non-interference.",
)


def _build_kernel_def(kernel_key: str, target: str) -> KernelDef:
    ensure_repo_on_syspath()
    from kernels.decode_gemv import build_decode_gemv
    from kernels.flash_attention import build_flash_attention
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

    builders: dict[str, Callable[..., KernelDef]] = {
        "vadd": build_vadd,
        "gemm_v1": build_gemm_v1_naive,
        "gemm_v2": build_gemm_v2_lds_mfma,
        "gemm_v3": build_gemm_v3_swizzle_db,
        "decode_gemv": build_decode_gemv,
        "gemm_v4": build_gemm_fp8_splitk,
        "gemm_v5": lambda *, target: build_gemm_v5_tiled(GemmV5Config(target=target)),
        "flash_attention": build_flash_attention,
        "paged_attention": build_paged_attention,
        "rmsnorm": build_rmsnorm,
        "rope": build_rope,
        "swiglu": build_swiglu,
        "moe_topk_router": build_moe_topk_router,
    }
    if kernel_key not in builders:
        raise ValueError(f"unsupported kernel_key {kernel_key!r}; expected one of {SUPPORTED_KERNELS}")
    return builders[kernel_key](target=target)


def extract_regalloc_triple(compiled: CompiledKernel) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extracts `(pre_regalloc_program, physical_program, claim)` from a `CompiledKernel`."""
    data = json.loads(compiled._artifact_json)
    pre = data.get("pre_regalloc_program")
    if pre is None:
        raise ValueError("CompileArtifact missing pre_regalloc_program snapshot")
    phys = data["physical_program"]
    alloc = data["manifest"]["allocation"]
    claim = {
        "assignments": {int(k): int(v) for k, v in alloc["assignments"].items()},
        "vgpr_allocated": int(alloc["vgpr"]["allocated_dwords"]),
        "sgpr_allocated": int(alloc["sgpr"]["allocated_dwords"]),
        "agpr_allocated": int(alloc["agpr"]["allocated_dwords"]),
        "vgpr_peak_live": int(alloc["vgpr"]["peak_live_dwords"]),
        "sgpr_peak_live": int(alloc["sgpr"]["peak_live_dwords"]),
        "agpr_peak_live": int(alloc["agpr"]["peak_live_dwords"]),
    }
    return pre, phys, claim


def validate_regalloc_raw(
    virtual_prog: Mapping[str, Any],
    physical_prog: Mapping[str, Any],
    claim: Mapping[str, Any],
    *,
    allow_inserted_nops: bool = True,
) -> dict[str, Any]:
    """Runs the independent Rust `mica-verify` register allocation validator."""
    raw = _native.validate_regalloc_json(
        json.dumps(virtual_prog),
        json.dumps(physical_prog),
        json.dumps(claim),
        allow_inserted_nops,
    )
    return json.loads(raw)


def validate_compiled_regalloc(compiled: CompiledKernel) -> dict[str, Any]:
    """Validates a `CompiledKernel` directly via `mica_codegen::pipeline::validate_compiled_regalloc_json`."""
    return json.loads(_native.validate_compiled_regalloc_json(compiled._artifact_json))


def cross_check_regalloc_with_z3(
    virtual_prog: Mapping[str, Any],
    claim: Mapping[str, Any],
    *,
    timeout_ms: int = 10000,
) -> dict[str, Any]:
    """Independently cross-checks register bounds, alignment, pinning, and live-set disjointness in Z3."""
    t0 = time.perf_counter()
    try:
        import z3  # type: ignore[import-untyped]
    except ImportError:
        return {
            "status": "UNAVAILABLE",
            "reason": "z3-solver is not installed",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    values = virtual_prog["values"]
    instrs = virtual_prog["instrs"]
    assignments = {int(k): int(v) for k, v in claim["assignments"].items()}
    file_limits = {"V": 256, "S": 102, "A": 256}

    # Build minimal independent CFG and backward liveness in Python.
    n = len(instrs)
    labels: dict[str, int] = {}
    for idx, ins in enumerate(instrs):
        if ins.get("label"):
            labels[ins["label"]] = idx
    succs: list[list[int]] = [[] for _ in range(n)]
    for idx, ins in enumerate(instrs):
        mnem = str(ins.get("mnemonic", ""))
        if ins.get("label") and not mnem:
            if idx + 1 < n:
                succs[idx].append(idx + 1)
            continue
        if mnem == "s_endpgm":
            continue
        if mnem == "s_branch" or mnem.startswith("s_cbranch_"):
            for op in list(ins.get("srcs", [])) + list(ins.get("dsts", [])):
                if isinstance(op, dict) and "Label" in op and op["Label"] in labels:
                    succs[idx].append(labels[op["Label"]])
            if mnem != "s_branch" and idx + 1 < n:
                succs[idx].append(idx + 1)
        elif idx + 1 < n:
            succs[idx].append(idx + 1)

    defs: list[set[int]] = [set() for _ in range(n)]
    whole_defs: list[set[int]] = [set() for _ in range(n)]
    uses: list[set[int]] = [set() for _ in range(n)]
    for idx, ins in enumerate(instrs):
        mnem = str(ins.get("mnemonic", "")).lower()
        is_rmw = mnem.startswith(
            ("s_addk_", "s_mulk_", "s_bitset0_", "s_bitset1_", "v_fmac_", "v_mac_", "v_pk_fmac_", "v_dot")
        )
        for op in ins.get("dsts", []):
            if isinstance(op, dict) and "Virt" in op:
                vid = int(op["Virt"])
                defs[idx].add(vid)
                if is_rmw:
                    uses[idx].add(vid)
                else:
                    whole_defs[idx].add(vid)
            elif isinstance(op, dict) and "VirtSlice" in op:
                vid = int(op["VirtSlice"]["id"])
                defs[idx].add(vid)
        for op in ins.get("srcs", []):
            if isinstance(op, dict) and "Virt" in op:
                uses[idx].add(int(op["Virt"]))
            elif isinstance(op, dict) and "VirtSlice" in op:
                uses[idx].add(int(op["VirtSlice"]["id"]))

    live_in: list[set[int]] = [set() for _ in range(n)]
    live_out: list[set[int]] = [set() for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for idx in range(n - 1, -1, -1):
            out_s: set[int] = set()
            for sc in succs[idx]:
                out_s |= live_in[sc]
            in_s = (out_s - whole_defs[idx]) | uses[idx]
            if out_s != live_out[idx] or in_s != live_in[idx]:
                live_out[idx] = out_s
                live_in[idx] = in_s
                changed = True
    if n > 0:
        for v in values:
            if v.get("entry_live"):
                live_in[0].add(int(v["id"]))

    pairs: set[tuple[int, int]] = set()
    by_id = {int(v["id"]): v for v in values}

    def add_pair(a: int, b: int) -> None:
        if a != b and by_id[a]["file"] == by_id[b]["file"]:
            pairs.add((a, b) if a < b else (b, a))

    for idx in range(n):
        lin = sorted(live_in[idx])
        for i in range(len(lin)):
            for j in range(i + 1, len(lin)):
                add_pair(lin[i], lin[j])
        lout = sorted(live_out[idx])
        for i in range(len(lout)):
            for j in range(i + 1, len(lout)):
                add_pair(lout[i], lout[j])
        for d in defs[idx]:
            for o in lout:
                add_pair(d, o)
            for d2 in defs[idx]:
                add_pair(d, d2)

    # Encode concrete assignment constraints in Z3 and check satisfiability (valid iff SAT).
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    reg_vars: dict[int, Any] = {}
    for v in values:
        vid = int(v["id"])
        if vid not in assignments:
            return {
                "status": "FAILED",
                "reason": f"missing assignment for value {vid}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        rv = z3.Int(f"r_{vid}")
        reg_vars[vid] = rv
        dwords = int(v["dwords"])
        align = max(1, int(v["align"]))
        limit = file_limits[str(v["file"])]
        s.add(rv == assignments[vid])
        s.add(rv >= 0, rv + dwords <= limit, (rv % align) == 0)
        if v.get("pinned") is not None:
            s.add(rv == int(v["pinned"]))

    for a, b in sorted(pairs):
        wa = int(by_id[a]["dwords"])
        wb = int(by_id[b]["dwords"])
        s.add(z3.Or(reg_vars[a] + wa <= reg_vars[b], reg_vars[b] + wb <= reg_vars[a]))

    res = s.check()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res == z3.sat:
        return {
            "status": "CHECKED",
            "pairs_checked": len(pairs),
            "values_checked": len(values),
            "elapsed_ms": elapsed_ms,
        }
    if res == z3.unsat:
        return {
            "status": "FAILED",
            "reason": "Z3 found concrete assignment violates bounds, alignment, pinning, or interference constraints",
            "pairs_checked": len(pairs),
            "elapsed_ms": elapsed_ms,
        }
    reason = str(s.reason_unknown())
    st = "TIMEOUT" if "timeout" in reason.lower() or "canceled" in reason.lower() else "UNKNOWN"
    return {"status": st, "reason": reason, "elapsed_ms": elapsed_ms}


def verify_kernel_regalloc(
    kernel_key: str,
    *,
    target: str = "gfx942",
    z3_crosscheck: bool = True,
    timeout_ms: int = 10000,
    repo_root: str | Path | None = None,
    proof_artifact_location: str = "",
) -> dict[str, Any]:
    """Compiles a kernel and independently validates its register allocation, returning `mica.proof.v1`."""
    t0 = time.perf_counter()
    norm_target = target.lower()
    if norm_target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported target {target!r}")
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    spec_sha = compute_spec_sha256(root)
    verifier_sha = compute_verifier_sha256(root)

    kdef = _build_kernel_def(kernel_key, norm_target)
    compiled = compile(kdef)
    pre, phys, claim = extract_regalloc_triple(compiled)
    rust_rep = validate_compiled_regalloc(compiled)

    props: list[dict[str, Any]] = [
        {
            "id": f"regalloc_rust_{kernel_key}_{norm_target}",
            "domain": "register_allocation",
            "statement": (
                f"Independent Rust translation validation of {compiled.name} on {norm_target}: "
                f"{rust_rep['checked_values']} values, {rust_rep['checked_instructions']} instrs, "
                f"{rust_rep['interference_pairs_checked']} interference pairs, "
                f"{rust_rep['async_loads_tracked']} async loads"
            ),
            "status": str(rust_rep["status"]),
            "backend": "mica-verify:0.1.0",
            "theorem_or_query": "mica_verify::regalloc::validate_regalloc",
            "elapsed_ms": float(rust_rep["elapsed_ms"]),
        }
    ]

    _status_rank = {
        "FAILED": 7,
        "TIMEOUT": 6,
        "UNKNOWN": 5,
        "UNSUPPORTED": 4,
        "UNAVAILABLE": 3,
        "CONDITIONAL": 2,
        "CHECKED": 1,
        "PROVED": 0,
    }

    def _merge_status(a: str, b: str) -> str:
        return a if _status_rank.get(a, 7) >= _status_rank.get(b, 7) else b

    overall_status = "CHECKED" if rust_rep["status"] == "CHECKED" else "FAILED"
    counterexamples: list[dict[str, Any]] = list(rust_rep.get("violations", []))

    if z3_crosscheck:
        z3_rep = cross_check_regalloc_with_z3(pre, claim, timeout_ms=timeout_ms)
        props.append(
            {
                "id": f"regalloc_z3_{kernel_key}_{norm_target}",
                "domain": "register_allocation",
                "statement": f"Z3 concrete interference/bounds/alignment/pinned cross-check for {compiled.name} ({norm_target})",
                "status": str(z3_rep["status"]),
                "backend": "z3-regalloc-crosscheck",
                "theorem_or_query": "cross_check_regalloc_with_z3",
                "elapsed_ms": float(z3_rep["elapsed_ms"]),
            }
        )
        if z3_rep["status"] != "CHECKED":
            overall_status = _merge_status(overall_status, str(z3_rep["status"]))
            counterexamples.append({"kind": "z3_regalloc_crosscheck", "detail": z3_rep})

    co_bytes = compiled.emit_co()
    preconditions = [
        f"target == {norm_target}",
        f"wgsize == {phys['wgsize']}",
        "virtual_ir is post-wait-lowering IR before register allocation",
        "physical_ir allows only pure s_nop 0..=15 hazard insertions relative to virtual_ir",
    ]
    checked_count = sum(1 for p in props if p["status"] == "CHECKED")
    return build_proof_artifact(
        kind="regalloc_translation_validation",
        target=norm_target,
        kernel_symbol=compiled.name,
        proof_backend="mica-verify:0.1.0+z3" if z3_crosscheck else "mica-verify:0.1.0",
        status=overall_status,
        preconditions=preconditions,
        preconditions_satisfiable=True,
        trusted_assumptions=TRUSTED_REGALLOC_ASSUMPTIONS,
        proved_properties=props,
        unsupported_properties=[],
        counterexamples=counterexamples,
        proof_artifact_location=proof_artifact_location,
        coverage={
            "ir_verified": True,
            "host_only": False,
            "total_obligations": len(props),
            "proved_obligations": 0,
            "checked_obligations": checked_count,
            "unsupported_obligations": 0,
            "checked_values": int(rust_rep["checked_values"]),
            "checked_instructions": int(rust_rep["checked_instructions"]),
            "interference_pairs_checked": int(rust_rep["interference_pairs_checked"]),
            "async_loads_tracked": int(rust_rep["async_loads_tracked"]),
        },
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        ir={"virtual": pre, "physical": phys},
        asm=compiled.asm,
        co=co_bytes,
        args=phys["args"],
        compile_options={"insert_hazards": True, "verify_waits": True, "verify_regalloc": True},
        spec_sha256=spec_sha,
        verifier_sha256=verifier_sha,
        repo_root=root,
    )


def _rewrite_phys_from_assignments(
    virtual_prog: Mapping[str, Any],
    assignments: Mapping[int, int],
    *,
    file_override: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Rewrites a virtual IR program into physical IR using `assignments` (for building clean mutants)."""
    by_id = {int(v["id"]): v for v in virtual_prog["values"]}
    phys = copy.deepcopy(dict(virtual_prog))

    def rw(op: Any) -> Any:
        if isinstance(op, dict) and "Virt" in op:
            vid = int(op["Virt"])
            vdef = by_id[vid]
            f = file_override[vid] if file_override and vid in file_override else vdef["file"]
            return {"Phys": {"file": f, "start": int(assignments[vid]), "count": int(vdef["dwords"])}}
        if isinstance(op, dict) and "VirtSlice" in op:
            sl = op["VirtSlice"]
            vid = int(sl["id"])
            vdef = by_id[vid]
            f = file_override[vid] if file_override and vid in file_override else vdef["file"]
            return {
                "Phys": {
                    "file": f,
                    "start": int(assignments[vid]) + int(sl["offset"]),
                    "count": int(sl["dwords"]),
                }
            }
        return op

    for ins in phys["instrs"]:
        ins["dsts"] = [rw(o) for o in ins["dsts"]]
        ins["srcs"] = [rw(o) for o in ins["srcs"]]
    return phys


def _recompute_alloc_counts(virtual_prog: Mapping[str, Any], assignments: Mapping[int, int]) -> tuple[int, int, int]:
    alloc = {"V": 0, "S": 0, "A": 0}
    for v in virtual_prog["values"]:
        vid = int(v["id"])
        if vid in assignments:
            f = str(v["file"])
            alloc[f] = max(alloc[f], int(assignments[vid]) + int(v["dwords"]))
    return alloc["V"], alloc["S"], alloc["A"]


def run_regalloc_mutation_suite() -> list[dict[str, Any]]:
    """Injects 11 distinct register-allocation defects and verifies `mica-verify` rejects every single one."""
    results: list[dict[str, Any]] = []

    def record(case_id: str, description: str, rep: Mapping[str, Any], expected_codes: Sequence[str]) -> None:
        codes = [str(v["code"]) for v in rep.get("violations", [])]
        caught = rep.get("status") == "FAILED" and any(c in expected_codes for c in codes)
        results.append(
            {
                "case_id": case_id,
                "description": description,
                "status": rep.get("status"),
                "violation_codes": codes,
                "expected_codes": list(expected_codes),
                "passed": caught,
                "violations": rep.get("violations", []),
            }
        )

    # Base compiled kernel: vadd_f32 (real compiled virtual/physical triple).
    vadd_compiled = compile(_build_kernel_def("vadd", "gfx942"))
    vadd_pre, vadd_phys, vadd_claim = extract_regalloc_triple(vadd_compiled)
    assert validate_regalloc_raw(vadd_pre, vadd_phys, vadd_claim, allow_inserted_nops=True)["status"] == "CHECKED"

    # Base compiled kernel: gemm_v1_naive (has a K loop!).
    gemm1_compiled = compile(_build_kernel_def("gemm_v1", "gfx942"))
    gemm1_pre, gemm1_phys, gemm1_claim = extract_regalloc_triple(gemm1_compiled)
    assert validate_regalloc_raw(gemm1_pre, gemm1_phys, gemm1_claim, allow_inserted_nops=True)["status"] == "CHECKED"

    by_name_vadd = {v["name"]: int(v["id"]) for v in vadd_pre["values"]}

    # 1. regalloc_live_overlap: assign `a` and `c` (both live across buffer_loads -> v_add_f32) to same VGPR.
    m1_assign = dict(vadd_claim["assignments"])
    id_a, id_c = by_name_vadd["a"], by_name_vadd["c"]
    m1_assign[id_c] = m1_assign[id_a]
    m1_phys = _rewrite_phys_from_assignments(vadd_pre, m1_assign)
    v1, s1, a1 = _recompute_alloc_counts(vadd_pre, m1_assign)
    m1_claim = {**vadd_claim, "assignments": m1_assign, "vgpr_allocated": v1, "sgpr_allocated": s1, "agpr_allocated": a1}
    record(
        "regalloc_live_overlap",
        "Assign two simultaneously live VGPRs (a, c in vadd) to the same physical VGPR",
        validate_regalloc_raw(vadd_pre, m1_phys, m1_claim, allow_inserted_nops=False),
        ("LIVE_OVERLAP", "ASYNC_LOAD_OVERWRITE"),
    )

    # 2. regalloc_partial_tuple_overlap: overlap 4-SGPR descriptor `rsrc_y` with `rsrc_x` by 2 dwords.
    m2_assign = dict(vadd_claim["assignments"])
    id_rx, id_ry = by_name_vadd["rsrc_x"], by_name_vadd["rsrc_y"]
    m2_assign[id_ry] = m2_assign[id_rx] + 2
    m2_phys = _rewrite_phys_from_assignments(vadd_pre, m2_assign)
    v2, s2, a2 = _recompute_alloc_counts(vadd_pre, m2_assign)
    m2_claim = {**vadd_claim, "assignments": m2_assign, "vgpr_allocated": v2, "sgpr_allocated": s2, "agpr_allocated": a2}
    record(
        "regalloc_partial_tuple_overlap",
        "Partially overlap 4-SGPR descriptors rsrc_x and rsrc_y by 2 dwords",
        validate_regalloc_raw(vadd_pre, m2_phys, m2_claim, allow_inserted_nops=False),
        ("LIVE_OVERLAP", "ALIGNMENT_VIOLATION"),
    )

    # 3. regalloc_broken_pinned: move pinned `tid_x` from v0 to v15.
    m3_assign = dict(vadd_claim["assignments"])
    m3_assign[by_name_vadd["tid_x"]] = 15
    m3_phys = _rewrite_phys_from_assignments(vadd_pre, m3_assign)
    v3, s3, a3 = _recompute_alloc_counts(vadd_pre, m3_assign)
    m3_claim = {**vadd_claim, "assignments": m3_assign, "vgpr_allocated": v3, "sgpr_allocated": s3, "agpr_allocated": a3}
    record(
        "regalloc_broken_pinned",
        "Break hardware ABI pinned constraint by moving tid_x from v0 to v15",
        validate_regalloc_raw(vadd_pre, m3_phys, m3_claim, allow_inserted_nops=False),
        ("PINNED_MISMATCH",),
    )

    # 4. regalloc_broken_alignment: move 4-aligned `rsrc_x` to unaligned SGPR 42.
    m4_assign = dict(vadd_claim["assignments"])
    m4_assign[id_rx] = 42
    m4_phys = _rewrite_phys_from_assignments(vadd_pre, m4_assign)
    v4, s4, a4 = _recompute_alloc_counts(vadd_pre, m4_assign)
    m4_claim = {**vadd_claim, "assignments": m4_assign, "vgpr_allocated": v4, "sgpr_allocated": s4, "agpr_allocated": a4}
    record(
        "regalloc_broken_alignment",
        "Break 4-SGPR alignment constraint on rsrc_x (assign to s[42:45])",
        validate_regalloc_raw(vadd_pre, m4_phys, m4_claim, allow_inserted_nops=False),
        ("ALIGNMENT_VIOLATION",),
    )

    # 5. regalloc_exceeds_limit: assign `out` VGPR to v256 (exceeds 256-VGPR hardware limit).
    m5_assign = dict(vadd_claim["assignments"])
    m5_assign[by_name_vadd["out"]] = 256
    m5_phys = _rewrite_phys_from_assignments(vadd_pre, m5_assign)
    m5_claim = {**vadd_claim, "assignments": m5_assign, "vgpr_allocated": 257}
    record(
        "regalloc_exceeds_limit",
        "Exceed gfx942 256-VGPR hardware limit by assigning out to v256",
        validate_regalloc_raw(vadd_pre, m5_phys, m5_claim, allow_inserted_nops=False),
        ("PHYS_RANGE_EXCEEDS_LIMIT",),
    )

    # 6. regalloc_file_mismatch: rewrite VGPR `out` to SGPR `s50` in physical IR.
    m6_phys = _rewrite_phys_from_assignments(vadd_pre, vadd_claim["assignments"], file_override={by_name_vadd["out"]: "S"})
    record(
        "regalloc_file_mismatch",
        "Change register file of VGPR `out` to SGPR in physical IR",
        validate_regalloc_raw(vadd_pre, m6_phys, vadd_claim, allow_inserted_nops=False),
        ("REG_FILE_MISMATCH", "OPERAND_REWRITE_MISMATCH"),
    )

    # 7. regalloc_missing_assignment: delete assignment entry for `out`.
    m7_assign = dict(vadd_claim["assignments"])
    del m7_assign[by_name_vadd["out"]]
    m7_claim = {**vadd_claim, "assignments": m7_assign}
    record(
        "regalloc_missing_assignment",
        "Delete physical assignment for virtual value `out`",
        validate_regalloc_raw(vadd_pre, vadd_phys, m7_claim, allow_inserted_nops=True),
        ("MISSING_ASSIGNMENT",),
    )

    # 8. regalloc_mutated_src_operand: change a single source VGPR in `v_add_f32` of physical IR.
    m8_phys = copy.deepcopy(vadd_phys)
    mutated_src = False
    for ins in m8_phys["instrs"]:
        if ins["mnemonic"] == "v_add_f32" and ins["srcs"]:
            ins["srcs"][0]["Phys"]["start"] += 1
            mutated_src = True
            break
    assert mutated_src
    record(
        "regalloc_mutated_src_operand",
        "Mutate one source operand physical register index in v_add_f32",
        validate_regalloc_raw(vadd_pre, m8_phys, vadd_claim, allow_inserted_nops=True),
        ("OPERAND_REWRITE_MISMATCH",),
    )

    # 9. regalloc_loop_early_reuse: in gemm_v1 K-loop, alias loop-carried `acc` with per-iter `prod_0`.
    by_name_g1 = {v["name"]: int(v["id"]) for v in gemm1_pre["values"]}
    m9_assign = dict(gemm1_claim["assignments"])
    m9_assign[by_name_g1["prod_0"]] = m9_assign[by_name_g1["acc"]]
    m9_phys = _rewrite_phys_from_assignments(gemm1_pre, m9_assign)
    v9, s9, a9 = _recompute_alloc_counts(gemm1_pre, m9_assign)
    m9_claim = {**gemm1_claim, "assignments": m9_assign, "vgpr_allocated": v9, "sgpr_allocated": s9, "agpr_allocated": a9}
    record(
        "regalloc_loop_early_reuse",
        "Reuse loop-carried `acc` VGPR for `prod_0` inside gemm_v1 K-loop",
        validate_regalloc_raw(gemm1_pre, m9_phys, m9_claim, allow_inserted_nops=False),
        ("LIVE_OVERLAP",),
    )

    # 10. regalloc_async_load_overwrite: overwrite destination of an unwaited dead buffer_load_dword before vmcnt(0).
    def async_body(b: Builder) -> None:
        rsrc = b.make_buffer_rsrc("rsrc", b.kernarg, 1024)
        dead_load = b.v("dead_load")
        other = b.v("other")
        b.buffer_load(dead_load, b.tid_x, rsrc)
        b.emit("v_mov_b32", dsts=[other], srcs=[42])
        b.wait_queue("vmcnt", 0)
        b.buffer_store(other, b.tid_x, rsrc)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    async_k = compile(KernelDef("async_mut", Args(), async_body, wgsize=64, target="gfx942"))
    apre, _, aclaim = extract_regalloc_triple(async_k)
    by_name_async = {v["name"]: int(v["id"]) for v in apre["values"]}
    m10_assign = dict(aclaim["assignments"])
    # Force `other` onto `dead_load`'s physical VGPR BEFORE s_waitcnt vmcnt(0)!
    m10_assign[by_name_async["other"]] = m10_assign[by_name_async["dead_load"]]
    m10_phys = _rewrite_phys_from_assignments(apre, m10_assign)
    v10, s10, a10 = _recompute_alloc_counts(apre, m10_assign)
    m10_claim = {**aclaim, "assignments": m10_assign, "vgpr_allocated": v10, "sgpr_allocated": s10, "agpr_allocated": a10}
    record(
        "regalloc_async_load_overwrite",
        "Overwrite unwaited async buffer_load_dword destination before s_waitcnt vmcnt(0)",
        validate_regalloc_raw(apre, m10_phys, m10_claim, allow_inserted_nops=False),
        ("ASYNC_LOAD_OVERWRITE",),
    )

    # 11. regalloc_forged_resource_stats: under-report vgpr_allocated in claim.
    m11_claim = dict(vadd_claim)
    m11_claim["vgpr_allocated"] = max(0, int(vadd_claim["vgpr_allocated"]) - 1)
    record(
        "regalloc_forged_resource_stats",
        "Under-report allocated VGPR count in allocation resource summary",
        validate_regalloc_raw(vadd_pre, vadd_phys, m11_claim, allow_inserted_nops=True),
        ("RESOURCE_ALLOCATED_MISMATCH",),
    )

    # 12. regalloc_async_saturation_16_overwrite: 16 unwaited ds_reads (saturating lgkmcnt cap=15),
    #     then overwrite the FIRST unwaited load before s_waitcnt lgkmcnt(0).
    def sat_body(b: Builder) -> None:
        buf = b.alloc_lds("buf", 1024)
        rsrc = b.make_buffer_rsrc("rsrc", b.kernarg, 1024)
        loads = [b.v(f"ld{i}") for i in range(16)]
        for i in range(16):
            b.ds_read(loads[i], b.tid_x, buf, bytes_width=4, offset=i * 4)
        clobber = b.v("clobber")
        b.emit("v_mov_b32", dsts=[clobber], srcs=[7])
        b.wait_queue("lgkmcnt", 0)
        b.buffer_store(clobber, b.tid_x, rsrc)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    sat_k = compile(KernelDef("sat_async_mut", Args(), sat_body, wgsize=64, target="gfx942"))
    sat_pre, _, sat_claim = extract_regalloc_triple(sat_k)
    by_name_sat = {v["name"]: int(v["id"]) for v in sat_pre["values"]}
    m12_assign = dict(sat_claim["assignments"])
    m12_assign[by_name_sat["clobber"]] = m12_assign[by_name_sat["ld0"]]
    m12_phys = _rewrite_phys_from_assignments(sat_pre, m12_assign)
    v12, s12, a12 = _recompute_alloc_counts(sat_pre, m12_assign)
    m12_claim = {**sat_claim, "assignments": m12_assign, "vgpr_allocated": v12, "sgpr_allocated": s12, "agpr_allocated": a12}
    record(
        "regalloc_async_saturation_16_overwrite",
        "Overwrite oldest of 16 unwaited ds_read_b32 destinations past lgkmcnt saturation cap (15)",
        validate_regalloc_raw(sat_pre, m12_phys, m12_claim, allow_inserted_nops=False),
        ("ASYNC_LOAD_OVERWRITE",),
    )

    # 13. regalloc_explicit_phys_clobber: clobber an explicit Operand::Phys register live between def and use.
    def phys_body(b: Builder) -> None:
        rsrc = b.make_buffer_rsrc("rsrc", b.kernarg, 1024)
        tmp = b.v("tmp")
        out = b.v("out")
        p_v10 = {"Phys": {"file": "V", "start": 10, "count": 1}}
        # Build via virtual IR directly below; here compile a skeleton and inject explicit Phys def/use.
        b.emit("v_mov_b32", dsts=[tmp], srcs=[1])
        b.emit("v_add_u32", dsts=[out], srcs=[tmp, b.tid_x])
        b.buffer_store(out, b.tid_x, rsrc)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    phys_k = compile(KernelDef("phys_mut", Args(), phys_body, wgsize=64, target="gfx942"))
    ppre, _, pclaim = extract_regalloc_triple(phys_k)
    by_name_phys = {v["name"]: int(v["id"]) for v in ppre["values"]}
    # Insert explicit Phys v10 def before `v_mov_b32 tmp, 1` and explicit Phys v10 use after it, then assign tmp -> v10.
    ppre_mut = copy.deepcopy(ppre)
    mov_idx = next(i for i, ins in enumerate(ppre_mut["instrs"]) if ins["mnemonic"] == "v_mov_b32")
    p_v10 = {"Phys": {"file": "V", "start": 10, "count": 1}}
    ins_def = copy.deepcopy(ppre_mut["instrs"][mov_idx])
    ins_def.update({"mnemonic": "v_mov_b32", "label": None, "dsts": [p_v10], "srcs": [{"Int": 99}], "mods": []})
    ins_use = copy.deepcopy(ppre_mut["instrs"][mov_idx])
    ins_use.update(
        {
            "mnemonic": "v_add_u32",
            "label": None,
            "dsts": [{"Virt": by_name_phys["out"]}],
            "srcs": [p_v10, {"Virt": by_name_phys["tmp"]}],
            "mods": [],
        }
    )
    ppre_mut["instrs"].insert(mov_idx, ins_def)
    ppre_mut["instrs"].insert(mov_idx + 2, ins_use)
    m13_assign = dict(pclaim["assignments"])
    m13_assign[by_name_phys["tmp"]] = 10
    m13_phys = _rewrite_phys_from_assignments(ppre_mut, m13_assign)
    v13, s13, a13 = _recompute_alloc_counts(ppre_mut, m13_assign)
    m13_claim = {**pclaim, "assignments": m13_assign, "vgpr_allocated": max(v13, 11), "sgpr_allocated": s13, "agpr_allocated": a13}
    record(
        "regalloc_explicit_phys_clobber",
        "Assign virtual `tmp` to explicit Phys v10 live across `tmp`'s definition",
        validate_regalloc_raw(ppre_mut, m13_phys, m13_claim, allow_inserted_nops=False),
        ("EXPLICIT_PHYS_CONFLICT",),
    )

    # 14. regalloc_rmw_bitset_clobber: alias a live value with the destination of RMW `s_bitset0_b32`.
    def rmw_body(b: Builder) -> None:
        rsrc = b.make_buffer_rsrc("rsrc", b.kernarg, 1024)
        s_acc = b.s("s_acc")
        s_other = b.s("s_other")
        out = b.v("out")
        b.emit("s_mov_b32", dsts=[s_acc], srcs=[7])
        b.emit("s_mov_b32", dsts=[s_other], srcs=[3])
        b.emit("s_bitset0_b32", dsts=[s_acc], srcs=[0])
        b.emit("v_mov_b32", dsts=[out], srcs=[s_acc])
        b.emit("v_add_u32", dsts=[out], srcs=[out, s_other])
        b.buffer_store(out, b.tid_x, rsrc)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    rmw_k = compile(KernelDef("rmw_mut", Args(), rmw_body, wgsize=64, target="gfx942"))
    rpre, _, rclaim = extract_regalloc_triple(rmw_k)
    by_name_rmw = {v["name"]: int(v["id"]) for v in rpre["values"]}
    m14_assign = dict(rclaim["assignments"])
    m14_assign[by_name_rmw["s_other"]] = m14_assign[by_name_rmw["s_acc"]]
    m14_phys = _rewrite_phys_from_assignments(rpre, m14_assign)
    v14, s14, a14 = _recompute_alloc_counts(rpre, m14_assign)
    m14_claim = {**rclaim, "assignments": m14_assign, "vgpr_allocated": v14, "sgpr_allocated": s14, "agpr_allocated": a14}
    record(
        "regalloc_rmw_bitset_clobber",
        "Alias `s_other` with RMW destination `s_acc` across `s_bitset0_b32`",
        validate_regalloc_raw(rpre, m14_phys, m14_claim, allow_inserted_nops=False),
        ("LIVE_OVERLAP",),
    )

    return results
