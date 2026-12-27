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
from mica.regalloc_check import cross_check_regalloc_with_z3
from mica.verify_artifact import (
    KernelProof,
    ProofSurface,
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
    "flash_attention_mfma",
    "paged_attention",
    "rmsnorm",
    "rope",
    "swiglu",
    "moe_topk_router",
    "splitk_reduce",
    "gemm_v5_splitk_reduce",
    "gemm_mxfp4",
    "gemm_v5_streamk",
    "gemm_v5_streamk_fixup",
)

SUPPORTED_TARGETS: tuple[str, ...] = ("gfx942", "gfx950")

TRUSTED_REGALLOC_ASSUMPTIONS: tuple[str, ...] = (
    "Independent Rust validator `crates/mica-verify` (no dependency on `crates/mica-passes`) is sound.",
    "Shared IR schema (`crates/mica-ir`) and CDNA ISA op classification table (`crates/mica-isa`) accurately describe operand roles and hardware limits.",
    "Lean 4 soundness theorems (`Mica.RegAlloc.*`) establish that accepted half-open intervals, bounds, alignment, pinned, physical, async, and rewrite checks imply non-interference.",
)


def _build_kernel_def(kernel_key: str, target: str, *, cfg: Any = None, **options: Any) -> KernelDef:
    ensure_repo_on_syspath()
    from kernels.decode_gemv import build_decode_gemv
    from kernels.flash_attention import FlashAttnMfmaConfig, build_flash_attention, build_flash_attention_mfma
    from kernels.gemm_v1_naive import build_gemm_v1_naive
    from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
    from kernels.gemm_v4_fp8_splitk import build_gemm_fp8_splitk, build_gemm_mxfp4_cdna4, build_splitk_reduce
    from kernels.gemm_v5_tiled import (
        GemmV5Config, build_gemm_v5_grouped, build_gemm_v5_splitk_reduce, build_gemm_v5_streamk,
        build_gemm_v5_streamk_fixup, build_gemm_v5_tiled,
    )
    from kernels.moe_topk_router import build_moe_topk_router
    from kernels.paged_attention import build_paged_attention, build_paged_attention_merge
    from kernels.rmsnorm import build_rmsnorm
    from kernels.rope import build_rope
    from kernels.swiglu import build_swiglu
    from kernels.vadd import build_vadd

    if kernel_key == "decode_gemv" and cfg is None and options.keys() <= {"dtype", "wgsize", "unroll", "eager_wait"}:
        return build_decode_gemv(target=target, **options)
    if kernel_key == "paged_attention" and cfg is None:
        builder = build_paged_attention_merge if options.pop("merge", False) else build_paged_attention
        return builder(target=target, **options)
    grouped = kernel_key == "gemm_v5" and options.pop("grouped", False)
    if options:
        raise ValueError(f"unsupported options for {kernel_key}: {sorted(options)}")
    if kernel_key in ("gemm_v5", "gemm_v5_streamk", "gemm_v5_streamk_fixup"):
        tile = GemmV5Config(target=target) if cfg is None else cfg
        if not isinstance(tile, GemmV5Config) or tile.target != target:
            raise ValueError("expected a GEMM v5 configuration matching the verification target")
        if grouped:
            return build_gemm_v5_grouped(tile)
        if kernel_key == "gemm_v5_streamk_fixup":
            return build_gemm_v5_streamk_fixup(tile.tile_m, tile.tile_n, target=target)
        return (build_gemm_v5_tiled if kernel_key == "gemm_v5" else build_gemm_v5_streamk)(tile)
    if cfg is not None:
        raise ValueError(f"{kernel_key} does not accept cfg")
    builders: dict[str, Callable[..., KernelDef]] = {
        "vadd": build_vadd,
        "gemm_v1": build_gemm_v1_naive,
        "gemm_v2": build_gemm_v2_lds_mfma,
        "gemm_v3": build_gemm_v3_swizzle_db,
        "gemm_v4": build_gemm_fp8_splitk,
        "gemm_v5_splitk_reduce": build_gemm_v5_splitk_reduce,
        "splitk_reduce": build_splitk_reduce,
        "gemm_mxfp4": build_gemm_mxfp4_cdna4,
        "flash_attention": build_flash_attention,
        "flash_attention_mfma": lambda *, target: build_flash_attention_mfma(FlashAttnMfmaConfig(target=target)),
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


def verify_kernel_regalloc(
    kernel_key: str,
    *,
    target: str = "gfx942",
    z3_crosscheck: bool = True,
    cfg: Any = None,
    timeout_ms: int = 10000,
    repo_root: str | Path | None = None,
    proof_artifact_location: str = "",
    **options: Any,
) -> dict[str, Any]:
    """Compiles a kernel and independently validates its register allocation, returning `mica.proof.v1`."""
    run = KernelProof(ProofSurface.read(repo_root), kernel_key, target.lower())
    if cfg is not None or options:
        run.compiled = compile(_build_kernel_def(kernel_key, run.target, cfg=cfg, **options))
    return _verify_regalloc(run, z3_crosscheck=z3_crosscheck, timeout_ms=timeout_ms,
                            proof_artifact_location=proof_artifact_location)


def _verify_regalloc(
    run: KernelProof, *, z3_crosscheck: bool, timeout_ms: int, proof_artifact_location: str = "",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    kernel_key, norm_target = run.key, run.target
    if norm_target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported target {norm_target!r}")
    if run.compiled is None:
        run.compiled = compile(_build_kernel_def(kernel_key, norm_target))
    compiled = run.compiled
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

    preconditions = [
        f"target == {norm_target}",
        f"wgsize == {phys['wgsize']}",
        "virtual_ir is post-wait-lowering IR before register allocation",
        "physical_ir allows only pure s_nop 0..=15 hazard insertions relative to virtual_ir",
    ]
    checked_count = sum(1 for p in props if p["status"] == "CHECKED")
    return run.artifact(
        kind="regalloc_translation_validation",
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
        args=phys["args"],
        compile_options={"insert_hazards": True, "verify_waits": True, "verify_regalloc": True},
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


def run_regalloc_mutation_suite(*, z3_crosscheck: bool = False) -> list[dict[str, Any]]:
    """Require the expected diagnostic for each independent allocation mutation."""
    results: list[dict[str, Any]] = []

    def validate(pre, phys, claim, **kwargs):
        report = validate_regalloc_raw(pre, phys, claim, **kwargs)
        if z3_crosscheck:
            report["cross_check"] = cross_check_regalloc_with_z3(pre, claim)
        return report

    def record(case_id: str, description: str, rep: Mapping[str, Any], expected_codes: Sequence[str]) -> None:
        codes = [str(v["code"]) for v in rep.get("violations", [])]
        caught = rep.get("status") == "FAILED" and any(c in expected_codes for c in codes)
        cross = rep.get("cross_check")
        if cross is not None:
            # The two physical-only mutations do not alter the virtual IR or allocation claim.
            physical_only = case_id in ("regalloc_file_mismatch", "regalloc_mutated_src_operand")
            caught &= cross["status"] == ("CHECKED" if physical_only else "FAILED")
        results.append(
            {
                "case_id": case_id,
                "description": description,
                "status": rep.get("status"),
                "violation_codes": codes,
                "expected_codes": list(expected_codes),
                "passed": caught,
                "cross_check": cross,
                "violations": rep.get("violations", []),
            }
        )

    # Base compiled kernel: vadd_f32 (real compiled virtual/physical triple).
    vadd_compiled = compile(_build_kernel_def("vadd", "gfx942"))
    vadd_pre, vadd_phys, vadd_claim = extract_regalloc_triple(vadd_compiled)
    assert validate(vadd_pre, vadd_phys, vadd_claim, allow_inserted_nops=True)["status"] == "CHECKED"

    # Base compiled kernel: gemm_v1_naive (has a K loop!).
    gemm1_compiled = compile(_build_kernel_def("gemm_v1", "gfx942"))
    gemm1_pre, gemm1_phys, gemm1_claim = extract_regalloc_triple(gemm1_compiled)
    assert validate(gemm1_pre, gemm1_phys, gemm1_claim, allow_inserted_nops=True)["status"] == "CHECKED"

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
        validate(vadd_pre, m1_phys, m1_claim, allow_inserted_nops=False),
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
        validate(vadd_pre, m2_phys, m2_claim, allow_inserted_nops=False),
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
        validate(vadd_pre, m3_phys, m3_claim, allow_inserted_nops=False),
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
        validate(vadd_pre, m4_phys, m4_claim, allow_inserted_nops=False),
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
        validate(vadd_pre, m5_phys, m5_claim, allow_inserted_nops=False),
        ("PHYS_RANGE_EXCEEDS_LIMIT",),
    )

    # 6. regalloc_file_mismatch: rewrite VGPR `out` to SGPR `s50` in physical IR.
    m6_phys = _rewrite_phys_from_assignments(vadd_pre, vadd_claim["assignments"], file_override={by_name_vadd["out"]: "S"})
    record(
        "regalloc_file_mismatch",
        "Change register file of VGPR `out` to SGPR in physical IR",
        validate(vadd_pre, m6_phys, vadd_claim, allow_inserted_nops=False),
        ("REG_FILE_MISMATCH", "OPERAND_REWRITE_MISMATCH"),
    )

    # 7. regalloc_missing_assignment: delete assignment entry for `out`.
    m7_assign = dict(vadd_claim["assignments"])
    del m7_assign[by_name_vadd["out"]]
    m7_claim = {**vadd_claim, "assignments": m7_assign}
    record(
        "regalloc_missing_assignment",
        "Delete physical assignment for virtual value `out`",
        validate(vadd_pre, vadd_phys, m7_claim, allow_inserted_nops=True),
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
        validate(vadd_pre, m8_phys, vadd_claim, allow_inserted_nops=True),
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
        validate(gemm1_pre, m9_phys, m9_claim, allow_inserted_nops=False),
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
        validate(apre, m10_phys, m10_claim, allow_inserted_nops=False),
        ("ASYNC_LOAD_OVERWRITE",),
    )

    # 11. regalloc_forged_resource_stats: under-report vgpr_allocated in claim.
    m11_claim = dict(vadd_claim)
    m11_claim["vgpr_allocated"] = max(0, int(vadd_claim["vgpr_allocated"]) - 1)
    record(
        "regalloc_forged_resource_stats",
        "Under-report allocated VGPR count in allocation resource summary",
        validate(vadd_pre, vadd_phys, m11_claim, allow_inserted_nops=True),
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
        validate(sat_pre, m12_phys, m12_claim, allow_inserted_nops=False),
        ("ASYNC_LOAD_OVERWRITE",),
    )

    # 13. regalloc_explicit_phys_clobber: clobber an explicit Operand::Phys register live between def and use.
    def phys_body(b: Builder) -> None:
        rsrc = b.make_buffer_rsrc("rsrc", b.kernarg, 1024)
        tmp = b.v("tmp")
        out = b.v("out")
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
        validate(ppre_mut, m13_phys, m13_claim, allow_inserted_nops=False),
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
        validate(rpre, m14_phys, m14_claim, allow_inserted_nops=False),
        ("LIVE_OVERLAP",),
    )

    # Register effects are easiest to isolate in short fragments of the compiled IR.
    def fragment(case_id, file, instructions, slots, expected):
        values = [dict(vadd_pre["values"][0], name=f"t{i}", id=i, file=file, dwords=1,
                       align=1, pinned=None, entry_live=False) for i in range(len(slots))]
        pre = dict(vadd_pre, values=values, instrs=[*instructions, vadd_pre["instrs"][-1]])
        assignment = dict(enumerate(slots))
        nv, ns, na = _recompute_alloc_counts(pre, assignment)
        claim = dict(assignments=assignment, vgpr_allocated=nv, sgpr_allocated=ns, agpr_allocated=na,
                     sgpr_peak_live=None, vgpr_peak_live=None, agpr_peak_live=None)
        phys = _rewrite_phys_from_assignments(pre, assignment)
        record(case_id, instructions[0]["mnemonic"], validate(pre, phys, claim), (expected,))

    def op(name, dst, *srcs, mods=()):
        return dict(vadd_pre["instrs"][0], mnemonic=name, dsts=[dst], srcs=list(srcs),
                    mods=list(mods), comment=None)

    x, y, z = ({"Virt": i} for i in range(3))
    zero = {"Int": 0}
    for kind, producer in (
        ("ds", op("ds_add_rtn_u32", x, y, z)),
        ("global", op("global_atomic_add_f32", x, y, z, {"Named": "off"}, mods=[{"Flag": "glc"}])),
    ):
        fragment(f"regalloc_{kind}_atomic_raw", "V", [producer, op("v_mov_b32", y, x)],
                 (0, 1, 2), "ASYNC_LOAD_UNWAITED_READ")
        fragment(f"regalloc_{kind}_atomic_waw", "V", [producer, op("v_mov_b32", x, zero)],
                 (0, 1, 2), "ASYNC_LOAD_OVERWRITE")
    for key, name, file in (("cmovk", "s_cmovk_i32", "S"), ("sr_fp8", "v_cvt_sr_fp8_f32", "V"),
                            ("dpp", "v_mov_b32_dpp", "V")):
        mov = "s_mov_b32" if file == "S" else "v_mov_b32"
        fragment(f"regalloc_rmw_{key}", file, [op(mov, x, zero), op(mov, y, zero), op(name, x, zero)],
                 (0, 0), "LIVE_OVERLAP")
    fragment("regalloc_uppercase_exec", "V", [
        op("v_mov_b32", x, zero), op("s_mov_b64", {"Named": "EXEC"}, {"Int": 1}),
        op("v_mov_b32", y, zero), op("v_mov_b32", x, zero),
    ], (0, 0), "LIVE_OVERLAP")
    fragment("regalloc_swap_second_dst", "V", [
        op("ds_read_b32", x, y), op("v_swap_b32", z, x),
    ], (0, 1, 2), "ASYNC_LOAD_OVERWRITE")
    fragment("regalloc_mfma_multiplicand_overlap", "V", [
        op("v_mfma_f32_16x16x16_bf16", x, y, z, zero),
    ], (0, 0, 1), "MATRIX_INPUT_OVERLAP")
    return results
