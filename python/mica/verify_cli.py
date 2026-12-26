"""Formal verification runner and CLI (`uv run mica verify ...`).

Exit codes:
- 0: All requested verification obligations succeeded (`PROVED` / `CHECKED`).
- 1: One or more verification checks `FAILED` (violation, counterexample, tamper, or policy error).
- 2: Tooling `UNAVAILABLE`, solver `TIMEOUT` / `UNKNOWN`, `UNSUPPORTED`, or invalid CLI input.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from mica.layout import Layout, Swizzle, SwizzledLayout, analyze_lds_banks
from mica.verify_address import (
    SUPPORTED_KERNELS as ADDRESS_KERNELS,
    SUPPORTED_TARGETS,
    _verify_address,
)
from mica.verify_artifact import (
    SCHEMA_VERSION,
    KernelProof,
    ProofSurface,
    build_proof_artifact,
    compute_spec_sha256,
    compute_verifier_sha256,
    default_repo_root,
    ensure_repo_on_syspath,
    kernel_targets,
    lean_inventory_errors,
    load_proof_artifact,
    save_proof_artifact,
    verify_proof_artifact_binding,
)
from mica.verify_regalloc import (
    SUPPORTED_KERNELS as REGALLOC_KERNELS,
    _verify_regalloc,
)

TRUSTED_LEAN_ASSUMPTIONS: tuple[str, ...] = (
    "Lean 4 kernel (`v4.37.1`) type checker and standard axioms `{propext, Classical.choice, Quot.sound}` are sound.",
    "Locked theorem signatures in `formal/lean/Mica/SpecLock.lean` match intended mathematical specifications.",
)

TRUSTED_LAYOUT_ASSUMPTIONS: tuple[str, ...] = (
    "Lean 4 certificate checker `mica-layout-check` compiles predicates proved sound in `Mica.Layout` and `Mica.Swizzle`.",
    "LDS bank model assumes 4-byte bank width, contiguous lane phases, exact dword broadcast deduplication, and no cross-wave bank interference.",
)


def _find_lean_dir(repo_root: Path) -> Path:
    return repo_root / "formal" / "lean"


def _find_layout_checker_bin(repo_root: Path) -> Path:
    return _find_lean_dir(repo_root) / ".lake" / "build" / "bin" / "mica-layout-check"


def verify_lean_proofs(
    *,
    repo_root: str | Path | None = None,
    build: bool = True,
) -> dict[str, Any]:
    """Builds Lean 4 proofs and runs kernel theorem-lock & axiom audit (`Mica/AuditAxioms.lean`)."""
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    lean_dir = _find_lean_dir(root)
    spec_sha = compute_spec_sha256(root)
    verifier_sha = compute_verifier_sha256(root)
    required_doc = json.loads((root / "formal" / "specs" / "required_theorems.json").read_text(encoding="utf-8"))
    required_theorems: list[str] = list(required_doc["required_theorems"])

    lake_bin = shutil.which("lake")
    if lake_bin is None:
        return build_proof_artifact(
            kind="lean4_theorems",
            target="target-independent",
            kernel_symbol="mica_formal_lean",
            proof_backend="lean4",
            status="UNAVAILABLE",
            preconditions=["Lean 4 toolchain matching formal/lean/lean-toolchain installed"],
            preconditions_satisfiable=None,
            trusted_assumptions=TRUSTED_LEAN_ASSUMPTIONS,
            proved_properties=[],
            unsupported_properties=[],
            counterexamples=[{"kind": "tool_unavailable", "message": "`lake` not found on PATH"}],
            proof_artifact_location="formal/lean/Mica/AuditAxioms.lean",
            coverage={
                "ir_verified": False,
                "host_only": False,
                "total_obligations": len(required_theorems),
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
            },
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            spec_sha256=spec_sha,
            verifier_sha256=verifier_sha,
            repo_root=root,
        )

    toolchain = (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()

    if build:
        proc_build = subprocess.run(
            [lake_bin, "build"],
            cwd=lean_dir,
            text=True,
            capture_output=True,
        )
        if proc_build.returncode != 0:
            return build_proof_artifact(
                kind="lean4_theorems",
                target="target-independent",
                kernel_symbol="mica_formal_lean",
                proof_backend=f"lean4:{toolchain}",
                status="FAILED",
                preconditions=[f"lean-toolchain == {toolchain}"],
                preconditions_satisfiable=True,
                trusted_assumptions=TRUSTED_LEAN_ASSUMPTIONS,
                proved_properties=[],
                unsupported_properties=[],
                counterexamples=[
                    {
                        "kind": "lean_build_failed",
                        "returncode": proc_build.returncode,
                        "stderr": proc_build.stderr.strip(),
                        "stdout": proc_build.stdout.strip(),
                    }
                ],
                proof_artifact_location="formal/lean/",
                coverage={
                    "ir_verified": False,
                    "host_only": False,
                    "total_obligations": len(required_theorems),
                    "proved_obligations": 0,
                    "checked_obligations": 0,
                    "unsupported_obligations": 0,
                },
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                spec_sha256=spec_sha,
                verifier_sha256=verifier_sha,
                repo_root=root,
            )

    proc_audit = subprocess.run(
        [lake_bin, "env", "lean", "Mica/AuditAxioms.lean"],
        cwd=lean_dir,
        text=True,
        capture_output=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc_audit.returncode != 0:
        return build_proof_artifact(
            kind="lean4_theorems",
            target="target-independent",
            kernel_symbol="mica_formal_lean",
            proof_backend=f"lean4:{toolchain}",
            status="FAILED",
            preconditions=[f"lean-toolchain == {toolchain}"],
            preconditions_satisfiable=True,
            trusted_assumptions=TRUSTED_LEAN_ASSUMPTIONS,
            proved_properties=[],
            unsupported_properties=[],
            counterexamples=[
                {
                    "kind": "lean_axiom_audit_failed",
                    "returncode": proc_audit.returncode,
                    "stderr": proc_audit.stderr.strip(),
                    "stdout": proc_audit.stdout.strip(),
                }
            ],
            proof_artifact_location="formal/lean/Mica/AuditAxioms.lean",
            coverage={
                "ir_verified": False,
                "host_only": False,
                "total_obligations": len(required_theorems),
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
            },
            elapsed_ms=elapsed_ms,
            spec_sha256=spec_sha,
            verifier_sha256=verifier_sha,
            repo_root=root,
        )

    # Parse JSON emitted by AuditAxioms.lean.
    audit_json: dict[str, Any] | None = None
    stdout_text = proc_audit.stdout.strip()
    try:
        audit_json = json.loads(stdout_text)
    except json.JSONDecodeError:
        start = stdout_text.find("{")
        end = stdout_text.rfind("}")
        if start != -1 and end > start:
            try:
                audit_json = json.loads(stdout_text[start : end + 1])
            except json.JSONDecodeError:
                audit_json = None

    if not isinstance(audit_json, dict) or audit_json.get("status") != "ok":
        return build_proof_artifact(
            kind="lean4_theorems",
            target="target-independent",
            kernel_symbol="mica_formal_lean",
            proof_backend=f"lean4:{toolchain}",
            status="FAILED",
            preconditions=[f"lean-toolchain == {toolchain}"],
            preconditions_satisfiable=True,
            trusted_assumptions=TRUSTED_LEAN_ASSUMPTIONS,
            proved_properties=[],
            unsupported_properties=[],
            counterexamples=[{"kind": "lean_audit_parse_error", "stdout": stdout_text}],
            proof_artifact_location="formal/lean/Mica/AuditAxioms.lean",
            coverage={
                "ir_verified": False,
                "host_only": False,
                "total_obligations": len(required_theorems),
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
            },
            elapsed_ms=elapsed_ms,
            spec_sha256=spec_sha,
            verifier_sha256=verifier_sha,
            repo_root=root,
        )

    allowed = set(required_doc["allowed_axioms"])
    audited_rows = {
        row["name"]: row for row in audit_json.get("theorems", [])
        if isinstance(row, dict) and isinstance(row.get("name"), str)
    }
    violations = [
        {"kind": "lean_inventory_mismatch", "error": error}
        for error in lean_inventory_errors(audit_json, required_doc)
    ]
    proved_props: list[dict[str, Any]] = []
    for name in required_theorems:
        row = audited_rows.get(name)
        if row is None:
            violations.append({"kind": "missing_theorem", "theorem": name})
            continue
        axioms = list(row.get("axioms", []))
        disallowed = [a for a in axioms if a not in allowed]
        if disallowed or row.get("spec_locked") is not True or row.get("kind") != "theorem":
            violations.append(
                {
                    "kind": "policy_violation",
                    "theorem": name,
                    "disallowed_axioms": disallowed,
                    "spec_locked": row.get("spec_locked", False),
                }
            )
            continue
        proved_props.append(
            {
                "id": name,
                "domain": name.split(".")[1].lower() if "." in name else "lean",
                "statement": f"Lean 4 machine-checked theorem `{name}` (axioms={axioms}, spec_locked=true)",
                "status": "PROVED",
                "backend": f"lean4:{toolchain}",
                "theorem_or_query": name,
                "axioms": axioms,
            }
        )

    status = "PROVED" if not violations and len(proved_props) == len(required_theorems) else "FAILED"
    lean_sources = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted((lean_dir / "Mica").glob("*.lean"))
    }
    return build_proof_artifact(
        kind="lean4_theorems",
        target="target-independent",
        kernel_symbol="mica_formal_lean",
        proof_backend=f"lean4:{toolchain}",
        status=status,
        preconditions=[
            f"lean-toolchain == {toolchain}",
            f"allowed_axioms == {sorted(allowed)}",
        ],
        preconditions_satisfiable=True,
        trusted_assumptions=TRUSTED_LEAN_ASSUMPTIONS,
        proved_properties=proved_props,
        unsupported_properties=[],
        counterexamples=violations,
        proof_artifact_location="formal/lean/Mica/AuditAxioms.lean",
        coverage={
            "ir_verified": False,
            "host_only": False,
            "total_obligations": len(required_theorems),
            "proved_obligations": len(proved_props),
            "checked_obligations": 0,
            "unsupported_obligations": 0,
        },
        elapsed_ms=elapsed_ms,
        ir=lean_sources,
        spec_sha256=spec_sha,
        verifier_sha256=verifier_sha,
        repo_root=root,
    )


def run_lean_layout_check(
    spec: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Invokes the compiled Lean `mica-layout-check` binary on a JSON layout/swizzle/bank spec."""
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    checker_bin = _find_layout_checker_bin(root)
    if not checker_bin.is_file():
        return 2, {"status": "UNAVAILABLE", "error": f"missing Lean checker binary: {checker_bin}"}
    proc = subprocess.run(
        [str(checker_bin)],
        input=json.dumps(spec),
        text=True,
        capture_output=True,
    )
    raw = proc.stdout.strip() or proc.stderr.strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"raw_output": raw}
    return proc.returncode, parsed


def run_lean_layout_batch(
    specs: Sequence[Mapping[str, Any]], *, repo_root: str | Path | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    """Check a sequence in one Lean process. Missing or malformed results fail the entire batch."""
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    checker = _find_layout_checker_bin(root)
    try:
        proc = subprocess.run([str(checker), "--batch"], input=json.dumps(specs), text=True, capture_output=True)
        rows = json.loads(proc.stdout)
        if proc.returncode or not isinstance(rows, list) or len(rows) != len(specs):
            raise ValueError("Lean layout result count mismatch")
        results = []
        for row in rows:
            code, detail = row["code"], row["detail"]
            if type(code) is not int or code not in (0, 1, 2) or detail["valid"] is not (code == 0):
                raise ValueError("invalid Lean layout result")
            results.append((code, detail))
        return results
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [(2, {"valid": False, "error": str(exc)}) for _ in specs]


def verify_layout_bridge(
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Bridges live `python/mica/layout.py` and `gemm_v3` swizzle outputs to Lean `mica-layout-check`."""
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    spec_sha = compute_spec_sha256(root)
    verifier_sha = compute_verifier_sha256(root)
    checker_bin = _find_layout_checker_bin(root)

    if not checker_bin.is_file():
        return build_proof_artifact(
            kind="layout_certificate_bridge",
            target="target-independent",
            kernel_symbol="mica_layout_swizzle",
            proof_backend="lean4:mica-layout-check",
            status="UNAVAILABLE",
            preconditions=["compiled Lean checker `formal/lean/.lake/build/bin/mica-layout-check` present"],
            preconditions_satisfiable=None,
            trusted_assumptions=TRUSTED_LAYOUT_ASSUMPTIONS,
            proved_properties=[],
            unsupported_properties=[],
            counterexamples=[{"kind": "tool_unavailable", "message": f"missing {checker_bin}"}],
            proof_artifact_location="formal/lean/Mica/LayoutCheckCli.lean",
            coverage={
                "ir_verified": False,
                "host_only": False,
                "total_obligations": 0,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
            },
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            spec_sha256=spec_sha,
            verifier_sha256=verifier_sha,
            repo_root=root,
        )

    cases: list[tuple[str, dict[str, Any], bool]] = []
    ensure_repo_on_syspath(root)
    from kernels.gemm_v3_swizzle_db import _SWIZZLE as GEMM_V3_SWIZZLE
    from kernels.gemm_v3_swizzle_db import verify_gemm_lds_swizzle

    # 1. Historical span counterexample: Layout.row_major(2), Swizzle(1, 3, 1), elem_bytes=2 -> bytes_required == 12.
    sl_span12 = SwizzledLayout(Layout.row_major(2), Swizzle(1, 3, 1), elem_bytes=2)
    cases.append(("historical_span_12", sl_span12.to_certificate_spec(), True))

    # 2. Overlapping non-involution swizzle: Swizzle(2, 1, 2) with 2-byte elements.
    sl_overlap = SwizzledLayout(Layout.row_major(4, 4), Swizzle(2, 1, 2), elem_bytes=2)
    assert not sl_overlap.swizzle.is_involution()
    cases.append(("overlapping_bijective_swizzle", sl_overlap.to_certificate_spec(), True))

    # 3. GEMM v3 actual tile swizzle: Swizzle(4, 3, 7) on 16x64 BF16 tile.
    sl_v3 = SwizzledLayout(Layout.row_major(16, 64), GEMM_V3_SWIZZLE, elem_bytes=2)
    assert sl_v3.swizzle.is_involution()
    cases.append(("gemm_v3_tile_swizzle", sl_v3.to_certificate_spec(), True))

    # 4. Padded 2D layout.
    padded = Layout.row_major(8, 16).padded(4)
    cases.append(
        (
            "padded_2d_layout",
            {
                "mode": "layout",
                "shape": list(padded.shape),
                "stride": list(padded.stride),
                "elem_bytes": 2,
                "expected_size": padded.size(),
                "expected_cosize": padded.cosize(),
            },
            True,
        )
    )

    # 5. LDS bank conflict model on gfx942 (32 banks) and gfx950 (64 banks) for gemm_v3 swizzled & unswizzled.
    for banks, label in ((32, "gfx942"), (64, "gfx950")):
        for sw_flag, suffix in ((True, "swizzled"), (False, "unswizzled")):
            py_rep = verify_gemm_lds_swizzle(banks=banks, swizzle=sw_flag)
            raw_sub0 = [(tid % 16) * 128 + (tid // 16 % 4) * 8 for tid in range(256)]
            offs = [GEMM_V3_SWIZZLE(x) for x in raw_sub0] if sw_flag else raw_sub0
            py_sub0 = analyze_lds_banks(offs, banks=banks, access_bytes=8, phase_lanes=banks)
            assert py_sub0.max_way_conflict == py_rep.max_way_conflict
            cases.append(
                (
                    f"lds_banks_{label}_{suffix}",
                    {
                        "mode": "lds_banks",
                        "byte_offsets": offs,
                        "banks": banks,
                        "access_bytes": 8,
                        "phase_lanes": banks,
                        "expected_max_way": py_sub0.max_way_conflict,
                    },
                    True,
                )
            )

    # 6. Negative controls rejected by Lean checker: Swizzle(1, 1, 1) bit erasure & aliased zero-stride.
    cases.append(
        (
            "negative_swizzle_1_1_1_bit_erasure",
            {
                "mode": "swizzled_layout",
                "shape": [4],
                "stride": [1],
                "bits": 1,
                "base": 1,
                "shift": 1,
                "elem_bytes": 2,
                "expected_bytes_required": 8,
                "sample_coords": [],
            },
            False,
        )
    )
    cases.append(
        (
            "negative_zero_stride_alias",
            {
                "mode": "swizzled_layout",
                "shape": [2],
                "stride": [0],
                "bits": 1,
                "base": 3,
                "shift": 1,
                "elem_bytes": 2,
                "expected_bytes_required": 4,
                "sample_coords": [],
            },
            False,
        )
    )
    cases.append(
        (
            "negative_misaligned_lds_offset",
            {
                "mode": "lds_banks",
                "byte_offsets": [0, 2],
                "banks": 32,
                "access_bytes": 4,
                "phase_lanes": 32,
                "expected_max_way": 1,
            },
            False,
        )
    )

    proved_props: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    results = run_lean_layout_batch([spec for _, spec, _ in cases], repo_root=root)
    for (cid, spec, expect_valid), (rc, out) in zip(cases, results, strict=True):
        ok = rc == (0 if expect_valid else 1)
        if ok:
            proved_props.append(
                {
                    "id": f"layout_bridge_{cid}",
                    "domain": "layout_bridge",
                    "statement": f"Lean checker verified Python layout case `{cid}` (expect_valid={expect_valid})",
                    "status": "CHECKED",
                    "backend": "lean4:mica-layout-check",
                    "theorem_or_query": f"mica-layout-check:{spec['mode']}",
                }
            )
        else:
            failures.append(
                {
                    "case_id": cid,
                    "expect_valid": expect_valid,
                    "returncode": rc,
                    "output": out,
                }
            )

    status = "CHECKED" if not failures else "FAILED"
    layout_src = (root / "python" / "mica" / "layout.py").read_text(encoding="utf-8")
    return build_proof_artifact(
        kind="layout_certificate_bridge",
        target="target-independent",
        kernel_symbol="mica_layout_swizzle",
        proof_backend="lean4:mica-layout-check",
        status=status,
        preconditions=[
            "Python layout/swizzle specs serialized from live `mica.layout` objects",
            "Lean binary `mica-layout-check` built from verified `Mica.Layout` and `Mica.Swizzle`",
        ],
        preconditions_satisfiable=True,
        trusted_assumptions=TRUSTED_LAYOUT_ASSUMPTIONS,
        proved_properties=proved_props,
        unsupported_properties=[],
        counterexamples=failures,
        proof_artifact_location="formal/lean/Mica/LayoutCheckCli.lean",
        coverage={
            "ir_verified": False,
            "host_only": False,
            "total_obligations": len(cases),
            "proved_obligations": 0,
            "checked_obligations": len(proved_props),
            "unsupported_obligations": 0,
        },
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        ir={"layout_py_source": layout_src, "cases": [c[1] for c in cases]},
        spec_sha256=spec_sha,
        verifier_sha256=verifier_sha,
        repo_root=root,
    )


def verify_certificate_file(
    cert_path: str | Path,
    *,
    kernel_key: str | None = None,
    target: str | None = None,
    repo_root: str | Path | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Recomputes live artifact digests and verifies a saved `mica.proof.v1` JSON certificate."""
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    cert = load_proof_artifact(cert_path)
    if not isinstance(cert, dict) or not isinstance(cert.get("input_artifact"), dict):
        return False, ["missing certificate input_artifact"], {}
    kind = cert["input_artifact"].get("kind")
    eff_target = target or cert.get("target")
    if kernel_key is None or eff_target not in SUPPORTED_TARGETS:
        return False, ["--kernel and a supported target are required for live verification"], cert
    surface = ProofSurface.read(root)
    run = KernelProof(surface, kernel_key, eff_target)
    if kind == "kernel_address_safety":
        fresh = _verify_address(run, timeout_ms=15000)
    elif kind == "regalloc_translation_validation":
        want_z3 = "z3" in str(cert.get("proof_backend", "")).lower()
        fresh = _verify_regalloc(run, z3_crosscheck=want_z3, timeout_ms=15000)
    else:
        return False, [f"unsupported certificate kind {kind!r} for --check-cert"], cert
    if fresh["status"] not in ("PROVED", "CHECKED"):
        return False, [f"live re-verification returned {fresh['status']}"], cert

    _, reasons = verify_proof_artifact_binding(
        cert, live_inputs=run.live_inputs, expected_spec_sha256=surface.spec,
        expected_verifier_sha256=surface.verifier, expected_kernel_symbol=fresh["kernel_symbol"],
        expected_kind=kind,
    )
    # Timings and satisfying witnesses can differ between solver runs.
    for field in ("proof_backend", "status", "trusted_assumptions", "coverage", "input_artifact"):
        if cert.get(field) != fresh[field]:
            reasons.append(f"{field} differs from live verification")

    def properties(proof):
        return [{k: v for k, v in prop.items() if k != "elapsed_ms"}
                for prop in proof["proved_properties"]]

    if not reasons and properties(cert) != properties(fresh):
        reasons.append("proved_properties differ from live verification")
    return not reasons, reasons, cert


def _verify_pair(task):
    run, address, regalloc, z3_crosscheck, timeout_ms = task
    addr = _verify_address(run, timeout_ms=timeout_ms) if address else None
    reg = _verify_regalloc(run, z3_crosscheck=z3_crosscheck, timeout_ms=timeout_ms) if regalloc else None
    return (run.target, run.key), (addr, reg)


def _kernel_artifacts(surface, targets, address, regalloc, *, jobs, z3_crosscheck, timeout_ms):
    tasks = [
        (KernelProof(surface, key, target), key in address, key in regalloc, z3_crosscheck, timeout_ms)
        for target in targets for key in dict.fromkeys([*address, *regalloc]) if target in kernel_targets(key)
    ]
    if jobs > 1 and len(tasks) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        # Each solver has its own Z3 context. Never fork a process holding live solver state.
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            pairs = dict(pool.map(_verify_pair, tasks))
    else:
        pairs = dict(map(_verify_pair, tasks))
    return [pairs[target, key][index] for index, keys in enumerate((address, regalloc))
            for target in targets for key in keys if target in kernel_targets(key)]


def _classify_exit_code(statuses: Sequence[str]) -> int:
    if not statuses:
        return 2
    if any(s == "FAILED" for s in statuses):
        return 1
    if any(s in ("UNKNOWN", "UNSUPPORTED", "TIMEOUT", "UNAVAILABLE") for s in statuses):
        return 2
    if all(s in ("PROVED", "CHECKED") for s in statuses):
        return 0
    return 2


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `mica verify ...`."""
    raw_argv = sys.argv[1:] if argv is None else argv
    if raw_argv and raw_argv[0] == "verify":
        raw_argv = raw_argv[1:]

    parser = argparse.ArgumentParser(
        prog="mica verify",
        description="Run MICA formal verification (Lean 4 proofs, Layout bridge, Z3 BitVec address safety, Rust regalloc validation).",
    )
    parser.add_argument("--all", action="store_true", help="Run all verification suites across gfx942 and gfx950")
    parser.add_argument("--lean", action="store_true", help="Build and audit Lean 4 theorems and axioms")
    parser.add_argument("--layout", action="store_true", help="Run Lean layout/swizzle/LDS certificate bridge")
    parser.add_argument("--address", action="store_true", help="Run Z3 BitVec address safety proofs")
    parser.add_argument("--regalloc", action="store_true", help="Run independent Rust regalloc translation validation")
    parser.add_argument(
        "--kernel",
        choices=list(REGALLOC_KERNELS),
        default=None,
        help="Restrict address/regalloc verification (or --check-cert) to one kernel",
    )
    parser.add_argument(
        "--target",
        choices=list(SUPPORTED_TARGETS),
        default=None,
        help="Restrict address/regalloc verification to one target architecture",
    )
    parser.add_argument(
        "--check-cert",
        type=Path,
        default=None,
        help="Verify an existing `mica.proof.v1` JSON certificate against live compiled artifacts",
    )
    parser.add_argument("--no-z3-regalloc", action="store_true", help="Skip optional Z3 regalloc cross-check")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                        help="Worker processes for independent kernel checks (default up to 4)")
    parser.add_argument("--timeout-ms", type=int, default=15000, help="Z3 solver timeout per query in milliseconds")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Write JSON report/certificate to path")
    args = parser.parse_args(raw_argv)
    if args.jobs <= 0 or args.timeout_ms <= 0:
        parser.error("--jobs and --timeout-ms must be positive")

    root = default_repo_root()

    if args.check_cert is not None:
        try:
            ok, reasons, cert = verify_certificate_file(
                args.check_cert,
                kernel_key=args.kernel,
                target=args.target,
                repo_root=root,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            msg = {"verified": False, "error": str(exc)}
            if args.json:
                print(json.dumps(msg, indent=2))
            else:
                print(f"error: {exc}", file=sys.stderr)
            return 2
        payload = {"verified": ok, "reasons": reasons, "kernel_symbol": cert.get("kernel_symbol"), "target": cert.get("target")}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            if ok:
                print(f"CHECKED certificate {args.check_cert}: {cert.get('kernel_symbol')} ({cert.get('target')})")
            else:
                print(f"FAILED certificate {args.check_cert}: " + "; ".join(reasons), file=sys.stderr)
        return 0 if ok else 1

    run_lean = args.all or args.lean
    run_layout = args.all or args.layout
    run_addr = args.all or args.address or (args.kernel is not None and not args.regalloc and args.kernel in ADDRESS_KERNELS)
    run_reg = args.all or args.regalloc or (args.kernel is not None and not args.address)

    if args.kernel and args.target and args.target not in kernel_targets(args.kernel):
        parser.error(f"{args.kernel} is unavailable on {args.target}")
    if args.kernel and run_addr and args.kernel not in ADDRESS_KERNELS:
        if args.address:
            parser.error(f"no address contract for {args.kernel}")
        run_addr = False
    if not any((run_lean, run_layout, run_addr, run_reg)):
        parser.print_help(sys.stderr)
        return 2

    targets = [args.target] if args.target else list(SUPPORTED_TARGETS)
    addr_kernels = [args.kernel] if args.kernel else list(ADDRESS_KERNELS)
    reg_kernels = [args.kernel] if args.kernel else list(REGALLOC_KERNELS)

    t0 = time.perf_counter()
    artifacts: list[dict[str, Any]] = []

    surface = ProofSurface.read(root)
    if run_lean:
        artifacts.append(verify_lean_proofs(repo_root=root, build=True))
    if run_layout:
        artifacts.append(verify_layout_bridge(repo_root=root))
    if run_addr or run_reg:
        artifacts.extend(_kernel_artifacts(
            surface, targets, addr_kernels if run_addr else [], reg_kernels if run_reg else [],
            jobs=args.jobs, z3_crosscheck=not args.no_z3_regalloc, timeout_ms=args.timeout_ms,
        ))
    if ProofSurface.read(root) != surface:
        print("verification sources changed during verification", file=sys.stderr)
        return 2

    statuses = [str(a["status"]) for a in artifacts]
    rc = _classify_exit_code(statuses)
    overall = (
        "PROVED"
        if all(s == "PROVED" for s in statuses)
        else ("CHECKED" if rc == 0 else ("FAILED" if rc == 1 else next(s for s in statuses if s not in ("PROVED", "CHECKED"))))
    )

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "bundle_kind": "mica_formal_verification_report",
        "overall_status": overall,
        "total_artifacts": len(artifacts),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "artifacts": artifacts,
    }

    if args.output is not None:
        if len(artifacts) == 1 and not args.all:
            save_proof_artifact(artifacts[0], args.output)
        else:
            save_proof_artifact(bundle, args.output)

    if args.json:
        print(json.dumps(artifacts[0] if len(artifacts) == 1 and not args.all else bundle, indent=2, sort_keys=True))
    else:
        for art in artifacts:
            cov = art["coverage"]
            print(
                f"[{art['status']:11s}] {art['input_artifact']['kind']:30s} "
                f"{art['kernel_symbol']:20s} ({art['target']:18s}) "
                f"proved={cov.get('proved_obligations', 0)} checked={cov.get('checked_obligations', 0)} "
                f"unsup={cov.get('unsupported_obligations', 0)} "
                f"{art.get('elapsed_ms', 0.0):.1f} ms"
            )
        print(f"\nOverall: {overall} ({len(artifacts)} artifacts, {bundle['elapsed_ms']:.1f} ms)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
