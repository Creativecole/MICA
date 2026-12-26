"""Replay address counterexamples and reject mutated IR, assignments, proofs and certificates."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from mica.verify_address import (
    check_preconditions_vacuity,
    run_negative_address_suite,
    verify_kernel_address_safety,
    verify_physical_ir_unsupported_check,
)
from mica.verify_artifact import (
    compute_spec_sha256,
    compute_verifier_sha256,
    default_repo_root,
    verify_proof_artifact_binding,
)
from mica.verify_regalloc import run_regalloc_mutation_suite


def run_lean_negative_controls(repo_root: Path) -> list[dict[str, Any]]:
    """Checks in isolated temp directories that Lean AuditAxioms rejects sorry, axiom, native_decide, and weakened statements."""
    lake_bin = shutil.which("lake")
    lean_dir = repo_root / "formal" / "lean"
    if lake_bin is None:
        return [{"case_id": "lean_negative_controls", "passed": False, "error": "`lake` not on PATH"}]

    # Keep these intentionally invalid declarations outside the proof library.
    snippet = """\
import Lean.Meta.ExprDefEq
import Lean.Util.CollectAxioms
import Lean.Elab.Tactic.Decide
import Mica.SpecLock
open Lean Meta Mica.RegAlloc

theorem badSorry : 1 = 2 := by sorry
axiom bogusAxiom : False
theorem badAxiom : 1 = 2 := False.elim bogusAxiom
theorem badNative : 1 + 1 = 2 := by native_decide
theorem weakened : True := trivial
def badValidShape (_ : List Nat) : Prop := False
def badCheckPhys (_ : List ValueSpec) (_ : Nat → Option Nat) (_ : Nat × RegFile × RegRange) : Bool := true
def badRadix (_ : List (Nat × Nat)) (_ : Nat) : Prop := True

#eval show MetaM Unit from do
  let env ← getEnv
  let allowed : List Name := [`propext, `Classical.choice, `Quot.sound]
  if (← collectAxioms ``badSorry).contains ``sorryAx then IO.println "lean_reject_sorry"
  if (← collectAxioms ``badAxiom).contains ``bogusAxiom then IO.println "lean_reject_custom_axiom"
  if (← collectAxioms ``badNative).any (fun ax => !allowed.contains ax && ax != ``sorryAx) then
    IO.println "lean_reject_native_decide"
  for (bad, lock, label) in [
      (``weakened, ``Mica.SpecLock.spec_Swizzle_swizzle_injective_of_ne, "lean_reject_weakened_spec"),
      (``badValidShape, ``Mica.SpecLock.lock_Layout_validShape, "lean_reject_modified_spec_def"),
      (``badCheckPhys, ``Mica.SpecLock.lock_RegAlloc_checkPhysBlock, "lean_reject_modified_phys_check"),
      (``badRadix, ``Mica.SpecLock.lock_Layout_radixSortedOk, "lean_reject_modified_radix")] do
    let some info := env.find? bad | throwError "missing negative control"
    let some actual := (if bad == ``weakened then some info.type else info.value?)
      | throwError "missing control body"
    let some expected := (env.find? lock).bind (·.value?) | throwError "missing locked spec"
    if !(← isDefEq actual expected) then
      IO.println label
"""

    results: list[dict[str, Any]] = []
    # Also test defense-in-depth source scanner directly on forbidden Lean constructs.
    from tools.check_proof_policy import _FORBIDDEN_LEAN_PATTERNS, _strip_lean_comments_and_strings

    for tag_name, sample in (
        ("lean_source_scan_sorry", "theorem t : 1 = 1 := by sorry"),
        ("lean_source_scan_native_decide", "theorem t : 1 = 1 := by native_decide"),
        ("lean_source_scan_axiom", "axiom bogus : False"),
    ):
        cleaned = _strip_lean_comments_and_strings(sample)
        matched = [t for t, pat in _FORBIDDEN_LEAN_PATTERNS if pat.search(cleaned)]
        results.append({"case_id": tag_name, "passed": len(matched) > 0, "matched": matched})
    with tempfile.TemporaryDirectory(prefix="mica-lean-neg-") as tmp:
        path = Path(tmp) / "Controls.lean"
        path.write_text(snippet, encoding="utf-8")
        proc = subprocess.run([lake_bin, "env", "lean", str(path)], cwd=lean_dir, text=True, capture_output=True)
        for cid in (
            "lean_reject_sorry", "lean_reject_custom_axiom", "lean_reject_native_decide",
            "lean_reject_weakened_spec", "lean_reject_modified_spec_def",
            "lean_reject_modified_phys_check", "lean_reject_modified_radix",
        ):
            passed = proc.returncode == 0 and proc.stdout.splitlines().count(cid) == 1
            results.append({
                "case_id": cid, "passed": passed,
                "error": None if passed else (proc.stderr or proc.stdout).strip(),
            })
    return results


def run_certificate_tamper_controls(repo_root: Path) -> list[dict[str, Any]]:
    """Verifies certificate tamper rejection across IR, asm, co, target, preconditions, spec, verifier, and status."""
    from mica.verify_address import _build_kernel_context, _import_z3

    z3_mod = _import_z3()
    if z3_mod is None:
        return [{"case_id": "cert_tamper", "passed": False, "error": "z3 unavailable"}]

    cert = verify_kernel_address_safety("vadd", target="gfx942", repo_root=repo_root)
    ctx = _build_kernel_context(z3_mod, "vadd", target="gfx942")
    spec_sha = compute_spec_sha256(repo_root)
    ver_sha = compute_verifier_sha256(repo_root)
    base_live = {
        "target": "gfx942",
        "ir": ctx.physical_program,
        "asm": ctx.compiled.asm,
        "co": ctx.compiled.emit_co(),
        "args": ctx.physical_program["args"],
        "compile_options": ctx.compile_options,
        "preconditions": ctx.precondition_texts,
    }
    ok_clean, reasons_clean = verify_proof_artifact_binding(
        cert, live_inputs=base_live, expected_spec_sha256=spec_sha, expected_verifier_sha256=ver_sha
    )
    assert ok_clean, f"clean certificate failed: {reasons_clean}"

    tamper_cases: list[tuple[str, dict[str, Any], dict[str, Any], str, str]] = [
        ("tamper_ir", cert, {**base_live, "ir": {**base_live["ir"], "wgsize": 128}}, spec_sha, ver_sha),
        ("tamper_asm", cert, {**base_live, "asm": base_live["asm"] + "\ts_nop 0\n"}, spec_sha, ver_sha),
        ("tamper_co", cert, {**base_live, "co": base_live["co"] + b"\x00"}, spec_sha, ver_sha),
        ("tamper_target", cert, {**base_live, "target": "gfx950"}, spec_sha, ver_sha),
        ("tamper_preconditions", cert, {**base_live, "preconditions": ["False"]}, spec_sha, ver_sha),
        ("tamper_compile_options", cert, {**base_live, "compile_options": {**base_live["compile_options"], "wgsize": 64}}, spec_sha, ver_sha),
        ("tamper_spec_sha", cert, base_live, "0" * 64, ver_sha),
        ("tamper_verifier_sha", cert, base_live, spec_sha, "f" * 64),
        ("tamper_forged_unknown_status", {**copy.deepcopy(cert), "status": "UNKNOWN"}, base_live, spec_sha, ver_sha),
        ("tamper_forged_conditional_status", {**copy.deepcopy(cert), "status": "CONDITIONAL"}, base_live, spec_sha, ver_sha),
        (
            "tamper_forged_backend_none_vacuous",
            {**copy.deepcopy(cert), "proof_backend": "none", "preconditions_satisfiable": None},
            base_live,
            spec_sha,
            ver_sha,
        ),
        ("tamper_vacuous_preconditions", {**copy.deepcopy(cert), "preconditions_satisfiable": False}, base_live, spec_sha, ver_sha),
    ]

    results: list[dict[str, Any]] = []
    for cid, c_doc, live, s_sha, v_sha in tamper_cases:
        ok, reasons = verify_proof_artifact_binding(
            c_doc, live_inputs=live, expected_spec_sha256=s_sha, expected_verifier_sha256=v_sha
        )
        results.append({"case_id": cid, "passed": (not ok and len(reasons) > 0), "reasons": reasons})
    return results


def run_fail_closed_controls() -> list[dict[str, Any]]:
    """Checks vacuous preconditions, unsupported opcodes, and contradictory/timeout failure modes."""
    results: list[dict[str, Any]] = []

    vac = check_preconditions_vacuity(lambda z3: [z3.Int("x") > 10, z3.Int("x") < 5])
    results.append({"case_id": "vacuous_preconditions_rejected", "passed": vac["status"] == "FAILED", "detail": vac})

    unsup_prog = {
        "name": "unknown_op_test",
        "target": "Gfx942",
        "wgsize": 64,
        "lds_bytes": 0,
        "args": [],
        "values": [],
        "instrs": [
            {
                "mnemonic": "v_mystery_unmodeled_op",
                "label": None,
                "dsts": [{"Phys": {"file": "V", "start": 1, "count": 1}}],
                "srcs": [{"Phys": {"file": "V", "start": 0, "count": 1}}],
                "mods": [],
            }
        ],
        "user_sgpr_count": 2,
        "workgroup_ids": [True, False, False],
    }
    unsup = verify_physical_ir_unsupported_check(unsup_prog)
    results.append({"case_id": "unsupported_opcode_rejected", "passed": unsup["status"] == "UNSUPPORTED", "detail": unsup})
    return results


def run_live_ir_adversarial_controls() -> list[dict[str, Any]]:
    """Change compiled IR and require a failed obligation or explicit unsupported result."""
    from mica.verify_address import _build_kernel_context, _execute_and_verify_program, _import_z3

    z3_mod = _import_z3()
    if z3_mod is None:
        return [{"case_id": "live_ir_adversarial", "passed": False, "error": "z3 unavailable"}]

    results: list[dict[str, Any]] = []

    def run_mut(case_id: str, kernel_key: str, mutate_fn: Any) -> None:
        ctx = _build_kernel_context(z3_mod, kernel_key, target="gfx942")
        mutate_fn(ctx.physical_program["instrs"])
        status, _, _, _, unsup, cxs, _ = _execute_and_verify_program(z3_mod, ctx, timeout_ms=15000)
        rejected = status in ("FAILED", "UNSUPPORTED")
        results.append(
            {
                "case_id": case_id,
                "kernel": kernel_key,
                "status": status,
                "unsupported_count": len(unsup),
                "counterexample_count": len(cxs),
                "passed": rejected,
            }
        )

    def _find_buf_srsrc(instrs: list[dict[str, Any]], mnem_prefix: str, nth: int = 0) -> int:
        found = 0
        for ins in instrs:
            if str(ins.get("mnemonic", "")).startswith(mnem_prefix):
                for op in ins.get("srcs", []):
                    if isinstance(op, dict) and "Phys" in op and op["Phys"]["file"] == "S" and op["Phys"]["count"] == 4:
                        if found == nth:
                            return int(op["Phys"]["start"])
                        found += 1
        raise RuntimeError(f"srsrc not found for {mnem_prefix} #{nth}")

    def mut_1a(instrs: list[dict[str, Any]]) -> None:
        rz = _find_buf_srsrc(instrs, "buffer_store_")
        st_idx = next(i for i, x in enumerate(instrs) if str(x.get("mnemonic", "")).startswith("buffer_store_"))
        instrs.insert(
            st_idx,
            {
                "mnemonic": "s_add_u32",
                "label": None,
                "dsts": [{"Phys": {"file": "S", "start": rz, "count": 1}}],
                "srcs": [{"Phys": {"file": "S", "start": rz, "count": 1}}, {"Int": 4}],
                "mods": [],
            },
        )

    def mut_1b(instrs: list[dict[str, Any]]) -> None:
        rx = _find_buf_srsrc(instrs, "buffer_load_", 0)
        rz = _find_buf_srsrc(instrs, "buffer_store_", 0)
        st_idx = next(i for i, x in enumerate(instrs) if str(x.get("mnemonic", "")).startswith("buffer_store_"))
        instrs.insert(
            st_idx,
            {
                "mnemonic": "s_mov_b32",
                "label": None,
                "dsts": [{"Phys": {"file": "S", "start": rz, "count": 1}}],
                "srcs": [{"Phys": {"file": "S", "start": rx, "count": 1}}],
                "mods": [],
            },
        )

    def mut_1c(instrs: list[dict[str, Any]]) -> None:
        ra = _find_buf_srsrc(instrs, "buffer_load_", 0)
        ld_idx = next(i for i, x in enumerate(instrs) if str(x.get("mnemonic", "")).startswith("buffer_load_"))
        instrs.insert(
            ld_idx,
            {
                "mnemonic": "s_add_u32",
                "label": None,
                "dsts": [{"Phys": {"file": "S", "start": ra, "count": 1}}],
                "srcs": [{"Phys": {"file": "S", "start": ra, "count": 1}}, {"Int": 16}],
                "mods": [],
            },
        )

    def mut_1d(instrs: list[dict[str, Any]]) -> None:
        addc_idx = next(i for i, x in enumerate(instrs) if x.get("mnemonic") == "s_addc_u32")
        instrs.insert(
            addc_idx,
            {
                "mnemonic": "s_add_u32",
                "label": None,
                "dsts": [{"Phys": {"file": "S", "start": 95, "count": 1}}],
                "srcs": [{"Int": 0}, {"Int": 0}],
                "mods": [],
            },
        )

    def mut_2a(instrs: list[dict[str, Any]]) -> None:
        lbl_idx = next(i for i, x in enumerate(instrs) if x.get("label"))
        ld_idx = next(i for i in range(lbl_idx, len(instrs)) if str(instrs[i].get("mnemonic", "")).startswith("buffer_load_"))
        voff = instrs[ld_idx]["srcs"][0]
        instrs.insert(
            ld_idx,
            {
                "mnemonic": "v_xor_b32",
                "label": None,
                "dsts": [copy.deepcopy(voff)],
                "srcs": [copy.deepcopy(voff), {"Int": 12}],
                "mods": [],
            },
        )

    def mut_2b(instrs: list[dict[str, Any]]) -> None:
        br_idx = next(i for i, x in enumerate(instrs) if str(x.get("mnemonic", "")).startswith("s_cbranch_"))
        instrs.insert(
            br_idx,
            {
                "mnemonic": "s_cmp_eq_u32",
                "label": None,
                "dsts": [],
                "srcs": [{"Int": 0}, {"Int": 1}],
                "mods": [],
            },
        )

    def mut_2c(instrs: list[dict[str, Any]]) -> None:
        br_idx = next(i for i, x in enumerate(instrs) if str(x.get("mnemonic", "")).startswith("s_cbranch_"))
        # Mutate loop counter decrement before the backedge branch so it can underflow!
        for j in range(br_idx - 1, -1, -1):
            if instrs[j].get("mnemonic") in ("s_sub_u32", "s_add_u32"):
                for k, src in enumerate(instrs[j]["srcs"]):
                    if isinstance(src, dict) and "Int" in src:
                        instrs[j]["srcs"][k] = {"Int": 64}
                        return
        raise RuntimeError("loop counter update not found")

    def mut_5a(instrs: list[dict[str, Any]]) -> None:
        rx = _find_buf_srsrc(instrs, "buffer_load_", 0)
        ld_idx = next(i for i, x in enumerate(instrs) if str(x.get("mnemonic", "")).startswith("buffer_load_"))
        instrs.insert(
            ld_idx,
            {
                "mnemonic": "s_mov_b32",
                "label": None,
                "dsts": [{"Phys": {"file": "S", "start": rx + 3, "count": 1}}],
                "srcs": [{"Int": 0}],
                "mods": [],
            },
        )

    def mut_5b(instrs: list[dict[str, Any]]) -> None:
        ld = next(x for x in instrs if str(x.get("mnemonic", "")).startswith("buffer_load_"))
        before = list(ld.get("mods", []))
        ld["mods"] = [m for m in before if m != {"Flag": "offen"} and m != "offen"]
        assert len(ld["mods"]) < len(before), f"failed to drop offen from {before}"

    def mut_5c(instrs: list[dict[str, Any]]) -> None:
        ld = next(x for x in instrs if str(x.get("mnemonic", "")).startswith("buffer_load_"))
        ld["mods"] = list(ld.get("mods", [])) + [{"Flag": "idxen"}]

    def mut_5d(instrs: list[dict[str, Any]]) -> None:
        for ins in instrs:
            if ins.get("mnemonic") == "s_lshl_b32":
                ins["srcs"][1] = {"Int": 34}
                return
        raise RuntimeError("s_lshl_b32 not found")

    run_mut("ir_exploit_1a_vadd_rz_lo_shift", "vadd", mut_1a)
    run_mut("ir_exploit_1b_vadd_rz_lo_mix_rx_lo", "vadd", mut_1b)
    run_mut("ir_exploit_1c_gemm_v2_ra_lo_shift", "gemm_v2", mut_1c)
    run_mut("ir_exploit_1d_gemm_v1_decoy_addc", "gemm_v1", mut_1d)
    run_mut("ir_exploit_2a_gemm_v1_opaque_loop_off", "gemm_v1", mut_2a)
    run_mut("ir_exploit_2b_gemm_v1_stale_scc_cmp", "gemm_v1", mut_2b)
    run_mut("ir_exploit_2c_gemm_v2_backedge_underflow", "gemm_v2", mut_2c)
    run_mut("ir_exploit_5a_vadd_corrupt_rsrc3", "vadd", mut_5a)
    run_mut("ir_exploit_5b_vadd_drop_offen", "vadd", mut_5b)
    run_mut("ir_exploit_5c_vadd_add_idxen", "vadd", mut_5c)
    run_mut("ir_exploit_5d_gemm_v2_shift_34", "gemm_v2", mut_5d)

    def first(rows, name):
        return next(ins for ins in rows if ins["mnemonic"] == name)

    def change_offset(name, offset):
        def mutate(rows):
            ins = first(rows, name)
            ins["mods"] = [{"KeyVal": {"key": "offset", "value": str(offset)}}]
        return mutate

    def change_mask(rows):
        first(rows, "s_and_saveexec_b64")["srcs"] = [{"Phys": {"file": "S", "start": 96, "count": 2}}]

    def skip_m0(rows):
        idx = rows.index(first(rows, "s_cbranch_execz"))
        rows.insert(idx + 1, {"mnemonic": "s_mov_b32", "dsts": [{"Named": "m0"}], "srcs": [{"Int": 4}]})

    def dma_wrap(rows):
        # The wrapped value is zero and passes a bounds-only check.
        idx = next(i for i, x in enumerate(rows) if {"Flag": "lds"} in x.get("mods", ()))
        rows.insert(idx, {"mnemonic": "s_add_u32", "dsts": [{"Named": "m0"}],
                          "srcs": [{"Int": 0xffff_fffc}, {"Int": 4}]})

    def change_page_table(rows):
        load = next(x for x in rows if x["mnemonic"] == "s_load_dword" and "Phys" in x["srcs"][1])
        load["srcs"][1] = {"Int": 0xffff_fffc}

    def bad_peer(rows):
        first(rows, "ds_bpermute_b32")["srcs"][0] = {"Int": 3}

    def mul24(rows):
        first(rows, "v_mul_i32_i24")["srcs"][0] = {"Int": 1 << 24}

    def drain_mask(rows):
        start = next(i for i, x in enumerate(rows) if x.get("label") == ".L_v5_drain1")
        rows.insert(start + 1, {"mnemonic": "s_mov_b64", "dsts": [{"Named": "exec"}], "srcs": [{"Int": 0}]})

    def repeat_last_plane(rows):
        first(rows, "s_sub_u32")["srcs"][1] = {"Int": 0}

    def include_tail(rows):
        first(rows, "v_cmp_lt_u32_e64")["mnemonic"] = "v_cmp_le_u32_e64"

    run_mut("ir_splitk_extra_plane", "gemm_v5_splitk_reduce", repeat_last_plane)
    run_mut("ir_splitk_wrong_exec", "splitk_reduce", include_tail)
    run_mut("ir_ds_offset_encoding", "gemm_v2", change_offset("ds_read_b64", 65536))
    run_mut("ir_ds_write_bounds", "gemm_v5", change_offset("ds_write_b128", 65520))
    run_mut("ir_ds_read_bounds", "gemm_v2", change_offset("ds_read_b64", 65528))
    run_mut("ir_lds_dma_wrap", "gemm_v2", dma_wrap)
    run_mut("ir_unbound_mask", "swiglu", change_mask)
    run_mut("ir_skipped_m0", "swiglu", skip_m0)
    run_mut("ir_page_table_offset", "paged_attention", change_page_table)
    run_mut("ir_permute_unaligned", "rmsnorm", bad_peer)
    run_mut("ir_gemm_drain_mask", "gemm_v5", drain_mask)
    for kernel in ("gemm_v2", "gemm_v3", "gemm_v5"):
        run_mut(f"ir_{kernel}_mul24", kernel, mul24)
    return results


def coverage_errors(root: Path, cases: list[dict[str, Any]], *, skip_lean: bool) -> list[str]:
    """Compare identities, including duplicates, even if every executed control passed."""
    manifest = json.loads((root / "formal/specs/coverage_manifest.json").read_text(encoding="utf-8"))
    required = [cid for cid in manifest["required_negative_categories"] if not (skip_lean and cid.startswith("lean_"))]
    actual = [case["case_id"] for case in cases]
    if sorted(actual) == sorted(required) and len(set(required)) == len(required) and required:
        return []
    return [
        f"missing {sorted(set(required) - set(actual))}, unexpected {sorted(set(actual) - set(required))}, "
        f"duplicates {sorted({c for c in actual + required if actual.count(c) > 1 or required.count(c) > 1})}"
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all formal verification negative and mutation tests.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Write JSON summary to file")
    parser.add_argument("--skip-lean", action="store_true", help="Skip Lean negative controls")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    root = default_repo_root()

    addr_neg = run_negative_address_suite()
    live_ir_neg = run_live_ir_adversarial_controls()
    reg_mut = run_regalloc_mutation_suite(z3_crosscheck=True)
    lean_neg = [] if args.skip_lean else run_lean_negative_controls(root)
    cert_tamper = run_certificate_tamper_controls(root)
    fail_closed = run_fail_closed_controls()

    all_cases = addr_neg + live_ir_neg + reg_mut + lean_neg + cert_tamper + fail_closed
    errors = coverage_errors(root, all_cases, skip_lean=args.skip_lean)
    passed = sum(1 for c in all_cases if c.get("passed"))
    failed = [c for c in all_cases if not c.get("passed")]

    summary = {
        "all_passed": not failed and not errors,
        "coverage_errors": errors,
        "case_ids": [c["case_id"] for c in all_cases],
        "total_cases": len(all_cases),
        "passed_cases": passed,
        "failed_cases": len(failed),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "suites": {
            "address_negative": {"total": len(addr_neg), "passed": sum(1 for c in addr_neg if c["passed"])},
            "live_ir_adversarial": {"total": len(live_ir_neg), "passed": sum(1 for c in live_ir_neg if c["passed"])},
            "regalloc_mutants": {"total": len(reg_mut), "passed": sum(1 for c in reg_mut if c["passed"])},
            "lean_negative": {"total": len(lean_neg), "passed": sum(1 for c in lean_neg if c["passed"])},
            "certificate_tamper": {"total": len(cert_tamper), "passed": sum(1 for c in cert_tamper if c["passed"])},
            "fail_closed": {"total": len(fail_closed), "passed": sum(1 for c in fail_closed if c["passed"])},
        },
        "failures": failed,
    }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        for name, st in summary["suites"].items():
            print(f"[{name:20s}] {st['passed']}/{st['total']} caught")
        print(f"Total negative/mutant controls: {passed}/{len(all_cases)} caught in {summary['elapsed_ms']:.1f} ms")
        for error in errors:
            print(f"negative coverage mismatch: {error}", file=sys.stderr)
        if failed:
            print("FAILURES:", file=sys.stderr)
            for item in failed:
                print(f"  - {item.get('case_id')}: {item}", file=sys.stderr)

    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
