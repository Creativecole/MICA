"""Negative policy, certificate tamper, solver failure, and CLI exit-code tests."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from mica import audit_asm
from mica.verify_address import _import_z3, verify_kernel_address_safety
from mica.verify_artifact import default_repo_root, save_proof_artifact
from mica.verify_cli import main as verify_cli_main
from mica.verify_regalloc import verify_kernel_regalloc
from tools.check_proof_policy import check_report_policy, scan_lean_sources
from tools.run_formal_mutants import (
    run_certificate_tamper_controls,
    run_fail_closed_controls,
    run_lean_negative_controls,
    run_live_ir_adversarial_controls,
)

ROOT = default_repo_root()
REQUIRE_FORMAL = os.getenv("MICA_REQUIRE_FORMAL") == "1"


def test_checks_rs_rejects_signed_add_carry_and_shifted_mul32() -> None:
    # Verifies the two real soundness bugs fixed in `crates/mica-passes/src/checks.rs`.
    signed_carry = """
        s_mul_i32 s61, s5, s72
        s_mul_hi_u32 s62, s5, s72
        s_add_i32 s24, s61, s24
        s_addc_u32 s25, s62, s25
        s_endpgm
    """
    rep1 = audit_asm(signed_carry, target="gfx942", name="signed_carry_bug")
    assert any(f["kind"] == "AddrOverflow32" for f in rep1["findings"])

    shifted_mul = """
        s_mul_i32 s61, s5, s72
        s_lshl_b32 s61, s61, 2
        s_add_u32 s24, s61, s24
        s_addc_u32 s25, 0, s25
        s_endpgm
    """
    rep2 = audit_asm(shifted_mul, target="gfx942", name="shifted_mul_bug")
    assert any(f["kind"] == "AddrOverflow32" for f in rep2["findings"])


def test_missing_z3_fails_closed_as_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import mica.verify_address as va

    monkeypatch.setattr(va, "_import_z3", lambda: None)
    cert = va.verify_kernel_address_safety("vadd", target="gfx942", repo_root=ROOT)
    assert cert["status"] == "UNAVAILABLE"
    assert cert["coverage"]["proved_obligations"] == 0
    # CLI must return exit code 2 (UNAVAILABLE), NEVER 0!
    rc = verify_cli_main(["--kernel", "vadd", "--address", "--target", "gfx942", "--json"])
    assert rc == 2


def test_z3_timeout_fails_closed_never_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    if _import_z3() is None:
        if REQUIRE_FORMAL:
            pytest.fail("MICA_REQUIRE_FORMAL=1 but z3-solver missing")
        pytest.skip("z3-solver not installed")

    import mica.verify_address as va

    # Simulate solver returning TIMEOUT on the first query.
    monkeypatch.setattr(va, "_check_solver", lambda solver, timeout_ms: ("TIMEOUT", None, "timeout"))
    cert = va.verify_kernel_address_safety("vadd", target="gfx942", timeout_ms=1, repo_root=ROOT)
    assert cert["status"] == "TIMEOUT"
    rc = verify_cli_main(["--kernel", "vadd", "--address", "--target", "gfx942", "--json"])
    assert rc == 2


def test_certificate_tamper_and_cli_check_cert(tmp_path: Path) -> None:
    if _import_z3() is None:
        if REQUIRE_FORMAL:
            pytest.fail("MICA_REQUIRE_FORMAL=1 but z3-solver missing")
        pytest.skip("z3-solver not installed")

    for res in run_certificate_tamper_controls(ROOT):
        assert res["passed"] is True, res
    for res in run_fail_closed_controls():
        assert res["passed"] is True, res

    # End-to-end CLI `--check-cert` passes on live cert and rejects tampered cert!
    cert_path = tmp_path / "vadd_cert.json"
    cert = verify_kernel_address_safety("vadd", target="gfx942", repo_root=ROOT)
    save_proof_artifact(cert, cert_path)
    assert verify_cli_main(["--check-cert", str(cert_path), "--kernel", "vadd", "--target", "gfx942"]) == 0

    altered = json.loads(cert_path.read_text())
    altered["proved_properties"][0]["statement"] = "unrelated property"
    save_proof_artifact(altered, cert_path)
    assert verify_cli_main(["--check-cert", str(cert_path), "--kernel", "vadd"]) == 1
    save_proof_artifact(cert, cert_path)

    # Tamper status / IR digest on disk -> CLI must exit 1!
    tampered = json.loads(cert_path.read_text(encoding="utf-8"))
    tampered["input_artifact"]["canonical_inputs"]["ir_sha256"] = "0" * 64
    cert_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert verify_cli_main(["--check-cert", str(cert_path), "--kernel", "vadd", "--target", "gfx942"]) == 1

    # Also test end-to-end CLI `--check-cert` on a regalloc certificate (pass + forged kernel_symbol reject).
    reg_path = tmp_path / "gemm_v3_regalloc.json"
    reg_cert = verify_kernel_regalloc("gemm_v3", target="gfx942", z3_crosscheck=True, repo_root=ROOT)
    save_proof_artifact(reg_cert, reg_path)
    assert verify_cli_main(["--check-cert", str(reg_path), "--kernel", "gemm_v3", "--target", "gfx942"]) == 0
    bad_reg = json.loads(reg_path.read_text(encoding="utf-8"))
    bad_reg["kernel_symbol"] = "vadd_f32"
    reg_path.write_text(json.dumps(bad_reg), encoding="utf-8")
    assert verify_cli_main(["--check-cert", str(reg_path), "--kernel", "gemm_v3", "--target", "gfx942"]) == 1


def test_live_ir_adversarial_exploits_all_rejected() -> None:
    if _import_z3() is None:
        if REQUIRE_FORMAL:
            pytest.fail("MICA_REQUIRE_FORMAL=1 but z3-solver missing")
        pytest.skip("z3-solver not installed")
    results = run_live_ir_adversarial_controls()
    required = json.loads((ROOT / "formal/specs/coverage_manifest.json").read_text())["required_negative_categories"]
    assert sorted(row["case_id"] for row in results) == sorted(cid for cid in required if cid.startswith("ir_"))
    for item in results:
        assert item["passed"] is True, f"live IR exploit {item['case_id']} slipped past Z3: {item}"


def test_check_report_policy_rejects_forged_reports(tmp_path: Path) -> None:
    if _import_z3() is None:
        if REQUIRE_FORMAL:
            pytest.fail("MICA_REQUIRE_FORMAL=1 but z3-solver missing")
        pytest.skip("z3-solver not installed")
    cert = verify_kernel_address_safety("vadd", target="gfx942", repo_root=ROOT)
    # 1. Forged empty proved_properties with forged input_artifact.sha256.
    forged = dict(cert)
    forged["proved_properties"] = []
    forged["input_artifact"] = dict(cert["input_artifact"], sha256="0" * 64)
    p = tmp_path / "forged_report.json"
    p.write_text(json.dumps({"overall_status": "PROVED", "total_artifacts": 1, "artifacts": [forged]}), encoding="utf-8")
    errs = check_report_policy(ROOT, p)
    assert any("internally inconsistent" in e for e in errs), errs
    assert any("proved_properties must be non-empty" in e for e in errs), errs
    assert any("missing required `lean4_theorems`" in e for e in errs), errs


def test_lean_source_scan_clean_and_negative_controls_reject_cheating() -> None:
    assert scan_lean_sources(ROOT) == []
    if shutil.which("lake") is None:
        if REQUIRE_FORMAL:
            pytest.fail("MICA_REQUIRE_FORMAL=1 but `lake` missing")
        pytest.skip("Lean 4 `lake` not installed")
    for res in run_lean_negative_controls(ROOT):
        assert res["passed"] is True, res


def test_dropped_s_mul_hi_u32_is_rejected() -> None:
    if _import_z3() is None:
        if REQUIRE_FORMAL:
            pytest.fail("MICA_REQUIRE_FORMAL=1 but z3-solver missing")
        pytest.skip("z3-solver not installed")
    from mica.verify_address import _build_kernel_context, _execute_and_verify_program

    z3_mod = _import_z3()
    ctx = _build_kernel_context(z3_mod, "gemm_v1", target="gfx942")
    instrs = ctx.physical_program["instrs"]
    idx = next(i for i, ins in enumerate(instrs) if ins.get("mnemonic") == "s_mul_hi_u32")
    hi_dst = instrs[idx]["dsts"][0]
    instrs[idx] = {
        "mnemonic": "s_mov_b32",
        "label": None,
        "dsts": [hi_dst],
        "srcs": [{"Int": 0}],
        "mods": [],
    }
    status, _, _, _, _, cxs, _ = _execute_and_verify_program(z3_mod, ctx, timeout_ms=15000)
    assert status == "FAILED", f"expected FAILED when s_mul_hi_u32 is dropped, got {status} (cxs={cxs})"

