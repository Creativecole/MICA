"""The reviewed sources and the files bound to certificates come from one manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mica.verify_artifact import (
    KERNEL_TARGETS,
    compute_spec_sha256,
    compute_verifier_sha256,
    default_repo_root,
    protected_paths,
)

ROOT = default_repo_root()
MANIFEST = "formal/specs/coverage_manifest.json"


def test_manifest_covers_each_registered_contract_once():
    from mica import verify_address, verify_regalloc

    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    for key, entries in (
        ("required_kernels", verify_address.SUPPORTED_KERNELS),
        ("required_regalloc_kernels", verify_regalloc.SUPPORTED_KERNELS),
        ("required_targets", verify_address.SUPPORTED_TARGETS),
        ("required_targets", verify_regalloc.SUPPORTED_TARGETS),
    ):
        assert sorted(manifest[key]) == sorted(set(entries))
        assert len(set(entries)) == len(entries)
    assert manifest["kernel_targets"] == {k: list(v) for k, v in KERNEL_TARGETS.items()}
    assert verify_address.VARIANT_WGSIZES.keys() <= set(verify_address.SUPPORTED_KERNELS)


def test_all_verification_modules_are_bound_and_reviewed():
    roles = protected_paths(ROOT)
    for path in roles:
        assert (ROOT / path).exists(), path
    for directory, pattern in (
        ("python/mica/address", "*.py"),
        ("crates/mica-verify/src", "*.rs"),
        ("crates/mica-audit/src", "*.rs"),
        ("crates/mica-codegen/src", "*.rs"),
        ("python/mica", "verify*.py"),
        ("crates/mica-ir/src", "*.rs"),
        ("crates/mica-isa/src", "*.rs"),
        ("crates/mica-isa/data", "isa_table.json"),
        ("crates/mica-passes/src/hazards", "*.rs"),
        ("crates/mica-passes/src/waitcnt", "*.rs"),
        ("crates/mica-passes/src/rewrite", "equiv*.rs"),
    ):
        for file in (ROOT / directory).rglob(pattern):
            if file.name == "tests.rs" or file.name.endswith("_tests.rs"):
                continue
            assert roles.get(file.relative_to(ROOT).as_posix()) == "verifier", file
    for path in (ROOT / "formal/lean/Mica").rglob("*.lean"):
        assert roles.get(path.relative_to(ROOT).as_posix()) in {"spec", "verifier"}


def _fixture(root: Path, paths: dict[str, str]) -> None:
    manifest = root / MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"protected_paths": paths}), encoding="utf-8")


def test_missing_and_changed_sources_cannot_reuse_a_digest(tmp_path):
    op = "crates/mica-isa/src/op.rs"
    _fixture(tmp_path, {MANIFEST: "spec", op: "verifier", "tests/": "review"})
    with pytest.raises(FileNotFoundError, match="op.rs"):
        compute_verifier_sha256(tmp_path)
    path = tmp_path / op
    path.parent.mkdir(parents=True)
    path.write_text("first")
    spec, verifier = compute_spec_sha256(tmp_path), compute_verifier_sha256(tmp_path)
    path.write_text("second")
    assert compute_verifier_sha256(tmp_path) != verifier
    assert compute_spec_sha256(tmp_path) == spec


@pytest.mark.parametrize("paths", [
    {"case.py": "verifier"},
    {MANIFEST: "spec"},
    {MANIFEST: "spec", "case.py": "unknown"},
    {MANIFEST: "spec", "../outside.py": "verifier"},
])
def test_invalid_proof_surface_stops_verification(tmp_path, paths):
    _fixture(tmp_path, paths)
    with pytest.raises(ValueError):
        compute_spec_sha256(tmp_path)

def test_lean_inventory_rejects_missing_or_duplicate_locks():
    from mica.verify_artifact import lean_inventory_errors

    required = json.loads((ROOT / "formal/specs/required_theorems.json").read_text())
    audit = {k: required[k] for k in ("spec_version", "lean_toolchain", "allowed_axioms")}
    names = required["required_definitions"]
    audit.update(status="ok", locked_defs=names, locked_def_count=len(names),
                 theorems=[{"name": t} for t in required["required_theorems"]],
                 theorem_count=len(required["required_theorems"]))
    assert not lean_inventory_errors(audit, required)
    for changed in (names[:-1], names[:-1] + [names[0]], names[:-1] + ["unrelated"]):
        assert lean_inventory_errors(dict(audit, locked_defs=changed), required)
    assert lean_inventory_errors(dict(audit, locked_def_count=9), required)
    assert lean_inventory_errors(dict(audit, theorems=audit["theorems"][:-1]), required)


def test_negative_control_inventory_is_exact():
    from tools.run_formal_mutants import coverage_errors

    cases = [{"case_id": key} for key in json.loads((ROOT / MANIFEST).read_text())["required_negative_categories"]]
    assert not coverage_errors(ROOT, cases, skip_lean=False)
    assert coverage_errors(ROOT, cases[:-1], skip_lean=False)
    assert coverage_errors(ROOT, cases[:-1] + cases[:1], skip_lean=False)
    assert coverage_errors(ROOT, cases + [{"case_id": "new"}], skip_lean=False)


def test_lean_scanner_handles_char_literals_and_recursive_modules(tmp_path):
    from tools.check_proof_policy import scan_lean_sources

    entry = tmp_path / "formal/lean/Mica.lean"
    child = entry.with_suffix("") / "Nested/Proof.lean"
    child.parent.mkdir(parents=True)
    entry.write_text("def quote : Char := '\"'\naxiom bad : False\n")
    child.write_text("def x' := \"sorry\"\n/- /- admit -/ -/\ntheorem t : True := by sorry\n")
    errors = scan_lean_sources(tmp_path)
    assert len(errors) == 2
    assert any("Proof.lean:3" in e and "sorry" in e for e in errors)
    assert any("Mica.lean:2" in e and "axiom_decl" in e for e in errors)
