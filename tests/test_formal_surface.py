"""The reviewed sources and the files bound to certificates come from one manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mica.verify_artifact import (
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
    assert verify_address.VARIANT_WGSIZES.keys() <= set(verify_address.SUPPORTED_KERNELS)


def test_all_verification_modules_are_bound_and_reviewed():
    roles = protected_paths(ROOT)
    for path in roles:
        assert (ROOT / path).exists(), path
    for directory, pattern in (
        ("python/mica/address", "*.py"),
        ("crates/mica-verify/src", "*.rs"),
        ("crates/mica-ir/src", "*.rs"),
        ("crates/mica-isa/src", "*.rs"),
        ("crates/mica-isa/data", "isa_table.json"),
        ("crates/mica-passes/src/rewrite", "equiv*.rs"),
    ):
        for file in (ROOT / directory).rglob(pattern):
            if file.name.endswith("_tests.rs"):
                continue
            assert roles.get(file.relative_to(ROOT).as_posix()) == "verifier", file
    for path in (ROOT / "formal/lean/Mica").glob("*.lean"):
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
