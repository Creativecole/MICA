"""Independent Rust register allocation translation validation and mutation tests."""

from __future__ import annotations

import os

import pytest

from mica.verify_address import _import_z3
from mica.verify_artifact import default_repo_root
from mica.verify_regalloc import (
    SUPPORTED_KERNELS,
    SUPPORTED_TARGETS,
    run_regalloc_mutation_suite,
    verify_kernel_regalloc,
)

ROOT = default_repo_root()
REQUIRE_FORMAL = os.getenv("MICA_REQUIRE_FORMAL") == "1"


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
@pytest.mark.parametrize("kernel_key", SUPPORTED_KERNELS)
def test_independent_rust_regalloc_validation_passes_all_kernels(kernel_key: str, target: str) -> None:
    has_z3 = _import_z3() is not None
    if REQUIRE_FORMAL and not has_z3:
        pytest.fail("MICA_REQUIRE_FORMAL=1 but `z3-solver` is not installed")
    cert = verify_kernel_regalloc(
        kernel_key,
        target=target,
        z3_crosscheck=has_z3,
        repo_root=ROOT,
    )
    assert cert["status"] == "CHECKED", cert
    assert cert["counterexamples"] == []
    assert cert["coverage"]["ir_verified"] is True
    assert cert["coverage"]["checked_values"] > 0
    assert cert["coverage"]["checked_instructions"] > 0


def test_regalloc_mutation_suite_rejects_all_14_injected_defects() -> None:
    # Runs unconditionally (pure Rust `mica-verify`, zero Z3/Lean dependency).
    results = run_regalloc_mutation_suite()
    assert len(results) == 14
    for item in results:
        assert item["passed"] is True, (
            f"mutant {item['case_id']} was NOT caught: status={item['status']}, "
            f"codes={item['violation_codes']}, expected={item['expected_codes']}"
        )


def test_regalloc_status_precedence_preserves_rust_failure_when_z3_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mica.verify_regalloc as vr

    monkeypatch.setattr(
        vr,
        "validate_compiled_regalloc",
        lambda _compiled: {
            "status": "FAILED",
            "violations": [{"code": "LIVE_OVERLAP", "message": "injected test failure"}],
            "checked_values": 1,
            "checked_instructions": 1,
            "interference_pairs_checked": 1,
            "async_loads_tracked": 0,
            "elapsed_ms": 0.1,
        },
    )
    monkeypatch.setattr(
        vr,
        "cross_check_regalloc_with_z3",
        lambda _pre, _claim, timeout_ms=10000: {"status": "UNAVAILABLE", "reason": "simulated missing z3", "elapsed_ms": 0.1},
    )
    cert = vr.verify_kernel_regalloc("vadd", target="gfx942", z3_crosscheck=True, repo_root=ROOT)
    assert cert["status"] == "FAILED"
