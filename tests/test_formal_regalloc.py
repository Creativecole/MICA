"""Independent Rust register allocation translation validation and mutation tests."""

from __future__ import annotations

import json
import os

import pytest

from mica.verify_address import _import_z3
from mica.verify_artifact import default_repo_root, kernel_targets
from mica.verify_regalloc import (
    SUPPORTED_KERNELS,
    run_regalloc_mutation_suite,
    verify_kernel_regalloc,
)

ROOT = default_repo_root()
REQUIRE_FORMAL = os.getenv("MICA_REQUIRE_FORMAL") == "1"


@pytest.mark.parametrize("kernel_key,target", [(k, t) for k in SUPPORTED_KERNELS for t in kernel_targets(k)])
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


def test_regalloc_mutation_suite_rejects_all_injected_defects() -> None:
    results = run_regalloc_mutation_suite(z3_crosscheck=_import_z3() is not None)
    required = json.loads((ROOT / "formal/specs/coverage_manifest.json").read_text())["required_negative_categories"]
    assert sorted(row["case_id"] for row in results) == sorted(cid for cid in required if cid.startswith("regalloc_"))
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


def test_cross_check_uses_live_target_limits_and_unified_granule(monkeypatch):
    from mica import regalloc_check

    if _import_z3() is None:
        pytest.skip("z3-solver not installed")
    spec = json.loads(regalloc_check._native.target_spec_json("gfx950"))
    spec.update(max_vgprs_per_wave=5, max_agprs_per_wave=4, accum_granule=4, unified_vgpr_per_simd=8)
    monkeypatch.setattr(regalloc_check._native, "target_spec_json", lambda target: json.dumps(spec))
    program = {
        "target": "Gfx950",
        "values": [dict(id=i, file=file, dwords=1, align=1) for i, file in enumerate(("V", "A"))],
        "instrs": [dict(mnemonic="s_endpgm", srcs=[], dsts=[])],
    }
    for vgpr, expected in [(3, "CHECKED"), (4, "FAILED"), (5, "FAILED")]:
        report = regalloc_check.cross_check_regalloc_with_z3(program, {"assignments": {0: vgpr, 1: 0}})
        assert report["status"] == expected, report


def test_z3_regalloc_crosscheck_enforces_vgpr_alignment_sc0_flat_and_mfma_scales():
    from mica import regalloc_check

    if _import_z3() is None:
        pytest.skip("z3-solver not installed")

    # 1. Odd-aligned 2-dword VGPR tuple must fail.
    odd_v2 = {
        "target": "Gfx942",
        "values": [dict(id=0, file="V", dwords=2, align=1)],
        "instrs": [dict(mnemonic="s_endpgm", srcs=[], dsts=[])],
    }
    assert regalloc_check.cross_check_regalloc_with_z3(odd_v2, {"assignments": {0: 1}})["status"] == "FAILED"
    assert regalloc_check.cross_check_regalloc_with_z3(odd_v2, {"assignments": {0: 2}})["status"] == "CHECKED"

    # 2. sc0 returning atomic without wait must fail.
    sc0_prog = {
        "target": "Gfx942",
        "values": [
            dict(id=0, file="V", dwords=1, align=1, entry_live=True),
            dict(id=1, file="V", dwords=1, align=1, entry_live=True),
            dict(id=2, file="S", dwords=4, align=4, entry_live=True),
            dict(id=3, file="V", dwords=1, align=1),
        ],
        "instrs": [
            dict(mnemonic="buffer_atomic_add", dsts=[], srcs=[{"Virt": 0}, {"Virt": 1}, {"Virt": 2}, {"Int": 0}], mods=[{"Flag": "offen"}, {"Flag": "sc0"}]),
            dict(mnemonic="v_add_u32", dsts=[{"Virt": 3}], srcs=[{"Virt": 0}, {"Int": 1}], mods=[]),
            dict(mnemonic="s_endpgm", dsts=[], srcs=[], mods=[]),
        ],
    }
    assert regalloc_check.cross_check_regalloc_with_z3(
        sc0_prog, {"assignments": {0: 0, 1: 1, 2: 4, 3: 2}}
    )["status"] == "FAILED"

    # 3. Two flat_load_dword ops cannot order each other via vmcnt(1) lgkmcnt(1).
    flat_prog = {
        "target": "Gfx942",
        "values": [
            dict(id=0, file="V", dwords=2, align=2, entry_live=True),
            dict(id=1, file="V", dwords=2, align=2, entry_live=True),
            dict(id=2, file="V", dwords=1, align=1),
            dict(id=3, file="V", dwords=1, align=1),
            dict(id=4, file="V", dwords=1, align=1),
        ],
        "instrs": [
            dict(mnemonic="flat_load_dword", dsts=[{"Virt": 2}], srcs=[{"Virt": 0}], mods=[]),
            dict(mnemonic="flat_load_dword", dsts=[{"Virt": 3}], srcs=[{"Virt": 1}], mods=[]),
            dict(mnemonic="s_waitcnt", dsts=[], srcs=[], mods=[{"WaitCnt": {"counter": "vmcnt", "value": 1}}, {"WaitCnt": {"counter": "lgkmcnt", "value": 1}}]),
            dict(mnemonic="v_add_u32", dsts=[{"Virt": 4}], srcs=[{"Virt": 2}, {"Int": 1}], mods=[]),
            dict(mnemonic="s_endpgm", dsts=[], srcs=[], mods=[]),
        ],
    }
    assert regalloc_check.cross_check_regalloc_with_z3(
        flat_prog, {"assignments": {0: 0, 1: 2, 2: 4, 3: 5, 4: 6}}
    )["status"] == "FAILED"

    # 4. v_mfma_scale dst overlapping scaleA (src 3) must fail.
    scale_prog = {
        "target": "Gfx950",
        "values": [
            dict(id=0, file="V", dwords=4, align=2, entry_live=True),
            dict(id=1, file="V", dwords=4, align=2, entry_live=True),
            dict(id=2, file="V", dwords=1, align=1, entry_live=True),
            dict(id=3, file="V", dwords=1, align=1, entry_live=True),
            dict(id=4, file="V", dwords=4, align=2),
        ],
        "instrs": [
            dict(mnemonic="v_mfma_scale_f32_16x16x128_f8f6f4", dsts=[{"Virt": 4}], srcs=[{"Virt": 0}, {"Virt": 1}, {"Int": 0}, {"Virt": 2}, {"Virt": 3}], mods=[]),
            dict(mnemonic="s_endpgm", dsts=[], srcs=[], mods=[]),
        ],
    }
    assert regalloc_check.cross_check_regalloc_with_z3(
        scale_prog, {"assignments": {0: 0, 1: 4, 2: 8, 3: 9, 4: 8}}
    )["status"] == "FAILED"
