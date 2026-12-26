"""Z3 BitVec IR address safety verification and negative counterexample replay tests."""

from __future__ import annotations

import json
import os

import pytest

from mica.verify_address import (
    NEGATIVE_CASE_IDS,
    SUPPORTED_KERNELS,
    SUPPORTED_TARGETS,
    _import_z3,
    check_preconditions_vacuity,
    replay_address_counterexample,
    run_negative_case,
    verify_kernel_address_safety,
    verify_physical_ir_unsupported_check,
)
from mica.verify_artifact import default_repo_root

ROOT = default_repo_root()
REQUIRE_FORMAL = os.getenv("MICA_REQUIRE_FORMAL") == "1"


def _require_z3() -> None:
    if _import_z3() is not None:
        return
    if REQUIRE_FORMAL:
        pytest.fail("MICA_REQUIRE_FORMAL=1 but `z3-solver` is not installed")
    pytest.skip("z3-solver not installed (install with `uv sync --extra verify` or set MICA_REQUIRE_FORMAL=1)")


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
@pytest.mark.parametrize("kernel_key", SUPPORTED_KERNELS)
def test_kernel_address_safety_proved_on_compiled_ir(kernel_key: str, target: str) -> None:
    _require_z3()
    cert = verify_kernel_address_safety(kernel_key, target=target, repo_root=ROOT)
    assert cert["status"] == "PROVED", f"{kernel_key} ({target}) failed: {cert['counterexamples']}"
    assert cert["preconditions_satisfiable"] is True
    assert isinstance(cert.get("preconditions_witness"), dict) and len(cert["preconditions_witness"]) > 0
    assert cert["counterexamples"] == []
    assert cert["unsupported_properties"] == []
    cov = cert["coverage"]
    assert cov["ir_verified"] is True
    assert cov["host_only"] is False
    assert cov["total_obligations"] > 0
    assert cov["proved_obligations"] == cov["total_obligations"]
    assert cov["unsupported_obligations"] == 0
    assert cov["total_memory_ops"] > 0
    assert cov["proved_memory_ops"] == cov["total_memory_ops"]
    assert cov["unmodeled_ops"] == 0


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
def test_kernel_variants_non_pow2_wgsize_and_single_wave_decode(target: str) -> None:
    _require_z3()
    for kernel_key, kw in (
        ("vadd", {"wgsize": 192}),
        ("gemm_v1", {"wgsize": 192}),
        ("decode_gemv", {"wgsize": 64}),
    ):
        cert = verify_kernel_address_safety(kernel_key, target=target, repo_root=ROOT, **kw)
        assert cert["status"] == "PROVED", f"{kernel_key} {kw} ({target}): {cert['counterexamples']}"
        assert cert["preconditions_satisfiable"] is True
        assert cert["coverage"]["ir_verified"] is True


@pytest.mark.parametrize("case_id", NEGATIVE_CASE_IDS)
def test_negative_address_case_finds_replayable_sat_counterexample(case_id: str) -> None:
    _require_z3()
    res = run_negative_case(case_id)
    assert res["solver_status"] == "SAT", res
    assert res["passed"] is True, res
    assert isinstance(res["counterexample"], dict) and len(res["counterexample"]) > 0
    replay = replay_address_counterexample(case_id, res["counterexample"])
    assert replay["violation_reproduced"] is True, replay


def test_saved_counterexample_corpus_replays_without_z3() -> None:
    # Pure-Python replay must reproduce every saved negative counterexample even without Z3!
    corpus_path = ROOT / "formal" / "counterexamples" / "address_counterexamples.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    assert corpus["all_passed"] is True
    seen = set()
    for item in corpus["cases"]:
        cid = item["case_id"]
        seen.add(cid)
        replay = replay_address_counterexample(cid, item["counterexample"])
        assert replay["violation_reproduced"] is True, f"saved replay failed for {cid}: {replay}"
    assert set(NEGATIVE_CASE_IDS).issubset(seen)


def test_vacuous_preconditions_and_unrecognized_opcode_fail_closed() -> None:
    _require_z3()
    vac = check_preconditions_vacuity(lambda z3: [z3.BitVec("x", 32) == 1, z3.BitVec("x", 32) == 2])
    assert vac["status"] == "FAILED"
    assert vac["preconditions_satisfiable"] is False

    bad_ir = {
        "name": "unmodeled_op_kernel",
        "target": "Gfx942",
        "wgsize": 64,
        "lds_bytes": 0,
        "args": [],
        "values": [],
        "instrs": [
            {
                "mnemonic": "v_unmodeled_addr_op",
                "label": None,
                "dsts": [{"Phys": {"file": "V", "start": 1, "count": 1}}],
                "srcs": [{"Phys": {"file": "V", "start": 0, "count": 1}}],
                "mods": [],
            }
        ],
        "user_sgpr_count": 2,
        "workgroup_ids": [True, False, False],
    }
    res = verify_physical_ir_unsupported_check(bad_ir)
    assert res["status"] == "UNSUPPORTED"


def test_unsupported_variant_cannot_certify_the_default_kernel():
    _require_z3()
    with pytest.raises(ValueError, match="no address contract for wgsize"):
        verify_kernel_address_safety("gemm_v5", wgsize=64)
    with pytest.raises(ValueError, match="no address contract for k_unroll"):
        verify_kernel_address_safety("vadd", k_unroll=4)
