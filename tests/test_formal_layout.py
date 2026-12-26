"""Formal verification and Lean-bridge differential tests for `mica.layout`."""

from __future__ import annotations

import json
import os
import random
import shutil
from itertools import product
from pathlib import Path

import pytest

from kernels.gemm_v3_swizzle_db import _SWIZZLE as GEMM_V3_SWIZZLE
from kernels.gemm_v3_swizzle_db import verify_gemm_lds_swizzle
from mica.layout import Layout, Swizzle, SwizzledLayout, analyze_lds_banks
from mica.verify_artifact import default_repo_root
from mica.verify_cli import run_lean_layout_batch, run_lean_layout_check, verify_layout_bridge, verify_lean_proofs

ROOT = default_repo_root()
CHECKER_BIN = ROOT / "formal" / "lean" / ".lake" / "build" / "bin" / "mica-layout-check"
REQUIRE_FORMAL = os.getenv("MICA_REQUIRE_FORMAL") == "1"


def _require_lean_checker() -> None:
    if CHECKER_BIN.is_file():
        return
    if REQUIRE_FORMAL:
        pytest.fail(f"MICA_REQUIRE_FORMAL=1 but Lean checker missing at {CHECKER_BIN}")
    pytest.skip("Lean 4 checker binary not built (set MICA_REQUIRE_FORMAL=1 in formal CI)")


def _require_lake() -> None:
    if shutil.which("lake") is not None:
        return
    if REQUIRE_FORMAL:
        pytest.fail("MICA_REQUIRE_FORMAL=1 but `lake` is not found on PATH")
    pytest.skip("Lean 4 `lake` not installed (set MICA_REQUIRE_FORMAL=1 in formal CI)")


def test_affine_layout_bounds_and_validation() -> None:
    # Row-major and col-major bijectivity on concrete shapes.
    for shape in [(1,), (4,), (3, 5), (2, 3, 4)]:
        for lay in (Layout.row_major(*shape), Layout.col_major(*shape)):
            assert lay.is_injective()
            assert lay.cosize() == lay.size()
            offsets = [lay(*c) for c in product(*map(range, shape))]
            assert sorted(offsets) == list(range(lay.size()))

    # Padded 2D layout rejects negative padding and stays injective for non-negative pad.
    padded = Layout.row_major(4, 8).padded(3)
    assert padded.is_injective()
    assert padded.cosize() == 3 * 11 + 8
    with pytest.raises(ValueError):
        Layout.row_major(4, 8).padded(-1)

    # Tiling equivalence and invalid tile rejection.
    base = Layout.row_major(12, 16)
    outer, inner = base.tile(4, 8)
    for om, on in product(range(3), range(2)):
        for im, in_ in product(range(4), range(8)):
            assert outer(om, on) + inner(im, in_) == base(om * 4 + im, on * 8 + in_)
    with pytest.raises(ValueError):
        base.tile(0, 4)
    with pytest.raises(ValueError):
        base.tile(4, -2)

    # Zero-stride broadcast is not injective; negative stride rejects cosize() and SwizzledLayout.
    bcast = Layout((2, 4), (0, 1))
    assert not bcast.is_injective()
    neg = Layout((2,), (-1,))
    with pytest.raises(ValueError):
        neg.cosize()
    with pytest.raises(ValueError):
        SwizzledLayout(neg, Swizzle(0, 0, 0), elem_bytes=2)


def test_swizzle_invertibility_overlapping_vs_disjoint_and_counterexamples() -> None:
    # Historical counterexample 1: Layout.row_major(2), Swizzle(1, 3, 1), elem_bytes=2 -> offsets {0, 10}, capacity 12.
    sl = SwizzledLayout(Layout.row_major(2), Swizzle(1, 3, 1), elem_bytes=2)
    assert [sl.byte_offset(i) for i in range(2)] == [0, 10]
    assert sl.bytes_required() == 12

    # Historical counterexample 2: Swizzle(1, 1, 1) erases address bits and must raise ValueError.
    with pytest.raises(ValueError):
        Swizzle(1, 1, 1)

    # Overlapping bit windows (0 < |base - shift| < bits) are bijective but NOT involutions!
    for sw in (Swizzle(2, 1, 2), Swizzle(3, 2, 1), Swizzle(4, 2, 1), Swizzle(4, 1, 3)):
        assert not sw.is_involution()
        saw_non_involution = False
        for x in range(0, 512, 2):
            y = sw(x)
            assert sw.inverse(y) == x
            assert sw(sw.inverse(x)) == x
            if sw(y) != x:
                saw_non_involution = True
        assert saw_non_involution, f"{sw} should not be an involution"

    # Disjoint bit windows ARE involutions (including gemm_v3 Swizzle(4, 3, 7)).
    for sw in (Swizzle(0, 0, 0), Swizzle(1, 3, 1), GEMM_V3_SWIZZLE, Swizzle(3, 5, 1)):
        assert sw.is_involution()
        for x in range(0, 1024, 8):
            assert sw(sw(x)) == x
            assert sw.inverse(sw(x)) == x


def test_lds_bank_conflict_input_validation_and_models() -> None:
    with pytest.raises(ValueError):
        analyze_lds_banks([], banks=32)
    with pytest.raises(ValueError):
        analyze_lds_banks([0, 4], banks=0)
    with pytest.raises(ValueError):
        analyze_lds_banks([0, 4], banks=32, phase_lanes=0)
    with pytest.raises(ValueError):
        analyze_lds_banks([-4, 0], banks=32)
    with pytest.raises(ValueError):
        analyze_lds_banks([0, 2], banks=32)

    # Broadcast deduplication: identical dword addresses across lanes cause 1-way (no conflict).
    bcast = analyze_lds_banks([64] * 32, banks=32, access_bytes=4, phase_lanes=32)
    assert bcast.conflict_free and bcast.max_way_conflict == 1

    # CDNA 3 (32 banks) and CDNA 4 (64 banks) gemm_v3 models.
    assert verify_gemm_lds_swizzle(banks=32, swizzle=True).max_way_conflict == 1
    assert verify_gemm_lds_swizzle(banks=64, swizzle=True).max_way_conflict == 1
    assert verify_gemm_lds_swizzle(banks=32, swizzle=False).max_way_conflict == 16
    assert verify_gemm_lds_swizzle(banks=64, swizzle=False).max_way_conflict == 8


def test_lean_axiom_audit_and_layout_bridge() -> None:
    _require_lake()
    _require_lean_checker()

    lean_art = verify_lean_proofs(repo_root=ROOT, build=False)
    assert lean_art["status"] == "PROVED", lean_art
    required = json.loads((ROOT / "formal/specs/required_theorems.json").read_text())["required_theorems"]
    assert sorted(row["id"] for row in lean_art["proved_properties"]) == sorted(required)
    assert lean_art["coverage"]["proved_obligations"] == len(required)
    assert lean_art["coverage"]["unsupported_obligations"] == 0

    bridge_art = verify_layout_bridge(repo_root=ROOT)
    assert bridge_art["status"] == "CHECKED", bridge_art
    assert bridge_art["counterexamples"] == []

    # Lean LDS checker must reject misaligned byte offsets (<4-byte alignment) just like Python.
    rc, out = run_lean_layout_check(
        {
            "mode": "lds_banks",
            "byte_offsets": [0, 2],
            "banks": 32,
            "access_bytes": 4,
            "phase_lanes": 32,
            "expected_max_way": 1,
        },
        repo_root=ROOT,
    )
    assert rc == 1 and out.get("valid") is False, f"expected misaligned LDS rejection, got rc={rc}, out={out}"


def test_differential_python_vs_lean_layout_checker() -> None:
    _require_lean_checker()

    fixtures = json.loads(
        (ROOT / "formal" / "fixtures" / "layout_certificate_fixtures.json").read_text(encoding="utf-8")
    )
    cases = fixtures["valid_cases"] + fixtures["invalid_cases"]
    batch = run_lean_layout_batch([case["spec"] for case in cases], repo_root=ROOT)
    for index, (case, (rc, out)) in enumerate(zip(cases, batch, strict=True)):
        if index < len(fixtures["valid_cases"]):
            assert rc == 0, f"valid fixture {case['id']} failed: rc={rc}, out={out}"
            continue
        if case["id"] == "negative_stride":
            # Negative integer fails Nat JSON parsing (rc=2) or domain validation (rc=1).
            assert rc in (1, 2), f"invalid fixture {case['id']} unexpected rc={rc}, out={out}"
        else:
            assert rc == 1 and out.get("valid") is False, (
                f"invalid fixture {case['id']} expected domain rejection rc=1/valid=False, got rc={rc}, out={out}"
            )

    # Randomized differential checks across diverse shapes, strides, overlapping & disjoint swizzles.
    rng = random.Random(2026)
    layouts = []
    for _ in range(25):
        rank = rng.choice([1, 2, 3])
        shape = tuple(rng.randint(1, 4) for _ in range(rank))
        lay = Layout.row_major(*shape) if rng.random() < 0.5 else Layout.col_major(*shape)
        elem_k = rng.choice([0, 1, 2, 3])
        elem_bytes = 1 << elem_k
        bits = rng.randint(0, 4)
        base = rng.randint(elem_k, elem_k + 4)
        shift = rng.randint(0, 6)
        if bits > 0 and base == shift:
            shift += 1
        layouts.append(SwizzledLayout(lay, Swizzle(bits, base, shift), elem_bytes=elem_bytes))
    batch = run_lean_layout_batch([layout.to_certificate_spec() for layout in layouts], repo_root=ROOT)
    for sl, (rc, out) in zip(layouts, batch, strict=True):
        assert rc == 0, f"differential mismatch for {sl}: rc={rc}, out={out}"
        assert out.get("is_involution") == sl.swizzle.is_involution()
        assert out.get("bytes_required") == sl.bytes_required()
