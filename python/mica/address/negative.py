"""Negative address fixtures and counterexample export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from mica.address.contracts.common import _make_tid_sym
from mica.address.machine import CDNASymbolicMachine
from mica.address.model import SymVal, _U32_LIMIT
from mica.address.replay import replay_address_counterexample
from mica.address.solver import _check_solver, _import_z3, _model_to_int_dict
from mica.verify_artifact import default_repo_root


NEGATIVE_CASE_IDS: tuple[str, ...] = (
    "addr_4gib_boundary",
    "addr_last_valid_first_invalid",
    "addr_unrelated_mul_hi",
    "addr_mismatched_mul_hi_operands",
    "addr_clobbered_mul_hi",
    "addr_wrong_carry_input",
    "addr_mul24_truncation",
    "addr_extreme_stride",
    "addr_partial_workgroup",
    "addr_illegal_dimensions",
    "addr_zero_length_buffer",
    "addr_end_of_access_overflow",
    "addr_branch_bypass",
)


def run_negative_case(case_id: str, *, timeout_ms: int = 15000) -> dict[str, Any]:
    """Executes one negative address safety query in Z3 BitVec and replays the counterexample."""
    t0 = time.perf_counter()
    z3 = _import_z3()
    if z3 is None:
        return {
            "case_id": case_id,
            "expected": "SAT",
            "solver_status": "UNAVAILABLE",
            "counterexample": None,
            "replay": None,
            "passed": False,
            "elapsed_ms": 0.0,
            "description": "z3-solver is not installed",
        }

    s = z3.Solver()
    vars_map: dict[str, Any] = {}
    description = ""

    if case_id == "addr_4gib_boundary":
        description = "32-bit s_mul_i32 + s_add_u32 + s_addc_u32(..., 0) wraps past 4 GiB"
        base_lo, base_hi, idx, stride = z3.BitVecs("base_lo base_hi idx stride", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = idx * stride
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        buggy_hi = base_hi + z3.BitVecVal(0, 32) + z3.ZeroExt(31, carry)
        actual64 = z3.Concat(buggy_hi, z3.Extract(31, 0, sum_lo33))
        prod64 = z3.ZeroExt(32, idx) * z3.ZeroExt(32, stride)
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, prod64)
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(z3.UGE(prod64, z3.BitVecVal(_U32_LIMIT, 64)))
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "idx": idx, "stride": stride}

    elif case_id == "addr_last_valid_first_invalid":
        description = "Boundary contrast: num_records - 4 is valid (UNSAT violation) while num_records and num_records - 2 fail (SAT)"
        # First confirm last_valid = num_records - 4 is genuinely valid (UNSAT to violate)!
        num_rec = z3.BitVec("num_records", 32)
        s_valid = z3.Solver()
        s_valid.add(z3.UGE(num_rec, 4), (num_rec & 3) == 0)
        last_valid = num_rec - 4
        s_valid.add(z3.Not(z3.ULE(z3.ZeroExt(1, last_valid) + 4, z3.ZeroExt(1, num_rec))))
        st_valid, _, _ = _check_solver(s_valid, timeout_ms)
        if st_valid != "UNSAT":
            return {
                "case_id": case_id,
                "expected": "SAT",
                "solver_status": "FAILED_VALID_BOUNDARY",
                "counterexample": None,
                "replay": None,
                "passed": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "description": description,
            }
        # Now find concrete boundary witness for last_valid, first_invalid, and partial_oob!
        first_inv = z3.BitVec("first_invalid_offset", 32)
        partial_oob = z3.BitVec("partial_oob_offset", 32)
        s.add(
            z3.UGE(num_rec, 8),
            z3.ULE(num_rec, 1024),
            (num_rec & 3) == 0,
            first_inv == num_rec,
            partial_oob == num_rec - 2,
            z3.UGT(z3.ZeroExt(1, first_inv) + 4, z3.ZeroExt(1, num_rec)),
            z3.ULT(partial_oob, num_rec),
            z3.UGT(z3.ZeroExt(1, partial_oob) + 4, z3.ZeroExt(1, num_rec)),
        )
        vars_map = {
            "num_records": num_rec,
            "last_valid_offset": last_valid,
            "first_invalid_offset": first_inv,
            "partial_oob_offset": partial_oob,
        }

    elif case_id == "addr_unrelated_mul_hi":
        description = "s_mul_hi_u32 computed on unrelated operands (c, d) fed into s_addc_u32"
        base_lo, base_hi, a, b, c, d = z3.BitVecs("base_lo base_hi a b c d", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = a * b
        hi = z3.Extract(63, 32, z3.ZeroExt(32, c) * z3.ZeroExt(32, d))
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        actual64 = z3.Concat(base_hi + hi + z3.ZeroExt(31, carry), z3.Extract(31, 0, sum_lo33))
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "a": a, "b": b, "c": c, "d": d}

    elif case_id == "addr_mismatched_mul_hi_operands":
        description = "s_mul_i32(a, b) paired with s_mul_hi_u32(a, c) where c != b"
        base_lo, base_hi, a, b, c = z3.BitVecs("base_lo base_hi a b c", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = a * b
        hi = z3.Extract(63, 32, z3.ZeroExt(32, a) * z3.ZeroExt(32, c))
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        actual64 = z3.Concat(base_hi + hi + z3.ZeroExt(31, carry), z3.Extract(31, 0, sum_lo33))
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))
        s.add(z3.Extract(64, 64, exp65) == 0, b != c)
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "a": a, "b": b, "c": c}

    elif case_id == "addr_clobbered_mul_hi":
        description = "s_mul_hi_u32 high product overwritten by s_mov_b32 s_hi, 1 before s_addc_u32"
        base_lo, base_hi, a, b = z3.BitVecs("base_lo base_hi a b", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = a * b
        hi_clobbered = z3.BitVecVal(1, 32)
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        actual64 = z3.Concat(base_hi + hi_clobbered + z3.ZeroExt(31, carry), z3.Extract(31, 0, sum_lo33))
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "a": a, "b": b}

    elif case_id == "addr_wrong_carry_input":
        description = "Both s_add_i32 signed-overflow SCC feeding s_addc_u32 AND wrong high base register"
        base_lo, base_hi, off_lo, off_hi, alt_hi = z3.BitVecs("base_lo base_hi off_lo off_hi alt_base_hi", 32)
        base64 = z3.Concat(base_hi, base_lo)
        off64 = z3.Concat(off_hi, off_lo)
        res_lo = base_lo + off_lo
        sa = z3.Extract(31, 31, base_lo)
        sb = z3.Extract(31, 31, off_lo)
        sr = z3.Extract(31, 31, res_lo)
        signed_scc = z3.If(z3.And(sa == sb, sr != sa), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
        true_carry = z3.ZeroExt(31, z3.Extract(32, 32, z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, off_lo)))
        buggy64_a = z3.Concat(base_hi + off_hi + signed_scc, res_lo)
        buggy64_b = z3.Concat(alt_hi + off_hi + true_carry, res_lo)
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, off64)
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(buggy64_a != z3.Extract(63, 0, exp65))
        s.add(buggy64_b != z3.Extract(63, 0, exp65))
        vars_map = {
            "base_lo": base_lo,
            "base_hi": base_hi,
            "off_lo": off_lo,
            "off_hi": off_hi,
            "alt_base_hi": alt_hi,
        }

    elif case_id == "addr_mul24_truncation":
        description = "v_mul_i32_i24 truncates operands >= 2^23 and v_mul_u32_u24 truncates operands >= 2^24"
        ai, bi, au, bu = z3.BitVecs("i24_a i24_b u24_a u24_b", 32)
        hw_i24 = z3.SignExt(8, z3.Extract(23, 0, ai)) * z3.SignExt(8, z3.Extract(23, 0, bi))
        hw_u24 = z3.ZeroExt(8, z3.Extract(23, 0, au)) * z3.ZeroExt(8, z3.Extract(23, 0, bu))
        exact_i64 = z3.ZeroExt(32, ai) * z3.ZeroExt(32, bi)
        exact_u64 = z3.ZeroExt(32, au) * z3.ZeroExt(32, bu)
        s.add(
            z3.Extract(63, 32, exact_i64) == 0,
            z3.UGE(ai, z3.BitVecVal(1 << 23, 32)),
            z3.UGT(bi, 0),
            hw_i24 != z3.Extract(31, 0, exact_i64),
            z3.Extract(63, 32, exact_u64) == 0,
            z3.UGE(au, z3.BitVecVal(1 << 24, 32)),
            z3.UGT(bu, 0),
            hw_u24 != z3.Extract(31, 0, exact_u64),
        )
        vars_map = {"i24_a": ai, "i24_b": bi, "u24_a": au, "u24_b": bu}

    elif case_id == "addr_extreme_stride":
        description = "gemm_v1 without (k-1)*ldb + groups*wgsize*4 <= 2^32 wraps 32-bit b_off into [0, span)"
        n, k, ldb, groups, wgx, tid = z3.Ints("n k ldb_bytes groups wgid_x tid_x")
        wgsize = 256
        span = (k - 1) * ldb + 4 * n
        col = (wgx * wgsize + tid) * 4
        exact_b_off = (k - 1) * ldb + col
        s.add(
            n >= 1,
            k >= 2,
            ldb >= 4 * n,
            ldb < _U32_LIMIT,
            ldb % 4 == 0,
            groups >= 1,
            (groups - 1) * wgsize < n,
            n <= groups * wgsize,
            span < _U32_LIMIT,
            0 <= wgx,
            wgx < groups,
            0 <= tid,
            tid < wgsize,
            exact_b_off >= _U32_LIMIT,
            exact_b_off - _U32_LIMIT < span,
        )
        vars_map = {
            "n": n,
            "k": k,
            "ldb_bytes": ldb,
            "wgsize": z3.IntVal(wgsize),
            "wgid_x": wgx,
            "tid_x": tid,
        }

    elif case_id == "addr_partial_workgroup":
        description = "vadd with non-power-of-two wgsize=192 and without groups*wgsize <= 2^30 wraps tail-lane voff mod 2^32 into [0, 4*n) and corrupts z[0]"
        wgsize = 192
        n, wgx, tid = z3.BitVecs("n wgid_x tid_x", 32)
        groups = z3.UDiv(n + z3.BitVecVal(wgsize - 1, 32), z3.BitVecVal(wgsize, 32))
        gid = wgx * z3.BitVecVal(wgsize, 32) + tid
        voff = gid << z3.BitVecVal(2, 32)
        num_rec = n << z3.BitVecVal(2, 32)
        s.add(
            z3.UGT(n, 0),
            z3.ULT(n, z3.BitVecVal(1 << 30, 32)),
            z3.ULT(wgx, groups),
            z3.ULT(tid, z3.BitVecVal(wgsize, 32)),
            z3.UGE(gid, n),  # tail lane!
            z3.ULT(voff, num_rec),  # wraps into valid [0, 4*n) and bypasses MUBUF suppression!
        )
        vars_map = {"n": n, "wgsize": z3.BitVecVal(wgsize, 32), "wgid_x": wgx, "tid_x": tid}

    elif case_id == "addr_illegal_dimensions":
        description = "gemm_v2 with non-multiple-of-64 dimension m = 65 exceeds allocated A buffer bounds"
        m_dim = z3.IntVal(65)
        n_dim, k_iters, wgy, tid = z3.Ints("n k_iters wgid_y tid_x")
        stride = 64 * k_iters
        size_a = m_dim * stride
        group = tid / 16
        index = tid % 16
        row_idx = 64 * wgy + 48 + group
        addr = row_idx * stride + 4 * index
        s.add(
            n_dim == 64,
            k_iters == 1,
            wgy == 1,
            0 <= tid,
            tid < 256,
            addr + 4 > size_a,
        )
        vars_map = {"m": m_dim, "n": n_dim, "k_iters": k_iters, "wgid_y": wgy, "tid_x": tid}

    elif case_id == "addr_zero_length_buffer":
        description = "k == 0 causes s_sub_u32 remaining underflow to 0xFFFFFFFF; n == 0 makes offset 0 OOB"
        k_bv, n_bv, off_bv = z3.BitVecs("k n offset", 32)
        rem = k_bv - z3.BitVecVal(1, 32)
        num_rec = n_bv << z3.BitVecVal(2, 32)
        s.add(
            k_bv == 0,
            rem == z3.BitVecVal(0xFFFF_FFFF, 32),
            n_bv == 0,
            off_bv == 0,
            z3.UGT(z3.ZeroExt(1, off_bv) + 4, z3.ZeroExt(1, num_rec)),
        )
        vars_map = {"k": k_bv, "n": n_bv, "offset": off_bv}

    elif case_id == "addr_end_of_access_overflow":
        description = "4-byte MUBUF access at offset = num_records - 2 starts in-bounds yet overflows end of buffer"
        num_rec, off = z3.BitVecs("num_records offset", 32)
        width = 4
        s.add(
            z3.UGE(num_rec, 4),
            z3.ULE(num_rec, 1024),
            z3.ULT(off, num_rec),
            z3.UGT(z3.ZeroExt(1, off) + z3.BitVecVal(width, 33), z3.ZeroExt(1, num_rec)),
        )
        vars_map = {"num_records": num_rec, "offset": off, "access_bytes": z3.BitVecVal(width, 32)}

    elif case_id == "addr_branch_bypass":
        description = "Conditional branch s_cbranch_scc0 .L_write bypasses bounds guard and executes unguarded OOB store"
        # Execute actual IR snippet with inverted guard branch on CDNASymbolicMachine!
        voff_bv, cap_bv = z3.BitVecs("voff capacity", 32)
        ir_prog = {
            "name": "branch_bypass_neg",
            "target": "Gfx942",
            "wgsize": 64,
            "lds_bytes": 0,
            "args": [
                {"name": "cap", "kind": "by_value", "dtype": "u32", "size": 4, "align": 4, "offset": 0},
            ],
            "values": [],
            "instrs": [
                {
                    "mnemonic": "s_load_dword",
                    "label": None,
                    "dsts": [{"Phys": {"file": "S", "start": 4, "count": 1}}],
                    "srcs": [{"Phys": {"file": "S", "start": 0, "count": 2}}, {"Int": 0}],
                    "mods": [],
                },
                {
                    "mnemonic": "s_cmp_lt_u32",
                    "label": None,
                    "dsts": [],
                    "srcs": [{"Phys": {"file": "S", "start": 2, "count": 1}}, {"Phys": {"file": "S", "start": 4, "count": 1}}],
                    "mods": [],
                },
                {
                    "mnemonic": "s_cbranch_scc0",
                    "label": None,
                    "dsts": [],
                    "srcs": [{"Label": ".L_write"}],
                    "mods": [],
                },
                {"mnemonic": "s_endpgm", "label": None, "dsts": [], "srcs": [], "mods": []},
                {"mnemonic": "", "label": ".L_write", "dsts": [], "srcs": [], "mods": []},
            ],
            "user_sgpr_count": 2,
            "workgroup_ids": [True, False, False],
        }
        tid_sym, tid_bv, _ = _make_tid_sym(z3, 64)
        mach = CDNASymbolicMachine(
            z3,
            ir_prog,
            kernarg_vals={"cap": (SymVal(bv=cap_bv), None)},
            wgid_vals={"wgid_x": SymVal(bv=voff_bv)},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            wgsize=64,
            timeout_ms=timeout_ms,
        )
        # Step instructions 0..2 and evaluate taken condition of `s_cbranch_scc0 .L_write` (`Not(scc_bv)`).
        mach.step(0, ir_prog["instrs"][0], phase="neg")
        mach.step(1, ir_prog["instrs"][1], phase="neg")
        branch_lbl = mach.step(2, ir_prog["instrs"][2], phase="neg")
        assert branch_lbl == ".L_write"
        taken_bypass = z3.Not(mach.scc_bv)  # s_cbranch_scc0 branches when SCC == 0!
        s.add(
            z3.UGT(cap_bv, 0),
            z3.ULE(cap_bv, 1024),
            taken_bypass,
            z3.UGT(z3.ZeroExt(1, voff_bv) + 4, z3.ZeroExt(1, cap_bv)),
        )
        vars_map = {"voff": voff_bv, "capacity": cap_bv}

    else:
        raise ValueError(f"unknown negative case_id {case_id!r}; expected one of {NEGATIVE_CASE_IDS}")

    status, model, reason = _check_solver(s, timeout_ms)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if status != "SAT":
        return {
            "case_id": case_id,
            "expected": "SAT",
            "solver_status": status,
            "reason": reason,
            "counterexample": None,
            "replay": None,
            "passed": False,
            "elapsed_ms": elapsed_ms,
            "description": description,
        }

    cx = _model_to_int_dict(model, vars_map)
    replay = replay_address_counterexample(case_id, cx)
    return {
        "case_id": case_id,
        "expected": "SAT",
        "solver_status": "SAT",
        "counterexample": cx,
        "replay": replay,
        "passed": bool(replay["violation_reproduced"]),
        "elapsed_ms": elapsed_ms,
        "description": description,
    }


def run_negative_address_suite(
    *,
    case_ids: Sequence[str] = NEGATIVE_CASE_IDS,
    timeout_ms: int = 15000,
) -> list[dict[str, Any]]:
    """Runs all 13+ negative address cases in Z3 and replays every concrete counterexample."""
    return [run_negative_case(cid, timeout_ms=timeout_ms) for cid in case_ids]


def save_negative_counterexamples(
    path: str | Path | None = None,
    results: Sequence[Mapping[str, Any]] | None = None,
    *,
    timeout_ms: int = 15000,
) -> Path:
    """Saves reproducible negative counterexample witnesses to `formal/counterexamples/`."""
    out_path = (
        Path(path)
        if path is not None
        else default_repo_root() / "formal" / "counterexamples" / "address_counterexamples.json"
    )
    items = list(results) if results is not None else run_negative_address_suite(timeout_ms=timeout_ms)
    payload = {
        "schema_version": "mica.counterexamples.v1",
        "suite": "address_safety_negative",
        "total_cases": len(items),
        "all_passed": all(bool(item.get("passed")) for item in items),
        "cases": [
            {
                "case_id": item["case_id"],
                "expected": item["expected"],
                "solver_status": item["solver_status"],
                "description": item["description"],
                "counterexample": item["counterexample"],
                "replay": item["replay"],
                "passed": item["passed"],
            }
            for item in items
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path
