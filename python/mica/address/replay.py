"""Concrete replay of address counterexamples with integer and bit-vector operations."""

from __future__ import annotations

from typing import Any, Mapping

from mica.address.model import (
    _U32_LIMIT,
    _U32_MASK,
    _U64_LIMIT,
    _mul_i24_u32,
    _mul_u24_u32,
    _s_add_i32_overflow,
    _u32,
)


def replay_address_counterexample(case_id: str, model: Mapping[str, int]) -> dict[str, Any]:
    """Independently replays a concrete counterexample using pure-Python exact BitVec math.

    Has zero dependency on Z3. Confirms that the extracted integer assignment concretely
    triggers the modeled address-safety defect.
    """
    m = {k: int(v) for k, v in model.items()}

    if case_id == "addr_4gib_boundary":
        base64 = (m["base_hi"] << 32) | _u32(m["base_lo"])
        idx, stride = _u32(m["idx"]), _u32(m["stride"])
        # Buggy 32-bit multiply without s_mul_hi_u32: s_addc_u32 adds 0 instead of hi32!
        lo = _u32(idx * stride)
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual_lo = _u32(sum_lo)
        actual_hi = _u32(_u32(m["base_hi"]) + 0 + carry)
        actual64 = (actual_hi << 32) | actual_lo
        expected64 = base64 + idx * stride
        reproduced = expected64 < _U64_LIMIT and (idx * stride >= _U32_LIMIT) and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "prod64": idx * stride,
                "actual64": actual64,
                "expected64": expected64,
                "lost_bytes": expected64 - actual64,
            },
        }

    if case_id == "addr_last_valid_first_invalid":
        num_rec = _u32(m["num_records"])
        last_valid = _u32(m["last_valid_offset"])
        first_invalid = _u32(m["first_invalid_offset"])
        partial_oob = _u32(m["partial_oob_offset"])
        valid_ok = (num_rec >= 4) and (num_rec % 4 == 0) and (last_valid == num_rec - 4) and (last_valid + 4 <= num_rec)
        first_inv_oob = (first_invalid == num_rec) and (first_invalid + 4 > num_rec)
        partial_bad = (partial_oob < num_rec) and (partial_oob + 4 > num_rec)
        reproduced = valid_ok and first_inv_oob and partial_bad
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "num_records": num_rec,
                "last_valid_ok": valid_ok,
                "first_invalid_oob": first_inv_oob,
                "partial_oob": partial_bad,
            },
        }

    if case_id == "addr_unrelated_mul_hi":
        base64 = (_u32(m["base_hi"]) << 32) | _u32(m["base_lo"])
        a, b, c, d = _u32(m["a"]), _u32(m["b"]), _u32(m["c"]), _u32(m["d"])
        lo = _u32(a * b)
        hi = ((c * d) >> 32) & _U32_MASK
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual64 = (_u32(_u32(m["base_hi"]) + hi + carry) << 32) | _u32(sum_lo)
        expected64 = base64 + a * b
        reproduced = expected64 < _U64_LIMIT and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"actual64": actual64, "expected64": expected64, "unrelated_hi": hi},
        }

    if case_id == "addr_mismatched_mul_hi_operands":
        base64 = (_u32(m["base_hi"]) << 32) | _u32(m["base_lo"])
        a, b, c = _u32(m["a"]), _u32(m["b"]), _u32(m["c"])
        lo = _u32(a * b)
        hi = ((a * c) >> 32) & _U32_MASK
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual64 = (_u32(_u32(m["base_hi"]) + hi + carry) << 32) | _u32(sum_lo)
        expected64 = base64 + a * b
        reproduced = expected64 < _U64_LIMIT and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"actual64": actual64, "expected64": expected64, "wrong_hi": hi},
        }

    if case_id == "addr_clobbered_mul_hi":
        base64 = (_u32(m["base_hi"]) << 32) | _u32(m["base_lo"])
        a, b = _u32(m["a"]), _u32(m["b"])
        lo = _u32(a * b)
        hi_clobbered = 1  # s_mov_b32 s_hi, 1 overwrote s_mul_hi_u32 output!
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual64 = (_u32(_u32(m["base_hi"]) + hi_clobbered + carry) << 32) | _u32(sum_lo)
        expected64 = base64 + a * b
        reproduced = expected64 < _U64_LIMIT and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"actual64": actual64, "expected64": expected64, "clobbered_hi": hi_clobbered},
        }

    if case_id == "addr_wrong_carry_input":
        # Sub-case (a): s_add_i32 signed overflow feeding s_addc_u32
        base_lo, base_hi = _u32(m["base_lo"]), _u32(m["base_hi"])
        off_lo, off_hi = _u32(m["off_lo"]), _u32(m["off_hi"])
        signed_scc = _s_add_i32_overflow(base_lo, off_lo)
        true_carry = 1 if (base_lo + off_lo) >= _U32_LIMIT else 0
        buggy_lo = _u32(base_lo + off_lo)
        buggy_hi = _u32(base_hi + off_hi + signed_scc)
        buggy64_a = (buggy_hi << 32) | buggy_lo
        expected64_a = ((base_hi << 32) | base_lo) + ((off_hi << 32) | off_lo)
        sub_a_reproduced = (
            expected64_a < _U64_LIMIT and (signed_scc != true_carry) and (buggy64_a != expected64_a)
        )
        # Sub-case (b): s_addc_u32 using wrong high base register (alt_base_hi != base_hi)
        alt_hi = _u32(m["alt_base_hi"])
        buggy_hi_b = _u32(alt_hi + off_hi + true_carry)
        buggy64_b = (buggy_hi_b << 32) | buggy_lo
        sub_b_reproduced = expected64_a < _U64_LIMIT and (buggy64_b != expected64_a)
        return {
            "case_id": case_id,
            "violation_reproduced": sub_a_reproduced and sub_b_reproduced,
            "details": {
                "signed_scc": signed_scc,
                "true_unsigned_carry": true_carry,
                "sub_a_buggy64": buggy64_a,
                "sub_b_buggy64": buggy64_b,
                "expected64": expected64_a,
            },
        }

    if case_id == "addr_mul24_truncation":
        ai, bi = _u32(m["i24_a"]), _u32(m["i24_b"])
        au, bu = _u32(m["u24_a"]), _u32(m["u24_b"])
        hw_i24 = _mul_i24_u32(ai, bi)
        exact_i24 = ai * bi
        hw_u24 = _mul_u24_u32(au, bu)
        exact_u24 = au * bu
        i24_bad = exact_i24 < _U32_LIMIT and (hw_i24 != exact_i24)
        u24_bad = exact_u24 < _U32_LIMIT and (hw_u24 != exact_u24)
        return {
            "case_id": case_id,
            "violation_reproduced": i24_bad and u24_bad,
            "details": {
                "i24_hw": hw_i24,
                "i24_exact": exact_i24,
                "u24_hw": hw_u24,
                "u24_exact": exact_u24,
            },
        }

    if case_id == "addr_extreme_stride":
        n, k, ldb = m["n"], m["k"], m["ldb_bytes"]
        wgsize, wgx, tid = m["wgsize"], m["wgid_x"], m["tid_x"]
        col = (wgx * wgsize + tid) * 4
        span = (k - 1) * ldb + 4 * n
        exact_b_off = (k - 1) * ldb + col
        hw_b_off = _u32(exact_b_off)
        reproduced = (
            span < _U32_LIMIT
            and exact_b_off >= _U32_LIMIT
            and hw_b_off != exact_b_off
            and hw_b_off < span
        )
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "span": span,
                "exact_b_off": exact_b_off,
                "wrapped_hw_b_off": hw_b_off,
                "corrupts_in_bounds": hw_b_off < span,
            },
        }

    if case_id == "addr_partial_workgroup":
        n, wgsize, wgx, tid = m["n"], m["wgsize"], m["wgid_x"], m["tid_x"]
        gid = wgx * wgsize + tid
        num_records = _u32(n << 2)
        voff32 = _u32(gid << 2)
        reproduced = (0 < n < (1 << 30)) and (gid >= n) and (voff32 < num_records)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "gid": gid,
                "n": n,
                "voff32": voff32,
                "num_records": num_records,
                "tail_lane_corrupts_valid_slot": voff32 < num_records,
            },
        }

    if case_id == "addr_illegal_dimensions":
        m_dim, n_dim, k_iters = m["m"], m["n"], m["k_iters"]
        wgy, tid = m["wgid_y"], m["tid_x"]
        stride = 64 * k_iters
        size_a = m_dim * stride
        group = tid >> 4
        index = tid & 15
        # Last A DMA slab i=3: row = 64 * wgy + 48 + group
        row_idx = 64 * wgy + 48 + group
        addr = row_idx * stride + 4 * index
        reproduced = (m_dim % 64 != 0 or m_dim == 0) and (addr + 4 > size_a)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"m": m_dim, "row_idx": row_idx, "addr": addr, "size_a": size_a},
        }

    if case_id == "addr_zero_length_buffer":
        # Sub-case (a): k == 0 -> s_sub_u32 remaining, 0, 1 == 0xFFFFFFFF underflow!
        k_val = _u32(m["k"])
        rem = _u32(k_val - 1)
        sub_a = (k_val == 0) and (rem == 0xFFFF_FFFF)
        # Sub-case (b): n == 0 -> num_records == 0, unguarded access at offset 0 of 4 bytes OOB!
        n_val = _u32(m["n"])
        off = _u32(m["offset"])
        num_rec = _u32(n_val * 4)
        sub_b = (n_val == 0) and (off + 4 > num_rec)
        return {
            "case_id": case_id,
            "violation_reproduced": sub_a and sub_b,
            "details": {"k": k_val, "remaining_underflow": rem, "num_records": num_rec, "offset": off},
        }

    if case_id == "addr_end_of_access_overflow":
        num_rec = _u32(m["num_records"])
        off = _u32(m["offset"])
        width = m["access_bytes"]
        reproduced = (off < num_rec) and (off + width > num_rec)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "num_records": num_rec,
                "offset": off,
                "last_byte": off + width - 1,
                "start_in_bounds": off < num_rec,
                "end_out_of_bounds": off + width > num_rec,
            },
        }

    if case_id == "addr_branch_bypass":
        # Guard computes s_cmp_lt_u32(voff, cap) -> SCC = (voff < cap).
        # Buggy branch `s_cbranch_scc0 .L_write` jumps to write when SCC == 0 (i.e. voff >= cap)!
        voff = _u32(m["voff"])
        cap = _u32(m["capacity"])
        scc = 1 if voff < cap else 0
        bypass_taken = scc == 0
        oob_write = bypass_taken and (voff + 4 > cap)
        return {
            "case_id": case_id,
            "violation_reproduced": oob_write,
            "details": {"voff": voff, "capacity": cap, "scc": scc, "bypass_taken": bypass_taken},
        }

    raise ValueError(f"unknown negative case_id {case_id!r}")
