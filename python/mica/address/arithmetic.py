"""Integer addition, carry and multiply semantics."""

from __future__ import annotations

import math
from typing import Any

from mica.address.model import SymVal, _U32_LIMIT, _U32_MASK, _mul_i24_u32, _mul_u24_u32, _u32
from mica.address.state import Instruction, SymbolicState


def minimum_u32(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a, b = (state._read_operand(op, ins.pc) for op in ins.srcs)
    ni, nb = state._combine_nowrap(a, b)
    state.scc_bv = z3.ULT(a.bv, b.bv)
    state.scc_int = None
    state.scc_kind = "cmp"
    exact = None
    if a.exact is not None and b.exact is not None:
        ni.extend(z3.And(0 <= v, v < _U32_LIMIT) for v in (a.exact, b.exact))
        state.scc_int = a.exact < b.exact
        exact = z3.If(state.scc_int, a.exact, b.exact)
    value = SymVal(bv=z3.If(state.scc_bv, a.bv, b.bv), exact=exact, nowrap_int=ni, nowrap_bv=nb)
    state._write_operand(ins.dsts[0], value, ins.pc)


def add(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    bv_res = a.bv + b.bv
    sum33 = z3.ZeroExt(1, a.bv) + z3.ZeroExt(1, b.bv)
    carry_bv = z3.Extract(32, 32, sum33) == z3.BitVecVal(1, 1)

    ni, nb = state._combine_nowrap(a, b)
    nb.append(z3.Not(carry_bv))

    const_val = _u32(a.const + b.const) if (a.const is not None and b.const is not None) else None
    tid_only = a.tid_only and b.tid_only
    tid_table = (
        tuple(_u32(x + y) for x, y in zip(a.tid_table, b.tid_table))
        if (tid_only and a.tid_table is not None and b.tid_table is not None)
        else None
    )

    # Exact integer sum and aligned-hi + tid-lo decomposition.
    exact_val: Any | None = None
    aligned_hi: Any | None = None
    aligned_mod = 1
    aligned_lo: SymVal | None = None
    if tid_only:
        if a.exact is not None and b.exact is not None:
            exact_val = a.exact + b.exact
            ni.append(exact_val < _U32_LIMIT)
    else:
        ea = state._ensure_tid_exact(a, f"add_a_pc{ins.pc}") if a.tid_only else a.exact
        eb = state._ensure_tid_exact(b, f"add_b_pc{ins.pc}") if b.tid_only else b.exact
        if ea is not None and eb is not None:
            exact_val = ea + eb
            ni.append(exact_val < _U32_LIMIT)
        # Preserve (hi_aligned + lo_tid) structure for exact XOR-block commutativity.
        if not a.tid_only and b.tid_only and a.aligned_hi is not None and a.aligned_lo is None:
            aligned_hi, aligned_mod, aligned_lo = a.aligned_hi, a.aligned_mod, b
        elif a.tid_only and not b.tid_only and b.aligned_hi is not None and b.aligned_lo is None:
            aligned_hi, aligned_mod, aligned_lo = b.aligned_hi, b.aligned_mod, a
        elif a.aligned_hi is not None and b.aligned_hi is not None:
            if a.aligned_lo is None and b.aligned_lo is None:
                aligned_hi = a.aligned_hi + b.aligned_hi
                aligned_mod = math.gcd(a.aligned_mod, b.aligned_mod)
                aligned_lo = None
            elif a.aligned_lo is None and b.aligned_lo is not None:
                aligned_hi = a.aligned_hi + b.aligned_hi
                aligned_mod = math.gcd(a.aligned_mod, b.aligned_mod)
                aligned_lo = b.aligned_lo
            elif a.aligned_lo is not None and b.aligned_lo is None:
                aligned_hi = a.aligned_hi + b.aligned_hi
                aligned_mod = math.gcd(a.aligned_mod, b.aligned_mod)
                aligned_lo = a.aligned_lo

    res = SymVal(
        bv=bv_res,
        exact=exact_val,
        const=const_val,
        tid_only=tid_only,
        tid_table=tid_table,
        nowrap_int=ni,
        nowrap_bv=nb,
        aligned_hi=aligned_hi,
        aligned_mod=aligned_mod,
        aligned_lo=aligned_lo,
    )
    # Preserve exact 64-bit addend metadata for immediate s_addc_u32 pairing.
    if ins.mnemonic == "s_add_u32":
        state.scc_bv = carry_bv
        state.scc_int = (exact_val >= _U32_LIMIT) if exact_val is not None else None
        state.scc_kind = "unsigned_add_carry"
        state.last_add_lo = a, b, res
    elif ins.mnemonic == "v_add_co_u32":
        state.vcc_bv = carry_bv
    state._write_operand(ins.dsts[0], res, ins.pc)


def add_signed(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    bv_res = a.bv + b.bv
    sa = z3.Extract(31, 31, a.bv)
    sb = z3.Extract(31, 31, b.bv)
    sr = z3.Extract(31, 31, bv_res)
    signed_ovf = z3.And(sa == sb, sr != sa)
    state.scc_bv = signed_ovf
    state.scc_int = None
    state.scc_kind = "signed_add_overflow"
    res = SymVal(bv=bv_res, nowrap_bv=[z3.Not(signed_ovf)])
    state._write_operand(ins.dsts[0], res, ins.pc)


def add_carry(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    carry_in = state.scc_bv if ins.mnemonic == "s_addc_u32" else state.vcc_bv
    c33 = z3.If(carry_in, z3.BitVecVal(1, 33), z3.BitVecVal(0, 33))
    sum33 = z3.ZeroExt(1, a.bv) + z3.ZeroExt(1, b.bv) + c33
    bv_res = z3.Extract(31, 0, sum33)
    carry_out = z3.Extract(32, 32, sum33) == z3.BitVecVal(1, 1)
    carry_valid = (state.scc_kind == "unsigned_add_carry") if ins.mnemonic == "s_addc_u32" else True

    # Derive exact 64-bit integer and 66-bit BitVec pointer sum ONLY when strictly paired
    # with the matching preceding unsigned s_add_u32 on the same base pointer's low word.
    ptr64_exact: Any | None = None
    ptr64_expected66: Any | None = None
    ptr64_paired_lo: SymVal | None = None
    ptr64_subs: list[tuple[Any, Any]] = []
    base_hi_op = lo_other = None
    if ins.mnemonic == "s_addc_u32" and carry_valid and state.last_add_lo is not None:
        lo_a, lo_b, lo_res = state.last_add_lo
        base_hi_op = a if a.ptr64_exact is not None else (b if b.ptr64_exact is not None else None)
        hi_other = b if base_hi_op is a else a
        if base_hi_op is not None and base_hi_op.ptr64_expected66 is not None and base_hi_op.ptr64_paired_lo is not None:
            expected_lo = base_hi_op.ptr64_paired_lo.bv
            if lo_a.bv.eq(expected_lo):
                lo_other = lo_b
            elif lo_b.bv.eq(expected_lo):
                lo_other = lo_a
            else:
                lo_other = None
                carry_valid = False
            if lo_other is not None:
                ptr64_subs = list(base_hi_op.ptr64_subs)
                if (
                    hi_other.mul64_part == "hi"
                    and lo_other.mul64_part == "lo"
                    and hi_other.mul64_key == lo_other.mul64_key
                    and hi_other.mul64_exact is not None
                    and hi_other.mul64_prod_bv is not None
                ):
                    p64 = hi_other.mul64_prod_bv
                    ptr64_exact = base_hi_op.ptr64_exact + hi_other.mul64_exact
                    ptr64_expected66 = base_hi_op.ptr64_expected66 + z3.ZeroExt(2, p64)
                    ptr64_paired_lo = lo_res
                    ptr64_subs.append((lo_other.bv, z3.Extract(31, 0, p64)))
                    ptr64_subs.append((hi_other.bv, z3.Extract(63, 32, p64)))
                elif hi_other.const == 0 and lo_other.exact is not None:
                    ptr64_exact = base_hi_op.ptr64_exact + lo_other.exact
                    ptr64_expected66 = base_hi_op.ptr64_expected66 + z3.ZeroExt(34, lo_other.bv)
                    ptr64_paired_lo = lo_res
                elif hi_other.const == 0 and lo_other.tid_only:
                    ptr64_exact = base_hi_op.ptr64_exact + state._ensure_tid_exact(lo_other, f"addc_lo_pc{ins.pc}")
                    ptr64_expected66 = base_hi_op.ptr64_expected66 + z3.ZeroExt(34, lo_other.bv)
                    ptr64_paired_lo = lo_res
                else:
                    carry_valid = False
        elif base_hi_op is not None:
            carry_valid = False

    prev_no_ovf = a.ptr64_no_overflow_bv if a.ptr64_no_overflow_bv is not None else b.ptr64_no_overflow_bv
    combined_no_ovf = z3.And(prev_no_ovf, z3.Not(carry_out)) if prev_no_ovf is not None else z3.Not(carry_out)

    # Propagate nowrap constraints: in the unpaired `hi_other == 0` path, carry
    # `lo_other.nowrap_int` so a dropped `s_mul_hi_u32` fails on >4 GiB wraparound.
    # In the paired 64-bit mul path, propagate operand nowrap from `a`/`b` only
    # (the full 64-bit product IS permitted to exceed 2^32).
    ni, nb = state._combine_nowrap(a, b)
    if base_hi_op is not None and lo_other is not None:
        if (
            hi_other.mul64_part == "hi"
            and lo_other.mul64_part == "lo"
            and hi_other.mul64_key == lo_other.mul64_key
        ):
            ni.extend(hi_other.nowrap_int)
            nb.extend(hi_other.nowrap_bv)
        elif hi_other.const == 0:
            ni.extend(lo_other.nowrap_int)
            nb.extend(lo_other.nowrap_bv)
    elif base_hi_op is None:
        ni.extend(a.nowrap_int)
        ni.extend(b.nowrap_int)

    res = SymVal(
        bv=bv_res,
        exact=None,
        nowrap_int=ni,
        nowrap_bv=nb,
        pointer_arg=a.pointer_arg or b.pointer_arg,
        ptr64_exact=ptr64_exact,
        ptr64_carry_valid=carry_valid,
        ptr64_no_overflow_bv=combined_no_ovf,
        ptr64_expected66=ptr64_expected66,
        ptr64_paired_lo=ptr64_paired_lo,
        ptr64_subs=ptr64_subs,
    )
    if ins.mnemonic == "s_addc_u32":
        state.last_add_lo = None
        state.scc_bv = carry_out
        state.scc_int = None
        state.scc_kind = "unsigned_add_carry"
    else:
        state.vcc_bv = carry_out
    state._write_operand(ins.dsts[0], res, ins.pc)


def subtract(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    bv_res = a.bv - b.bv
    borrow_bv = z3.ULT(a.bv, b.bv)

    ni, nb = state._combine_nowrap(a, b)
    nb.append(z3.Not(borrow_bv))

    const_val = _u32(a.const - b.const) if (a.const is not None and b.const is not None) else None
    tid_only = a.tid_only and b.tid_only
    tid_table = (
        tuple(_u32(x - y) for x, y in zip(a.tid_table, b.tid_table))
        if (tid_only and a.tid_table is not None and b.tid_table is not None)
        else None
    )
    ea = state._ensure_tid_exact(a, f"sub_a_pc{ins.pc}") if (not tid_only and a.tid_only) else a.exact
    eb = state._ensure_tid_exact(b, f"sub_b_pc{ins.pc}") if (not tid_only and b.tid_only) else b.exact
    exact_val = (ea - eb) if (ea is not None and eb is not None) else None
    if exact_val is not None:
        ni.append(exact_val >= 0)
    borrow_int = (ea < eb) if (ea is not None and eb is not None) else None

    res = SymVal(
        bv=bv_res,
        exact=exact_val,
        const=const_val,
        tid_only=tid_only,
        tid_table=tid_table,
        nowrap_int=ni,
        nowrap_bv=nb,
    )
    if ins.mnemonic == "s_sub_u32":
        state.scc_bv = borrow_bv
        state.scc_int = borrow_int
        state.scc_kind = "unsigned_sub_borrow"
    state._write_operand(ins.dsts[0], res, ins.pc)


def subtract_borrow(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    b33 = z3.If(state.scc_bv, z3.BitVecVal(1, 33), z3.BitVecVal(0, 33))
    diff33 = z3.ZeroExt(1, a.bv) - z3.ZeroExt(1, b.bv) - b33
    bv_res = z3.Extract(31, 0, diff33)
    state.scc_bv = z3.Extract(32, 32, diff33) == z3.BitVecVal(1, 1)
    state.scc_int = None
    state.scc_kind = "unsigned_sub_borrow"
    state._write_operand(ins.dsts[0], SymVal(bv=bv_res), ins.pc)


def multiply_low(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    key, prod64_sym = state._get_mul64_prod(a, b)
    prod64_actual = z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv)
    no_hi_bv = z3.Extract(63, 32, prod64_actual) == z3.BitVecVal(0, 32)

    ni, nb = state._combine_nowrap(a, b)
    nb.append(no_hi_bv)

    const_val = _u32(a.const * b.const) if (a.const is not None and b.const is not None) else None
    tid_only = a.tid_only and b.tid_only
    tid_table = (
        tuple(_u32(x * y) for x, y in zip(a.tid_table, b.tid_table))
        if (tid_only and a.tid_table is not None and b.tid_table is not None)
        else None
    )
    ea = state._ensure_tid_exact(a, f"mul_a_pc{ins.pc}") if (not tid_only and a.tid_only) else a.exact
    eb = state._ensure_tid_exact(b, f"mul_b_pc{ins.pc}") if (not tid_only and b.tid_only) else b.exact
    exact_val = (ea * eb) if (ea is not None and eb is not None) else None
    if exact_val is not None:
        ni.append(exact_val < _U32_LIMIT)

    aligned_hi = exact_val if (exact_val is not None and not tid_only) else None
    aligned_mod = min(1 << 30, state._align_of(a) * state._align_of(b))

    res = SymVal(
        bv=a.bv * b.bv,
        exact=exact_val,
        const=const_val,
        tid_only=tid_only,
        tid_table=tid_table,
        nowrap_int=ni,
        nowrap_bv=nb,
        mul64_key=key,
        mul64_part="lo",
        mul64_prod_bv=prod64_sym,
        mul64_exact=exact_val,
        aligned_hi=aligned_hi,
        aligned_mod=aligned_mod,
    )
    state._write_operand(ins.dsts[0], res, ins.pc)


def multiply_high(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    key, prod64_sym = state._get_mul64_prod(a, b)
    bv_res = z3.Extract(63, 32, z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv))
    ni, nb = state._combine_nowrap(a, b)
    ea = state._ensure_tid_exact(a, f"mulhi_a_pc{ins.pc}") if a.tid_only else a.exact
    eb = state._ensure_tid_exact(b, f"mulhi_b_pc{ins.pc}") if b.tid_only else b.exact
    exact_prod = (ea * eb) if (ea is not None and eb is not None) else None
    res = SymVal(
        bv=bv_res,
        exact=None,
        nowrap_int=ni,
        nowrap_bv=nb,
        mul64_key=key,
        mul64_part="hi",
        mul64_prod_bv=prod64_sym,
        mul64_exact=exact_prod,
    )
    state._write_operand(ins.dsts[0], res, ins.pc)


def multiply_high_signed(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    bv_res = z3.Extract(63, 32, z3.SignExt(32, a.bv) * z3.SignExt(32, b.bv))
    state._write_operand(ins.dsts[0], SymVal(bv=bv_res), ins.pc)


def multiply_i24(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    a24 = z3.SignExt(8, z3.Extract(23, 0, a.bv))
    b24 = z3.SignExt(8, z3.Extract(23, 0, b.bv))
    bv_res = a24 * b24

    ni, nb = state._combine_nowrap(a, b)
    nb.append(a.bv == a24)
    nb.append(b.bv == b24)
    nb.append(z3.Extract(63, 32, z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv)) == z3.BitVecVal(0, 32))

    tid_only = a.tid_only and b.tid_only
    tid_table = (
        tuple(_mul_i24_u32(x, y) for x, y in zip(a.tid_table, b.tid_table))
        if (tid_only and a.tid_table is not None and b.tid_table is not None)
        else None
    )
    ea = state._ensure_tid_exact(a, f"mul24_a_pc{ins.pc}") if (not tid_only and a.tid_only) else a.exact
    eb = state._ensure_tid_exact(b, f"mul24_b_pc{ins.pc}") if (not tid_only and b.tid_only) else b.exact
    exact_val = None
    if ea is not None and eb is not None:
        ni.append(z3.And(ea >= 0, ea < (1 << 23)))
        ni.append(z3.And(eb >= 0, eb < (1 << 23)))
        exact_val = ea * eb
        ni.append(exact_val < _U32_LIMIT)

    aligned_hi = exact_val if (exact_val is not None and not tid_only) else None
    aligned_mod = min(1 << 30, state._align_of(a) * state._align_of(b))

    res = SymVal(
        bv=bv_res,
        exact=exact_val,
        tid_only=tid_only,
        tid_table=tid_table,
        nowrap_int=ni,
        nowrap_bv=nb,
        aligned_hi=aligned_hi,
        aligned_mod=aligned_mod,
    )
    state._write_operand(ins.dsts[0], res, ins.pc)


def multiply_u24(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    a24 = z3.ZeroExt(8, z3.Extract(23, 0, a.bv))
    b24 = z3.ZeroExt(8, z3.Extract(23, 0, b.bv))
    bv_res = a24 * b24

    ni, nb = state._combine_nowrap(a, b)
    nb.append(a.bv == a24)
    nb.append(b.bv == b24)
    nb.append(z3.Extract(63, 32, z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv)) == z3.BitVecVal(0, 32))

    tid_only = a.tid_only and b.tid_only
    tid_table = (
        tuple(_mul_u24_u32(x, y) for x, y in zip(a.tid_table, b.tid_table))
        if (tid_only and a.tid_table is not None and b.tid_table is not None)
        else None
    )
    ea = state._ensure_tid_exact(a, f"mulu24_a_pc{ins.pc}") if (not tid_only and a.tid_only) else a.exact
    eb = state._ensure_tid_exact(b, f"mulu24_b_pc{ins.pc}") if (not tid_only and b.tid_only) else b.exact
    exact_val = None
    if ea is not None and eb is not None:
        ni.append(z3.And(ea >= 0, ea < (1 << 24)))
        ni.append(z3.And(eb >= 0, eb < (1 << 24)))
        exact_val = ea * eb
        ni.append(exact_val < _U32_LIMIT)

    state._write_operand(
        ins.dsts[0],
        SymVal(bv=bv_res, exact=exact_val, tid_only=tid_only, tid_table=tid_table, nowrap_int=ni, nowrap_bv=nb),
        ins.pc,
    )


def mad_u24(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    c = state._read_operand(ins.srcs[2], ins.pc)
    a24 = z3.ZeroExt(8, z3.Extract(23, 0, a.bv))
    b24 = z3.ZeroExt(8, z3.Extract(23, 0, b.bv))
    prod = a24 * b24
    bv_res = prod + c.bv
    ni, nb = state._combine_nowrap(a, b, c)
    nb.append(a.bv == a24)
    nb.append(b.bv == b24)
    nb.append(
        z3.ULE(
            z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv) + z3.ZeroExt(32, c.bv),
            z3.BitVecVal(_U32_MASK, 64),
        )
    )
    ea = state._ensure_tid_exact(a, f"mad_a_pc{ins.pc}") if a.tid_only else a.exact
    eb = state._ensure_tid_exact(b, f"mad_b_pc{ins.pc}") if b.tid_only else b.exact
    ec = state._ensure_tid_exact(c, f"mad_c_pc{ins.pc}") if c.tid_only else c.exact
    exact_val = None
    if ea is not None and eb is not None and ec is not None:
        ni.append(z3.And(ea >= 0, ea < (1 << 24), eb >= 0, eb < (1 << 24)))
        exact_val = ea * eb + ec
        ni.append(exact_val < _U32_LIMIT)
    state._write_operand(ins.dsts[0], SymVal(bv=bv_res, exact=exact_val, nowrap_int=ni, nowrap_bv=nb), ins.pc)
