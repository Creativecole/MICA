"""Shifts, alignment and XOR address transformations."""

from __future__ import annotations

from typing import Any

from mica.address.model import ProofObligation, SymVal, _U32_LIMIT, _u32
from mica.address.state import Instruction, SymbolicState


def shift_left(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    val, sh = (
        (state._read_operand(ins.srcs[0], ins.pc), state._read_operand(ins.srcs[1], ins.pc))
        if ins.mnemonic == "s_lshl_b32"
        else (state._read_operand(ins.srcs[1], ins.pc), state._read_operand(ins.srcs[0], ins.pc))
    )
    sh5 = (
        z3.BitVecVal(sh.const & 31, 32)
        if sh.const is not None
        else z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
    )
    bv_res = val.bv << sh5

    ni, nb = state._combine_nowrap(val, sh)
    nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
    nb.append(z3.LShR(bv_res, sh5) == val.bv)
    if sh.const is not None:
        if not (0 <= sh.const < 32):
            ni.append(z3.BoolVal(False))
    elif sh.exact is not None:
        ni.append(z3.And(sh.exact >= 0, sh.exact < 32))
    if ins.mnemonic == "s_lshl_b32":
        state.scc_bv = bv_res != z3.BitVecVal(0, 32)
        state.scc_int = None
        state.scc_kind = "salu_nonzero"

    const_val = (
        _u32(val.const << (sh.const & 31))
        if (val.const is not None and sh.const is not None)
        else None
    )
    tid_only = val.tid_only and sh.tid_only
    tid_table = (
        tuple(_u32(x << (y & 31)) for x, y in zip(val.tid_table, sh.tid_table))
        if (tid_only and val.tid_table is not None and sh.tid_table is not None)
        else None
    )
    exact_val = None
    aligned_hi = None
    aligned_mod = 1
    if sh.const is not None and 0 <= sh.const < 32:
        factor = 1 << sh.const
        if tid_only:
            if val.exact is not None:
                exact_val = val.exact * factor
                ni.append(exact_val < _U32_LIMIT)
        elif val.exact is not None:
            exact_val = val.exact * factor
            ni.append(exact_val < _U32_LIMIT)
            aligned_hi = exact_val
            aligned_mod = min(1 << 30, state._align_of(val) * factor)

    state._write_operand(
        ins.dsts[0],
        SymVal(
            bv=bv_res,
            exact=exact_val,
            const=const_val,
            tid_only=tid_only,
            tid_table=tid_table,
            nowrap_int=ni,
            nowrap_bv=nb,
            aligned_hi=aligned_hi,
            aligned_mod=aligned_mod,
        ),
        ins.pc,
    )


def shift_right(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    val, sh = (
        (state._read_operand(ins.srcs[0], ins.pc), state._read_operand(ins.srcs[1], ins.pc))
        if ins.mnemonic == "s_lshr_b32"
        else (state._read_operand(ins.srcs[1], ins.pc), state._read_operand(ins.srcs[0], ins.pc))
    )
    sh5 = (
        z3.BitVecVal(sh.const & 31, 32)
        if sh.const is not None
        else z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
    )
    bv_res = z3.LShR(val.bv, sh5)
    ni, nb = state._combine_nowrap(val, sh)
    nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
    if sh.const is not None and not (0 <= sh.const < 32):
        ni.append(z3.BoolVal(False))
    elif sh.exact is not None:
        ni.append(z3.And(sh.exact >= 0, sh.exact < 32))
    if ins.mnemonic == "s_lshr_b32":
        state.scc_bv = bv_res != z3.BitVecVal(0, 32)
        state.scc_int = None
        state.scc_kind = "salu_nonzero"
    const_val = (
        (val.const >> (sh.const & 31))
        if (val.const is not None and sh.const is not None)
        else None
    )
    tid_only = val.tid_only and sh.tid_only
    tid_table = (
        tuple(x >> (y & 31) for x, y in zip(val.tid_table, sh.tid_table))
        if (tid_only and val.tid_table is not None and sh.tid_table is not None)
        else None
    )
    if ins.mnemonic in ("s_and_b32", "s_or_b32"):
        state.scc_bv = bv_res != z3.BitVecVal(0, 32)
        state.scc_int = None
        state.scc_kind = "salu_nonzero"
    exact_val: Any | None = None
    new_align = 1
    if val.exact is not None and sh.const is not None and 0 <= sh.const < 32:
        if sh.const == 0:
            exact_val = val.exact
            new_align = val.aligned_mod
        else:
            div = 1 << sh.const
            ni.append(z3.And(val.exact >= 0, val.exact < _U32_LIMIT))
            exact_val = val.exact / div
            new_align = (val.aligned_mod // div) if (val.aligned_mod % div == 0) else 1
    state._write_operand(
        ins.dsts[0],
        SymVal(
            bv=bv_res,
            exact=exact_val,
            const=const_val,
            tid_only=tid_only,
            tid_table=tid_table,
            nowrap_int=ni,
            nowrap_bv=nb,
            aligned_mod=new_align,
        ),
        ins.pc,
    )


def arithmetic_shift(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    val = state._read_operand(ins.srcs[0], ins.pc)
    sh = state._read_operand(ins.srcs[1], ins.pc)
    sh5 = (
        z3.BitVecVal(sh.const & 31, 32)
        if sh.const is not None
        else z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
    )
    bv_res = val.bv >> sh5
    ni, nb = state._combine_nowrap(val, sh)
    nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
    state.scc_bv = bv_res != z3.BitVecVal(0, 32)
    state.scc_int = None
    state.scc_kind = "salu_nonzero"
    state._write_operand(ins.dsts[0], SymVal(bv=bv_res, nowrap_int=ni, nowrap_bv=nb), ins.pc)


def and_or(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    is_and = "and" in ins.mnemonic
    bv_res = (a.bv & b.bv) if is_and else (a.bv | b.bv)
    ni, nb = state._combine_nowrap(a, b)
    const_val = (
        (a.const & b.const if is_and else a.const | b.const)
        if (a.const is not None and b.const is not None)
        else None
    )
    tid_only = a.tid_only and b.tid_only
    tid_table = (
        tuple((x & y if is_and else x | y) for x, y in zip(a.tid_table, b.tid_table))
        if (tid_only and a.tid_table is not None and b.tid_table is not None)
        else None
    )
    if ins.mnemonic in ("s_and_b32", "s_or_b32"):
        state.scc_bv = bv_res != z3.BitVecVal(0, 32)
        state.scc_int = None
        state.scc_kind = "salu_nonzero"
    exact_val: Any | None = None
    if is_and:
        v_op, m_op = (a, b) if (b.const is not None and a.exact is not None) else ((b, a) if (a.const is not None and b.exact is not None) else (None, None))
        if v_op is not None and m_op is not None:
            mc = int(m_op.const)
            if mc >= 0 and (mc & (mc + 1)) == 0:
                ni.append(z3.And(v_op.exact >= 0, v_op.exact < _U32_LIMIT))
                exact_val = v_op.exact % (mc + 1)
    state._write_operand(
        ins.dsts[0],
        SymVal(bv=bv_res, exact=exact_val, const=const_val, tid_only=tid_only, tid_table=tid_table, nowrap_int=ni, nowrap_bv=nb),
        ins.pc,
    )


def xor(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    bv_res = a.bv ^ b.bv
    ni, nb = state._combine_nowrap(a, b)
    const_val = (a.const ^ b.const) if (a.const is not None and b.const is not None) else None
    tid_only = a.tid_only and b.tid_only
    tid_table = (
        tuple(x ^ y for x, y in zip(a.tid_table, b.tid_table))
        if (tid_only and a.tid_table is not None and b.tid_table is not None)
        else None
    )
    exact_val = None
    aligned_hi = None
    aligned_mod = 1
    aligned_lo = None

    if not tid_only:
        # Exact XOR-block commutativity when XORing a small constant mask into
        # `aligned_hi + aligned_lo` where `M | aligned_hi` and `aligned_lo < M`.
        c_op, v_op = (a, b) if a.const is not None else ((b, a) if b.const is not None else (None, None))
        if c_op is not None and v_op is not None and v_op.aligned_hi is not None:
            mask_val = c_op.const
            assert mask_val is not None
            block_m = 1 << mask_val.bit_length() if mask_val > 0 else 1
            if v_op.aligned_mod % block_m == 0:
                lo_sym = v_op.aligned_lo if v_op.aligned_lo is not None else state._const_sym(0)
                if lo_sym.tid_only and lo_sym.tid_table is not None and max(lo_sym.tid_table) < block_m:
                    # Emit Z3 BitVec proof of XOR-block commutativity lemma once per (block_m, mask_val).
                    if (block_m, mask_val) not in state._proved_xor_mods:
                        state._proved_xor_mods.add((block_m, mask_val))
                        hb, lb = z3.BitVec("xor_hi", 32), z3.BitVec("xor_lo", 32)
                        lemma = z3.Implies(
                            z3.And(
                                (hb & z3.BitVecVal(block_m - 1, 32)) == z3.BitVecVal(0, 32),
                                z3.ULT(lb, z3.BitVecVal(block_m, 32)),
                            ),
                            ((hb + lb) ^ z3.BitVecVal(mask_val, 32)) == (hb + (lb ^ z3.BitVecVal(mask_val, 32))),
                        )
                        state.xor_lemma_obligations_bv.append(
                            ProofObligation(
                                id=f"xor_block_lemma_m{block_m}_c{mask_val}",
                                domain="address_bitvec_lemma",
                                statement=f"For {block_m}-aligned base and offset < {block_m}, (base + off) ^ {mask_val} == base + (off ^ {mask_val})",
                                backend="z3-bitvec",
                                query_kind="bv",
                                expr=lemma,
                            )
                        )
                    new_lo = SymVal(
                        bv=lo_sym.bv ^ c_op.bv,
                        tid_only=True,
                        tid_table=tuple(x ^ mask_val for x in lo_sym.tid_table),
                        nowrap_int=list(lo_sym.nowrap_int),
                        nowrap_bv=list(lo_sym.nowrap_bv),
                    )
                    # Verify lo_sym < block_m in Z3 BitVec!
                    state.tid_bridge_obligations_bv.append(
                        ProofObligation(
                            id=f"xor_lo_bound_pc{ins.pc}",
                            domain="address_bitvec_bridge",
                            statement=f"pc {ins.pc}: low offset < {block_m} for exact XOR-{mask_val} commutativity",
                            backend="z3-bitvec",
                            query_kind="bv",
                            expr=z3.ULT(lo_sym.bv, z3.BitVecVal(block_m, 32)),
                        )
                    )
                    new_lo_int = state._ensure_tid_exact(new_lo, f"xor_lo_pc{ins.pc}")
                    exact_val = v_op.aligned_hi + new_lo_int
                    ni.append(exact_val < _U32_LIMIT)
                    aligned_hi = v_op.aligned_hi
                    aligned_mod = v_op.aligned_mod
                    aligned_lo = new_lo

    if ins.mnemonic == "s_xor_b32":
        state.scc_bv = bv_res != z3.BitVecVal(0, 32)
        state.scc_int = None
        state.scc_kind = "salu_nonzero"
    state._write_operand(
        ins.dsts[0],
        SymVal(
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
        ),
        ins.pc,
    )


def shift_or(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    val = state._read_operand(ins.srcs[0], ins.pc)
    sh = state._read_operand(ins.srcs[1], ins.pc)
    mask = state._read_operand(ins.srcs[2], ins.pc)
    sh5 = z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
    shifted = val.bv << sh5
    bv_res = shifted | mask.bv
    ni, nb = state._combine_nowrap(val, sh, mask)
    nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
    nb.append(z3.LShR(shifted, sh5) == val.bv)
    tid_only = val.tid_only and sh.tid_only and mask.tid_only
    tid_table = (
        tuple(_u32(x << (y & 31)) | z for x, y, z in zip(val.tid_table, sh.tid_table, mask.tid_table))
        if (tid_only and val.tid_table and sh.tid_table and mask.tid_table)
        else None
    )
    state._write_operand(
        ins.dsts[0], SymVal(bv=bv_res, tid_only=tid_only, tid_table=tid_table, nowrap_int=ni, nowrap_bv=nb), ins.pc
    )


def add_shift(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    sh = state._read_operand(ins.srcs[2], ins.pc)
    sum_bv = a.bv + b.bv
    carry = z3.Extract(32, 32, z3.ZeroExt(1, a.bv) + z3.ZeroExt(1, b.bv)) == z3.BitVecVal(1, 1)
    sh5 = z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
    bv_res = sum_bv << sh5
    ni, nb = state._combine_nowrap(a, b, sh)
    nb.extend([z3.Not(carry), z3.ULT(sh.bv, z3.BitVecVal(32, 32)), z3.LShR(bv_res, sh5) == sum_bv])
    exact_val = None
    if sh.const is not None and 0 <= sh.const < 32 and a.exact is not None and b.exact is not None:
        exact_val = (a.exact + b.exact) * (1 << sh.const)
        ni.append(exact_val < _U32_LIMIT)
    state._write_operand(ins.dsts[0], SymVal(bv=bv_res, exact=exact_val, nowrap_int=ni, nowrap_bv=nb), ins.pc)
