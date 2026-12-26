"""Moves, wave-uniform reads, predicates and EXEC masks."""

from __future__ import annotations

import copy
from typing import Any, Mapping

from mica.address.model import ProofObligation, SymVal, UnsupportedError
from mica.address.state import Instruction, SymbolicState


def move(state: SymbolicState, ins: Instruction) -> None:
    src = state._read_operand(ins.srcs[0], ins.pc)
    state._write_operand(ins.dsts[0], copy.copy(src), ins.pc)


def read_first_lane(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    src = state._read_operand(ins.srcs[0], ins.pc)
    if src.opaque or not z3.is_true(state.exec_bv):
        state._write_opaque_dsts(ins.dsts, ins.pc)
        return
    tid_peer = z3.BitVec("tid_peer", 32)
    src_peer = z3.substitute(src.bv, (state.tid_bv, tid_peer))
    same_wave = z3.And(
        z3.ULT(tid_peer, z3.BitVecVal(state.wgsize, 32)),
        z3.LShR(state.tid_bv, z3.BitVecVal(6, 32)) == z3.LShR(tid_peer, z3.BitVecVal(6, 32)),
    )
    state.uniformity_obligations_bv.append(
        ProofObligation(
            id=f"readfirstlane_uniform_pc{ins.pc}",
            domain="wave_uniformity",
            statement=f"pc {ins.pc}: v_readfirstlane_b32 source is wave-uniform across all 64 lanes in a wave",
            backend="z3-bitvec",
            query_kind="bv",
            expr=z3.Implies(same_wave, src.bv == src_peer),
        )
    )
    state._write_operand(ins.dsts[0], copy.copy(src), ins.pc)


def compare(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    ea = a.exact if a.exact is not None else (z3.IntVal(a.const) if a.const is not None else None)
    eb = b.exact if b.exact is not None else (z3.IntVal(b.const) if b.const is not None else None)
    pred_int: Any | None = None
    if "_lt_u32" in ins.mnemonic:
        pred = z3.ULT(a.bv, b.bv)
        if ea is not None and eb is not None:
            pred_int = ea < eb
    elif "_le_u32" in ins.mnemonic:
        pred = z3.ULE(a.bv, b.bv)
        if ea is not None and eb is not None:
            pred_int = ea <= eb
    elif "_gt_u32" in ins.mnemonic:
        pred = z3.UGT(a.bv, b.bv)
        if ea is not None and eb is not None:
            pred_int = ea > eb
    elif "_ge_u32" in ins.mnemonic:
        pred = z3.UGE(a.bv, b.bv)
        if ea is not None and eb is not None:
            pred_int = ea >= eb
    elif "_lt_i32" in ins.mnemonic:
        pred = a.bv < b.bv
    elif "_ge_i32" in ins.mnemonic:
        pred = a.bv >= b.bv
    elif "_eq_u32" in ins.mnemonic or "_eq_i32" in ins.mnemonic:
        pred = a.bv == b.bv
        if ea is not None and eb is not None:
            pred_int = ea == eb
    elif "_ne_u32" in ins.mnemonic or "_lg_u32" in ins.mnemonic:
        pred = a.bv != b.bv
        if ea is not None and eb is not None:
            pred_int = ea != eb
    elif "_f32" in ins.mnemonic:
        pred = z3.Bool(f"fcmp_pc{ins.pc}")
    else:
        raise UnsupportedError(f"pc:{ins.pc}", f"unsupported compare opcode '{ins.mnemonic}'")
    if ins.mnemonic.startswith("s_cmp_"):
        state.scc_bv = pred
        state.scc_int = pred_int
        state.scc_kind = "cmp"
    else:
        if ins.dsts and "Phys" in ins.dsts[0]:
            _save_mask(state, ins, pred)
        else:
            state.vcc_bv = pred


def _mask_pair(op: Mapping[str, Any], pc: int) -> tuple[str, int]:
    p = op.get("Phys", {})
    if p.get("file") != "S" or p.get("count") != 2:
        raise UnsupportedError(f"pc:{pc}", "expected an SGPR pair for a saved mask")
    return "S", int(p["start"])


def _read_mask(state: SymbolicState, op: Mapping[str, Any], pc: int) -> Any:
    name = str(op.get("Named", "")).lower()
    if name == "exec":
        return state.exec_bv
    if name == "vcc":
        return state.vcc_bv
    if "Int" in op:
        val = int(op["Int"])
        if val in (0, -1, 0xffff_ffff_ffff_ffff):
            return state.z3.BoolVal(val != 0)
        raise UnsupportedError(f"pc:{pc}", f"unsupported EXEC constant {val}")
    key = _mask_pair(op, pc)
    if key not in state.named_masks:
        raise UnsupportedError(f"pc:{pc}", f"read of unrecorded mask S{key[1]}")
    return state.named_masks[key]


def _save_mask(state: SymbolicState, ins: Instruction, mask: Any) -> None:
    if len(ins.dsts) != 1:
        raise UnsupportedError(f"pc:{ins.pc}", "missing saved mask destination")
    key = _mask_pair(ins.dsts[0], ins.pc)
    state._write_opaque_dsts(ins.dsts, ins.pc)
    state.named_masks[key] = mask


def _set_mask_scc(state: SymbolicState, pc: int) -> None:
    # SCC is a wave-wide nonzero test. A single symbolic lane cannot determine it.
    state.scc_bv = state.z3.Bool(f"scc_mask_pc{pc}")
    state.scc_int = None
    state.scc_kind = "unknown"
    state.last_add_lo = None


def save_exec(state: SymbolicState, ins: Instruction) -> None:
    if len(ins.srcs) != 1:
        raise UnsupportedError(f"pc:{ins.pc}", "expected one saveexec mask source")
    src_pred = _read_mask(state, ins.srcs[0], ins.pc)
    _save_mask(state, ins, state.exec_bv)
    state.exec_bv = state.z3.And(state.exec_bv, src_pred)
    _set_mask_scc(state, ins.pc)


def restore_exec(state: SymbolicState, ins: Instruction) -> None:
    if len(ins.dsts) != 1 or str(ins.dsts[0].get("Named", "")).lower() != "exec":
        raise UnsupportedError(f"pc:{ins.pc}", f"unsupported destination for {ins.mnemonic}")
    expected = 1 if ins.mnemonic == "s_mov_b64" else 2
    if len(ins.srcs) != expected:
        raise UnsupportedError(f"pc:{ins.pc}", f"expected {expected} mask sources")
    sources = [_read_mask(state, op, ins.pc) for op in ins.srcs]
    if expected == 1:
        state.exec_bv = sources[0]
    else:
        state.exec_bv = state.z3.simplify(state.z3.Or(*sources))
        _set_mask_scc(state, ins.pc)


def conditional_mask(state: SymbolicState, ins: Instruction) -> None:
    if len(ins.srcs) >= 3:
        _read_mask(state, ins.srcs[2], ins.pc)
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    if a.opaque or b.opaque:
        state._write_opaque_dsts(ins.dsts, ins.pc)
        return
    raise UnsupportedError(f"pc:{ins.pc}", f"'{ins.mnemonic}' on non-opaque address operand")
