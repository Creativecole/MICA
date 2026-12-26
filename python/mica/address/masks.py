"""Moves, wave-uniform reads, predicates and EXEC masks."""

from __future__ import annotations

import copy
from typing import Any

from mica.address.model import ProofObligation, SymVal, UnsupportedError
from mica.address.state import Instruction, SymbolicState


def move(state: SymbolicState, ins: Instruction) -> None:
    src = state._read_operand(ins.srcs[0], ins.pc)
    state._write_operand(ins.dsts[0], copy.copy(src), ins.pc)


def read_first_lane(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    src = state._read_operand(ins.srcs[0], ins.pc)
    if src.opaque or state.exec_bv.sexpr() != "true":
        state._write_opaque_dsts(ins.dsts, ins.pc)
        return
    # Formally verify wave-uniformity in Z3 BitVec!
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
            p = ins.dsts[0]["Phys"]
            state.named_masks[(str(p["file"]), int(p["start"]))] = pred
        else:
            state.vcc_bv = pred


def save_exec(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    src_pred = state.vcc_bv
    if ins.srcs and "Phys" in ins.srcs[0]:
        p = ins.srcs[0]["Phys"]
        src_pred = state.named_masks.get((str(p["file"]), int(p["start"])), state.vcc_bv)
    if ins.dsts and "Phys" in ins.dsts[0]:
        p = ins.dsts[0]["Phys"]
        state.named_masks[(str(p["file"]), int(p["start"]))] = state.exec_bv
        for k in range(int(p["count"])):
            rkey = (str(p["file"]), int(p["start"]) + k)
            state.regs[rkey] = SymVal(
                bv=z3.BitVec(f"saveexec_{rkey[0]}{rkey[1]}_pc{ins.pc}", 32),
                exact=None,
                opaque=True,
            )
    state.exec_bv = z3.And(state.exec_bv, src_pred)
    # SCC reflects wave-wide (new_exec != 0), not a single lane's exec bit.
    state.scc_bv = z3.Bool(f"scc_saveexec_pc{ins.pc}")
    state.scc_int = None
    state.scc_kind = "unknown"


def restore_exec(state: SymbolicState, ins: Instruction) -> None:
    z3 = state.z3
    if ins.dsts and "Named" in ins.dsts[0] and str(ins.dsts[0]["Named"]).lower() == "exec":
        src_op = ins.srcs[-1]
        if "Int" in src_op:
            iv = int(src_op["Int"])
            if iv == -1 or iv == 0xFFFF_FFFF_FFFF_FFFF:
                restored = z3.BoolVal(True)
            elif iv == 0:
                restored = z3.BoolVal(False)
            else:
                raise UnsupportedError(f"pc:{ins.pc}", f"unsupported exec constant {iv}")
            state.exec_bv = restored if ins.mnemonic == "s_mov_b64" else z3.Or(state.exec_bv, restored)
            return
        if "Phys" in src_op:
            p = src_op["Phys"]
            key = (str(p["file"]), int(p["start"]))
            if key not in state.named_masks:
                raise UnsupportedError(f"pc:{ins.pc}", f"restoring exec from unrecorded mask {key[0]}{key[1]}")
            restored = state.named_masks[key]
            state.exec_bv = restored if ins.mnemonic == "s_mov_b64" else z3.Or(state.exec_bv, restored)
            return
        raise UnsupportedError(f"pc:{ins.pc}", f"unsupported exec write source {src_op!r}")
    raise UnsupportedError(f"pc:{ins.pc}", f"unsupported destination for {ins.mnemonic}")


def conditional_mask(state: SymbolicState, ins: Instruction) -> None:
    a = state._read_operand(ins.srcs[0], ins.pc)
    b = state._read_operand(ins.srcs[1], ins.pc)
    if a.opaque and b.opaque:
        state._write_opaque_dsts(ins.dsts, ins.pc)
        return
    raise UnsupportedError(f"pc:{ins.pc}", f"'{ins.mnemonic}' on non-opaque address operand")
