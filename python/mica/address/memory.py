"""Kernarg, global and LDS accesses recorded during symbolic execution."""

from __future__ import annotations

import copy

from mica.address.model import (
    MemAccessRecord,
    UnsupportedError,
    _EXPECTED_RSRC3_FLAGS,
    _identify_buffer_for_srsrc,
)
from mica.address.state import Instruction, SymbolicState


def scalar_load(state: SymbolicState, ins: Instruction) -> None:
    base_pair = state._read_phys_tuple(ins.srcs[0], 2, ins.pc)
    if (base_pair[0].kernarg_part, base_pair[1].kernarg_part) != ("lo", "hi"):
        if ins.mnemonic != "s_load_dword":
            raise UnsupportedError(f"pc:{ins.pc}", f"{ins.mnemonic} from non-kernarg base pointer")
        off_sym = state._read_operand(ins.srcs[1], ins.pc)
        buf_match = _identify_buffer_for_srsrc(base_pair, dict(state.buffers_map))
        if buf_match is None:
            raise UnsupportedError(f"pc:{ins.pc}", "s_load_dword from unbound non-kernarg pointer")
        buf_name, _ = buf_match
        if ins.record_mem:
            state.mem_accesses.append(
                MemAccessRecord(
                    pc=ins.pc,
                    phase=ins.phase,
                    mnemonic=ins.mnemonic,
                    kind="smem_load",
                    width=4,
                    align=4,
                    voffset=off_sym,
                    soffset=state._const_sym(0),
                    inst_offset=0,
                    srsrc_regs=(base_pair[0], base_pair[1], state._const_sym(0), state._const_sym(_EXPECTED_RSRC3_FLAGS)),
                    m0_val=None,
                    exec_mask_bv=state.exec_bv,
                    path_cond_int=list(ins.path_cond_int),
                    path_cond_bv=list(ins.path_cond_bv),
                    lds_access=None,
                )
            )
        if buf_name in state.smem_value_bindings:
            bound = copy.copy(state.smem_value_bindings[buf_name])
            state._write_operand(ins.dsts[0], bound, ins.pc)
        else:
            state._write_opaque_dsts(ins.dsts, ins.pc)
        return
    if "Int" not in ins.srcs[1]:
        raise UnsupportedError(f"pc:{ins.pc}", f"{ins.mnemonic} with non-constant kernarg offset")
    off = int(ins.srcs[1]["Int"])
    if off not in state.kernarg_by_offset:
        raise UnsupportedError(f"pc:{ins.pc}", f"{ins.mnemonic} at undeclared kernarg offset {off}")
    _, sz, lo, hi = state.kernarg_by_offset[off]
    p = ins.dsts[0]["Phys"]
    f, start, count = str(p["file"]), int(p["start"]), int(p["count"])
    if ins.mnemonic == "s_load_dwordx2":
        if sz != 8 or hi is None or count != 2:
            raise UnsupportedError(f"pc:{ins.pc}", f"s_load_dwordx2 size mismatch at offset {off}")
        state._write_register(f, start, lo)
        state._write_register(f, start + 1, hi)
    else:
        if sz != 4 or count != 1:
            raise UnsupportedError(f"pc:{ins.pc}", f"s_load_dword size mismatch at offset {off}")
        state._write_register(f, start, lo)
    if ins.record_mem:
        state.kernarg_pcs.add(ins.pc)


def buffer_load(state: SymbolicState, ins: Instruction) -> None:
    if "offen" not in ins.flags:
        raise UnsupportedError(f"pc:{ins.pc}", f"MUBUF '{ins.mnemonic}' missing required 'offen' modifier")
    if "idxen" in ins.flags or "addr64" in ins.flags:
        raise UnsupportedError(f"pc:{ins.pc}", f"MUBUF '{ins.mnemonic}' uses unmodeled addressing modifier in {sorted(ins.flags)}")
    if not (0 <= ins.offset < 4096):
        raise UnsupportedError(f"pc:{ins.pc}", f"MUBUF '{ins.mnemonic}' offset {ins.offset} outside 12-bit range [0, 4095]")
    width = {"buffer_load_ushort": 2, "buffer_load_dword": 4, "buffer_load_dwordx2": 8, "buffer_load_dwordx4": 16}[ins.mnemonic]
    voff = state._read_operand(ins.srcs[0], ins.pc)
    srsrc = state._read_phys_tuple(ins.srcs[1], 4, ins.pc)
    soff = state._read_operand(ins.srcs[2], ins.pc)
    is_lds = "lds" in ins.flags
    if width == 2 and is_lds:
        raise UnsupportedError(f"pc:{ins.pc}", "unmodeled 16-bit LDS transfer")
    if ins.record_mem:
        state.mem_accesses.append(
            MemAccessRecord(
                pc=ins.pc,
                phase=ins.phase,
                mnemonic=ins.mnemonic,
                kind="buffer_load_lds" if is_lds else "buffer_load",
                width=width,
                align=min(4, width),
                voffset=voff,
                soffset=soff,
                inst_offset=ins.offset,
                srsrc_regs=srsrc,  # type: ignore[arg-type]
                m0_val=copy.copy(state.m0) if is_lds else None,
                exec_mask_bv=state.exec_bv,
                path_cond_int=list(ins.path_cond_int),
                path_cond_bv=list(ins.path_cond_bv),
                lds_access=ins.lds_access,
            )
        )
    if not is_lds:
        state._write_opaque_dsts(ins.dsts, ins.pc)


def buffer_store(state: SymbolicState, ins: Instruction) -> None:
    if "offen" not in ins.flags:
        raise UnsupportedError(f"pc:{ins.pc}", f"MUBUF '{ins.mnemonic}' missing required 'offen' modifier")
    if "idxen" in ins.flags or "addr64" in ins.flags:
        raise UnsupportedError(f"pc:{ins.pc}", f"MUBUF '{ins.mnemonic}' uses unmodeled addressing modifier in {sorted(ins.flags)}")
    if not (0 <= ins.offset < 4096):
        raise UnsupportedError(f"pc:{ins.pc}", f"MUBUF '{ins.mnemonic}' offset {ins.offset} outside 12-bit range [0, 4095]")
    width = {"buffer_store_dword": 4, "buffer_store_dwordx2": 8, "buffer_store_dwordx4": 16}[ins.mnemonic]
    voff = state._read_operand(ins.srcs[1], ins.pc)
    srsrc = state._read_phys_tuple(ins.srcs[2], 4, ins.pc)
    soff = state._read_operand(ins.srcs[3], ins.pc)
    if ins.record_mem:
        state.mem_accesses.append(
            MemAccessRecord(
                pc=ins.pc,
                phase=ins.phase,
                mnemonic=ins.mnemonic,
                kind="buffer_store",
                width=width,
                align=4,
                voffset=voff,
                soffset=soff,
                inst_offset=ins.offset,
                srsrc_regs=srsrc,  # type: ignore[arg-type]
                m0_val=None,
                exec_mask_bv=state.exec_bv,
                path_cond_int=list(ins.path_cond_int),
                path_cond_bv=list(ins.path_cond_bv),
                lds_access=None,
            )
        )


def ds_read(state: SymbolicState, ins: Instruction) -> None:
    width = {"ds_read_b32": 4, "ds_read_b64": 8, "ds_read_b128": 16}[ins.mnemonic]
    vaddr = state._read_operand(ins.srcs[0], ins.pc)
    if ins.record_mem:
        state.mem_accesses.append(
            MemAccessRecord(
                pc=ins.pc,
                phase=ins.phase,
                mnemonic=ins.mnemonic,
                kind="ds_read",
                width=width,
                align=width,
                voffset=vaddr,
                soffset=None,
                inst_offset=ins.offset,
                srsrc_regs=None,
                m0_val=None,
                exec_mask_bv=state.exec_bv,
                path_cond_int=list(ins.path_cond_int),
                path_cond_bv=list(ins.path_cond_bv),
                lds_access=ins.lds_access,
            )
        )
    state._write_opaque_dsts(ins.dsts, ins.pc)


def ds_write(state: SymbolicState, ins: Instruction) -> None:
    width = {"ds_write_b32": 4, "ds_write_b64": 8, "ds_write_b128": 16}[ins.mnemonic]
    vaddr = state._read_operand(ins.srcs[0], ins.pc)
    if ins.record_mem:
        state.mem_accesses.append(
            MemAccessRecord(
                pc=ins.pc,
                phase=ins.phase,
                mnemonic=ins.mnemonic,
                kind="ds_write",
                width=width,
                align=width,
                voffset=vaddr,
                soffset=None,
                inst_offset=ins.offset,
                srsrc_regs=None,
                m0_val=None,
                exec_mask_bv=state.exec_bv,
                path_cond_int=list(ins.path_cond_int),
                path_cond_bv=list(ins.path_cond_bv),
                lds_access=ins.lds_access,
            )
        )


def ds_permute(state: SymbolicState, ins: Instruction) -> None:
    peer = state._read_operand(ins.srcs[0], ins.pc)
    if ins.record_mem:
        state.mem_accesses.append(
            MemAccessRecord(
                pc=ins.pc,
                phase=ins.phase,
                mnemonic=ins.mnemonic,
                kind="ds_bpermute",
                width=4,
                align=4,
                voffset=peer,
                soffset=None,
                inst_offset=0,
                srsrc_regs=None,
                m0_val=None,
                exec_mask_bv=state.exec_bv,
                path_cond_int=list(ins.path_cond_int),
                path_cond_bv=list(ins.path_cond_bv),
                lds_access=None,
            )
        )
    state._write_opaque_dsts(ins.dsts, ins.pc)
