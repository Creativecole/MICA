"""Dispatch physical opcodes to their modeled effects. Unknown operations stop the proof."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from mica.address import arithmetic, bitwise, masks, memory
from mica.address.model import UnsupportedError
from mica.address.state import Instruction, SymbolicState


_NON_ADDRESS_DATA_OPS: frozenset[str] = frozenset(
    {
        "v_add_f32",
        "v_add_f32_dpp",
        "v_dot2_f32_bf16",
        "v_cvt_f32_f16",
        "v_sub_f32",
        "v_mul_f32",
        "v_fma_f32",
        "v_mac_f32",
        "v_fmac_f32",
        "v_accvgpr_write_b32",
        "v_accvgpr_read_b32",
        "v_mfma_f32_16x16x16_bf16",
        "v_mfma_f32_16x16x16_f16",
        "v_mfma_f32_32x32x8_bf16",
        "v_mfma_f32_32x32x8_f16",
        "v_mfma_f32_16x16x32_bf16",
        "v_mfma_f32_16x16x32_fp8_fp8",
        "v_mfma_scale_f32_16x16x128_f8f6f4",
        "v_exp_f32",
        "v_rcp_f32",
        "v_rsq_f32",
        "v_max_f32",
        "v_cvt_f32_u32",
    }
)

_SYNC_AND_NOP_OPS: frozenset[str] = frozenset(
    {
        "s_waitcnt",
        "s_nop",
        "s_barrier",
        "s_setprio",
        "s_endpgm",
    }
)


_EFFECTS: dict[str, Callable[[SymbolicState, Instruction], None]] = {
    "s_add_u32": arithmetic.add,
    "v_add_u32": arithmetic.add,
    "v_add_co_u32": arithmetic.add,
    "s_add_i32": arithmetic.add_signed,
    "s_addc_u32": arithmetic.add_carry,
    "v_addc_co_u32": arithmetic.add_carry,
    "s_min_u32": arithmetic.minimum_u32,
    "s_sub_u32": arithmetic.subtract,
    "v_sub_u32": arithmetic.subtract,
    "s_subb_u32": arithmetic.subtract_borrow,
    "s_mul_i32": arithmetic.multiply_low,
    "v_mul_lo_u32": arithmetic.multiply_low,
    "s_mul_hi_u32": arithmetic.multiply_high,
    "v_mul_hi_u32": arithmetic.multiply_high,
    "s_mul_hi_i32": arithmetic.multiply_high_signed,
    "v_mul_i32_i24": arithmetic.multiply_i24,
    "v_mul_u32_u24": arithmetic.multiply_u24,
    "v_mad_u32_u24": arithmetic.mad_u24,
    "s_lshl_b32": bitwise.shift_left,
    "v_lshlrev_b32": bitwise.shift_left,
    "s_lshr_b32": bitwise.shift_right,
    "v_lshrrev_b32": bitwise.shift_right,
    "s_ashr_i32": bitwise.arithmetic_shift,
    "v_and_b32": bitwise.and_or,
    "s_and_b32": bitwise.and_or,
    "v_or_b32": bitwise.and_or,
    "s_or_b32": bitwise.and_or,
    "v_xor_b32": bitwise.xor,
    "s_xor_b32": bitwise.xor,
    "v_lshl_or_b32": bitwise.shift_or,
    "v_add_lshl_u32": bitwise.add_shift,
    "s_mov_b32": masks.move,
    "v_mov_b32": masks.move,
    "v_readfirstlane_b32": masks.read_first_lane,
    "s_and_saveexec_b64": masks.save_exec,
    "s_mov_b64": masks.restore_exec,
    "s_or_b64": masks.restore_exec,
    "v_cndmask_b32": masks.conditional_mask,
    "v_cndmask_b32_e64": masks.conditional_mask,
    "s_load_dword": memory.scalar_load,
    "s_load_dwordx2": memory.scalar_load,
    "buffer_load_ushort": memory.buffer_load,
    "buffer_load_dword": memory.buffer_load,
    "buffer_load_dwordx2": memory.buffer_load,
    "buffer_load_dwordx4": memory.buffer_load,
    "buffer_store_dword": memory.buffer_store,
    "buffer_store_dwordx2": memory.buffer_store,
    "buffer_store_dwordx4": memory.buffer_store,
    "ds_read_b32": memory.ds_read,
    "ds_read_b64": memory.ds_read,
    "ds_read_b128": memory.ds_read,
    "ds_write_b32": memory.ds_write,
    "ds_write_b64": memory.ds_write,
    "ds_write_b128": memory.ds_write,
    "ds_bpermute_b32": memory.ds_permute,
}


class CDNASymbolicMachine(SymbolicState):
    """Execute one instruction, returning a label when control transfers."""

    def step(
        self,
        pc: int,
        instr: Mapping[str, Any],
        *,
        phase: str,
        path_cond_int: Sequence[Any] = (),
        path_cond_bv: Sequence[Any] = (),
        record_mem: bool = True,
    ) -> str | None:
        """Executes one physical instruction. Returns branch label if control-flow op, else None."""
        mn = str(instr.get("mnemonic", "")).lower()
        if not mn:
            return None
        if mn in _SYNC_AND_NOP_OPS:
            return None

        dsts = instr.get("dsts", [])
        srcs = instr.get("srcs", [])
        flags, kv = self._parse_mods(instr.get("mods", []))
        if mn in _NON_ADDRESS_DATA_OPS:
            self._write_opaque_dsts(dsts, pc)
            return None
        if mn in ("s_branch", "s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_vccz", "s_cbranch_vccnz", "s_cbranch_execz"):
            if srcs and "Label" in srcs[0]:
                return str(srcs[0]["Label"])
            raise UnsupportedError(f"pc:{pc}", f"branch '{mn}' without label target")
        effect = masks.compare if mn.startswith(("v_cmp_", "s_cmp_")) else _EFFECTS.get(mn)
        if effect is None:
            raise UnsupportedError(f"pc:{pc}", f"unrecognized instruction '{mn}'")
        try:
            offset = int(kv.get("offset", "0"), 0)
        except ValueError as exc:
            raise UnsupportedError(f"pc:{pc}", "expected an integer offset") from exc
        if mn.startswith("ds_") and not 0 <= offset < 1 << 16:
            raise UnsupportedError(f"pc:{pc}", f"DS offset {offset} exceeds the 16-bit encoding")
        if mn == "ds_bpermute_b32" and offset:
            raise UnsupportedError(f"pc:{pc}", "ds_bpermute_b32 with a nonzero offset")
        effect(self, Instruction(
            pc=pc, mnemonic=mn, dsts=dsts, srcs=srcs, flags=flags,
            offset=offset, lds_access=instr.get("lds_access"),
            phase=phase, path_cond_int=path_cond_int, path_cond_bv=path_cond_bv,
            record_mem=record_mem,
        ))
        return None
