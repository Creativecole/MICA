"""Typed instruction constructors (`O.*`) returning immutable [`OpCall`] descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mica.dsl import LdsRegion, Val, ValSlice

_NAMED_REGS = frozenset(
    {"m0", "vcc", "vcc_lo", "vcc_hi", "exec", "exec_lo", "exec_hi", "scc", "off", "null"}
)


@dataclass(frozen=True)
class OpCall:
    """Immutable instruction record passed to `b.emit(op)`."""

    mnemonic: str
    dsts: tuple[Any, ...] = ()
    srcs: tuple[Any, ...] = ()
    mods: tuple[dict[str, Any], ...] = ()
    lds_access: dict[str, Any] | None = None
    comment: str | None = None
    store_order: bool = False


def _width(x: Any) -> int | None:
    if isinstance(x, (Val, ValSlice)):
        return x.dwords
    if isinstance(x, str) and x.lower() in {"vcc", "exec"}:
        return 2
    if isinstance(x, str) and x.lower() in {"m0", "vcc_lo", "vcc_hi", "exec_lo", "exec_hi", "scc", "null"}:
        return 1
    return None


def _reg_file(x: Any) -> str | None:
    if isinstance(x, Val):
        return x.file
    if isinstance(x, ValSlice):
        return x.base.file
    if isinstance(x, str) and x.lower() in _NAMED_REGS and x.lower() != "off":
        return "S"
    return None


def _is_sgpr_operand(x: Any) -> bool:
    return _reg_file(x) == "S"


def _check_reg(
    x: Any,
    files: str,
    *,
    dwords: int | None = None,
    name: str = "operand",
    allow_off: bool = False,
    allow_dst: bool = False,
) -> None:
    if isinstance(x, Val):
        file_ok = x.file in files
    elif isinstance(x, ValSlice):
        file_ok = x.base.file in files
    elif isinstance(x, str) and x.lower() in _NAMED_REGS:
        low = x.lower()
        if low == "off":
            file_ok = allow_off
        elif allow_dst and low == "scc":
            raise ValueError(f"{name} cannot write read-only/implicit register 'scc'")
        else:
            file_ok = "S" in files
    else:
        raise TypeError(f"{name} must be a register in {files!r}, got {type(x).__name__} ({x!r})")
    if not file_ok:
        raise ValueError(f"{name} must be in register file {files!r}, got {x!r}")
    if dwords is not None:
        w = _width(x)
        if w is not None and w != dwords:
            raise ValueError(f"{name} must be {dwords} dword(s), got {w} ({x!r})")


def _check_src(x: Any, *, allow_vec: bool = True, name: str = "src") -> None:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return
    if isinstance(x, str) and x.lower() in _NAMED_REGS:
        low = x.lower()
        if low == "off":
            raise ValueError(f"{name} cannot use 'off' as a source operand")
        return
    files = "VS" if allow_vec else "S"
    _check_reg(x, files, name=name)


def _salu1(mnem: str, dst: Any, src0: Any, *, dwords: int = 1, comment: str | None = None) -> OpCall:
    _check_reg(dst, "S", dwords=dwords, name=f"{mnem} dst", allow_dst=True)
    _check_src(src0, allow_vec=False, name=f"{mnem} src0")
    return OpCall(mnem, (dst,), (src0,), comment=comment)


def _salu2(mnem: str, dst: Any, src0: Any, src1: Any, *, dwords: int = 1, comment: str | None = None) -> OpCall:
    _check_reg(dst, "S", dwords=dwords, name=f"{mnem} dst", allow_dst=True)
    _check_src(src0, allow_vec=False, name=f"{mnem} src0")
    _check_src(src1, allow_vec=False, name=f"{mnem} src1")
    return OpCall(mnem, (dst,), (src0, src1), comment=comment)


def _valu1(mnem: str, dst: Any, src0: Any, *, comment: str | None = None) -> OpCall:
    _check_reg(dst, "V", dwords=1, name=f"{mnem} dst", allow_dst=True)
    _check_src(src0, allow_vec=True, name=f"{mnem} src0")
    return OpCall(mnem, (dst,), (src0,), comment=comment)


def _valu2(mnem: str, dst: Any, src0: Any, src1: Any, *, comment: str | None = None) -> OpCall:
    _check_reg(dst, "V", dwords=1, name=f"{mnem} dst", allow_dst=True)
    _check_src(src0, allow_vec=True, name=f"{mnem} src0")
    _check_src(src1, allow_vec=True, name=f"{mnem} src1")
    return OpCall(mnem, (dst,), (src0, src1), comment=comment)


def _valu3(mnem: str, dst: Any, src0: Any, src1: Any, src2: Any, *, comment: str | None = None) -> OpCall:
    _check_reg(dst, "V", dwords=1, name=f"{mnem} dst", allow_dst=True)
    _check_src(src0, allow_vec=True, name=f"{mnem} src0")
    _check_src(src1, allow_vec=True, name=f"{mnem} src1")
    _check_src(src2, allow_vec=True, name=f"{mnem} src2")
    return OpCall(mnem, (dst,), (src0, src1, src2), comment=comment)


class _Ops:
    """Namespace of typed CDNA 3/4 instruction constructors."""

    # --- Control flow, hints, sync ---
    @staticmethod
    def s_nop(count: int = 0, *, comment: str | None = None) -> OpCall:
        if not 0 <= count <= 15:
            raise ValueError(f"s_nop count must be in 0..=15, got {count}")
        return OpCall("s_nop", (), (count,), comment=comment)

    @staticmethod
    def s_setprio(level: int, *, comment: str | None = None) -> OpCall:
        if not 0 <= level <= 3:
            raise ValueError(f"s_setprio level must be in 0..=3, got {level}")
        return OpCall("s_setprio", (), (level,), comment=comment)

    @staticmethod
    def s_sleep(count: int, *, comment: str | None = None) -> OpCall:
        if not 0 <= count <= 127:
            raise ValueError(f"s_sleep count must be in 0..=127, got {count}")
        return OpCall("s_sleep", (), (count,), comment=comment)

    @staticmethod
    def s_barrier(*, comment: str | None = None) -> OpCall:
        return OpCall("s_barrier", comment=comment)

    @staticmethod
    def s_endpgm() -> OpCall:
        return OpCall("s_endpgm")

    # --- Scalar ALU ---
    @staticmethod
    def s_mov_b32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _salu1("s_mov_b32", dst, src, comment=comment)

    @staticmethod
    def s_mov_b64(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _salu1("s_mov_b64", dst, src, dwords=2, comment=comment)

    @staticmethod
    def s_add_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_add_u32", dst, a, b, comment=comment)

    @staticmethod
    def s_add_i32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_add_i32", dst, a, b, comment=comment)

    @staticmethod
    def s_addc_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_addc_u32", dst, a, b, comment=comment)

    @staticmethod
    def s_sub_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_sub_u32", dst, a, b, comment=comment)

    @staticmethod
    def s_sub_i32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_sub_i32", dst, a, b, comment=comment)

    @staticmethod
    def s_mul_i32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_mul_i32", dst, a, b, comment=comment)

    @staticmethod
    def s_mul_hi_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_mul_hi_u32", dst, a, b, comment=comment)

    @staticmethod
    def s_lshl_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_lshl_b32", dst, a, b, comment=comment)

    @staticmethod
    def s_lshr_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_lshr_b32", dst, a, b, comment=comment)

    @staticmethod
    def s_ashr_i32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_ashr_i32", dst, a, b, comment=comment)

    @staticmethod
    def s_and_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_and_b32", dst, a, b, comment=comment)

    @staticmethod
    def s_or_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_or_b32", dst, a, b, comment=comment)

    @staticmethod
    def s_xor_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_xor_b32", dst, a, b, comment=comment)

    @staticmethod
    def s_and_b64(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_and_b64", dst, a, b, dwords=2, comment=comment)

    @staticmethod
    def s_or_b64(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_or_b64", dst, a, b, dwords=2, comment=comment)

    @staticmethod
    def s_xor_b64(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_xor_b64", dst, a, b, dwords=2, comment=comment)

    @staticmethod
    def s_and_saveexec_b64(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _salu1("s_and_saveexec_b64", dst, src, dwords=2, comment=comment)

    @staticmethod
    def s_andn2_saveexec_b64(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _salu1("s_andn2_saveexec_b64", dst, src, dwords=2, comment=comment)

    @staticmethod
    def s_cselect_b32(dst: Any, t: Any, f: Any, *, comment: str | None = None) -> OpCall:
        return _salu2("s_cselect_b32", dst, t, f, comment=comment)

    # --- Vector ALU ---
    @staticmethod
    def v_mov_b32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu1("v_mov_b32", dst, src, comment=comment)

    @staticmethod
    def v_add_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_add_u32", dst, a, b, comment=comment)

    @staticmethod
    def v_sub_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_sub_u32", dst, a, b, comment=comment)

    @staticmethod
    def v_subrev_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_subrev_u32", dst, a, b, comment=comment)

    @staticmethod
    def v_mul_lo_u32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_mul_lo_u32", dst, a, b, comment=comment)

    @staticmethod
    def v_mul_u32_u24(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_mul_u32_u24", dst, a, b, comment=comment)

    @staticmethod
    def v_mul_i32_i24(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_mul_i32_i24", dst, a, b, comment=comment)

    @staticmethod
    def v_mad_u32_u24(dst: Any, a: Any, b: Any, c: Any, *, comment: str | None = None) -> OpCall:
        return _valu3("v_mad_u32_u24", dst, a, b, c, comment=comment)

    @staticmethod
    def v_add_f32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_add_f32", dst, a, b, comment=comment)

    @staticmethod
    def v_sub_f32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_sub_f32", dst, a, b, comment=comment)

    @staticmethod
    def v_subrev_f32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_subrev_f32", dst, a, b, comment=comment)

    @staticmethod
    def v_mul_f32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_mul_f32", dst, a, b, comment=comment)

    @staticmethod
    def v_fma_f32(dst: Any, a: Any, b: Any, c: Any, *, comment: str | None = None) -> OpCall:
        return _valu3("v_fma_f32", dst, a, b, c, comment=comment)

    @staticmethod
    def v_fmac_f32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_fmac_f32", dst, a, b, comment=comment)

    @staticmethod
    def v_max_f32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_max_f32", dst, a, b, comment=comment)

    @staticmethod
    def v_min_f32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_min_f32", dst, a, b, comment=comment)

    @staticmethod
    def v_and_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_and_b32", dst, a, b, comment=comment)

    @staticmethod
    def v_or_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_or_b32", dst, a, b, comment=comment)

    @staticmethod
    def v_xor_b32(dst: Any, a: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_xor_b32", dst, a, b, comment=comment)

    @staticmethod
    def v_lshlrev_b32(dst: Any, shift: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_lshlrev_b32", dst, shift, src, comment=comment)

    @staticmethod
    def v_lshrrev_b32(dst: Any, shift: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_lshrrev_b32", dst, shift, src, comment=comment)

    @staticmethod
    def v_ashrrev_i32(dst: Any, shift: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu2("v_ashrrev_i32", dst, shift, src, comment=comment)

    @staticmethod
    def v_lshl_add_u32(dst: Any, a: Any, shift: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu3("v_lshl_add_u32", dst, a, shift, b, comment=comment)

    @staticmethod
    def v_lshl_or_b32(dst: Any, a: Any, shift: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu3("v_lshl_or_b32", dst, a, shift, b, comment=comment)

    @staticmethod
    def v_and_or_b32(dst: Any, a: Any, mask: Any, b: Any, *, comment: str | None = None) -> OpCall:
        return _valu3("v_and_or_b32", dst, a, mask, b, comment=comment)

    @staticmethod
    def v_add3_u32(dst: Any, a: Any, b: Any, c: Any, *, comment: str | None = None) -> OpCall:
        return _valu3("v_add3_u32", dst, a, b, c, comment=comment)

    @staticmethod
    def v_cndmask_b32(dst: Any, false_val: Any, true_val: Any, mask: Any = "vcc", *, comment: str | None = None) -> OpCall:
        _check_reg(dst, "V", dwords=1, name="v_cndmask_b32 dst", allow_dst=True)
        _check_src(false_val, allow_vec=True, name="v_cndmask_b32 false_val")
        _check_reg(true_val, "V", dwords=1, name="v_cndmask_b32 true_val")
        _check_reg(mask, "S", dwords=2, name="v_cndmask_b32 mask")
        if _is_sgpr_operand(false_val):
            raise ValueError(
                "v_cndmask_b32_e64 violates constant bus restrictions when both false_val and mask are SGPRs"
            )
        if isinstance(false_val, (int, float)) and not isinstance(false_val, bool):
            from mica.dsl import _is_inline_const

            if not _is_inline_const(false_val):
                raise ValueError(
                    "v_cndmask_b32_e64 does not accept non-inline literal constants on false_val"
                )
        return OpCall("v_cndmask_b32_e64", (dst,), (false_val, true_val, mask), comment=comment)

    @staticmethod
    def v_readfirstlane_b32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        _check_reg(dst, "S", dwords=1, name="v_readfirstlane_b32 dst", allow_dst=True)
        _check_reg(src, "V", dwords=1, name="v_readfirstlane_b32 src")
        return OpCall("v_readfirstlane_b32", (dst,), (src,), comment=comment)

    @staticmethod
    def v_accvgpr_write_b32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        _check_reg(dst, "A", dwords=1, name="v_accvgpr_write_b32 dst")
        _check_src(src, allow_vec=True, name="v_accvgpr_write_b32 src")
        return OpCall("v_accvgpr_write_b32", (dst,), (src,), comment=comment)

    @staticmethod
    def v_accvgpr_read_b32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        _check_reg(dst, "V", dwords=1, name="v_accvgpr_read_b32 dst")
        _check_reg(src, "A", dwords=1, name="v_accvgpr_read_b32 src")
        return OpCall("v_accvgpr_read_b32", (dst,), (src,), comment=comment)

    # --- Memory / DS / MFMA ---
    @staticmethod
    def buffer_load(
        dst: Any,
        voffset: Any,
        srsrc: Any,
        *,
        soffset: int | Any = 0,
        dwords: int = 1,
        offset: int = 0,
        comment: str | None = None,
    ) -> OpCall:
        _check_reg(dst, "VA", dwords=dwords, name="buffer_load dst")
        _check_reg(voffset, "V", dwords=1, name="buffer_load voffset")
        _check_reg(srsrc, "S", dwords=4, name="buffer_load srsrc")
        op = {1: "buffer_load_dword", 2: "buffer_load_dwordx2", 4: "buffer_load_dwordx4"}[dwords]
        mods: list[dict[str, Any]] = [{"Flag": "offen"}]
        if offset:
            mods.append({"KeyVal": {"key": "offset", "value": str(offset)}})
        return OpCall(op, (dst,), (voffset, srsrc, soffset), tuple(mods), comment=comment)

    @staticmethod
    def buffer_load_lds(
        voffset: Any,
        srsrc: Any,
        region: LdsRegion,
        *,
        soffset: int | Any = 0,
        bytes_width: int = 4,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> OpCall:
        _check_reg(voffset, "V", dwords=1, name="buffer_load_lds voffset")
        _check_reg(srsrc, "S", dwords=4, name="buffer_load_lds srsrc")
        op = {4: "buffer_load_dword", 16: "buffer_load_dwordx4"}[bytes_width]
        mods: list[dict[str, Any]] = [{"Flag": "offen"}]
        if offset:
            mods.append({"KeyVal": {"key": "offset", "value": str(offset)}})
        mods.append({"Flag": "lds"})
        return OpCall(
            op,
            (),
            (voffset, srsrc, soffset),
            tuple(mods),
            lds_access=region.write(byte_range),
            comment=comment,
        )

    @staticmethod
    def buffer_store(
        src: Any,
        voffset: Any,
        srsrc: Any,
        *,
        soffset: int | Any = 0,
        dwords: int = 1,
        offset: int = 0,
        nt: bool = False,
        comment: str | None = None,
    ) -> OpCall:
        _check_reg(src, "VA", dwords=dwords, name="buffer_store src")
        _check_reg(voffset, "V", dwords=1, name="buffer_store voffset")
        _check_reg(srsrc, "S", dwords=4, name="buffer_store srsrc")
        op = {1: "buffer_store_dword", 2: "buffer_store_dwordx2", 4: "buffer_store_dwordx4"}[dwords]
        mods: list[dict[str, Any]] = [{"Flag": "offen"}]
        if offset:
            mods.append({"KeyVal": {"key": "offset", "value": str(offset)}})
        if nt:
            mods.append({"Flag": "nt"})
        return OpCall(op, (), (src, voffset, srsrc, soffset), tuple(mods), comment=comment, store_order=True)

    @staticmethod
    def global_load(
        dst: Any,
        vaddr: Any,
        saddr: Any = "off",
        *,
        dwords: int = 1,
        offset: int = 0,
        comment: str | None = None,
    ) -> OpCall:
        _check_reg(dst, "VA", dwords=dwords, name="global_load dst", allow_dst=True)
        if isinstance(saddr, str) and saddr.lower() == "off":
            _check_reg(vaddr, "V", dwords=2, name="global_load vaddr (saddr=off requires 64-bit VGPR pair)")
        else:
            _check_reg(vaddr, "V", dwords=1, name="global_load vaddr")
            _check_reg(saddr, "S", dwords=2, name="global_load saddr")
        op = {1: "global_load_dword", 2: "global_load_dwordx2", 4: "global_load_dwordx4"}[dwords]
        mods = ({"KeyVal": {"key": "offset", "value": str(offset)}},) if offset else ()
        return OpCall(op, (dst,), (vaddr, saddr), mods, comment=comment)

    @staticmethod
    def global_store(
        vaddr: Any,
        src: Any,
        saddr: Any = "off",
        *,
        dwords: int = 1,
        offset: int = 0,
        comment: str | None = None,
    ) -> OpCall:
        if isinstance(saddr, str) and saddr.lower() == "off":
            _check_reg(vaddr, "V", dwords=2, name="global_store vaddr (saddr=off requires 64-bit VGPR pair)")
        else:
            _check_reg(vaddr, "V", dwords=1, name="global_store vaddr")
            _check_reg(saddr, "S", dwords=2, name="global_store saddr")
        _check_reg(src, "VA", dwords=dwords, name="global_store src")
        op = {1: "global_store_dword", 2: "global_store_dwordx2", 4: "global_store_dwordx4"}[dwords]
        mods = ({"KeyVal": {"key": "offset", "value": str(offset)}},) if offset else ()
        return OpCall(op, (), (vaddr, src, saddr), mods, comment=comment, store_order=True)

    @staticmethod
    def ds_read(
        dst: Any,
        vaddr: Any,
        region: LdsRegion,
        *,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> OpCall:
        dwords = bytes_width // 4
        _check_reg(dst, "VA", dwords=dwords, name="ds_read dst")
        _check_reg(vaddr, "V", dwords=1, name="ds_read vaddr")
        op = {4: "ds_read_b32", 8: "ds_read_b64", 16: "ds_read_b128"}[bytes_width]
        mods = ({"KeyVal": {"key": "offset", "value": str(offset)}},) if offset else ()
        return OpCall(op, (dst,), (vaddr,), mods, lds_access=region.read(byte_range), comment=comment)

    @staticmethod
    def ds_write(
        vaddr: Any,
        src: Any,
        region: LdsRegion,
        *,
        bytes_width: int = 8,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> OpCall:
        dwords = bytes_width // 4
        _check_reg(vaddr, "V", dwords=1, name="ds_write vaddr")
        _check_reg(src, "VA", dwords=dwords, name="ds_write src")
        op = {4: "ds_write_b32", 8: "ds_write_b64", 16: "ds_write_b128"}[bytes_width]
        mods = ({"KeyVal": {"key": "offset", "value": str(offset)}},) if offset else ()
        return OpCall(
            op, (), (vaddr, src), mods, lds_access=region.write(byte_range), comment=comment, store_order=True
        )

    @staticmethod
    def ds_read2(
        dst: Any,
        vaddr: Any,
        region: LdsRegion,
        *,
        width: int = 64,
        offset0: int = 0,
        offset1: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> OpCall:
        op, dwords = {32: ("ds_read2_b32", 2), 64: ("ds_read2_b64", 4)}[width]
        _check_reg(dst, "VA", dwords=dwords, name="ds_read2 dst")
        _check_reg(vaddr, "V", dwords=1, name="ds_read2 vaddr")
        if not (0 <= offset0 <= 255 and 0 <= offset1 <= 255):
            raise ValueError(f"ds_read2 offsets must be in 0..=255, got ({offset0}, {offset1})")
        mods: list[dict[str, Any]] = []
        if offset0:
            mods.append({"KeyVal": {"key": "offset0", "value": str(offset0)}})
        if offset1:
            mods.append({"KeyVal": {"key": "offset1", "value": str(offset1)}})
        return OpCall(op, (dst,), (vaddr,), tuple(mods), lds_access=region.read(byte_range), comment=comment)

    @staticmethod
    def ds_write2(
        vaddr: Any,
        data0: Any,
        data1: Any,
        region: LdsRegion,
        *,
        width: int = 64,
        offset0: int = 0,
        offset1: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> OpCall:
        op, dwords = {32: ("ds_write2_b32", 1), 64: ("ds_write2_b64", 2)}[width]
        _check_reg(vaddr, "V", dwords=1, name="ds_write2 vaddr")
        _check_reg(data0, "VA", dwords=dwords, name="ds_write2 data0")
        _check_reg(data1, "VA", dwords=dwords, name="ds_write2 data1")
        if _reg_file(data0) != _reg_file(data1):
            raise ValueError("ds_write2 data0 and data1 must use the same register file (V or A)")
        if not (0 <= offset0 <= 255 and 0 <= offset1 <= 255):
            raise ValueError(f"ds_write2 offsets must be in 0..=255, got ({offset0}, {offset1})")
        mods: list[dict[str, Any]] = []
        if offset0:
            mods.append({"KeyVal": {"key": "offset0", "value": str(offset0)}})
        if offset1:
            mods.append({"KeyVal": {"key": "offset1", "value": str(offset1)}})
        return OpCall(
            op,
            (),
            (vaddr, data0, data1),
            tuple(mods),
            lds_access=region.write(byte_range),
            comment=comment,
            store_order=True,
        )

    @staticmethod
    def v_exp_f32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu1("v_exp_f32", dst, src, comment=comment)

    @staticmethod
    def v_rcp_f32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu1("v_rcp_f32", dst, src, comment=comment)

    @staticmethod
    def v_rsq_f32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu1("v_rsq_f32", dst, src, comment=comment)

    @staticmethod
    def v_log_f32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu1("v_log_f32", dst, src, comment=comment)

    @staticmethod
    def v_cvt_f32_u32(dst: Any, src: Any, *, comment: str | None = None) -> OpCall:
        return _valu1("v_cvt_f32_u32", dst, src, comment=comment)

    @staticmethod
    def ds_bpermute_b32(dst: Any, addr: Any, src: Any, *, comment: str | None = None) -> OpCall:
        _check_reg(dst, "V", dwords=1, name="ds_bpermute_b32 dst", allow_dst=True)
        _check_reg(addr, "V", dwords=1, name="ds_bpermute_b32 addr")
        _check_reg(src, "V", dwords=1, name="ds_bpermute_b32 src")
        return OpCall("ds_bpermute_b32", (dst,), (addr, src), comment=comment)

    @staticmethod
    def mfma(mnemonic: str, acc: Any, a: Any, b_op: Any, c: Any = None, *, comment: str | None = None) -> OpCall:
        _check_reg(acc, "AV", name=f"{mnemonic} acc", allow_dst=True)
        c_src = acc if c is None else c
        if c_src != 0:
            _check_reg(c_src, _reg_file(acc) or "AV", dwords=_width(acc), name=f"{mnemonic} c")
        return OpCall(mnemonic, (acc,), (a, b_op, c_src), comment=comment)

    @classmethod
    def mfma_bf16_16x16x16(cls, acc: Any, a: Any, b_op: Any, c: Any = None) -> OpCall:
        _check_reg(acc, "AV", dwords=4, name="mfma_bf16_16x16x16 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=2, name="mfma_bf16_16x16x16 a")
        _check_reg(b_op, "AV", dwords=2, name="mfma_bf16_16x16x16 b")
        return cls.mfma("v_mfma_f32_16x16x16_bf16", acc, a, b_op, c)

    @classmethod
    def mfma_bf16_32x32x8(cls, acc: Any, a: Any, b_op: Any, c: Any = None) -> OpCall:
        _check_reg(acc, "AV", dwords=16, name="mfma_bf16_32x32x8 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=2, name="mfma_bf16_32x32x8 a")
        _check_reg(b_op, "AV", dwords=2, name="mfma_bf16_32x32x8 b")
        return cls.mfma("v_mfma_f32_32x32x8_bf16", acc, a, b_op, c)

    @classmethod
    def mfma_f16_16x16x16(cls, acc: Any, a: Any, b_op: Any, c: Any = None) -> OpCall:
        _check_reg(acc, "AV", dwords=4, name="mfma_f16_16x16x16 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=2, name="mfma_f16_16x16x16 a")
        _check_reg(b_op, "AV", dwords=2, name="mfma_f16_16x16x16 b")
        return cls.mfma("v_mfma_f32_16x16x16_f16", acc, a, b_op, c)

    @classmethod
    def mfma_fp8_16x16x32(cls, acc: Any, a: Any, b_op: Any, c: Any = None) -> OpCall:
        _check_reg(acc, "AV", dwords=4, name="mfma_fp8_16x16x32 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=2, name="mfma_fp8_16x16x32 a")
        _check_reg(b_op, "AV", dwords=2, name="mfma_fp8_16x16x32 b")
        return cls.mfma("v_mfma_f32_16x16x32_fp8_fp8", acc, a, b_op, c)

    @classmethod
    def mfma_fp8_32x32x16(cls, acc: Any, a: Any, b_op: Any, c: Any = None) -> OpCall:
        _check_reg(acc, "AV", dwords=16, name="mfma_fp8_32x32x16 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=2, name="mfma_fp8_32x32x16 a")
        _check_reg(b_op, "AV", dwords=2, name="mfma_fp8_32x32x16 b")
        return cls.mfma("v_mfma_f32_32x32x16_fp8_fp8", acc, a, b_op, c)

    @classmethod
    def mfma_scale_mxfp4_16x16x128(
        cls,
        acc: Any,
        a: Any,
        b_op: Any,
        scale_a: Any,
        scale_b: Any,
        c: Any = None,
        *,
        comment: str | None = None,
    ) -> OpCall:
        _check_reg(acc, "AV", dwords=4, name="mfma_scale_mxfp4_16x16x128 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=4, name="mfma_scale_mxfp4_16x16x128 a")
        _check_reg(b_op, "AV", dwords=4, name="mfma_scale_mxfp4_16x16x128 b")
        _check_reg(scale_a, "V", dwords=1, name="mfma_scale_mxfp4_16x16x128 scale_a")
        _check_reg(scale_b, "V", dwords=1, name="mfma_scale_mxfp4_16x16x128 scale_b")
        c_src = acc if c is None else c
        if c_src != 0:
            _check_reg(
                c_src,
                _reg_file(acc) or "AV",
                dwords=4,
                name="mfma_scale_mxfp4_16x16x128 c",
            )
        mods = (
            {"KeyVal": {"key": "cbsz", "value": "4"}},
            {"KeyVal": {"key": "blgp", "value": "4"}},
        )
        return OpCall(
            "v_mfma_scale_f32_16x16x128_f8f6f4",
            (acc,),
            (a, b_op, c_src, scale_a, scale_b),
            mods=mods,
            comment=comment,
        )

    @classmethod
    def mfma_bf16_16x16x32(cls, acc: Any, a: Any, b_op: Any, c: Any = None) -> OpCall:
        _check_reg(acc, "AV", dwords=4, name="mfma_bf16_16x16x32 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=4, name="mfma_bf16_16x16x32 a")
        _check_reg(b_op, "AV", dwords=4, name="mfma_bf16_16x16x32 b")
        return cls.mfma("v_mfma_f32_16x16x32_bf16", acc, a, b_op, c)

    @classmethod
    def mfma_bf16_32x32x16(cls, acc: Any, a: Any, b_op: Any, c: Any = None) -> OpCall:
        _check_reg(acc, "AV", dwords=16, name="mfma_bf16_32x32x16 acc", allow_dst=True)
        _check_reg(a, "AV", dwords=4, name="mfma_bf16_32x32x16 a")
        _check_reg(b_op, "AV", dwords=4, name="mfma_bf16_32x32x16 b")
        return cls.mfma("v_mfma_f32_32x32x16_bf16", acc, a, b_op, c)


O = _Ops()

__all__ = ["O", "OpCall"]
