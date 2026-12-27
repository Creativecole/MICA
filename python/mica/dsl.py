"""Instruction-level Python DSL for AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) kernels.

Authoring model:
- What you write is what executes: instructions stay in the exact order emitted.
- Python handles metaprogramming (loop unrolling, tile offsets, swizzle math).
- The Rust backend handles aligned physical register allocation (`v`/`s`/`a`),
  CFG-accurate `s_waitcnt` lowering, minimal `s_nop` hazard insertion, and static
  safety verification (LDS races, 4 GiB 32-bit wraparound, independent wait checks).
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from mica import _control_flow, _dsl_values
from mica._control_flow import LoopHandle
from mica._dsl_values import (
    Args,
    ArgSpec,
    LaneCond,
    LdsRegion,
    ScalarCond,
    Val,
    ValSlice,
    _is_float_like,
    _is_inline_const,
    _is_sgpr_like,
    _is_signed_like,
    _is_vgpr_like,
    _legalize_vop3_srcs,
    _materialize_v,
    _to_operand,
    cdiv,
)

__all__ = [
    "ArgSpec",
    "Args",
    "Builder",
    "KernelDef",
    "LaneCond",
    "LdsRegion",
    "LoopHandle",
    "ScalarCond",
    "Val",
    "ValSlice",
    "cdiv",
]

_DSL_INTERNAL_FILES = frozenset({__file__, _dsl_values.__file__, _control_flow.__file__})


def _caller_line() -> int | None:
    try:
        frame = sys._getframe(2)
        while frame is not None and frame.f_code.co_filename in _DSL_INTERNAL_FILES:
            frame = frame.f_back
        return frame.f_lineno if frame is not None else None
    except ValueError:
        return None


class _RegFactory:
    """Typed register allocator namespace (`b.V` and `b.S`)."""

    def __init__(self, builder: Builder, file: str) -> None:
        self._b = builder
        self._file = file

    def _make(self, init: Any, dtype: str, dwords: int = 1, name: str | None = None) -> Val:
        if self._file == "S" and init is not None and _is_vgpr_like(init):
            raise TypeError("cannot move vector register to SGPR; use v_readfirstlane_b32")
        if self._file == "S" and isinstance(init, (Val, ValSlice)):
            init_file = init.file if isinstance(init, Val) else init.base.file
            if init_file != "S":
                raise TypeError("cannot move vector/AGPR register to SGPR; use v_readfirstlane_b32")
        reg = (
            self._b._tmp(self._file, dtype=dtype, dwords=dwords)
            if name is None
            else self._b._alloc(name, self._file, dwords=dwords, dtype=dtype)
        )
        if init is not None:
            if dwords == 2 and self._file == "V":
                if isinstance(init, int) and not isinstance(init, bool):
                    self._b.emit("v_mov_b32", dsts=[reg.slice(0, 1)], srcs=[init & 0xFFFF_FFFF])
                    self._b.emit("v_mov_b32", dsts=[reg.slice(1, 1)], srcs=[(init >> 32) & 0xFFFF_FFFF])
                elif isinstance(init, Val) and init.dwords == 2:
                    self._b.emit("v_mov_b32", dsts=[reg.slice(0, 1)], srcs=[init.slice(0, 1)])
                    self._b.emit("v_mov_b32", dsts=[reg.slice(1, 1)], srcs=[init.slice(1, 1)])
                else:
                    raise TypeError(f"unsupported 64-bit VGPR initializer: {init!r}")
            else:
                mov = "v_mov_b32" if self._file == "V" else ("s_mov_b64" if dwords == 2 else "s_mov_b32")
                self._b.emit(mov, dsts=[reg], srcs=[init])
        return reg

    def u32(self, init: Any = None, *, name: str | None = None) -> Val:
        return self._make(init, "u32", dwords=1, name=name)

    def i32(self, init: Any = None, *, name: str | None = None) -> Val:
        return self._make(init, "i32", dwords=1, name=name)

    def b32(self, init: Any = None, *, name: str | None = None) -> Val:
        return self._make(init, "b32", dwords=1, name=name)

    def b64(self, init: Any = None, *, name: str | None = None) -> Val:
        return self._make(init, "b64", dwords=2, name=name)

    def f32(self, init: Any = None, *, name: str | None = None) -> Val:
        if self._file != "V":
            raise TypeError("scalar FP32 registers are not supported; use b.V.f32()")
        if isinstance(init, int) and not isinstance(init, bool):
            init = float(init)
        return self._make(init, "f32", dwords=1, name=name)


class Builder:
    """Deterministic instruction builder emitting immutable IR rows for the Rust compiler."""

    def __init__(
        self,
        name: str,
        args: Args,
        *,
        target: str = "gfx942",
        wgsize: int = 256,
        workgroup_ids: tuple[bool, bool, bool] = (True, False, False),
        capture_lines: bool = True,
    ) -> None:
        self.name = name
        self.args = args
        if target.lower() not in {"gfx942", "gfx950"}:
            raise ValueError(f"unsupported target: {target}")
        self.target = target.lower()
        self.wgsize = wgsize
        self.workgroup_ids = list(workgroup_ids)
        self._capture_lines = capture_lines
        self.user_sgpr_count = 2
        self._values: list[dict[str, Any]] = []
        self._instrs: list[dict[str, Any]] = []
        self._lds_cursor = 0
        self._lds_regions: dict[str, LdsRegion] = {}
        self._lds_scopes: list[dict[str, Any]] = []
        self._open_if: list[Any] = [None]
        self._settling_if = False
        self._label_seq = 0
        self._tmp_seq = 0
        self.V = _RegFactory(self, "V")
        self.S = _RegFactory(self, "S")

        # Pre-allocate hardware ABI entry values (pinned physical registers).
        self.kernarg = self._alloc("kernarg_ptr", "S", dwords=2, align=2, pinned=0, entry_live=True)
        next_s = 2
        self.wgid_x = (
            self._alloc("wgid_x", "S", dwords=1, align=1, pinned=next_s, entry_live=True)
            if workgroup_ids[0]
            else None
        )
        if workgroup_ids[0]:
            next_s += 1
        self.wgid_y = (
            self._alloc("wgid_y", "S", dwords=1, align=1, pinned=next_s, entry_live=True)
            if workgroup_ids[1]
            else None
        )
        if workgroup_ids[1]:
            next_s += 1
        self.wgid_z = (
            self._alloc("wgid_z", "S", dwords=1, align=1, pinned=next_s, entry_live=True)
            if workgroup_ids[2]
            else None
        )
        self.tid_x = self._alloc("tid_x", "V", dwords=1, align=1, pinned=0, entry_live=True)

    def _tmp(self, file: str, *, dtype: str = "u32", dwords: int = 1) -> Val:
        name = f"_{file.lower()}t{self._tmp_seq}"
        self._tmp_seq += 1
        return self._alloc(name, file, dwords=dwords, dtype=dtype)

    def _alloc(
        self,
        name: str,
        file: str,
        *,
        dwords: int = 1,
        align: int | None = None,
        pinned: int | None = None,
        entry_live: bool = False,
        dtype: str = "u32",
    ) -> Val:
        vid = len(self._values)
        al = align if align is not None else (4 if dwords >= 4 else (2 if dwords == 2 else 1))
        self._values.append(
            {
                "id": vid,
                "name": name,
                "file": file,
                "dwords": dwords,
                "align": al,
                "pinned": pinned,
                "entry_live": entry_live,
            }
        )
        return Val(id=vid, name=name, file=file, dwords=dwords, align=al, dtype=dtype, _builder=self)

    def v(self, name: str, dwords: int = 1, *, align: int | None = None, dtype: str = "u32") -> Val:
        """Allocates a virtual VGPR (or aligned VGPR tuple)."""
        return self._alloc(name, "V", dwords=dwords, align=align, dtype=dtype)

    def s(self, name: str, dwords: int = 1, *, align: int | None = None, dtype: str = "u32") -> Val:
        """Allocates a virtual SGPR (or aligned SGPR tuple)."""
        return self._alloc(name, "S", dwords=dwords, align=align, dtype=dtype)

    def a(self, name: str, dwords: int = 4, *, align: int = 4) -> Val:
        """Allocates a virtual AGPR matrix accumulator tuple."""
        return self._alloc(name, "A", dwords=dwords, align=align)

    def srsrc(self, name: str) -> Val:
        """Allocates a 4-aligned 4-SGPR buffer resource descriptor."""
        return self._alloc(name, "S", dwords=4, align=4)

    def lds_union(self, *, align: int = 16):
        """Scoped LDS union: arms share the same base offset; overlap without barrier is rejected."""
        return _control_flow.lds_union_ctx(self, align=align)

    def lds_struct(self, *, align: int = 16):
        """Scoped sequential LDS group (opens a fresh arm when nested inside `lds_union`)."""
        return _control_flow.lds_struct_ctx(self, align=align)

    def alloc_lds(self, name: str, size_bytes: int, align: int = 16) -> LdsRegion:
        """Reserves a static named LDS buffer region."""
        return _control_flow.alloc_lds_scoped(self, name, size_bytes, align=align)

    def load_arg(self, arg_name: str, dst: Val | None = None) -> Val:
        """Emits an `s_load_dword` / `s_load_dwordx2` from the kernarg pointer for `arg_name`."""
        spec = self.args[arg_name]
        dwords = spec.size // 4
        reg_dtype = "b64" if spec.dtype in ("ptr", "u64", "i64") else spec.dtype
        out = dst or self.s(arg_name, dwords=dwords, align=dwords, dtype=reg_dtype)
        op = "s_load_dwordx2" if dwords == 2 else "s_load_dword"
        self.emit(
            op,
            dsts=[out],
            srcs=[self.kernarg, spec.offset],
            comment=f"load arg {arg_name}",
        )
        return out

    def load_args(self, *names: str, wait: bool = True) -> tuple[Val, ...]:
        """Loads all declared kernel arguments (or `names`) and optionally waits for them."""
        selected = names if names else tuple(spec.name for spec in self.args.specs)
        vals = tuple(self.load_arg(name) for name in selected)
        if wait and vals:
            self.wait(*vals)
        return vals

    def make_buffer_rsrc(
        self,
        name: str,
        base_ptr: Val,
        num_records: Val | int,
        rsrc3_flags: int = 0x00020000,
    ) -> Val:
        """Initializes a 4-SGPR CDNA MUBUF buffer resource descriptor (`s[N:N+3]`)."""
        rsrc = self.srsrc(name)
        self.emit("s_mov_b32", dsts=[rsrc.slice(0, 1)], srcs=[base_ptr.slice(0, 1)])
        self.emit("s_mov_b32", dsts=[rsrc.slice(1, 1)], srcs=[base_ptr.slice(1, 1)])
        self.emit("s_mov_b32", dsts=[rsrc.slice(2, 1)], srcs=[num_records])
        self.emit("s_mov_b32", dsts=[rsrc.slice(3, 1)], srcs=[rsrc3_flags])
        return rsrc

    def emit(
        self,
        mnemonic: Any,
        *,
        dsts: list[Any] | None = None,
        srcs: list[Any] | None = None,
        mods: list[dict[str, Any]] | None = None,
        lds_access: dict[str, Any] | None = None,
        comment: str | None = None,
        store_order: bool = False,
    ) -> None:
        """Appends one explicit instruction (or typed `OpCall`) to the kernel stream."""
        _control_flow.settle_if_chain(self)
        if not isinstance(mnemonic, str):
            op = mnemonic
            mnemonic = op.mnemonic
            dsts = list(op.dsts)
            srcs = list(op.srcs)
            mods = list(op.mods)
            lds_access = op.lds_access
            comment = op.comment if comment is None else comment
            store_order = op.store_order
        self._instrs.append(
            {
                "mnemonic": mnemonic,
                "label": None,
                "wait_directive": None,
                "dsts": [_to_operand(x) for x in (dsts or [])],
                "srcs": [_to_operand(x) for x in (srcs or [])],
                "mods": mods or [],
                "lds_access": lds_access,
                "comment": comment,
                "source_line": _caller_line() if self._capture_lines else None,
                "store_order": store_order,
            }
        )

    def label(self, name: str | None = None) -> str:
        """Defines a control-flow label at the current instruction position."""
        _control_flow.settle_if_chain(self)
        if name is None:
            name = f".Lbb_{self._label_seq}"
            self._label_seq += 1
        self._instrs.append(
            {
                "mnemonic": "",
                "label": name,
                "wait_directive": None,
                "dsts": [],
                "srcs": [],
                "mods": [],
                "lds_access": None,
                "comment": None,
                "source_line": _caller_line() if self._capture_lines else None,
                "store_order": False,
            }
        )
        return name

    def wait(self, *vals: Val) -> None:
        """Emits a high-level wait directive lowered to minimal exact `s_waitcnt` by Rust."""
        _control_flow.settle_if_chain(self)
        self._instrs.append(
            {
                "mnemonic": "__wait__",
                "label": None,
                "wait_directive": {"Values": [v.id for v in vals]},
                "dsts": [],
                "srcs": [],
                "mods": [],
                "lds_access": None,
                "comment": None,
                "source_line": _caller_line() if self._capture_lines else None,
                "store_order": False,
            }
        )

    def wait_lds(self, region: LdsRegion) -> None:
        """Waits until all outstanding VMEM-to-LDS DMAs / DS writes targeting `region` complete."""
        _control_flow.settle_if_chain(self)
        self._instrs.append(
            {
                "mnemonic": "__wait__",
                "label": None,
                "wait_directive": {"LdsRegion": region.name},
                "dsts": [],
                "srcs": [],
                "mods": [],
                "lds_access": None,
                "comment": None,
                "source_line": _caller_line() if self._capture_lines else None,
                "store_order": False,
            }
        )

    def wait_queue(self, counter: str, count: int = 0) -> None:
        """Emits an explicit `s_waitcnt <counter>(<count>)` directive."""
        _control_flow.settle_if_chain(self)
        self._instrs.append(
            {
                "mnemonic": "__wait__",
                "label": None,
                "wait_directive": {"Queue": {"counter": counter, "count": count}},
                "dsts": [],
                "srcs": [],
                "mods": [],
                "lds_access": None,
                "comment": None,
                "source_line": _caller_line() if self._capture_lines else None,
                "store_order": False,
            }
        )

    def barrier(self, comment: str | None = None) -> None:
        """Emits `s_barrier` workgroup synchronization."""
        self.emit("s_barrier", comment=comment)

    def set_m0(self, src: Val | int, comment: str | None = None) -> None:
        """Writes `m0` (the CDNA hazard pass automatically inserts `s_nop 0` before LDS DMA)."""
        self.emit("s_mov_b32", dsts=["m0"], srcs=[src], comment=comment)

    def buffer_load(
        self,
        dst: Val,
        voffset: Val,
        srsrc: Val,
        soffset: Val | int = 0,
        *,
        dwords: int = 1,
        offset: int = 0,
        nt: bool = False,
        comment: str | None = None,
    ) -> None:
        """Emits a `buffer_load_dword[x2|x4]` into `dst`."""
        op = {1: "buffer_load_dword", 2: "buffer_load_dwordx2", 4: "buffer_load_dwordx4"}[dwords]
        mods: list[dict[str, Any]] = [{"Flag": "offen"}]
        if offset:
            mods.append({"KeyVal": {"key": "offset", "value": str(offset)}})
        if nt:
            mods.append({"Flag": "nt"})
        self.emit(op, dsts=[dst], srcs=[voffset, srsrc, soffset], mods=mods, comment=comment)

    def buffer_load_lds(
        self,
        voffset: Val,
        srsrc: Val,
        region: LdsRegion,
        soffset: Val | int = 0,
        *,
        dwords: int = 1,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emit a direct VMEM-to-LDS DMA. Wide loads require gfx950."""
        op = {1: "buffer_load_dword", 4: "buffer_load_dwordx4"}[dwords]
        mods: list[dict[str, Any]] = [{"Flag": "offen"}]
        if offset:
            mods.append({"KeyVal": {"key": "offset", "value": str(offset)}})
        mods.append({"Flag": "lds"})
        self.emit(
            op,
            srcs=[voffset, srsrc, soffset],
            mods=mods,
            lds_access=region.write(byte_range),
            comment=comment,
        )

    def buffer_store(
        self,
        src_data: Val,
        voffset: Val,
        srsrc: Val,
        soffset: Val | int = 0,
        *,
        dwords: int = 1,
        offset: int = 0,
        nt: bool = False,
        comment: str | None = None,
    ) -> None:
        """Emits a `buffer_store_dword[x2|x4]`."""
        op = {1: "buffer_store_dword", 2: "buffer_store_dwordx2", 4: "buffer_store_dwordx4"}[dwords]
        mods: list[dict[str, Any]] = [{"Flag": "offen"}]
        if offset:
            mods.append({"KeyVal": {"key": "offset", "value": str(offset)}})
        if nt:
            mods.append({"Flag": "nt"})
        self.emit(
            op,
            srcs=[src_data, voffset, srsrc, soffset],
            mods=mods,
            comment=comment,
            store_order=True,
        )

    def ds_read(
        self,
        dst: Val,
        vaddr: Val,
        region: LdsRegion,
        *,
        bytes_width: int = 16,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emits `ds_read_b32` / `ds_read_b64` / `ds_read_b128` with LDS region tracking."""
        op = {4: "ds_read_b32", 8: "ds_read_b64", 16: "ds_read_b128"}[bytes_width]
        mods = [{"KeyVal": {"key": "offset", "value": str(offset)}}] if offset else []
        self.emit(
            op,
            dsts=[dst],
            srcs=[vaddr],
            mods=mods,
            lds_access=region.read(byte_range),
            comment=comment,
        )

    def ds_write(
        self,
        vaddr: Val,
        data: Val,
        region: LdsRegion,
        *,
        bytes_width: int = 16,
        offset: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emits `ds_write_b32` / `ds_write_b64` / `ds_write_b128` with LDS region tracking."""
        op = {4: "ds_write_b32", 8: "ds_write_b64", 16: "ds_write_b128"}[bytes_width]
        mods = [{"KeyVal": {"key": "offset", "value": str(offset)}}] if offset else []
        self.emit(
            op,
            srcs=[vaddr, data],
            mods=mods,
            lds_access=region.write(byte_range),
            comment=comment,
            store_order=True,
        )

    def _emit_vcmp(self, cond: LaneCond) -> None:
        lhs, rhs = cond.lhs, cond.rhs
        if cond.dtype == "f32":
            if isinstance(lhs, int) and not isinstance(lhs, bool):
                lhs = float(lhs)
            if isinstance(rhs, int) and not isinstance(rhs, bool):
                rhs = float(rhs)
        lhs, rhs = _legalize_vop3_srcs(self, [lhs, rhs], dtype=cond.dtype, is_fp=(cond.dtype == "f32"))
        mnem = f"v_cmp_{'neq' if (cond.op == 'ne' and cond.dtype == 'f32') else cond.op}_{cond.dtype}_e64"
        self.emit(mnem, dsts=["vcc"], srcs=[lhs, rhs])

    def _emit_scmp(self, cond: ScalarCond) -> None:
        sop_map = {"eq": "eq", "ne": "lg", "lt": "lt", "le": "le", "gt": "gt", "ge": "ge"}
        if cond.dtype == "f32":
            raise TypeError("scalar FP32 comparison is not supported")
        mnem = f"s_cmp_{sop_map[cond.op]}_{cond.dtype}"
        self.emit(mnem, srcs=[cond.lhs, cond.rhs])

    @contextmanager
    def lanes(self, cond: LaneCond, *, skip_if_empty: bool = False) -> Iterator[Val]:
        """Masks EXEC to lanes satisfying `cond` and restores EXEC on exit."""
        if not isinstance(cond, LaneCond):
            raise TypeError(f"b.lanes() requires a LaneCond, got {type(cond).__name__}")
        _control_flow.settle_if_chain(self)
        saved = self._tmp("S", dtype="b64", dwords=2)
        self._emit_vcmp(cond)
        self.emit("s_and_saveexec_b64", dsts=[saved], srcs=["vcc"])
        end_lbl = None
        if skip_if_empty:
            end_lbl = f".Llanes_end_{self._label_seq}"
            self._label_seq += 1
            self.emit("s_cbranch_execz", srcs=[end_lbl])
        self._open_if.append(None)
        try:
            yield saved
        finally:
            _control_flow.settle_if_chain(self)
            self._open_if.pop()
        if end_lbl is not None:
            self.label(end_lbl)
        self.emit("s_mov_b64", dsts=["exec"], srcs=[saved])

    def when(self, cond: ScalarCond | Callable[[], ScalarCond], *, name: str = "when"):
        """Structured scalar `when` / `elif_` / `otherwise` conditional branch."""
        return _control_flow.when_ctx(self, cond, name=name)

    def elif_(self, cond: ScalarCond | Callable[[], ScalarCond]):
        """Adds an `elif` arm to an immediately preceding `b.when()` or `b.elif_()`."""
        return _control_flow.elif_ctx(self, cond)

    def otherwise(self):
        """Adds the `else` arm to an immediately preceding `b.when()` or `b.elif_()`."""
        return _control_flow.otherwise_ctx(self)

    def for_range(
        self,
        count: Val | int,
        *,
        start: Val | int = 0,
        step: Val | int = 1,
        skip_zero: bool = True,
        name: str = "for",
    ):
        """Counted scalar loop yielding a `LoopHandle` with `i`, `break_when`, and `continue_when`."""
        return _control_flow.for_range_ctx(self, count, start=start, step=step, skip_zero=skip_zero, name=name)

    def exit_when(self, cond: ScalarCond, label: str = ".L_exit") -> None:
        """Branches to `label` when uniform `ScalarCond` evaluates true."""
        _control_flow.exit_when_emit(self, cond, label=label)

    @contextmanager
    def if_scc(self, cond: ScalarCond) -> Iterator[None]:
        """Runs the body only when uniform `ScalarCond` evaluates true."""
        if not isinstance(cond, ScalarCond):
            raise TypeError(f"b.if_scc() requires a ScalarCond, got {type(cond).__name__}")
        _control_flow.settle_if_chain(self)
        end_lbl = f".Lif_end_{self._label_seq}"
        self._label_seq += 1
        self._emit_scmp(cond)
        self.emit("s_cbranch_scc0", srcs=[end_lbl])
        self._open_if.append(None)
        try:
            yield
        finally:
            _control_flow.settle_if_chain(self)
            self._open_if.pop()
        self.label(end_lbl)

    @contextmanager
    def loop(self, count: Val | int, *, skip_zero: bool = True) -> Iterator[Val]:
        """Counted scalar loop decrementing `ctr` down to zero."""
        _control_flow.settle_if_chain(self)
        ctr = self._tmp("S", dtype="u32")
        self.emit("s_mov_b32", dsts=[ctr], srcs=[count])
        head_lbl = f".Lloop_{self._label_seq}"
        self._label_seq += 1
        end_lbl = f".Lloop_end_{self._label_seq}"
        self._label_seq += 1
        if skip_zero:
            self.emit("s_cmp_eq_u32", srcs=[ctr, 0])
            self.emit("s_cbranch_scc1", srcs=[end_lbl])
        self.label(head_lbl)
        self._open_if.append(None)
        try:
            yield ctr
        finally:
            _control_flow.settle_if_chain(self)
            self._open_if.pop()
        self.emit("s_sub_u32", dsts=[ctr], srcs=[ctr, 1])
        self.emit("s_cmp_lg_u32", srcs=[ctr, 0])
        self.emit("s_cbranch_scc1", srcs=[head_lbl])
        self.label(end_lbl)

    @contextmanager
    def countdown_loop(
        self,
        count: Val | int,
        *,
        step: int = 1,
        skip_zero: bool = True,
        label: str | None = None,
    ) -> Iterator[Val]:
        """Borrow-driven scalar countdown loop (`count // step` trips, zero latch `s_cmp`)."""
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise ValueError(f"countdown_loop step must be a positive int, got {step!r}")
        if isinstance(count, bool):
            raise TypeError("countdown_loop count cannot be bool")
        _control_flow.settle_if_chain(self)
        ctr = self._tmp("S", dtype="u32")
        seq = self._label_seq
        self._label_seq += 1
        head_lbl = label if label is not None else f".Lcd_loop_{seq}"
        end_lbl = f".Lcd_end_{seq}"
        self.emit("s_sub_u32", dsts=[ctr], srcs=[count, step])
        if skip_zero:
            self.emit("s_cbranch_scc1", srcs=[end_lbl])
        self.label(head_lbl)
        self._open_if.append(None)
        try:
            yield ctr
        finally:
            _control_flow.settle_if_chain(self)
            self._open_if.pop()
        self.emit("s_sub_u32", dsts=[ctr], srcs=[ctr, step])
        self.emit("s_cbranch_scc0", srcs=[head_lbl])
        if skip_zero:
            self.label(end_lbl)

    def ptr_offset(
        self,
        base_ptr: Val,
        elem_idx: Val | int,
        pitch_bytes: Val | int = 1,
        *,
        tag: str | None = None,
    ) -> Val:
        """Compute 64-bit pointer `base_ptr + u64(elem_idx) * u64(pitch_bytes)` safely."""
        if not isinstance(base_ptr, Val) or base_ptr.file != "S" or base_ptr.dwords != 2:
            raise TypeError("ptr_offset requires a 2-dword scalar base pointer")
        for name, val in (("elem_idx", elem_idx), ("pitch_bytes", pitch_bytes)):
            if isinstance(val, bool):
                raise TypeError(f"{name} cannot be bool")
            if isinstance(val, int) and val < 0:
                raise ValueError(f"{name} must be non-negative, got {val}")
            if isinstance(val, Val) and (val.file != "S" or val.dwords != 1):
                raise TypeError(f"{name} must be a 1-dword scalar Val or int")
        off_lo: Val | int
        off_hi: Val | int
        if isinstance(elem_idx, int) and isinstance(pitch_bytes, int):
            total = elem_idx * pitch_bytes
            off_lo = total & 0xFFFF_FFFF
            off_hi = (total >> 32) & 0xFFFF_FFFF
        elif pitch_bytes == 1:
            off_lo = elem_idx
            off_hi = 0
        elif elem_idx == 1:
            off_lo = pitch_bytes
            off_hi = 0
        elif isinstance(pitch_bytes, int) and pitch_bytes > 0 and (pitch_bytes & (pitch_bytes - 1)) == 0 and pitch_bytes < (1 << 32):
            shift = pitch_bytes.bit_length() - 1
            off_lo = self._tmp("S", dtype="u32")
            off_hi = self._tmp("S", dtype="u32")
            self.emit("s_lshl_b32", dsts=[off_lo], srcs=[elem_idx, shift])
            self.emit("s_lshr_b32", dsts=[off_hi], srcs=[elem_idx, 32 - shift])
        else:
            off_lo = self._tmp("S", dtype="u32")
            off_hi = self._tmp("S", dtype="u32")
            self.emit("s_mul_i32", dsts=[off_lo], srcs=[elem_idx, pitch_bytes])
            self.emit("s_mul_hi_u32", dsts=[off_hi], srcs=[elem_idx, pitch_bytes])
        dst = (
            self.s(tag, dwords=2, align=2, dtype="b64")
            if tag is not None
            else self._tmp("S", dtype="b64", dwords=2)
        )
        self.emit("s_add_u32", dsts=[dst.slice(0, 1)], srcs=[base_ptr.slice(0, 1), off_lo])
        self.emit("s_addc_u32", dsts=[dst.slice(1, 1)], srcs=[base_ptr.slice(1, 1), off_hi])
        return dst

    def select(self, cond: LaneCond, true_val: Any, false_val: Any, *, dst: Val | None = None) -> Val:
        """Per-lane ternary select using `v_cmp_*_e64` and `v_cndmask_b32_e64`."""
        if not isinstance(cond, LaneCond):
            raise TypeError(f"b.select() requires a LaneCond, got {type(cond).__name__}")
        is_fp = _is_float_like(true_val) or _is_float_like(false_val)
        is_signed = _is_signed_like(true_val) or _is_signed_like(false_val)
        dtype = "f32" if is_fp else ("i32" if is_signed else "u32")
        if is_fp:
            if isinstance(true_val, int) and not isinstance(true_val, bool):
                true_val = float(true_val)
            if isinstance(false_val, int) and not isinstance(false_val, bool):
                false_val = float(false_val)
        if dst is None:
            dst = self._tmp("V", dtype=dtype)
        self._emit_vcmp(cond)
        # `vcc` already consumes the constant bus on `v_cndmask_b32_e64`, so any SGPR or
        # non-inline literal data operand must be materialized in a VGPR first.
        f_op = false_val
        t_op = true_val
        if (isinstance(f_op, (int, float)) and not _is_inline_const(f_op, is_fp=is_fp)) or _is_sgpr_like(f_op):
            f_op = _materialize_v(self, f_op, dtype=dtype)
        if (isinstance(t_op, (int, float)) and not _is_inline_const(t_op, is_fp=is_fp)) or _is_sgpr_like(t_op):
            t_op = _materialize_v(self, t_op, dtype=dtype)
        self.emit("v_cndmask_b32_e64", dsts=[dst], srcs=[f_op, t_op, "vcc"])
        return dst

    def setprio(self, level: int) -> None:
        """Emits `s_setprio` hint (`0..=3`)."""
        if not 0 <= level <= 3:
            raise ValueError(f"s_setprio level must be in 0..=3, got {level}")
        self.emit("s_setprio", srcs=[level])

    @contextmanager
    def priority(self, level: int, *, restore: int = 0) -> Iterator[None]:
        """Raises wave scheduling priority for the block and restores it on exit."""
        if not 0 <= restore <= 3:
            raise ValueError(f"s_setprio restore level must be in 0..=3, got {restore}")
        self.setprio(level)
        try:
            yield
        finally:
            self.setprio(restore)

    def ds_read2(
        self,
        dst: Val,
        vaddr: Val,
        region: LdsRegion,
        *,
        width: int = 64,
        offset0: int = 0,
        offset1: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emits `ds_read2_b32` or `ds_read2_b64` with LDS region tracking."""
        from mica.ops import O

        self.emit(
            O.ds_read2(
                dst,
                vaddr,
                region,
                width=width,
                offset0=offset0,
                offset1=offset1,
                byte_range=byte_range,
                comment=comment,
            )
        )

    def ds_write2(
        self,
        vaddr: Val,
        data0: Val,
        data1: Val,
        region: LdsRegion,
        *,
        width: int = 64,
        offset0: int = 0,
        offset1: int = 0,
        byte_range: tuple[int, int] | None = None,
        comment: str | None = None,
    ) -> None:
        """Emits `ds_write2_b32` or `ds_write2_b64` with LDS region tracking."""
        from mica.ops import O

        self.emit(
            O.ds_write2(
                vaddr,
                data0,
                data1,
                region,
                width=width,
                offset0=offset0,
                offset1=offset1,
                byte_range=byte_range,
                comment=comment,
            )
        )

    def mfma(
        self,
        mnemonic: str,
        acc: Val,
        a: Val | ValSlice,
        b_op: Val | ValSlice,
        c: Val | int | None = None,
        *,
        comment: str | None = None,
    ) -> None:
        """Emits a CDNA Matrix FMA instruction (`v_mfma_*`)."""
        c_src = acc if c is None else c
        self.emit(mnemonic, dsts=[acc], srcs=[a, b_op, c_src], comment=comment)

    def endpgm(self) -> None:
        """Emits `s_endpgm`."""
        self.emit("s_endpgm")

    def to_ir_dict(self) -> dict[str, Any]:
        """Serializes this builder's program into the `mica_ir::Program` JSON schema."""
        _control_flow.settle_all_if_chains(self)
        target_variant = "Gfx942" if self.target.lower() == "gfx942" else "Gfx950"
        return {
            "name": self.name,
            "target": target_variant,
            "wgsize": self.wgsize,
            "lds_bytes": self._lds_cursor,
            "args": [a.to_ir() for a in self.args.specs],
            "values": self._values,
            "instrs": self._instrs,
            "user_sgpr_count": self.user_sgpr_count,
            "workgroup_ids": self.workgroup_ids,
        }


@dataclass
class KernelDef:
    """Declarative kernel definition passed to [`mica.compile`]."""

    name: str
    args: Args
    body: Callable[[Builder], None]
    wgsize: int = 256
    target: str = "gfx942"
    workgroup_ids: tuple[bool, bool, bool] = (True, False, False)
    meta: dict[str, Any] = field(default_factory=dict)

    def build_ir(self, *, capture_lines: bool = True) -> dict[str, Any]:
        """Executes `body` with a fresh [`Builder`] and returns the IR dictionary."""
        b = Builder(
            self.name,
            self.args,
            target=self.target,
            wgsize=self.wgsize,
            workgroup_ids=self.workgroup_ids,
            capture_lines=capture_lines,
        )
        self.body(b)
        return b.to_ir_dict()
