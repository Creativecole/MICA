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
from dataclasses import dataclass, field
from typing import Any, Callable


def cdiv(n: int, d: int) -> int:
    """Ceiling integer division."""
    return (n + d - 1) // d


@dataclass(frozen=True)
class ArgSpec:
    """One ABI argument entry inside the AMDHSA kernarg buffer."""

    name: str
    dtype: str
    kind: str  # "global_buffer" or "by_value"
    size: int
    align: int
    offset: int

    def to_ir(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "dtype": self.dtype,
            "size": self.size,
            "align": self.align,
            "offset": self.offset,
        }


class Args:
    """Declarative kernel argument block with automatic AMDHSA alignment."""

    def __init__(self, **spec: str) -> None:
        self.specs: list[ArgSpec] = []
        offset = 0
        for name, ty in spec.items():
            if ty == "ptr":
                kind, size, align = "global_buffer", 8, 8
            elif ty in ("u32", "i32", "f32"):
                kind, size, align = "by_value", 4, 4
            elif ty in ("u64", "i64"):
                kind, size, align = "by_value", 8, 8
            else:
                raise ValueError(f"unsupported arg type '{ty}' for '{name}'")
            offset = ((offset + align - 1) // align) * align
            self.specs.append(ArgSpec(name=name, dtype=ty, kind=kind, size=size, align=align, offset=offset))
            offset += size
        self._by_name = {a.name: a for a in self.specs}

    def __getitem__(self, name: str) -> ArgSpec:
        return self._by_name[name]

    @property
    def total_bytes(self) -> int:
        if not self.specs:
            return 0
        end = max(a.offset + a.size for a in self.specs)
        return ((end + 7) // 8) * 8


@dataclass(frozen=True)
class Val:
    """Virtual register handle allocated in a [`Builder`]."""

    id: int
    name: str
    file: str  # "V", "S", or "A"
    dwords: int
    align: int

    def slice(self, offset: int, dwords: int = 1) -> ValSlice:
        """Selects a sub-range `[offset : offset + dwords]` of this virtual register tuple."""
        if offset < 0 or dwords <= 0 or offset + dwords > self.dwords:
            raise ValueError(
                f"slice [{offset}:{offset + dwords}] out of bounds for {self.name} ({self.dwords} dwords)"
            )
        return ValSlice(base=self, offset=offset, dwords=dwords)

    def to_operand(self) -> dict[str, Any]:
        return {"Virt": self.id}


@dataclass(frozen=True)
class ValSlice:
    """Contiguous dword sub-range inside a wider [`Val`]."""

    base: Val
    offset: int
    dwords: int

    def to_operand(self) -> dict[str, Any]:
        return {"VirtSlice": {"id": self.base.id, "offset": self.offset, "dwords": self.dwords}}


@dataclass(frozen=True)
class LdsRegion:
    """Named static LDS allocation tracked for compile-time cross-wavefront race checks."""

    name: str
    offset: int
    size: int

    def write(self, byte_range: tuple[int, int] | None = None) -> dict[str, Any]:
        """Produces an LDS write access annotation for an instruction."""
        return {"region": self.name, "is_write": True, "byte_range": list(byte_range) if byte_range else None}

    def read(self, byte_range: tuple[int, int] | None = None) -> dict[str, Any]:
        """Produces an LDS read access annotation for an instruction."""
        return {"region": self.name, "is_write": False, "byte_range": list(byte_range) if byte_range else None}


def _to_operand(x: Any) -> dict[str, Any]:
    if isinstance(x, (Val, ValSlice)):
        return x.to_operand()
    if isinstance(x, int):
        return {"Int": x}
    if isinstance(x, float):
        return {"Float": repr(x)}
    if isinstance(x, str):
        low = x.lower()
        if low in {
            "m0",
            "vcc",
            "vcc_lo",
            "vcc_hi",
            "exec",
            "exec_lo",
            "exec_hi",
            "scc",
            "off",
            "null",
        }:
            return {"Named": low}
        return {"Label": x}
    raise TypeError(f"unsupported operand type: {type(x).__name__} ({x!r})")


def _caller_line() -> int | None:
    try:
        frame = sys._getframe(2)
        while frame is not None and frame.f_code.co_filename == __file__:
            frame = frame.f_back
        return frame.f_lineno if frame is not None else None
    except ValueError:
        return None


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
    ) -> None:
        self.name = name
        self.args = args
        if target.lower() not in {"gfx942", "gfx950"}:
            raise ValueError(f"unsupported target: {target}")
        self.target = target.lower()
        self.wgsize = wgsize
        self.workgroup_ids = list(workgroup_ids)
        self.user_sgpr_count = 2
        self._values: list[dict[str, Any]] = []
        self._instrs: list[dict[str, Any]] = []
        self._lds_cursor = 0
        self._lds_regions: dict[str, LdsRegion] = {}
        self._label_seq = 0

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

    def _alloc(
        self,
        name: str,
        file: str,
        *,
        dwords: int = 1,
        align: int | None = None,
        pinned: int | None = None,
        entry_live: bool = False,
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
        return Val(id=vid, name=name, file=file, dwords=dwords, align=al)

    def v(self, name: str, dwords: int = 1, *, align: int | None = None) -> Val:
        """Allocates a virtual VGPR (or aligned VGPR tuple)."""
        return self._alloc(name, "V", dwords=dwords, align=align)

    def s(self, name: str, dwords: int = 1, *, align: int | None = None) -> Val:
        """Allocates a virtual SGPR (or aligned SGPR tuple)."""
        return self._alloc(name, "S", dwords=dwords, align=align)

    def a(self, name: str, dwords: int = 4, *, align: int = 4) -> Val:
        """Allocates a virtual AGPR matrix accumulator tuple."""
        return self._alloc(name, "A", dwords=dwords, align=align)

    def srsrc(self, name: str) -> Val:
        """Allocates a 4-aligned 4-SGPR buffer resource descriptor."""
        return self._alloc(name, "S", dwords=4, align=4)

    def alloc_lds(self, name: str, size_bytes: int, align: int = 16) -> LdsRegion:
        """Reserves a static named LDS buffer region."""
        if name in self._lds_regions:
            raise ValueError(f"duplicate LDS region '{name}'")
        off = ((self._lds_cursor + align - 1) // align) * align
        reg = LdsRegion(name=name, offset=off, size=size_bytes)
        self._lds_regions[name] = reg
        self._lds_cursor = off + size_bytes
        return reg

    def load_arg(self, arg_name: str, dst: Val | None = None) -> Val:
        """Emits an `s_load_dword` / `s_load_dwordx2` from the kernarg pointer for `arg_name`."""
        spec = self.args[arg_name]
        dwords = spec.size // 4
        out = dst or self.s(arg_name, dwords=dwords, align=dwords)
        op = "s_load_dwordx2" if dwords == 2 else "s_load_dword"
        self.emit(
            op,
            dsts=[out],
            srcs=[self.kernarg, spec.offset],
            comment=f"load arg {arg_name}",
        )
        return out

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
        mnemonic: str,
        *,
        dsts: list[Any] | None = None,
        srcs: list[Any] | None = None,
        mods: list[dict[str, Any]] | None = None,
        lds_access: dict[str, Any] | None = None,
        comment: str | None = None,
        store_order: bool = False,
    ) -> None:
        """Appends one explicit instruction to the kernel stream."""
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
                "source_line": _caller_line(),
                "store_order": store_order,
            }
        )

    def label(self, name: str | None = None) -> str:
        """Defines a control-flow label at the current instruction position."""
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
                "source_line": _caller_line(),
                "store_order": False,
            }
        )
        return name

    def wait(self, *vals: Val) -> None:
        """Emits a high-level wait directive lowered to minimal exact `s_waitcnt` by Rust."""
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
                "source_line": _caller_line(),
                "store_order": False,
            }
        )

    def wait_lds(self, region: LdsRegion) -> None:
        """Waits until all outstanding VMEM-to-LDS DMAs / DS writes targeting `region` complete."""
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
                "source_line": _caller_line(),
                "store_order": False,
            }
        )

    def wait_queue(self, counter: str, count: int = 0) -> None:
        """Emits an explicit `s_waitcnt <counter>(<count>)` directive."""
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
                "source_line": _caller_line(),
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

    def build_ir(self) -> dict[str, Any]:
        """Executes `body` with a fresh [`Builder`] and returns the IR dictionary."""
        b = Builder(
            self.name,
            self.args,
            target=self.target,
            wgsize=self.wgsize,
            workgroup_ids=self.workgroup_ids,
        )
        self.body(b)
        return b.to_ir_dict()
