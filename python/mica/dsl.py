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


def _is_scalar_like(x: Any) -> bool:
    if isinstance(x, (int, float)):
        return True
    if isinstance(x, Val):
        return x.file == "S"
    if isinstance(x, ValSlice):
        return x.base.file == "S"
    return False


def _is_float_like(x: Any) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, Val):
        return x.dtype == "f32"
    if isinstance(x, ValSlice):
        return x.base.dtype == "f32"
    return False


def _is_signed_like(x: Any) -> bool:
    if isinstance(x, Val):
        return x.dtype == "i32"
    if isinstance(x, ValSlice):
        return x.base.dtype == "i32"
    return False


def _infer_cmp_dtype(lhs: Any, rhs: Any) -> str:
    if _is_float_like(lhs) or _is_float_like(rhs):
        return "f32"
    if _is_signed_like(lhs) or _is_signed_like(rhs):
        return "i32"
    return "u32"


@dataclass(frozen=True)
class LaneCond:
    """Per-lane comparison compiled to `v_cmp_<op>_<dtype>_e64`."""

    op: str
    dtype: str
    lhs: Any
    rhs: Any


@dataclass(frozen=True)
class ScalarCond:
    """Uniform wave comparison compiled to `s_cmp_<op>_<dtype>`."""

    op: str
    dtype: str
    lhs: Any
    rhs: Any


def _make_cond(op: str, lhs: Any, rhs: Any) -> LaneCond | ScalarCond:
    dtype = _infer_cmp_dtype(lhs, rhs)
    if _is_scalar_like(lhs) and _is_scalar_like(rhs):
        return ScalarCond(op=op, dtype=dtype, lhs=lhs, rhs=rhs)
    return LaneCond(op=op, dtype=dtype, lhs=lhs, rhs=rhs)


def _is_inline_const(x: Any, *, is_fp: bool = False) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return -16 <= x <= 64
    if isinstance(x, float):
        return x in {0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0}
    return False


def _is_sgpr_like(x: Any) -> bool:
    if isinstance(x, Val):
        return x.file == "S"
    if isinstance(x, ValSlice):
        return x.base.file == "S"
    return isinstance(x, str) and x.lower() in {
        "m0",
        "vcc",
        "vcc_lo",
        "vcc_hi",
        "exec",
        "exec_lo",
        "exec_hi",
        "scc",
    }


def _materialize_v(b: Builder, x: Any, dtype: str = "u32") -> Val:
    tmp = b._tmp("V", dtype=dtype)
    b.emit("v_mov_b32", dsts=[tmp], srcs=[x])
    return tmp


def _is_vgpr_like(x: Any) -> bool:
    return (isinstance(x, Val) and x.file == "V") or (isinstance(x, ValSlice) and x.base.file == "V")


def _vop2_order(lhs: Any, rhs: Any, *, sub: bool = False) -> tuple[bool, Any, Any]:
    """Return `(swapped, src0, src1)` so `src1` is always a VGPR for VOP2."""
    lhs_v = _is_vgpr_like(lhs)
    rhs_v = _is_vgpr_like(rhs)
    if not rhs_v and lhs_v:
        return (sub, rhs, lhs)
    return (False, lhs, rhs)


def _legalize_vop3_srcs(b: Builder, srcs: list[Any], *, dtype: str, is_fp: bool) -> list[Any]:
    """Materialize non-inline literals and extra SGPRs so VOP3 obeys CDNA constant-bus rules."""
    out: list[Any] = []
    seen_sgpr: Any = None
    for s in srcs:
        if isinstance(s, (int, float)) and not _is_inline_const(s, is_fp=is_fp):
            out.append(_materialize_v(b, s, dtype=dtype))
        elif _is_sgpr_like(s):
            if seen_sgpr is None:
                seen_sgpr = s
                out.append(s)
            elif isinstance(s, Val) and isinstance(seen_sgpr, Val) and s.id == seen_sgpr.id:
                out.append(s)
            elif isinstance(s, str) and isinstance(seen_sgpr, str) and s.lower() == seen_sgpr.lower():
                out.append(s)
            else:
                out.append(_materialize_v(b, s, dtype=dtype))
        else:
            out.append(s)
    return out


def _emit_binop(
    b: Builder,
    op: str,
    lhs: Any,
    rhs: Any,
    *,
    dst: Val | None = None,
) -> Val:
    scalar = _is_scalar_like(lhs) and _is_scalar_like(rhs)
    is_fp = _is_float_like(lhs) or _is_float_like(rhs)
    is_signed = _is_signed_like(lhs) or _is_signed_like(rhs)
    dtype = "f32" if is_fp else ("i32" if is_signed else "u32")
    if is_fp:
        if isinstance(lhs, int) and not isinstance(lhs, bool):
            lhs = float(lhs)
        if isinstance(rhs, int) and not isinstance(rhs, bool):
            rhs = float(rhs)
    if dst is None:
        if scalar:
            if is_fp:
                raise TypeError("scalar FP32 arithmetic is not supported; use a vector register")
            dst = b._tmp("S", dtype=dtype)
        else:
            dst = b._tmp("V", dtype=dtype)
    elif not scalar and dst.file != "V":
        raise TypeError(f"cannot write vector result of `{op}` into non-VGPR register '{dst.name}' ({dst.file})")
    if scalar:
        if is_fp:
            raise TypeError("scalar FP32 arithmetic is not supported; use a vector register")
        sop = {
            "+": "s_add_u32",
            "-": "s_sub_u32",
            "*": "s_mul_i32",
            "&": "s_and_b32",
            "|": "s_or_b32",
            "^": "s_xor_b32",
            "<<": "s_lshl_b32",
            ">>": "s_ashr_i32" if is_signed else "s_lshr_b32",
        }[op]
        b.emit(sop, dsts=[dst], srcs=[lhs, rhs])
        return dst
    if op in {"<<", ">>"}:
        vop = "v_lshlrev_b32" if op == "<<" else ("v_ashrrev_i32" if is_signed else "v_lshrrev_b32")
        src1 = lhs if _is_vgpr_like(lhs) else _materialize_v(b, lhs, dtype=dtype)
        b.emit(vop, dsts=[dst], srcs=[rhs, src1])
        return dst
    if op == "*":
        if is_fp:
            _, s0, s1 = _vop2_order(lhs, rhs)
            if not _is_vgpr_like(s1):
                s1 = _materialize_v(b, s1, dtype="f32")
            b.emit("v_mul_f32", dsts=[dst], srcs=[s0, s1])
        else:
            _, s0, s1 = _vop2_order(lhs, rhs)
            s0, s1 = _legalize_vop3_srcs(b, [s0, s1], dtype=dtype, is_fp=False)
            b.emit("v_mul_lo_u32", dsts=[dst], srcs=[s0, s1])
        return dst
    swapped, s0, s1 = _vop2_order(lhs, rhs, sub=(op == "-"))
    if not _is_vgpr_like(s1):
        s1 = _materialize_v(b, s1, dtype=dtype)
    if op == "+":
        mnem = "v_add_f32" if is_fp else "v_add_u32"
    elif op == "-":
        if is_fp:
            mnem = "v_subrev_f32" if swapped else "v_sub_f32"
        else:
            mnem = "v_subrev_u32" if swapped else "v_sub_u32"
    else:
        mnem = {"&": "v_and_b32", "|": "v_or_b32", "^": "v_xor_b32"}[op]
    b.emit(mnem, dsts=[dst], srcs=[s0, s1])
    return dst


@dataclass(frozen=True)
class Val:
    """Virtual register handle allocated in a [`Builder`]."""

    id: int
    name: str
    file: str  # "V", "S", or "A"
    dwords: int
    align: int
    dtype: str = "u32"
    _builder: Builder | None = field(default=None, repr=False, compare=False, hash=False)

    def _require_builder(self) -> Builder:
        if self._builder is None:
            raise ValueError(f"register '{self.name}' is not attached to a Builder")
        return self._builder

    def slice(self, offset: int, dwords: int = 1) -> ValSlice:
        """Selects a sub-range `[offset : offset + dwords]` of this virtual register tuple."""
        if offset < 0 or dwords <= 0 or offset + dwords > self.dwords:
            raise ValueError(
                f"slice [{offset}:{offset + dwords}] out of bounds for {self.name} ({self.dwords} dwords)"
            )
        return ValSlice(base=self, offset=offset, dwords=dwords)

    def to_operand(self) -> dict[str, Any]:
        return {"Virt": self.id}

    def bitcast(self, dtype: str) -> Val:
        """Returns a handle to the same register retyped as `dtype` without emitting instructions."""
        return Val(
            id=self.id,
            name=self.name,
            file=self.file,
            dwords=self.dwords,
            align=self.align,
            dtype=dtype,
            _builder=self._builder,
        )

    def eq(self, other: Any) -> LaneCond | ScalarCond:
        return _make_cond("eq", self, other)

    def ne(self, other: Any) -> LaneCond | ScalarCond:
        return _make_cond("ne", self, other)

    def __lt__(self, other: Any) -> LaneCond | ScalarCond:
        return _make_cond("lt", self, other)

    def __le__(self, other: Any) -> LaneCond | ScalarCond:
        return _make_cond("le", self, other)

    def __gt__(self, other: Any) -> LaneCond | ScalarCond:
        return _make_cond("gt", self, other)

    def __ge__(self, other: Any) -> LaneCond | ScalarCond:
        return _make_cond("ge", self, other)

    def __add__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "+", self, other)

    def __radd__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "+", other, self)

    def __sub__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "-", self, other)

    def __rsub__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "-", other, self)

    def __mul__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "*", self, other)

    def __rmul__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "*", other, self)

    def __and__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "&", self, other)

    def __rand__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "&", other, self)

    def __or__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "|", self, other)

    def __ror__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "|", other, self)

    def __xor__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "^", self, other)

    def __rxor__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "^", other, self)

    def __lshift__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "<<", self, other)

    def __rshift__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), ">>", self, other)

    def __iadd__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "+", self, other, dst=self)

    def __isub__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "-", self, other, dst=self)

    def __imul__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "*", self, other, dst=self)

    def __iand__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "&", self, other, dst=self)

    def __ior__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "|", self, other, dst=self)

    def __ixor__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "^", self, other, dst=self)

    def __ilshift__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), "<<", self, other, dst=self)

    def __irshift__(self, other: Any) -> Val:
        return _emit_binop(self._require_builder(), ">>", self, other, dst=self)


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
        import struct

        # Native encoder handles inline float literals {0.5..4.0}; encode 0.0 and others as u32 bits.
        if x in {0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0}:
            return {"Float": repr(x)}
        return {"Int": struct.unpack("<I", struct.pack("<f", x))[0]}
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

    def alloc_lds(self, name: str, size_bytes: int, align: int = 16) -> LdsRegion:
        """Reserves a static named LDS buffer region."""
        if name in self._lds_regions:
            raise ValueError(f"duplicate LDS region '{name}'")
        if size_bytes <= 0:
            raise ValueError(f"LDS region '{name}' size_bytes must be positive, got {size_bytes}")
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"LDS region '{name}' align must be a positive power of two, got {align}")
        off = ((self._lds_cursor + align - 1) // align) * align
        reg = LdsRegion(name=name, offset=off, size=size_bytes)
        self._lds_regions[name] = reg
        self._lds_cursor = off + size_bytes
        return reg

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
        saved = self._tmp("S", dtype="b64", dwords=2)
        self._emit_vcmp(cond)
        self.emit("s_and_saveexec_b64", dsts=[saved], srcs=["vcc"])
        end_lbl = None
        if skip_if_empty:
            end_lbl = f".Llanes_end_{self._label_seq}"
            self._label_seq += 1
            self.emit("s_cbranch_execz", srcs=[end_lbl])
        yield saved
        if end_lbl is not None:
            self.label(end_lbl)
        self.emit("s_mov_b64", dsts=["exec"], srcs=[saved])

    @contextmanager
    def if_scc(self, cond: ScalarCond) -> Iterator[None]:
        """Runs the body only when uniform `ScalarCond` evaluates true."""
        if not isinstance(cond, ScalarCond):
            raise TypeError(f"b.if_scc() requires a ScalarCond, got {type(cond).__name__}")
        end_lbl = f".Lif_end_{self._label_seq}"
        self._label_seq += 1
        self._emit_scmp(cond)
        self.emit("s_cbranch_scc0", srcs=[end_lbl])
        yield
        self.label(end_lbl)

    @contextmanager
    def loop(self, count: Val | int, *, skip_zero: bool = True) -> Iterator[Val]:
        """Counted scalar loop decrementing `ctr` down to zero."""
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
        yield ctr
        self.emit("s_sub_u32", dsts=[ctr], srcs=[ctr, 1])
        self.emit("s_cmp_lg_u32", srcs=[ctr, 0])
        self.emit("s_cbranch_scc1", srcs=[head_lbl])
        self.label(end_lbl)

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
        self.setprio(level)
        yield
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
