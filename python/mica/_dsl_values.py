"""Value handles, operand legalization, ABI arg specs, and operator overloading for MICA DSL."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mica.dsl import Builder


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
        if x == 0.0:
            return math.copysign(1.0, x) > 0.0
        return x in {0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0}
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

    def _abs_range(self, byte_range: tuple[int, int] | None) -> list[int]:
        if byte_range is None:
            return [self.offset, self.offset + self.size]
        lo, hi = byte_range
        if lo < 0 or hi <= lo or hi > self.size:
            raise ValueError(f"LDS byte_range {(lo, hi)} out of bounds for region '{self.name}' (size {self.size})")
        return [self.offset + lo, self.offset + hi]

    def write(self, byte_range: tuple[int, int] | None = None) -> dict[str, Any]:
        """Produces an LDS write access annotation for an instruction."""
        return {
            "region": self.name,
            "is_write": True,
            "byte_range": list(byte_range) if byte_range else None,
            "abs_range": self._abs_range(byte_range),
        }

    def read(self, byte_range: tuple[int, int] | None = None) -> dict[str, Any]:
        """Produces an LDS read access annotation for an instruction."""
        return {
            "region": self.name,
            "is_write": False,
            "byte_range": list(byte_range) if byte_range else None,
            "abs_range": self._abs_range(byte_range),
        }


def _to_operand(x: Any) -> dict[str, Any]:
    if isinstance(x, bool):
        raise TypeError(f"unsupported operand type: bool ({x!r})")
    if isinstance(x, (Val, ValSlice)):
        return x.to_operand()
    if isinstance(x, int):
        return {"Int": x}
    if isinstance(x, float):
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

