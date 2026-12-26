"""Structured scalar control flow (`when`/`elif_`/`otherwise`, `for_range`, `exit_when`)
and scoped LDS `union`/`struct` layout helpers for [`mica.dsl.Builder`].
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator

from mica._dsl_values import LdsRegion, ScalarCond, Val

if TYPE_CHECKING:
    from mica.dsl import Builder


def _align_up(offset: int, align: int) -> int:
    return ((offset + align - 1) // align) * align


@dataclass
class _IfChain:
    next_label: str | None
    end_label: str
    has_end_jump: bool = False
    closed_else: bool = False


class LoopHandle:
    """Handle yielded by `b.for_range(...)` exposing induction index and structured exits."""

    __slots__ = ("_b", "i", "remaining", "_latch_lbl", "_end_lbl", "_used_latch")

    def __init__(self, b: Builder, i: Val, remaining: Val, latch_lbl: str, end_lbl: str) -> None:
        self._b = b
        self.i = i
        self.remaining = remaining
        self._latch_lbl = latch_lbl
        self._end_lbl = end_lbl
        self._used_latch = False

    def break_when(self, cond: ScalarCond) -> None:
        """Exits the loop immediately when uniform `ScalarCond` evaluates true."""
        if not isinstance(cond, ScalarCond):
            raise TypeError(f"break_when requires a ScalarCond, got {type(cond).__name__}")
        self._b._emit_scmp(cond)
        self._b.emit("s_cbranch_scc1", srcs=[self._end_lbl])

    def continue_when(self, cond: ScalarCond) -> None:
        """Jumps to the loop increment/latch when uniform `ScalarCond` evaluates true."""
        if not isinstance(cond, ScalarCond):
            raise TypeError(f"continue_when requires a ScalarCond, got {type(cond).__name__}")
        self._used_latch = True
        self._b._emit_scmp(cond)
        self._b.emit("s_cbranch_scc1", srcs=[self._latch_lbl])


def settle_if_chain(b: Builder) -> None:
    """Closes any pending `when`/`elif_` chain at the current nesting depth."""
    if b._settling_if or not b._open_if:
        return
    chain = b._open_if[-1]
    if chain is None:
        return
    b._open_if[-1] = None
    b._settling_if = True
    try:
        if chain.next_label is not None:
            b.label(chain.next_label)
        if chain.has_end_jump:
            b.label(chain.end_label)
    finally:
        b._settling_if = False


def settle_all_if_chains(b: Builder) -> None:
    """Closes every open `when`/`elif_` chain before finalizing IR."""
    while len(b._open_if) > 1:
        settle_if_chain(b)
        b._open_if.pop()
    settle_if_chain(b)


@contextmanager
def when_ctx(
    b: Builder, cond: ScalarCond | Callable[[], ScalarCond], *, name: str = "when"
) -> Iterator[None]:
    """Opens a structured scalar `when` / `elif_` / `otherwise` chain."""
    settle_if_chain(b)
    if callable(cond):
        cond = cond()
    if not isinstance(cond, ScalarCond):
        raise TypeError(f"b.when() requires a ScalarCond, got {type(cond).__name__}")
    seq = b._label_seq
    b._label_seq += 1
    next_lbl = f".L_{name}_next_{seq}"
    end_lbl = f".L_{name}_end_{seq}"
    chain = _IfChain(next_label=next_lbl, end_label=end_lbl)
    b._emit_scmp(cond)
    b.emit("s_cbranch_scc0", srcs=[next_lbl])
    b._open_if[-1] = chain
    b._open_if.append(None)
    try:
        yield
    finally:
        settle_if_chain(b)
        b._open_if.pop()


@contextmanager
def elif_ctx(b: Builder, cond: ScalarCond | Callable[[], ScalarCond]) -> Iterator[None]:
    """Continues an immediately preceding `b.when()` or `b.elif_()` with another branch."""
    if not callable(cond) and not isinstance(cond, ScalarCond):
        raise TypeError(f"b.elif_() requires a ScalarCond or callable, got {type(cond).__name__}")
    chain = b._open_if[-1]
    if chain is None or chain.closed_else or chain.next_label is None:
        raise RuntimeError(
            "b.elif_() must immediately follow a b.when() or b.elif_() block "
            "(for computed conditions, pass a lambda: `b.elif_(lambda: ...)`)"
        )
    seq = b._label_seq
    b._label_seq += 1
    next_lbl = f".L_elif_next_{seq}"
    b._settling_if = True
    try:
        b.emit("s_branch", srcs=[chain.end_label])
        chain.has_end_jump = True
        b.label(chain.next_label)
        chain.next_label = next_lbl
        resolved = cond() if callable(cond) else cond
        if not isinstance(resolved, ScalarCond):
            raise TypeError(
                f"b.elif_() callable must return a ScalarCond, got {type(resolved).__name__}"
            )
        b._emit_scmp(resolved)
        b.emit("s_cbranch_scc0", srcs=[next_lbl])
    finally:
        b._settling_if = False
    b._open_if.append(None)
    try:
        yield
    finally:
        settle_if_chain(b)
        b._open_if.pop()


@contextmanager
def otherwise_ctx(b: Builder) -> Iterator[None]:
    """Adds the fallback `else` arm to an immediately preceding `b.when()` or `b.elif_()`."""
    chain = b._open_if[-1]
    if chain is None or chain.closed_else or chain.next_label is None:
        raise RuntimeError("b.otherwise() must immediately follow a b.when() or b.elif_() block")
    b._settling_if = True
    try:
        b.emit("s_branch", srcs=[chain.end_label])
        chain.has_end_jump = True
        b.label(chain.next_label)
        chain.next_label = None
        chain.closed_else = True
    finally:
        b._settling_if = False
    b._open_if.append(None)
    try:
        yield
    finally:
        settle_if_chain(b)
        b._open_if.pop()
        settle_if_chain(b)


@contextmanager
def for_range_ctx(
    b: Builder,
    count: Val | int,
    *,
    start: Val | int = 0,
    step: Val | int = 1,
    skip_zero: bool = True,
    name: str = "for",
) -> Iterator[LoopHandle]:
    """Counted scalar loop yielding a [`LoopHandle`] with `i`, `remaining`, `break_when`, `continue_when`."""
    if isinstance(count, bool) or isinstance(start, bool) or isinstance(step, bool):
        raise TypeError("for_range arguments cannot be bool")
    settle_if_chain(b)
    seq = b._label_seq
    b._label_seq += 1
    head_lbl = f".L_{name}_{seq}"
    latch_lbl = f".L_{name}_latch_{seq}"
    end_lbl = f".L_{name}_end_{seq}"

    rem = b._tmp("S", dtype="u32")
    idx = b._tmp("S", dtype="u32")
    b.emit("s_mov_b32", dsts=[rem], srcs=[count])
    b.emit("s_mov_b32", dsts=[idx], srcs=[start])
    if skip_zero:
        b.emit("s_cmp_eq_u32", srcs=[rem, 0])
        b.emit("s_cbranch_scc1", srcs=[end_lbl])
    b.label(head_lbl)
    handle = LoopHandle(b, idx, rem, latch_lbl, end_lbl)
    b._open_if.append(None)
    try:
        yield handle
    finally:
        settle_if_chain(b)
        b._open_if.pop()
    if handle._used_latch:
        b.label(latch_lbl)
    if not (isinstance(step, int) and step == 0):
        b.emit("s_add_u32", dsts=[idx], srcs=[idx, step])
    b.emit("s_sub_u32", dsts=[rem], srcs=[rem, 1])
    b.emit("s_cmp_lg_u32", srcs=[rem, 0])
    b.emit("s_cbranch_scc1", srcs=[head_lbl])
    b.label(end_lbl)


def exit_when_emit(b: Builder, cond: ScalarCond, label: str = ".L_exit") -> None:
    """Branches to `label` when uniform `ScalarCond` evaluates true."""
    if not isinstance(cond, ScalarCond):
        raise TypeError(f"b.exit_when() requires a ScalarCond, got {type(cond).__name__}")
    settle_if_chain(b)
    b._emit_scmp(cond)
    b.emit("s_cbranch_scc1", srcs=[label])


@contextmanager
def lds_union_ctx(b: Builder, *, align: int = 16) -> Iterator[None]:
    """Allocates arms sharing the same LDS base offset; total LDS advances to max arm size.

    Cross-wavefront races between overlapping union arms in the same barrier epoch are
    statically rejected by `mica-passes` via `LdsAccess.abs_range`.
    """
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"lds_union align must be a positive power of two, got {align}")
    if b._lds_scopes and b._lds_scopes[-1]["kind"] == "union":
        base = _align_up(b._lds_scopes[-1]["base"], align)
    else:
        base = _align_up(b._lds_cursor, align)
    scope: dict[str, Any] = {"kind": "union", "base": base, "max_end": base}
    b._lds_cursor = base
    b._lds_scopes.append(scope)
    try:
        yield
    finally:
        b._lds_scopes.pop()
        end = scope["max_end"]
        if b._lds_scopes and b._lds_scopes[-1]["kind"] == "union":
            parent = b._lds_scopes[-1]
            parent["max_end"] = max(parent["max_end"], end)
            b._lds_cursor = parent["base"]
        else:
            b._lds_cursor = max(b._lds_cursor, end)


@contextmanager
def lds_struct_ctx(b: Builder, *, align: int = 16) -> Iterator[None]:
    """Sequential LDS allocation group; inside `lds_union`, opens a fresh arm at the union base."""
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"lds_struct align must be a positive power of two, got {align}")
    in_union = bool(b._lds_scopes and b._lds_scopes[-1]["kind"] == "union")
    base = _align_up(b._lds_scopes[-1]["base"] if in_union else b._lds_cursor, align)
    b._lds_cursor = base
    b._lds_scopes.append({"kind": "struct", "base": base})
    try:
        yield
    finally:
        b._lds_scopes.pop()
        end = b._lds_cursor
        if in_union:
            parent = b._lds_scopes[-1]
            parent["max_end"] = max(parent["max_end"], end)
            b._lds_cursor = parent["base"]


def alloc_lds_scoped(b: Builder, name: str, size_bytes: int, align: int = 16) -> LdsRegion:
    """Allocates a named `LdsRegion` honoring any active `lds_union` / `lds_struct` scope."""
    if name in b._lds_regions:
        raise ValueError(f"duplicate LDS region '{name}'")
    if size_bytes <= 0:
        raise ValueError(f"LDS region '{name}' size_bytes must be positive, got {size_bytes}")
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"LDS region '{name}' align must be a positive power of two, got {align}")
    if b._lds_scopes and b._lds_scopes[-1]["kind"] == "union":
        top = b._lds_scopes[-1]
        off = _align_up(top["base"], align)
        top["max_end"] = max(top["max_end"], off + size_bytes)
        b._lds_cursor = top["base"]
    else:
        off = _align_up(b._lds_cursor, align)
        b._lds_cursor = off + size_bytes
    reg = LdsRegion(name=name, offset=off, size=size_bytes)
    b._lds_regions[name] = reg
    return reg
