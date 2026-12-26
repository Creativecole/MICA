"""Compilation for concrete launch contracts."""

from __future__ import annotations

import json
from typing import Any

from mica.address.model import SymVal
from mica.compiler import CompiledKernel, compile as mica_compile
from mica.dsl import KernelDef


def _compile_physical(kernel: KernelDef) -> tuple[CompiledKernel, dict[str, Any]]:
    compiled = mica_compile(kernel)
    return compiled, json.loads(compiled._artifact_json)["physical_program"]


def _make_ptr_pair(z3: Any, name: str) -> tuple[SymVal, SymVal, Any, Any]:
    lo_bv = z3.BitVec(f"{name}_lo", 32)
    hi_bv = z3.BitVec(f"{name}_hi", 32)
    ptr64_bv = z3.Concat(hi_bv, lo_bv)
    ptr_int = z3.Int(f"{name}_ptr")
    lo_sym = SymVal(bv=lo_bv, exact=None)
    hi_sym = SymVal(
        bv=hi_bv,
        exact=None,
        ptr64_exact=ptr_int,
        ptr64_expected66=z3.ZeroExt(2, ptr64_bv),
        ptr64_paired_lo=lo_sym,
    )
    setattr(lo_sym, "_ptr_arg_name", name)
    setattr(hi_sym, "_ptr_arg_name", name)
    return lo_sym, hi_sym, ptr64_bv, ptr_int


def _make_scalar_sym(z3: Any, name: str, exact: Any, *, aligned_mod: int = 1) -> SymVal:
    bv = z3.BitVec(name, 32)
    return SymVal(
        bv=bv,
        exact=exact,
        aligned_hi=exact,
        aligned_mod=aligned_mod,
    )


def _make_tid_sym(z3: Any, wgsize: int) -> tuple[SymVal, Any, Any]:
    tid_bv = z3.BitVec("tid_x", 32)
    tid_int = z3.Int("tid_x_int")
    sym = SymVal(
        bv=tid_bv,
        exact=tid_int,
        tid_only=True,
        tid_table=tuple(range(wgsize)),
    )
    return sym, tid_bv, tid_int
