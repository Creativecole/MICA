"""Register state, bit-vector bridges and operand decoding for physical CDNA instructions."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
from typing import Any, Mapping, Self, Sequence

from mica.address.model import (
    BufferSpec,
    MemAccessRecord,
    ProofObligation,
    SymVal,
    UnsupportedError,
    _u32,
)


@dataclass(frozen=True)
class Instruction:
    pc: int
    mnemonic: str
    dsts: Sequence[Mapping[str, Any]]
    srcs: Sequence[Mapping[str, Any]]
    flags: set[str]
    offset: int
    lds_access: Mapping[str, Any] | None
    phase: str
    path_cond_int: Sequence[Any]
    path_cond_bv: Sequence[Any]
    record_mem: bool


class SymbolicState:
    """Instruction-accurate AMDGPU CDNA BitVec(32)/BitVec(64) + Int symbolic executor."""

    def __init__(
        self,
        z3: Any,
        program: Mapping[str, Any],
        *,
        kernarg_vals: Mapping[str, tuple[SymVal, SymVal | None]],
        wgid_vals: Mapping[str, SymVal],
        tid_val: SymVal,
        tid_bv: Any,
        wgsize: int,
        timeout_ms: int = 15000,
        buffers: Mapping[str, BufferSpec] | None = None,
        smem_value_bindings: Mapping[str, SymVal] | None = None,
    ) -> None:
        self.z3 = z3
        self.program = program
        self.wgsize = wgsize
        self.timeout_ms = timeout_ms
        self.tid_bv = tid_bv
        self.lds_bytes = int(program.get("lds_bytes", 0))
        self.buffers_map: Mapping[str, BufferSpec] = buffers or {}
        self.smem_value_bindings: Mapping[str, SymVal] = smem_value_bindings or {}

        # Kernarg offset -> (arg_name, size, SymVal_lo, SymVal_hi_or_None)
        self.kernarg_by_offset: dict[int, tuple[str, int, SymVal, SymVal | None]] = {}
        for arg in program.get("args", []):
            name = str(arg["name"])
            off = int(arg["offset"])
            sz = int(arg["size"])
            if name not in kernarg_vals:
                raise UnsupportedError(f"arg:{name}", f"missing symbolic binding for kernarg '{name}'")
            lo, hi = kernarg_vals[name]
            self.kernarg_by_offset[off] = (name, sz, lo, hi)

        # Register files: ("S", idx), ("V", idx), ("A", idx)
        self.regs: dict[tuple[str, int], SymVal] = {}
        self.m0: SymVal | None = None
        self.scc_bv: Any = z3.Bool("entry_scc")
        self.scc_int: Any | None = None
        self.scc_kind: str = "none"  # "unsigned_add_carry", "signed_add_overflow", "unsigned_sub_borrow", "cmp"
        self.vcc_bv: Any = z3.Bool("entry_vcc")
        self.exec_bv: Any = z3.BoolVal(True)
        self.named_masks: dict[tuple[str, int], Any] = {}

        # Track kernarg pointer identity (`s[0:1]` at entry) before registers get reused.
        self.regs[("S", 0)] = SymVal(bv=z3.BitVec("kernarg_ptr_lo", 32), kernarg_part="lo")
        self.regs[("S", 1)] = SymVal(bv=z3.BitVec("kernarg_ptr_hi", 32), kernarg_part="hi")
        self.kernarg_pcs: set[int] = set()
        self.last_add_lo: tuple[SymVal, SymVal, SymVal] | None = None

        next_s = 2
        wg_ids = program.get("workgroup_ids", [True, False, False])
        for enabled, axis in zip(wg_ids, ("wgid_x", "wgid_y", "wgid_z")):
            if enabled:
                if axis not in wgid_vals:
                    raise UnsupportedError(f"abi:{axis}", f"missing symbolic binding for {axis}")
                self.regs[("S", next_s)] = wgid_vals[axis]
                next_s += 1
        self.regs[("V", 0)] = tid_val

        # Shared 64-bit product registry for exact (s_mul_i32, s_mul_hi_u32) pairing.
        self._mul64_symbols: dict[tuple[int, int], Any] = {}
        # Keep references alive across clones. Z3 can reuse the ID of a collected AST.
        self._asts: dict[int, Any] = {}
        self._tid_bridge_cache: dict[tuple[int, ...], Any] = {}
        self.tid_bridge_constraints_int: list[Any] = []
        self.tid_bridge_obligations_bv: list[ProofObligation] = []
        self.uniformity_obligations_bv: list[ProofObligation] = []
        self.xor_lemma_obligations_bv: list[ProofObligation] = []
        self.mem_accesses: list[MemAccessRecord] = []
        self.unsupported: list[dict[str, str]] = []
        self._fresh_seq = itertools.count(1)
        self._proved_xor_mods: set[tuple[int, int]] = set()

    def clone(self) -> Self:
        """Shallow-clones register/flag state while sharing caches and obligation lists."""
        m = copy.copy(self)
        m.regs = dict(self.regs)
        m.named_masks = dict(self.named_masks)
        return m

    def _fresh_int(self, prefix: str) -> Any:
        return self.z3.Int(f"{prefix}_{next(self._fresh_seq)}")

    def _ast_id(self, expr: Any) -> int:
        key = expr.get_id()
        self._asts.setdefault(key, expr)
        return key

    def _const_sym(self, val: int) -> SymVal:
        u = _u32(val)
        mod = 1 << (u & -u).bit_length() - 1 if u != 0 else (1 << 30)
        return SymVal(
            bv=self.z3.BitVecVal(u, 32),
            exact=self.z3.IntVal(u),
            const=u,
            tid_only=True,
            tid_table=(u,) * self.wgsize,
            aligned_hi=self.z3.IntVal(u),
            aligned_mod=mod,
            aligned_lo=None,
        )

    def _ensure_tid_exact(self, sym: SymVal, label: str = "tid_expr") -> Any:
        """Returns an Int expression for a `tid_only` SymVal, bridged via a Z3 BitVec proof."""
        if sym.const is not None:
            return self.z3.IntVal(sym.const)
        if sym.exact is not None:
            return sym.exact
        if not sym.tid_only or sym.tid_table is None:
            raise UnsupportedError(label, "cannot lift non-tid_only BitVec without exact Int track")

        key = (self._ast_id(sym.bv), *(self._ast_id(cond) for cond in sym.nowrap_bv))
        if key in self._tid_bridge_cache:
            return self._tid_bridge_cache[key]

        z3 = self.z3
        lo = min(sym.tid_table)
        hi = max(sym.tid_table)
        # Largest power-of-2 divisor dividing every concrete value in the table (capped at 4096).
        align = 4096
        for v in sym.tid_table:
            while align > 1 and (v & (align - 1)) != 0:
                align >>= 1

        # Emit formal Z3 BitVec proof obligation certifying [lo, hi], alignment, and non-wrap!
        bv_conds = list(sym.nowrap_bv) + [
            z3.UGE(sym.bv, z3.BitVecVal(lo, 32)),
            z3.ULE(sym.bv, z3.BitVecVal(hi, 32)),
            (sym.bv & z3.BitVecVal(align - 1, 32)) == z3.BitVecVal(0, 32),
        ]
        bv_prop = z3.And(*bv_conds)
        self.tid_bridge_obligations_bv.append(
            ProofObligation(
                id=f"tid_bridge_{len(self.tid_bridge_obligations_bv)}",
                domain="address_bitvec_bridge",
                statement=f"For all tid < {self.wgsize}, {lo} <= {label} <= {hi}, {align} | {label}, and intermediate ops do not wrap",
                backend="z3-bitvec",
                query_kind="bv",
                expr=bv_prop,
            )
        )

        # Represent exact integer as `align * q` (NO `%` operator in nonlinear constraints!).
        q = self._fresh_int(f"{label}_q")
        q_lo = lo // align
        q_hi = hi // align
        self.tid_bridge_constraints_int.append(z3.And(q >= q_lo, q <= q_hi))
        exact_expr = q if align == 1 else (align * q)
        self._tid_bridge_cache[key] = exact_expr
        sym.exact = exact_expr
        return exact_expr

    def _get_mul64_prod(self, a: SymVal, b: SymVal) -> tuple[tuple[int, int], Any]:
        """Returns canonical shared BitVec(64) product for commutative `(a, b)`."""
        ka, kb = self._ast_id(a.bv), self._ast_id(b.bv)
        key = (ka, kb) if ka <= kb else (kb, ka)
        if key not in self._mul64_symbols:
            self._mul64_symbols[key] = self.z3.BitVec(f"mul64_p{len(self._mul64_symbols)}", 64)
        return key, self._mul64_symbols[key]

    def _read_operand(self, op: Mapping[str, Any], pc: int) -> SymVal:
        if "Int" in op:
            return self._const_sym(int(op["Int"]))
        if "Float" in op:
            return SymVal(bv=self.z3.BitVec(f"f32_lit_{next(self._fresh_seq)}", 32), exact=None, opaque=True)
        if "Phys" in op:
            p = op["Phys"]
            f, start, count = str(p["file"]), int(p["start"]), int(p["count"])
            if count != 1:
                raise UnsupportedError(f"pc:{pc}", f"expected 1-dword operand, got {f}[{start}:{start+count-1}]")
            reg_key = (f, start)
            if reg_key not in self.regs:
                raise UnsupportedError(f"pc:{pc}", f"read of uninitialized register {f}{start}")
            return self.regs[reg_key]
        if "Named" in op:
            name = str(op["Named"]).lower()
            if name == "m0":
                if self.m0 is None:
                    raise UnsupportedError(f"pc:{pc}", "read of uninitialized m0")
                return self.m0
            raise UnsupportedError(f"pc:{pc}", f"unsupported named scalar/vector source '{name}'")
        raise UnsupportedError(f"pc:{pc}", f"unsupported source operand {op!r}")

    def _read_phys_tuple(self, op: Mapping[str, Any], expected_count: int, pc: int) -> tuple[SymVal, ...]:
        if "Phys" not in op:
            raise UnsupportedError(f"pc:{pc}", f"expected Phys tuple operand, got {op!r}")
        p = op["Phys"]
        f, start, count = str(p["file"]), int(p["start"]), int(p["count"])
        if count != expected_count:
            raise UnsupportedError(
                f"pc:{pc}", f"expected {expected_count}-dword tuple, got {f}[{start}:{start+count-1}]"
            )
        out = []
        for idx in range(start, start + count):
            key = (f, idx)
            if key not in self.regs:
                raise UnsupportedError(f"pc:{pc}", f"read of uninitialized register {f}{idx}")
            out.append(self.regs[key])
        return tuple(out)

    def _write_register(self, file: str, index: int, value: SymVal) -> None:
        if file == "S":
            # Either half of a saved mask may be reused by the allocator.
            self.named_masks.pop((file, index), None)
            self.named_masks.pop((file, index - 1), None)
        self.regs[(file, index)] = value

    def _write_operand(self, op: Mapping[str, Any], val: SymVal, pc: int) -> None:
        if "Phys" in op:
            p = op["Phys"]
            f, start, count = str(p["file"]), int(p["start"]), int(p["count"])
            if count != 1:
                raise UnsupportedError(f"pc:{pc}", f"single-value write to {count}-dword tuple {op!r}")
            self._write_register(f, start, val)
            return
        if "Named" in op:
            name = str(op["Named"]).lower()
            if name == "m0":
                self.m0 = val
                return
            raise UnsupportedError(f"pc:{pc}", f"unsupported named destination '{name}'")
        raise UnsupportedError(f"pc:{pc}", f"unsupported destination operand {op!r}")

    def _write_opaque_dsts(self, dsts: Sequence[Mapping[str, Any]], pc: int) -> None:
        z3 = self.z3
        for op in dsts:
            if "Phys" in op:
                p = op["Phys"]
                f, start, count = str(p["file"]), int(p["start"]), int(p["count"])
                for idx in range(start, start + count):
                    self._write_register(
                        f, idx, SymVal(bv=z3.BitVec(f"opaque_{f}{idx}_{pc}", 32), opaque=True)
                    )

    @staticmethod
    def _parse_mods(mods: Sequence[Mapping[str, Any]]) -> tuple[set[str], dict[str, str]]:
        flags: set[str] = set()
        kv: dict[str, str] = {}
        for m in mods:
            if "Flag" in m:
                flags.add(str(m["Flag"]).lower())
            elif "KeyVal" in m:
                entry = m["KeyVal"]
                kv[str(entry["key"]).lower()] = str(entry["value"])
        return flags, kv

    def _combine_nowrap(self, *vals: SymVal) -> tuple[list[Any], list[Any]]:
        ni: list[Any] = []
        nb: list[Any] = []
        seen_i: set[int] = set()
        seen_b: set[int] = set()
        for v in vals:
            for e in v.nowrap_int:
                eid = e.get_id()
                if eid not in seen_i:
                    seen_i.add(eid)
                    ni.append(e)
            for e in v.nowrap_bv:
                eid = e.get_id()
                if eid not in seen_b:
                    seen_b.add(eid)
                    nb.append(e)
        return ni, nb

    def _align_of(self, sym: SymVal) -> int:
        if sym.const is not None:
            return (1 << ((sym.const & -sym.const).bit_length() - 1)) if sym.const else (1 << 30)
        if sym.aligned_lo is None:
            return sym.aligned_mod
        return 1
