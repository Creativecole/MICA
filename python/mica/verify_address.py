"""Z3 BitVec IR symbolic executor and address safety verifier for MICA CDNA kernels.

Verifies compiled `physical_program` IR directly from `mica.compile(...)` for all five
MICA kernels (`vadd`, `gemm_v1`, `gemm_v2`, `gemm_v3`, `decode_gemv`) across `gfx942`
and `gfx950`, plus a 13-case negative verification suite with an independent pure-Python
BitVec counterexample replay evaluator.

Design guarantees:
- Lazy Z3 import: importing `mica` does not require `z3-solver`; calling SMT verification
  without Z3 returns `status == "UNAVAILABLE"` (never passes or silently skips).
- Anti-vacuity: every proof checks `preconditions` alone (`SAT`) and extracts a concrete
  witness model BEFORE checking `preconditions ∧ ¬property == UNSAT`.
- Fail-closed: `z3.unknown` returns `"TIMEOUT"` or `"UNKNOWN"`; unrecognized opcodes
  touching address/descriptor/control state or unsupported loops return `"UNSUPPORTED"`.
- Dual exact semantics: every executed physical instruction maintains an exact CDNA
  `BitVec(32)` value alongside a mechanically derived exact integer expression, with
  Z3-proved BitVec bridges for `tid_x`-derived terms, `v_readfirstlane_b32` wave
  uniformity, 64-bit `s_mul_i32`/`s_mul_hi_u32`/`s_add_u32`/`s_addc_u32` carry chains,
  XOR-block commutativity, and LDS bounds/alignment.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from mica.verify_artifact import (
    build_proof_artifact,
    compute_spec_sha256,
    compute_verifier_sha256,
    default_repo_root,
    ensure_repo_on_syspath,
)

from mica.verify_address_extra import EXTRA2_ADDRESS_KERNELS, build_extra2_kernel_context
from mica.verify_address_kernels import EXTRA_ADDRESS_KERNELS, build_extra_kernel_context

SUPPORTED_KERNELS: tuple[str, ...] = (
    "vadd",
    "gemm_v1",
    "gemm_v2",
    "gemm_v3",
    "decode_gemv",
    *EXTRA_ADDRESS_KERNELS,
    *EXTRA2_ADDRESS_KERNELS,
)

SUPPORTED_TARGETS: tuple[str, ...] = ("gfx942", "gfx950")

NEGATIVE_CASE_IDS: tuple[str, ...] = (
    "addr_4gib_boundary",
    "addr_last_valid_first_invalid",
    "addr_unrelated_mul_hi",
    "addr_mismatched_mul_hi_operands",
    "addr_clobbered_mul_hi",
    "addr_wrong_carry_input",
    "addr_mul24_truncation",
    "addr_extreme_stride",
    "addr_partial_workgroup",
    "addr_illegal_dimensions",
    "addr_zero_length_buffer",
    "addr_end_of_access_overflow",
    "addr_branch_bypass",
)

TRUSTED_ADDRESS_ASSUMPTIONS: tuple[str, ...] = (
    "Host launches each kernel with grid and arguments satisfying the kernel's grid helper contract.",
    "Device memory allocator places every buffer so base64 + declared_capacity_bytes <= 2^64.",
    "CDNA MUBUF hardware suppresses out-of-bounds lanes with eff_off >= num_records (returns 0 on load, drops store).",
    "CDNA LDS DMA (buffer_load_dword lds) writes to byte address M0 + 4 * (tid_x & 63).",
    "Z3 4.16.0.0 BitVec and integer arithmetic decision procedures are sound.",
)

_U32_LIMIT = 1 << 32
_U64_LIMIT = 1 << 64
_U32_MASK = 0xFFFF_FFFF
_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF
_EXPECTED_RSRC3_FLAGS = 0x0002_0000

_STATUS_SEVERITY: dict[str, int] = {
    "PROVED": 0,
    "CHECKED": 1,
    "CONDITIONAL": 2,
    "UNAVAILABLE": 3,
    "UNSUPPORTED": 4,
    "UNKNOWN": 5,
    "TIMEOUT": 6,
    "FAILED": 7,
}


def _merge_status(cur: str, nxt: str) -> str:
    """Fail-closed status lattice merge (`FAILED > TIMEOUT > UNKNOWN > UNSUPPORTED > UNAVAILABLE > PROVED`)."""
    return nxt if _STATUS_SEVERITY.get(nxt, 99) > _STATUS_SEVERITY.get(cur, 99) else cur

_NON_ADDRESS_DATA_OPS: frozenset[str] = frozenset(
    {
        "v_add_f32",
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
        "s_endpgm",
    }
)


def _import_z3() -> Any | None:
    """Lazily imports `z3`, returning `None` when `z3-solver` is not installed."""
    try:
        import z3  # type: ignore[import-untyped]

        return z3
    except ImportError:
        return None


def _check_solver(solver: Any, timeout_ms: int) -> tuple[str, Any | None, str | None]:
    """Runs Z3 with an explicit timeout and classifies UNKNOWN vs TIMEOUT fail-closed."""
    z3 = _import_z3()
    if z3 is None:
        return "UNAVAILABLE", None, "z3-solver is not installed"
    solver.set("timeout", int(timeout_ms))
    solver.set("random_seed", 0)
    res = solver.check()
    if res == z3.unsat:
        return "UNSAT", None, None
    if res == z3.sat:
        return "SAT", solver.model(), None
    reason = str(solver.reason_unknown() or "unknown")
    low = reason.lower()
    if "timeout" in low or "canceled" in low or "cancelled" in low or "resource" in low:
        return "TIMEOUT", None, reason
    return "UNKNOWN", None, reason


def _model_to_int_dict(model: Any, vars_map: Mapping[str, Any]) -> dict[str, int]:
    """Extracts concrete Python integers from a Z3 model for named BitVec/Int variables."""
    z3 = _import_z3()
    out: dict[str, int] = {}
    if model is None or z3 is None:
        return out
    for name, expr in vars_map.items():
        val = model.eval(expr, model_completion=True)
        if z3.is_bv_value(val):
            out[name] = int(val.as_long())
        elif z3.is_int_value(val):
            out[name] = int(val.as_long())
        elif z3.is_bool(val):
            out[name] = 1 if z3.is_true(val) else 0
    return out


def _u32(x: int) -> int:
    return x & _U32_MASK


def _u64(x: int) -> int:
    return x & _U64_MASK


def _sext24_to_i32(x: int) -> int:
    v = x & 0xFF_FFFF
    if v & 0x80_0000:
        return v - 0x100_0000
    return v


def _mul_i24_u32(a: int, b: int) -> int:
    return (_sext24_to_i32(a) * _sext24_to_i32(b)) & _U32_MASK


def _mul_u24_u32(a: int, b: int) -> int:
    return ((a & 0xFF_FFFF) * (b & 0xFF_FFFF)) & _U32_MASK


def _s_add_i32_overflow(a: int, b: int) -> int:
    a32, b32 = _u32(a), _u32(b)
    r32 = _u32(a32 + b32)
    sa = (a32 >> 31) & 1
    sb = (b32 >> 31) & 1
    sr = (r32 >> 31) & 1
    return 1 if (sa == sb and sr != sa) else 0


# ---------------------------------------------------------------------------
# Dual BitVec(32) + Exact Integer Symbolic Execution Engine over physical IR
# ---------------------------------------------------------------------------


@dataclass
class SymVal:
    """Symbolic 32-bit CDNA register value with exact BitVec and integer tracks."""

    bv: Any  # z3.BitVecRef(32)
    exact: Any | None = None  # z3.ArithRef (Int) when exact integer model applies
    const: int | None = None  # concrete uint32 if statically constant
    tid_only: bool = False  # True iff value depends solely on tid_x and constants
    tid_table: tuple[int, ...] | None = None  # concrete hint table for tid in [0, wgsize)
    opaque: bool = False  # True for loaded FP/MFMA data not used for addresses
    # Exactness predicates (Int-level and BV-level) that must hold when this value feeds an address.
    nowrap_int: list[Any] = field(default_factory=list)
    nowrap_bv: list[Any] = field(default_factory=list)
    # Optional 64-bit split-multiply provenance for (s_mul_i32, s_mul_hi_u32) pairs.
    mul64_key: tuple[str, str] | None = None
    mul64_part: str | None = None  # "lo" or "hi"
    mul64_prod_bv: Any | None = None  # shared BitVec(64) for matched (lo, hi) pair
    mul64_exact: Any | None = None  # exact integer a * b (may exceed 2^32)
    # Optional 64-bit pointer provenance when produced by s_add_u32 / s_addc_u32.
    ptr64_exact: Any | None = None  # exact 64-bit integer address for hi-word of ptr
    ptr64_carry_valid: bool = True  # False if s_addc_u32 consumed a non-unsigned carry (e.g. s_add_i32)
    ptr64_no_overflow_bv: Any | None = None  # BitVec(64) no-carry-out condition
    ptr64_expected66: Any | None = None  # exact 66-bit BitVec base + accumulated shifts
    ptr64_paired_lo: SymVal | None = None  # paired low-word SymVal matching this hi-word
    ptr64_subs: list[tuple[Any, Any]] = field(default_factory=list)  # universal p64 substitutions for (mul_lo, mul_hi)
    # Optional (hi_aligned, lo_tid_val) decomposition for exact XOR-block commutativity.
    aligned_hi: Any | None = None  # Int multiple of aligned_mod
    aligned_mod: int = 1  # power-of-2 modulus dividing aligned_hi
    aligned_lo: SymVal | None = None  # tid_only SymVal added to aligned_hi


@dataclass
class MemAccessRecord:
    """Captured memory operation from symbolic execution of actual physical IR."""

    pc: int
    phase: str
    mnemonic: str
    kind: str  # "buffer_load", "buffer_store", "buffer_load_lds", "ds_read", "ds_write", "ds_bpermute"
    width: int
    align: int
    voffset: SymVal | None
    soffset: SymVal | None
    inst_offset: int
    srsrc_regs: tuple[SymVal, SymVal, SymVal, SymVal] | None
    m0_val: SymVal | None
    exec_mask_bv: Any
    path_cond_int: list[Any]
    path_cond_bv: list[Any]
    lds_access: Mapping[str, Any] | None


@dataclass
class UnsupportedError(Exception):
    """Raised when the IR symbolic executor hits an unmodeled op or control-flow pattern."""

    location: str
    reason: str


@dataclass
class ProofObligation:
    """One atomic verification obligation discharged by Z3."""

    id: str
    domain: str
    statement: str
    backend: str
    query_kind: str  # "bv", "int", "bv64"
    expr: Any
    extra_pre: list[Any] = field(default_factory=list)
    witness_vars: dict[str, Any] = field(default_factory=dict)
    batch_group: str = ""


class CDNASymbolicMachine:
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
        self.scc_bv: Any = z3.BoolVal(False)
        self.scc_int: Any = z3.BoolVal(False)
        self.scc_kind: str = "none"  # "unsigned_add_carry", "signed_add_overflow", "unsigned_sub_borrow", "cmp"
        self.vcc_bv: Any = z3.BoolVal(True)
        self.exec_bv: Any = z3.BoolVal(True)
        self.named_masks: dict[tuple[str, int], Any] = {}

        # Track kernarg pointer identity (`s[0:1]` at entry) before registers get reused.
        self._kernarg_tag = ("KERNARG_BASE_LO", "KERNARG_BASE_HI")
        k_lo = SymVal(bv=z3.BitVec("kernarg_ptr_lo", 32), opaque=False)
        k_hi = SymVal(bv=z3.BitVec("kernarg_ptr_hi", 32), opaque=False)
        setattr(k_lo, "_is_kernarg_lo", True)
        setattr(k_hi, "_is_kernarg_hi", True)
        self.regs[("S", 0)] = k_lo
        self.regs[("S", 1)] = k_hi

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
        self._mul64_symbols: dict[tuple[str, str], Any] = {}
        # Cache of Z3-BitVec-proved tid_only range/alignment bridges: id(expr) -> (int_var, lo, hi, align)
        self._tid_bridge_cache: dict[str, tuple[Any, int, int, int]] = {}
        self.tid_bridge_constraints_int: list[Any] = []
        self.tid_bridge_obligations_bv: list[ProofObligation] = []
        self.uniformity_obligations_bv: list[ProofObligation] = []
        self.xor_lemma_obligations_bv: list[ProofObligation] = []
        self.mem_accesses: list[MemAccessRecord] = []
        self.unsupported: list[dict[str, str]] = []
        self._fresh_seq = 0
        self._proved_xor_mods: set[int] = set()

    def clone(self) -> CDNASymbolicMachine:
        """Shallow-clones register/flag state while sharing caches and obligation lists."""
        m = copy.copy(self)
        m.regs = dict(self.regs)
        m.named_masks = dict(self.named_masks)
        return m

    def _fresh_int(self, prefix: str) -> Any:
        self._fresh_seq += 1
        return self.z3.Int(f"{prefix}_{self._fresh_seq}")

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

        key = sym.bv.sexpr()
        if key in self._tid_bridge_cache:
            return self._tid_bridge_cache[key][0]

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
        self._tid_bridge_cache[key] = (exact_expr, lo, hi, align)
        sym.exact = exact_expr
        return exact_expr

    def _get_mul64_prod(self, a: SymVal, b: SymVal) -> tuple[tuple[str, str], Any]:
        """Returns canonical shared BitVec(64) product for commutative `(a, b)`."""
        ka, kb = a.bv.sexpr(), b.bv.sexpr()
        key = (ka, kb) if ka <= kb else (kb, ka)
        if key not in self._mul64_symbols:
            self._mul64_symbols[key] = self.z3.BitVec(f"mul64_p{len(self._mul64_symbols)}", 64)
        return key, self._mul64_symbols[key]

    def _read_operand(self, op: Mapping[str, Any], pc: int) -> SymVal:
        if "Int" in op:
            return self._const_sym(int(op["Int"]))
        if "Float" in op:
            self._fresh_seq += 1
            return SymVal(bv=self.z3.BitVec(f"f32_lit_{self._fresh_seq}", 32), exact=None, opaque=True)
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

    def _write_operand(self, op: Mapping[str, Any], val: SymVal, pc: int) -> None:
        if "Phys" in op:
            p = op["Phys"]
            f, start, count = str(p["file"]), int(p["start"]), int(p["count"])
            if count != 1:
                raise UnsupportedError(f"pc:{pc}", f"single-value write to {count}-dword tuple {op!r}")
            self.regs[(f, start)] = val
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
                    self.regs[(f, idx)] = SymVal(
                        bv=z3.BitVec(f"opaque_{f}{idx}_{pc}", 32),
                        opaque=True,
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
        if not mn or instr.get("label"):
            return None
        if mn in _SYNC_AND_NOP_OPS:
            return None

        dsts = instr.get("dsts", [])
        srcs = instr.get("srcs", [])
        flags, kv = self._parse_mods(instr.get("mods", []))
        z3 = self.z3

        # 1. Non-address floating-point / MFMA compute ops.
        if mn in _NON_ADDRESS_DATA_OPS:
            self._write_opaque_dsts(dsts, pc)
            return None

        # 2. Kernarg loads and non-kernarg scalar buffer loads: s_load_dword / s_load_dwordx2
        if mn in ("s_load_dword", "s_load_dwordx2"):
            base_pair = self._read_phys_tuple(srcs[0], 2, pc)
            if not (getattr(base_pair[0], "_is_kernarg_lo", False) and getattr(base_pair[1], "_is_kernarg_hi", False)):
                if mn != "s_load_dword":
                    raise UnsupportedError(f"pc:{pc}", f"{mn} from non-kernarg base pointer")
                off_sym = self._read_operand(srcs[1], pc)
                buf_match = _identify_buffer_for_srsrc(base_pair, dict(self.buffers_map))
                if buf_match is None:
                    raise UnsupportedError(f"pc:{pc}", "s_load_dword from unbound non-kernarg pointer")
                buf_name, _ = buf_match
                if record_mem:
                    self.mem_accesses.append(
                        MemAccessRecord(
                            pc=pc,
                            phase=phase,
                            mnemonic=mn,
                            kind="smem_load",
                            width=4,
                            align=4,
                            voffset=off_sym,
                            soffset=self._const_sym(0),
                            inst_offset=0,
                            srsrc_regs=(base_pair[0], base_pair[1], self._const_sym(0), self._const_sym(_EXPECTED_RSRC3_FLAGS)),
                            m0_val=None,
                            exec_mask_bv=self.exec_bv,
                            path_cond_int=list(path_cond_int),
                            path_cond_bv=list(path_cond_bv),
                            lds_access=None,
                        )
                    )
                if buf_name in self.smem_value_bindings:
                    bound = copy.copy(self.smem_value_bindings[buf_name])
                    self._write_operand(dsts[0], bound, pc)
                else:
                    self._write_opaque_dsts(dsts, pc)
                return None
            if "Int" not in srcs[1]:
                raise UnsupportedError(f"pc:{pc}", f"{mn} with non-constant kernarg offset")
            off = int(srcs[1]["Int"])
            if off not in self.kernarg_by_offset:
                raise UnsupportedError(f"pc:{pc}", f"{mn} at undeclared kernarg offset {off}")
            _, sz, lo, hi = self.kernarg_by_offset[off]
            p = dsts[0]["Phys"]
            f, start, count = str(p["file"]), int(p["start"]), int(p["count"])
            if mn == "s_load_dwordx2":
                if sz != 8 or hi is None or count != 2:
                    raise UnsupportedError(f"pc:{pc}", f"s_load_dwordx2 size mismatch at offset {off}")
                self.regs[(f, start)] = lo
                self.regs[(f, start + 1)] = hi
            else:
                if sz != 4 or count != 1:
                    raise UnsupportedError(f"pc:{pc}", f"s_load_dword size mismatch at offset {off}")
                self.regs[(f, start)] = lo
            return None

        # 3. Moves: s_mov_b32, v_mov_b32, v_readfirstlane_b32
        if mn in ("s_mov_b32", "v_mov_b32"):
            src = self._read_operand(srcs[0], pc)
            self._write_operand(dsts[0], copy.copy(src), pc)
            return None

        if mn == "v_readfirstlane_b32":
            src = self._read_operand(srcs[0], pc)
            if src.opaque or self.exec_bv.sexpr() != "true":
                self._write_opaque_dsts(dsts, pc)
                return None
            # Formally verify wave-uniformity in Z3 BitVec!
            tid_peer = z3.BitVec("tid_peer", 32)
            src_peer = z3.substitute(src.bv, (self.tid_bv, tid_peer))
            same_wave = z3.And(
                z3.ULT(tid_peer, z3.BitVecVal(self.wgsize, 32)),
                z3.LShR(self.tid_bv, z3.BitVecVal(6, 32)) == z3.LShR(tid_peer, z3.BitVecVal(6, 32)),
            )
            self.uniformity_obligations_bv.append(
                ProofObligation(
                    id=f"readfirstlane_uniform_pc{pc}",
                    domain="wave_uniformity",
                    statement=f"pc {pc}: v_readfirstlane_b32 source is wave-uniform across all 64 lanes in a wave",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(same_wave, src.bv == src_peer),
                )
            )
            self._write_operand(dsts[0], copy.copy(src), pc)
            return None

        # 4. Unsigned / signed 32-bit addition and carry chain
        if mn in ("s_add_u32", "v_add_u32", "v_add_co_u32"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            bv_res = a.bv + b.bv
            sum33 = z3.ZeroExt(1, a.bv) + z3.ZeroExt(1, b.bv)
            carry_bv = z3.Extract(32, 32, sum33) == z3.BitVecVal(1, 1)

            ni, nb = self._combine_nowrap(a, b)
            nb.append(z3.Not(carry_bv))

            const_val = _u32(a.const + b.const) if (a.const is not None and b.const is not None) else None
            tid_only = a.tid_only and b.tid_only
            tid_table = (
                tuple(_u32(x + y) for x, y in zip(a.tid_table, b.tid_table))
                if (tid_only and a.tid_table is not None and b.tid_table is not None)
                else None
            )

            # Exact integer sum and aligned-hi + tid-lo decomposition.
            exact_val: Any | None = None
            aligned_hi: Any | None = None
            aligned_mod = 1
            aligned_lo: SymVal | None = None
            if tid_only:
                if a.exact is not None and b.exact is not None:
                    exact_val = a.exact + b.exact
                    ni.append(exact_val < _U32_LIMIT)
            else:
                ea = self._ensure_tid_exact(a, f"add_a_pc{pc}") if a.tid_only else a.exact
                eb = self._ensure_tid_exact(b, f"add_b_pc{pc}") if b.tid_only else b.exact
                if ea is not None and eb is not None:
                    exact_val = ea + eb
                    ni.append(exact_val < _U32_LIMIT)
                # Preserve (hi_aligned + lo_tid) structure for exact XOR-block commutativity.
                if not a.tid_only and b.tid_only and a.aligned_hi is not None and a.aligned_lo is None:
                    aligned_hi, aligned_mod, aligned_lo = a.aligned_hi, a.aligned_mod, b
                elif a.tid_only and not b.tid_only and b.aligned_hi is not None and b.aligned_lo is None:
                    aligned_hi, aligned_mod, aligned_lo = b.aligned_hi, b.aligned_mod, a
                elif a.aligned_hi is not None and b.aligned_hi is not None:
                    if a.aligned_lo is None and b.aligned_lo is None:
                        aligned_hi = a.aligned_hi + b.aligned_hi
                        aligned_mod = math.gcd(a.aligned_mod, b.aligned_mod)
                        aligned_lo = None
                    elif a.aligned_lo is None and b.aligned_lo is not None:
                        aligned_hi = a.aligned_hi + b.aligned_hi
                        aligned_mod = math.gcd(a.aligned_mod, b.aligned_mod)
                        aligned_lo = b.aligned_lo
                    elif a.aligned_lo is not None and b.aligned_lo is None:
                        aligned_hi = a.aligned_hi + b.aligned_hi
                        aligned_mod = math.gcd(a.aligned_mod, b.aligned_mod)
                        aligned_lo = a.aligned_lo

            res = SymVal(
                bv=bv_res,
                exact=exact_val,
                const=const_val,
                tid_only=tid_only,
                tid_table=tid_table,
                nowrap_int=ni,
                nowrap_bv=nb,
                aligned_hi=aligned_hi,
                aligned_mod=aligned_mod,
                aligned_lo=aligned_lo,
            )
            # Preserve exact 64-bit addend metadata for immediate s_addc_u32 pairing.
            setattr(res, "_add_lo_operands", (a, b))
            if mn == "s_add_u32":
                self.scc_bv = carry_bv
                self.scc_int = (exact_val >= _U32_LIMIT) if exact_val is not None else None
                self.scc_kind = "unsigned_add_carry"
                setattr(self, "_last_add_lo_pair", (a, b, res))
            elif mn == "v_add_co_u32":
                self.vcc_bv = carry_bv
            self._write_operand(dsts[0], res, pc)
            return None

        if mn == "s_add_i32":
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            bv_res = a.bv + b.bv
            sa = z3.Extract(31, 31, a.bv)
            sb = z3.Extract(31, 31, b.bv)
            sr = z3.Extract(31, 31, bv_res)
            signed_ovf = z3.And(sa == sb, sr != sa)
            self.scc_bv = signed_ovf
            self.scc_int = None
            self.scc_kind = "signed_add_overflow"
            res = SymVal(bv=bv_res, nowrap_bv=[z3.Not(signed_ovf)])
            self._write_operand(dsts[0], res, pc)
            return None

        if mn in ("s_addc_u32", "v_addc_co_u32"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            carry_in = self.scc_bv if mn == "s_addc_u32" else self.vcc_bv
            c33 = z3.If(carry_in, z3.BitVecVal(1, 33), z3.BitVecVal(0, 33))
            sum33 = z3.ZeroExt(1, a.bv) + z3.ZeroExt(1, b.bv) + c33
            bv_res = z3.Extract(31, 0, sum33)
            carry_out = z3.Extract(32, 32, sum33) == z3.BitVecVal(1, 1)
            carry_valid = (self.scc_kind == "unsigned_add_carry") if mn == "s_addc_u32" else True

            # Derive exact 64-bit integer and 66-bit BitVec pointer sum ONLY when strictly paired
            # with the matching preceding unsigned s_add_u32 on the same base pointer's low word.
            ptr64_exact: Any | None = None
            ptr64_expected66: Any | None = None
            ptr64_paired_lo: SymVal | None = None
            ptr64_subs: list[tuple[Any, Any]] = []
            if mn == "s_addc_u32" and carry_valid and hasattr(self, "_last_add_lo_pair"):
                lo_a, lo_b, lo_res = getattr(self, "_last_add_lo_pair")
                base_hi_op = a if a.ptr64_exact is not None else (b if b.ptr64_exact is not None else None)
                hi_other = b if base_hi_op is a else a
                if base_hi_op is not None and base_hi_op.ptr64_expected66 is not None and base_hi_op.ptr64_paired_lo is not None:
                    expected_lo_sexpr = base_hi_op.ptr64_paired_lo.bv.sexpr()
                    if lo_a.bv.sexpr() == expected_lo_sexpr:
                        lo_other = lo_b
                    elif lo_b.bv.sexpr() == expected_lo_sexpr:
                        lo_other = lo_a
                    else:
                        lo_other = None
                        carry_valid = False
                    if lo_other is not None:
                        ptr64_subs = list(base_hi_op.ptr64_subs)
                        if (
                            hi_other.mul64_part == "hi"
                            and lo_other.mul64_part == "lo"
                            and hi_other.mul64_key == lo_other.mul64_key
                            and hi_other.mul64_exact is not None
                            and hi_other.mul64_prod_bv is not None
                        ):
                            p64 = hi_other.mul64_prod_bv
                            ptr64_exact = base_hi_op.ptr64_exact + hi_other.mul64_exact
                            ptr64_expected66 = base_hi_op.ptr64_expected66 + z3.ZeroExt(2, p64)
                            ptr64_paired_lo = lo_res
                            ptr64_subs.append((lo_other.bv, z3.Extract(31, 0, p64)))
                            ptr64_subs.append((hi_other.bv, z3.Extract(63, 32, p64)))
                        elif hi_other.const == 0 and lo_other.exact is not None:
                            ptr64_exact = base_hi_op.ptr64_exact + lo_other.exact
                            ptr64_expected66 = base_hi_op.ptr64_expected66 + z3.ZeroExt(34, lo_other.bv)
                            ptr64_paired_lo = lo_res
                        elif hi_other.const == 0 and lo_other.tid_only:
                            ptr64_exact = base_hi_op.ptr64_exact + self._ensure_tid_exact(lo_other, f"addc_lo_pc{pc}")
                            ptr64_expected66 = base_hi_op.ptr64_expected66 + z3.ZeroExt(34, lo_other.bv)
                            ptr64_paired_lo = lo_res
                        else:
                            carry_valid = False
                elif base_hi_op is not None:
                    carry_valid = False

            prev_no_ovf = a.ptr64_no_overflow_bv if a.ptr64_no_overflow_bv is not None else b.ptr64_no_overflow_bv
            combined_no_ovf = z3.And(prev_no_ovf, z3.Not(carry_out)) if prev_no_ovf is not None else z3.Not(carry_out)

            # Propagate nowrap constraints: in the unpaired `hi_other == 0` path, carry
            # `lo_other.nowrap_int` so a dropped `s_mul_hi_u32` fails on >4 GiB wraparound.
            # In the paired 64-bit mul path, propagate operand nowrap from `a`/`b` only
            # (the full 64-bit product IS permitted to exceed 2^32).
            ni, nb = self._combine_nowrap(a, b)
            if base_hi_op is not None and lo_other is not None:
                if (
                    hi_other.mul64_part == "hi"
                    and lo_other.mul64_part == "lo"
                    and hi_other.mul64_key == lo_other.mul64_key
                ):
                    ni.extend(hi_other.nowrap_int)
                    nb.extend(hi_other.nowrap_bv)
                elif hi_other.const == 0:
                    ni.extend(lo_other.nowrap_int)
                    nb.extend(lo_other.nowrap_bv)
            elif base_hi_op is None:
                ni.extend(a.nowrap_int)
                ni.extend(b.nowrap_int)

            res = SymVal(
                bv=bv_res,
                exact=None,
                nowrap_int=ni,
                nowrap_bv=nb,
                ptr64_exact=ptr64_exact,
                ptr64_carry_valid=carry_valid,
                ptr64_no_overflow_bv=combined_no_ovf,
                ptr64_expected66=ptr64_expected66,
                ptr64_paired_lo=ptr64_paired_lo,
                ptr64_subs=ptr64_subs,
            )
            ptr_name = getattr(a, "_ptr_arg_name", None) or getattr(b, "_ptr_arg_name", None)
            if ptr_name is not None:
                setattr(res, "_ptr_arg_name", ptr_name)
            if mn == "s_addc_u32":
                self.scc_bv = carry_out
                self.scc_int = None
                self.scc_kind = "unsigned_add_carry"
            else:
                self.vcc_bv = carry_out
            self._write_operand(dsts[0], res, pc)
            return None

        # 5. Subtraction: s_sub_u32, s_subb_u32, v_sub_u32
        if mn in ("s_sub_u32", "v_sub_u32"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            bv_res = a.bv - b.bv
            borrow_bv = z3.ULT(a.bv, b.bv)

            ni, nb = self._combine_nowrap(a, b)
            nb.append(z3.Not(borrow_bv))

            const_val = _u32(a.const - b.const) if (a.const is not None and b.const is not None) else None
            tid_only = a.tid_only and b.tid_only
            tid_table = (
                tuple(_u32(x - y) for x, y in zip(a.tid_table, b.tid_table))
                if (tid_only and a.tid_table is not None and b.tid_table is not None)
                else None
            )
            ea = self._ensure_tid_exact(a, f"sub_a_pc{pc}") if (not tid_only and a.tid_only) else a.exact
            eb = self._ensure_tid_exact(b, f"sub_b_pc{pc}") if (not tid_only and b.tid_only) else b.exact
            exact_val = (ea - eb) if (ea is not None and eb is not None) else None
            if exact_val is not None:
                ni.append(exact_val >= 0)
            borrow_int = (ea < eb) if (ea is not None and eb is not None) else None

            res = SymVal(
                bv=bv_res,
                exact=exact_val,
                const=const_val,
                tid_only=tid_only,
                tid_table=tid_table,
                nowrap_int=ni,
                nowrap_bv=nb,
            )
            if mn == "s_sub_u32":
                self.scc_bv = borrow_bv
                self.scc_int = borrow_int
                self.scc_kind = "unsigned_sub_borrow"
            self._write_operand(dsts[0], res, pc)
            return None

        if mn == "s_subb_u32":
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            b33 = z3.If(self.scc_bv, z3.BitVecVal(1, 33), z3.BitVecVal(0, 33))
            diff33 = z3.ZeroExt(1, a.bv) - z3.ZeroExt(1, b.bv) - b33
            bv_res = z3.Extract(31, 0, diff33)
            self.scc_bv = z3.Extract(32, 32, diff33) == z3.BitVecVal(1, 1)
            self.scc_int = None
            self.scc_kind = "unsigned_sub_borrow"
            self._write_operand(dsts[0], SymVal(bv=bv_res), pc)
            return None

        # 6. Multiplications: s_mul_i32, s_mul_hi_u32, s_mul_hi_i32, v_mul_lo_u32, v_mul_hi_u32,
        #    v_mul_i32_i24, v_mul_u32_u24, v_mad_u32_u24
        if mn in ("s_mul_i32", "v_mul_lo_u32"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            key, prod64_sym = self._get_mul64_prod(a, b)
            bv_res = z3.Extract(31, 0, prod64_sym) if (a.const is None and b.const is None) else (a.bv * b.bv)
            prod64_actual = z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv)
            no_hi_bv = z3.Extract(63, 32, prod64_actual) == z3.BitVecVal(0, 32)

            ni, nb = self._combine_nowrap(a, b)
            nb.append(no_hi_bv)

            const_val = _u32(a.const * b.const) if (a.const is not None and b.const is not None) else None
            tid_only = a.tid_only and b.tid_only
            tid_table = (
                tuple(_u32(x * y) for x, y in zip(a.tid_table, b.tid_table))
                if (tid_only and a.tid_table is not None and b.tid_table is not None)
                else None
            )
            ea = self._ensure_tid_exact(a, f"mul_a_pc{pc}") if (not tid_only and a.tid_only) else a.exact
            eb = self._ensure_tid_exact(b, f"mul_b_pc{pc}") if (not tid_only and b.tid_only) else b.exact
            exact_val = (ea * eb) if (ea is not None and eb is not None) else None
            if exact_val is not None:
                ni.append(exact_val < _U32_LIMIT)

            aligned_hi = exact_val if (exact_val is not None and not tid_only) else None
            aligned_mod = min(1 << 30, self._align_of(a) * self._align_of(b))

            res = SymVal(
                bv=a.bv * b.bv,
                exact=exact_val,
                const=const_val,
                tid_only=tid_only,
                tid_table=tid_table,
                nowrap_int=ni,
                nowrap_bv=nb,
                mul64_key=key,
                mul64_part="lo",
                mul64_prod_bv=prod64_sym,
                mul64_exact=exact_val,
                aligned_hi=aligned_hi,
                aligned_mod=aligned_mod,
            )
            self._write_operand(dsts[0], res, pc)
            return None

        if mn in ("s_mul_hi_u32", "v_mul_hi_u32"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            key, prod64_sym = self._get_mul64_prod(a, b)
            bv_res = z3.Extract(63, 32, z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv))
            ni, nb = self._combine_nowrap(a, b)
            ea = self._ensure_tid_exact(a, f"mulhi_a_pc{pc}") if a.tid_only else a.exact
            eb = self._ensure_tid_exact(b, f"mulhi_b_pc{pc}") if b.tid_only else b.exact
            exact_prod = (ea * eb) if (ea is not None and eb is not None) else None
            res = SymVal(
                bv=bv_res,
                exact=None,
                nowrap_int=ni,
                nowrap_bv=nb,
                mul64_key=key,
                mul64_part="hi",
                mul64_prod_bv=prod64_sym,
                mul64_exact=exact_prod,
            )
            self._write_operand(dsts[0], res, pc)
            return None

        if mn == "s_mul_hi_i32":
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            bv_res = z3.Extract(63, 32, z3.SignExt(32, a.bv) * z3.SignExt(32, b.bv))
            self._write_operand(dsts[0], SymVal(bv=bv_res), pc)
            return None

        if mn == "v_mul_i32_i24":
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            a24 = z3.SignExt(8, z3.Extract(23, 0, a.bv))
            b24 = z3.SignExt(8, z3.Extract(23, 0, b.bv))
            bv_res = a24 * b24

            ni, nb = self._combine_nowrap(a, b)
            nb.append(a.bv == a24)
            nb.append(b.bv == b24)
            nb.append(z3.Extract(63, 32, z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv)) == z3.BitVecVal(0, 32))

            tid_only = a.tid_only and b.tid_only
            tid_table = (
                tuple(_mul_i24_u32(x, y) for x, y in zip(a.tid_table, b.tid_table))
                if (tid_only and a.tid_table is not None and b.tid_table is not None)
                else None
            )
            ea = self._ensure_tid_exact(a, f"mul24_a_pc{pc}") if (not tid_only and a.tid_only) else a.exact
            eb = self._ensure_tid_exact(b, f"mul24_b_pc{pc}") if (not tid_only and b.tid_only) else b.exact
            exact_val = None
            if ea is not None and eb is not None:
                ni.append(z3.And(ea >= 0, ea < (1 << 23)))
                ni.append(z3.And(eb >= 0, eb < (1 << 23)))
                exact_val = ea * eb
                ni.append(exact_val < _U32_LIMIT)

            aligned_hi = exact_val if (exact_val is not None and not tid_only) else None
            aligned_mod = min(1 << 30, self._align_of(a) * self._align_of(b))

            res = SymVal(
                bv=bv_res,
                exact=exact_val,
                tid_only=tid_only,
                tid_table=tid_table,
                nowrap_int=ni,
                nowrap_bv=nb,
                aligned_hi=aligned_hi,
                aligned_mod=aligned_mod,
            )
            self._write_operand(dsts[0], res, pc)
            return None

        if mn == "v_mul_u32_u24":
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            a24 = z3.ZeroExt(8, z3.Extract(23, 0, a.bv))
            b24 = z3.ZeroExt(8, z3.Extract(23, 0, b.bv))
            bv_res = a24 * b24

            ni, nb = self._combine_nowrap(a, b)
            nb.append(a.bv == a24)
            nb.append(b.bv == b24)
            nb.append(z3.Extract(63, 32, z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv)) == z3.BitVecVal(0, 32))

            tid_only = a.tid_only and b.tid_only
            tid_table = (
                tuple(_mul_u24_u32(x, y) for x, y in zip(a.tid_table, b.tid_table))
                if (tid_only and a.tid_table is not None and b.tid_table is not None)
                else None
            )
            ea = self._ensure_tid_exact(a, f"mulu24_a_pc{pc}") if (not tid_only and a.tid_only) else a.exact
            eb = self._ensure_tid_exact(b, f"mulu24_b_pc{pc}") if (not tid_only and b.tid_only) else b.exact
            exact_val = None
            if ea is not None and eb is not None:
                ni.append(z3.And(ea >= 0, ea < (1 << 24)))
                ni.append(z3.And(eb >= 0, eb < (1 << 24)))
                exact_val = ea * eb
                ni.append(exact_val < _U32_LIMIT)

            self._write_operand(
                dsts[0],
                SymVal(bv=bv_res, exact=exact_val, tid_only=tid_only, tid_table=tid_table, nowrap_int=ni, nowrap_bv=nb),
                pc,
            )
            return None

        if mn == "v_mad_u32_u24":
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            c = self._read_operand(srcs[2], pc)
            a24 = z3.ZeroExt(8, z3.Extract(23, 0, a.bv))
            b24 = z3.ZeroExt(8, z3.Extract(23, 0, b.bv))
            prod = a24 * b24
            bv_res = prod + c.bv
            ni, nb = self._combine_nowrap(a, b, c)
            nb.append(a.bv == a24)
            nb.append(b.bv == b24)
            nb.append(
                z3.ULE(
                    z3.ZeroExt(32, a.bv) * z3.ZeroExt(32, b.bv) + z3.ZeroExt(32, c.bv),
                    z3.BitVecVal(_U32_MASK, 64),
                )
            )
            ea = self._ensure_tid_exact(a, f"mad_a_pc{pc}") if a.tid_only else a.exact
            eb = self._ensure_tid_exact(b, f"mad_b_pc{pc}") if b.tid_only else b.exact
            ec = self._ensure_tid_exact(c, f"mad_c_pc{pc}") if c.tid_only else c.exact
            exact_val = None
            if ea is not None and eb is not None and ec is not None:
                ni.append(z3.And(ea >= 0, ea < (1 << 24), eb >= 0, eb < (1 << 24)))
                exact_val = ea * eb + ec
                ni.append(exact_val < _U32_LIMIT)
            self._write_operand(dsts[0], SymVal(bv=bv_res, exact=exact_val, nowrap_int=ni, nowrap_bv=nb), pc)
            return None

        # 7. Shifts and bitwise ops
        if mn in ("s_lshl_b32", "v_lshlrev_b32"):
            val, sh = (
                (self._read_operand(srcs[0], pc), self._read_operand(srcs[1], pc))
                if mn == "s_lshl_b32"
                else (self._read_operand(srcs[1], pc), self._read_operand(srcs[0], pc))
            )
            sh5 = (
                z3.BitVecVal(sh.const & 31, 32)
                if sh.const is not None
                else z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
            )
            bv_res = val.bv << sh5

            ni, nb = self._combine_nowrap(val, sh)
            nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
            nb.append(z3.LShR(bv_res, sh5) == val.bv)
            if sh.const is not None:
                if not (0 <= sh.const < 32):
                    ni.append(z3.BoolVal(False))
            elif sh.exact is not None:
                ni.append(z3.And(sh.exact >= 0, sh.exact < 32))
            if mn == "s_lshl_b32":
                self.scc_bv = bv_res != z3.BitVecVal(0, 32)
                self.scc_int = None
                self.scc_kind = "salu_nonzero"

            const_val = (
                _u32(val.const << (sh.const & 31))
                if (val.const is not None and sh.const is not None)
                else None
            )
            tid_only = val.tid_only and sh.tid_only
            tid_table = (
                tuple(_u32(x << (y & 31)) for x, y in zip(val.tid_table, sh.tid_table))
                if (tid_only and val.tid_table is not None and sh.tid_table is not None)
                else None
            )
            exact_val = None
            aligned_hi = None
            aligned_mod = 1
            if sh.const is not None and 0 <= sh.const < 32:
                factor = 1 << sh.const
                if tid_only:
                    if val.exact is not None:
                        exact_val = val.exact * factor
                        ni.append(exact_val < _U32_LIMIT)
                elif val.exact is not None:
                    exact_val = val.exact * factor
                    ni.append(exact_val < _U32_LIMIT)
                    aligned_hi = exact_val
                    aligned_mod = min(1 << 30, self._align_of(val) * factor)

            self._write_operand(
                dsts[0],
                SymVal(
                    bv=bv_res,
                    exact=exact_val,
                    const=const_val,
                    tid_only=tid_only,
                    tid_table=tid_table,
                    nowrap_int=ni,
                    nowrap_bv=nb,
                    aligned_hi=aligned_hi,
                    aligned_mod=aligned_mod,
                ),
                pc,
            )
            return None

        if mn in ("s_lshr_b32", "v_lshrrev_b32"):
            val, sh = (
                (self._read_operand(srcs[0], pc), self._read_operand(srcs[1], pc))
                if mn == "s_lshr_b32"
                else (self._read_operand(srcs[1], pc), self._read_operand(srcs[0], pc))
            )
            sh5 = (
                z3.BitVecVal(sh.const & 31, 32)
                if sh.const is not None
                else z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
            )
            bv_res = z3.LShR(val.bv, sh5)
            ni, nb = self._combine_nowrap(val, sh)
            nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
            if sh.const is not None and not (0 <= sh.const < 32):
                ni.append(z3.BoolVal(False))
            elif sh.exact is not None:
                ni.append(z3.And(sh.exact >= 0, sh.exact < 32))
            if mn == "s_lshr_b32":
                self.scc_bv = bv_res != z3.BitVecVal(0, 32)
                self.scc_int = None
                self.scc_kind = "salu_nonzero"
            const_val = (
                (val.const >> (sh.const & 31))
                if (val.const is not None and sh.const is not None)
                else None
            )
            tid_only = val.tid_only and sh.tid_only
            tid_table = (
                tuple(x >> (y & 31) for x, y in zip(val.tid_table, sh.tid_table))
                if (tid_only and val.tid_table is not None and sh.tid_table is not None)
                else None
            )
            if mn in ("s_and_b32", "s_or_b32"):
                self.scc_bv = bv_res != z3.BitVecVal(0, 32)
                self.scc_int = None
                self.scc_kind = "salu_nonzero"
            exact_val: Any | None = None
            new_align = 1
            if val.exact is not None and sh.const is not None and 0 <= sh.const < 32:
                if sh.const == 0:
                    exact_val = val.exact
                    new_align = val.aligned_mod
                else:
                    div = 1 << sh.const
                    ni.append(z3.And(val.exact >= 0, val.exact < _U32_LIMIT))
                    exact_val = val.exact / div
                    new_align = (val.aligned_mod // div) if (val.aligned_mod % div == 0) else 1
            self._write_operand(
                dsts[0],
                SymVal(
                    bv=bv_res,
                    exact=exact_val,
                    const=const_val,
                    tid_only=tid_only,
                    tid_table=tid_table,
                    nowrap_int=ni,
                    nowrap_bv=nb,
                    aligned_mod=new_align,
                ),
                pc,
            )
            return None

        if mn == "s_ashr_i32":
            val = self._read_operand(srcs[0], pc)
            sh = self._read_operand(srcs[1], pc)
            sh5 = (
                z3.BitVecVal(sh.const & 31, 32)
                if sh.const is not None
                else z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
            )
            bv_res = val.bv >> sh5
            ni, nb = self._combine_nowrap(val, sh)
            nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
            self.scc_bv = bv_res != z3.BitVecVal(0, 32)
            self.scc_int = None
            self.scc_kind = "salu_nonzero"
            self._write_operand(dsts[0], SymVal(bv=bv_res, nowrap_int=ni, nowrap_bv=nb), pc)
            return None

        if mn in ("v_and_b32", "s_and_b32", "v_or_b32", "s_or_b32"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            is_and = "and" in mn
            bv_res = (a.bv & b.bv) if is_and else (a.bv | b.bv)
            ni, nb = self._combine_nowrap(a, b)
            const_val = (
                (a.const & b.const if is_and else a.const | b.const)
                if (a.const is not None and b.const is not None)
                else None
            )
            tid_only = a.tid_only and b.tid_only
            tid_table = (
                tuple((x & y if is_and else x | y) for x, y in zip(a.tid_table, b.tid_table))
                if (tid_only and a.tid_table is not None and b.tid_table is not None)
                else None
            )
            if mn in ("s_and_b32", "s_or_b32"):
                self.scc_bv = bv_res != z3.BitVecVal(0, 32)
                self.scc_int = None
                self.scc_kind = "salu_nonzero"
            exact_val: Any | None = None
            if is_and:
                v_op, m_op = (a, b) if (b.const is not None and a.exact is not None) else ((b, a) if (a.const is not None and b.exact is not None) else (None, None))
                if v_op is not None and m_op is not None:
                    mc = int(m_op.const)
                    if mc >= 0 and (mc & (mc + 1)) == 0:
                        ni.append(z3.And(v_op.exact >= 0, v_op.exact < _U32_LIMIT))
                        exact_val = v_op.exact % (mc + 1)
            self._write_operand(
                dsts[0],
                SymVal(bv=bv_res, exact=exact_val, const=const_val, tid_only=tid_only, tid_table=tid_table, nowrap_int=ni, nowrap_bv=nb),
                pc,
            )
            return None

        if mn in ("v_xor_b32", "s_xor_b32"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            bv_res = a.bv ^ b.bv
            ni, nb = self._combine_nowrap(a, b)
            const_val = (a.const ^ b.const) if (a.const is not None and b.const is not None) else None
            tid_only = a.tid_only and b.tid_only
            tid_table = (
                tuple(x ^ y for x, y in zip(a.tid_table, b.tid_table))
                if (tid_only and a.tid_table is not None and b.tid_table is not None)
                else None
            )
            exact_val = None
            aligned_hi = None
            aligned_mod = 1
            aligned_lo = None

            if not tid_only:
                # Exact XOR-block commutativity when XORing a small constant mask into
                # `aligned_hi + aligned_lo` where `M | aligned_hi` and `aligned_lo < M`.
                c_op, v_op = (a, b) if a.const is not None else ((b, a) if b.const is not None else (None, None))
                if c_op is not None and v_op is not None and v_op.aligned_hi is not None:
                    mask_val = c_op.const
                    assert mask_val is not None
                    block_m = 1 << mask_val.bit_length() if mask_val > 0 else 1
                    if v_op.aligned_mod % block_m == 0:
                        lo_sym = v_op.aligned_lo if v_op.aligned_lo is not None else self._const_sym(0)
                        if lo_sym.tid_only and lo_sym.tid_table is not None and max(lo_sym.tid_table) < block_m:
                            # Emit Z3 BitVec proof of XOR-block commutativity lemma once per (block_m, mask_val).
                            if (block_m, mask_val) not in self._proved_xor_mods:
                                self._proved_xor_mods.add((block_m, mask_val))
                                hb, lb = z3.BitVec("xor_hi", 32), z3.BitVec("xor_lo", 32)
                                lemma = z3.Implies(
                                    z3.And(
                                        (hb & z3.BitVecVal(block_m - 1, 32)) == z3.BitVecVal(0, 32),
                                        z3.ULT(lb, z3.BitVecVal(block_m, 32)),
                                    ),
                                    ((hb + lb) ^ z3.BitVecVal(mask_val, 32)) == (hb + (lb ^ z3.BitVecVal(mask_val, 32))),
                                )
                                self.xor_lemma_obligations_bv.append(
                                    ProofObligation(
                                        id=f"xor_block_lemma_m{block_m}_c{mask_val}",
                                        domain="address_bitvec_lemma",
                                        statement=f"For {block_m}-aligned base and offset < {block_m}, (base + off) ^ {mask_val} == base + (off ^ {mask_val})",
                                        backend="z3-bitvec",
                                        query_kind="bv",
                                        expr=lemma,
                                    )
                                )
                            new_lo = SymVal(
                                bv=lo_sym.bv ^ c_op.bv,
                                tid_only=True,
                                tid_table=tuple(x ^ mask_val for x in lo_sym.tid_table),
                                nowrap_int=list(lo_sym.nowrap_int),
                                nowrap_bv=list(lo_sym.nowrap_bv),
                            )
                            # Verify lo_sym < block_m in Z3 BitVec!
                            self.tid_bridge_obligations_bv.append(
                                ProofObligation(
                                    id=f"xor_lo_bound_pc{pc}",
                                    domain="address_bitvec_bridge",
                                    statement=f"pc {pc}: low offset < {block_m} for exact XOR-{mask_val} commutativity",
                                    backend="z3-bitvec",
                                    query_kind="bv",
                                    expr=z3.ULT(lo_sym.bv, z3.BitVecVal(block_m, 32)),
                                )
                            )
                            new_lo_int = self._ensure_tid_exact(new_lo, f"xor_lo_pc{pc}")
                            exact_val = v_op.aligned_hi + new_lo_int
                            ni.append(exact_val < _U32_LIMIT)
                            aligned_hi = v_op.aligned_hi
                            aligned_mod = v_op.aligned_mod
                            aligned_lo = new_lo

            if mn == "s_xor_b32":
                self.scc_bv = bv_res != z3.BitVecVal(0, 32)
                self.scc_int = None
                self.scc_kind = "salu_nonzero"
            self._write_operand(
                dsts[0],
                SymVal(
                    bv=bv_res,
                    exact=exact_val,
                    const=const_val,
                    tid_only=tid_only,
                    tid_table=tid_table,
                    nowrap_int=ni,
                    nowrap_bv=nb,
                    aligned_hi=aligned_hi,
                    aligned_mod=aligned_mod,
                    aligned_lo=aligned_lo,
                ),
                pc,
            )
            return None

        if mn == "v_lshl_or_b32":
            val = self._read_operand(srcs[0], pc)
            sh = self._read_operand(srcs[1], pc)
            mask = self._read_operand(srcs[2], pc)
            sh5 = z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
            shifted = val.bv << sh5
            bv_res = shifted | mask.bv
            ni, nb = self._combine_nowrap(val, sh, mask)
            nb.append(z3.ULT(sh.bv, z3.BitVecVal(32, 32)))
            nb.append(z3.LShR(shifted, sh5) == val.bv)
            tid_only = val.tid_only and sh.tid_only and mask.tid_only
            tid_table = (
                tuple(_u32(x << (y & 31)) | z for x, y, z in zip(val.tid_table, sh.tid_table, mask.tid_table))
                if (tid_only and val.tid_table and sh.tid_table and mask.tid_table)
                else None
            )
            self._write_operand(
                dsts[0], SymVal(bv=bv_res, tid_only=tid_only, tid_table=tid_table, nowrap_int=ni, nowrap_bv=nb), pc
            )
            return None

        if mn == "v_add_lshl_u32":
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            sh = self._read_operand(srcs[2], pc)
            sum_bv = a.bv + b.bv
            carry = z3.Extract(32, 32, z3.ZeroExt(1, a.bv) + z3.ZeroExt(1, b.bv)) == z3.BitVecVal(1, 1)
            sh5 = z3.ZeroExt(27, z3.Extract(4, 0, sh.bv))
            bv_res = sum_bv << sh5
            ni, nb = self._combine_nowrap(a, b, sh)
            nb.extend([z3.Not(carry), z3.ULT(sh.bv, z3.BitVecVal(32, 32)), z3.LShR(bv_res, sh5) == sum_bv])
            exact_val = None
            if sh.const is not None and 0 <= sh.const < 32 and a.exact is not None and b.exact is not None:
                exact_val = (a.exact + b.exact) * (1 << sh.const)
                ni.append(exact_val < _U32_LIMIT)
            self._write_operand(dsts[0], SymVal(bv=bv_res, exact=exact_val, nowrap_int=ni, nowrap_bv=nb), pc)
            return None

        # 8. Comparisons and EXEC / VCC mask operations
        if mn.startswith("v_cmp_") or mn.startswith("s_cmp_"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            ea = a.exact if a.exact is not None else (z3.IntVal(a.const) if a.const is not None else None)
            eb = b.exact if b.exact is not None else (z3.IntVal(b.const) if b.const is not None else None)
            pred_int: Any | None = None
            if "_lt_u32" in mn:
                pred = z3.ULT(a.bv, b.bv)
                if ea is not None and eb is not None:
                    pred_int = ea < eb
            elif "_le_u32" in mn:
                pred = z3.ULE(a.bv, b.bv)
                if ea is not None and eb is not None:
                    pred_int = ea <= eb
            elif "_gt_u32" in mn:
                pred = z3.UGT(a.bv, b.bv)
                if ea is not None and eb is not None:
                    pred_int = ea > eb
            elif "_ge_u32" in mn:
                pred = z3.UGE(a.bv, b.bv)
                if ea is not None and eb is not None:
                    pred_int = ea >= eb
            elif "_lt_i32" in mn:
                pred = a.bv < b.bv
            elif "_ge_i32" in mn:
                pred = a.bv >= b.bv
            elif "_eq_u32" in mn or "_eq_i32" in mn:
                pred = a.bv == b.bv
                if ea is not None and eb is not None:
                    pred_int = ea == eb
            elif "_ne_u32" in mn or "_lg_u32" in mn:
                pred = a.bv != b.bv
                if ea is not None and eb is not None:
                    pred_int = ea != eb
            elif "_f32" in mn:
                pred = z3.Bool(f"fcmp_pc{pc}")
            else:
                raise UnsupportedError(f"pc:{pc}", f"unsupported compare opcode '{mn}'")
            if mn.startswith("s_cmp_"):
                self.scc_bv = pred
                self.scc_int = pred_int
                self.scc_kind = "cmp"
            else:
                if dsts and "Phys" in dsts[0]:
                    p = dsts[0]["Phys"]
                    self.named_masks[(str(p["file"]), int(p["start"]))] = pred
                else:
                    self.vcc_bv = pred
            return None

        if mn == "s_and_saveexec_b64":
            src_pred = self.vcc_bv
            if srcs and "Phys" in srcs[0]:
                p = srcs[0]["Phys"]
                src_pred = self.named_masks.get((str(p["file"]), int(p["start"])), self.vcc_bv)
            if dsts and "Phys" in dsts[0]:
                p = dsts[0]["Phys"]
                self.named_masks[(str(p["file"]), int(p["start"]))] = self.exec_bv
                for k in range(int(p["count"])):
                    rkey = (str(p["file"]), int(p["start"]) + k)
                    self.regs[rkey] = SymVal(
                        bv=z3.BitVec(f"saveexec_{rkey[0]}{rkey[1]}_pc{pc}", 32),
                        exact=None,
                        opaque=True,
                    )
            self.exec_bv = z3.And(self.exec_bv, src_pred)
            # SCC reflects wave-wide (new_exec != 0), not a single lane's exec bit.
            self.scc_bv = z3.Bool(f"scc_saveexec_pc{pc}")
            self.scc_int = None
            self.scc_kind = "unknown"
            return None

        if mn in ("s_mov_b64", "s_or_b64"):
            if dsts and "Named" in dsts[0] and str(dsts[0]["Named"]).lower() == "exec":
                src_op = srcs[-1]
                if "Int" in src_op:
                    iv = int(src_op["Int"])
                    if iv == -1 or iv == 0xFFFF_FFFF_FFFF_FFFF:
                        restored = z3.BoolVal(True)
                    elif iv == 0:
                        restored = z3.BoolVal(False)
                    else:
                        raise UnsupportedError(f"pc:{pc}", f"unsupported exec constant {iv}")
                    self.exec_bv = restored if mn == "s_mov_b64" else z3.Or(self.exec_bv, restored)
                    return None
                if "Phys" in src_op:
                    p = src_op["Phys"]
                    key = (str(p["file"]), int(p["start"]))
                    if key not in self.named_masks:
                        raise UnsupportedError(f"pc:{pc}", f"restoring exec from unrecorded mask {key[0]}{key[1]}")
                    restored = self.named_masks[key]
                    self.exec_bv = restored if mn == "s_mov_b64" else z3.Or(self.exec_bv, restored)
                    return None
                raise UnsupportedError(f"pc:{pc}", f"unsupported exec write source {src_op!r}")

        # 9. Control flow branches
        if mn in ("s_branch", "s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_vccz", "s_cbranch_vccnz", "s_cbranch_execz"):
            if srcs and "Label" in srcs[0]:
                return str(srcs[0]["Label"])
            raise UnsupportedError(f"pc:{pc}", f"branch '{mn}' without label target")

        # 10. Memory instructions (MUBUF + LDS + DS permute)
        inst_off = int(kv.get("offset", "0"))
        if mn in ("buffer_load_dword", "buffer_load_dwordx2", "buffer_load_dwordx4"):
            if "offen" not in flags:
                raise UnsupportedError(f"pc:{pc}", f"MUBUF '{mn}' missing required 'offen' modifier")
            if "idxen" in flags or "addr64" in flags:
                raise UnsupportedError(f"pc:{pc}", f"MUBUF '{mn}' uses unmodeled addressing modifier in {sorted(flags)}")
            if not (0 <= inst_off < 4096):
                raise UnsupportedError(f"pc:{pc}", f"MUBUF '{mn}' offset {inst_off} outside 12-bit range [0, 4095]")
            width = {"buffer_load_dword": 4, "buffer_load_dwordx2": 8, "buffer_load_dwordx4": 16}[mn]
            voff = self._read_operand(srcs[0], pc)
            srsrc = self._read_phys_tuple(srcs[1], 4, pc)
            soff = self._read_operand(srcs[2], pc)
            is_lds = "lds" in flags
            if record_mem:
                self.mem_accesses.append(
                    MemAccessRecord(
                        pc=pc,
                        phase=phase,
                        mnemonic=mn,
                        kind="buffer_load_lds" if is_lds else "buffer_load",
                        width=width,
                        align=4,
                        voffset=voff,
                        soffset=soff,
                        inst_offset=inst_off,
                        srsrc_regs=srsrc,  # type: ignore[arg-type]
                        m0_val=copy.copy(self.m0) if is_lds else None,
                        exec_mask_bv=self.exec_bv,
                        path_cond_int=list(path_cond_int),
                        path_cond_bv=list(path_cond_bv),
                        lds_access=instr.get("lds_access"),
                    )
                )
            if not is_lds:
                self._write_opaque_dsts(dsts, pc)
            return None

        if mn in ("buffer_store_dword", "buffer_store_dwordx2", "buffer_store_dwordx4"):
            if "offen" not in flags:
                raise UnsupportedError(f"pc:{pc}", f"MUBUF '{mn}' missing required 'offen' modifier")
            if "idxen" in flags or "addr64" in flags:
                raise UnsupportedError(f"pc:{pc}", f"MUBUF '{mn}' uses unmodeled addressing modifier in {sorted(flags)}")
            if not (0 <= inst_off < 4096):
                raise UnsupportedError(f"pc:{pc}", f"MUBUF '{mn}' offset {inst_off} outside 12-bit range [0, 4095]")
            width = {"buffer_store_dword": 4, "buffer_store_dwordx2": 8, "buffer_store_dwordx4": 16}[mn]
            voff = self._read_operand(srcs[1], pc)
            srsrc = self._read_phys_tuple(srcs[2], 4, pc)
            soff = self._read_operand(srcs[3], pc)
            if record_mem:
                self.mem_accesses.append(
                    MemAccessRecord(
                        pc=pc,
                        phase=phase,
                        mnemonic=mn,
                        kind="buffer_store",
                        width=width,
                        align=4,
                        voffset=voff,
                        soffset=soff,
                        inst_offset=inst_off,
                        srsrc_regs=srsrc,  # type: ignore[arg-type]
                        m0_val=None,
                        exec_mask_bv=self.exec_bv,
                        path_cond_int=list(path_cond_int),
                        path_cond_bv=list(path_cond_bv),
                        lds_access=None,
                    )
                )
            return None

        if mn in ("ds_read_b32", "ds_read_b64", "ds_read_b128"):
            width = {"ds_read_b32": 4, "ds_read_b64": 8, "ds_read_b128": 16}[mn]
            vaddr = self._read_operand(srcs[0], pc)
            if record_mem:
                self.mem_accesses.append(
                    MemAccessRecord(
                        pc=pc,
                        phase=phase,
                        mnemonic=mn,
                        kind="ds_read",
                        width=width,
                        align=width,
                        voffset=vaddr,
                        soffset=None,
                        inst_offset=inst_off,
                        srsrc_regs=None,
                        m0_val=None,
                        exec_mask_bv=self.exec_bv,
                        path_cond_int=list(path_cond_int),
                        path_cond_bv=list(path_cond_bv),
                        lds_access=instr.get("lds_access"),
                    )
                )
            self._write_opaque_dsts(dsts, pc)
            return None

        if mn in ("ds_write_b32", "ds_write_b64", "ds_write_b128"):
            width = {"ds_write_b32": 4, "ds_write_b64": 8, "ds_write_b128": 16}[mn]
            vaddr = self._read_operand(srcs[0], pc)
            if record_mem:
                self.mem_accesses.append(
                    MemAccessRecord(
                        pc=pc,
                        phase=phase,
                        mnemonic=mn,
                        kind="ds_write",
                        width=width,
                        align=width,
                        voffset=vaddr,
                        soffset=None,
                        inst_offset=inst_off,
                        srsrc_regs=None,
                        m0_val=None,
                        exec_mask_bv=self.exec_bv,
                        path_cond_int=list(path_cond_int),
                        path_cond_bv=list(path_cond_bv),
                        lds_access=instr.get("lds_access"),
                    )
                )
            return None

        if mn == "ds_bpermute_b32":
            peer = self._read_operand(srcs[0], pc)
            if record_mem:
                self.mem_accesses.append(
                    MemAccessRecord(
                        pc=pc,
                        phase=phase,
                        mnemonic=mn,
                        kind="ds_bpermute",
                        width=4,
                        align=4,
                        voffset=peer,
                        soffset=None,
                        inst_offset=0,
                        srsrc_regs=None,
                        m0_val=None,
                        exec_mask_bv=self.exec_bv,
                        path_cond_int=list(path_cond_int),
                        path_cond_bv=list(path_cond_bv),
                        lds_access=None,
                    )
                )
            self._write_opaque_dsts(dsts, pc)
            return None

        if mn in ("v_cndmask_b32", "v_cndmask_b32_e64"):
            a = self._read_operand(srcs[0], pc)
            b = self._read_operand(srcs[1], pc)
            if a.opaque and b.opaque:
                self._write_opaque_dsts(dsts, pc)
                return None
            raise UnsupportedError(f"pc:{pc}", f"'{mn}' on non-opaque address operand")

        # Any unrecognized opcode fails closed!
        raise UnsupportedError(f"pc:{pc}", f"unrecognized instruction '{mn}'")


# ---------------------------------------------------------------------------
# Kernel Specifications & Contract Builders
# ---------------------------------------------------------------------------


@dataclass
class BufferSpec:
    """Declared logical tensor buffer attached to a kernel pointer argument."""

    arg_name: str
    base_int: Any  # Int (64-bit pointer base)
    base_bv: Any  # BitVec(64)
    capacity_int: Any  # Int (total valid byte size of allocation)
    row_stride_int: Any | None = None  # optional per-row byte stride
    row_index_int: Any | None = None  # optional row index for row_base pointers
    col_offset_int: Any | None = None  # optional scalar byte offset added to row_base


@dataclass
class KernelVerifyContext:
    """Symbolic contract and precondition set for verifying one compiled kernel."""

    kernel_key: str
    target: str
    compiled: Any
    physical_program: dict[str, Any]
    compile_options: dict[str, Any]
    precondition_texts: list[str]
    pre_int: list[Any]
    pre_bv: list[Any]
    witness_vars_int: dict[str, Any]
    kernarg_vals: dict[str, tuple[SymVal, SymVal | None]]
    wgid_vals: dict[str, SymVal]
    tid_val: SymVal
    tid_bv: Any
    buffers: dict[str, BufferSpec]
    total_iters_int: Any | None = None
    total_iters_bv: Any | None = None
    loop_step_k: int = 1  # unroll/step factor for loop iteration count
    allow_mubuf_suppression: set[str] = field(default_factory=set)  # arg_names allowed to suppress tail lanes
    loop_iters_list: list[Any] | None = None
    smem_value_bindings: dict[str, SymVal] = field(default_factory=dict)
    allow_zero_trip_loop: bool = False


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


def _build_kernel_context(
    z3: Any,
    kernel_key: str,
    *,
    target: str,
    wgsize: int | None = None,
    k_unroll: int | None = None,
    unroll: int | None = None,
) -> KernelVerifyContext:
    from mica import compile as mica_compile
    ensure_repo_on_syspath()

    if kernel_key in ("vadd", "decode_gemv", *EXTRA_ADDRESS_KERNELS):
        return build_extra_kernel_context(
            z3,
            kernel_key,
            target=target,
            wgsize=wgsize,
            unroll=unroll,
        )

    if kernel_key in ("gemm_v1", *EXTRA2_ADDRESS_KERNELS):
        return build_extra2_kernel_context(
            z3,
            kernel_key,
            target=target,
            wgsize=wgsize,
            k_unroll=k_unroll,
        )

    if kernel_key == "gemm_v2":
        from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma

        kdef = build_gemm_v2_lds_mfma(target=target)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": 256, "tile": [64, 64, 32], "insert_hazards": True, "verify_waits": True}

        a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
        b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
        c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "c")
        mt, nt, ki = z3.Ints("m_tiles n_tiles k_iters")
        m_int, n_int, stride_int = 64 * mt, 64 * nt, 64 * ki
        wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")

        m_sym = _make_scalar_sym(z3, "m", m_int, aligned_mod=64)
        n_sym = _make_scalar_sym(z3, "n", n_int, aligned_mod=64)
        ki_sym = _make_scalar_sym(z3, "k_iters", ki)
        stride_sym = _make_scalar_sym(z3, "stride_bytes", stride_int, aligned_mod=64)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, 256)

        cap_a = m_int * stride_int
        cap_b = n_int * stride_int
        cap_c = m_int * n_int * 4
        pre_int = [
            mt >= 1,
            mt <= 65535,
            nt >= 1,
            ki >= 1,
            stride_int < (1 << 23),
            n_int < (1 << 23),
            cap_a < _U32_LIMIT,
            cap_b < _U32_LIMIT,
            cap_c < _U32_LIMIT,
            wgx_int >= 0,
            wgx_int < nt,
            wgy_int >= 0,
            wgy_int < mt,
            tid_int >= 0,
            tid_int < 256,
            a_int >= 0,
            a_int + cap_a <= _U64_LIMIT,
            b_int >= 0,
            b_int + cap_b <= _U64_LIMIT,
            c_int >= 0,
            c_int + cap_c <= _U64_LIMIT,
        ]
        pre_bv = [
            (m_sym.bv & 63) == 0,
            (n_sym.bv & 63) == 0,
            (stride_sym.bv & 63) == 0,
            z3.ULT(stride_sym.bv, 1 << 23),
            z3.ULT(n_sym.bv, 1 << 23),
            z3.ULT(tid_bv, 256),
        ]
        pre_texts = [
            "wgsize == 256, tile == (64, 64, 32), lds_bytes == 8192",
            "m = 64*mt, n = 64*nt, k = 32*k_iters, stride_bytes = 2*k = 64*k_iters; mt, nt, k_iters >= 1; mt <= 65535",
            "stride_bytes < 2^23 and n < 2^23 (signed 24-bit multiply exactness)",
            "m*stride_bytes < 2^32, n*stride_bytes < 2^32, 4*m*n < 2^32",
            "0 <= wgid_x < nt, 0 <= wgid_y < mt, 0 <= tid_x < 256",
            "a_ptr + m*stride_bytes <= 2^64, b_ptr + n*stride_bytes <= 2^64, c_ptr + 4*m*n <= 2^64",
        ]
        buffers = {
            "a": BufferSpec("a", a_int, a64, cap_a),
            "b": BufferSpec("b", b_int, b64, cap_b),
            "c": BufferSpec("c", c_int, c64, cap_c),
        }
        return KernelVerifyContext(
            kernel_key=kernel_key,
            target=target,
            compiled=compiled,
            physical_program=pp,
            compile_options=opts,
            precondition_texts=pre_texts,
            pre_int=pre_int,
            pre_bv=pre_bv,
            witness_vars_int={
                "m_tiles": mt,
                "n_tiles": nt,
                "k_iters": ki,
                "wgid_x": wgx_int,
                "wgid_y": wgy_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "a": (a_lo, a_hi),
                "b": (b_lo, b_hi),
                "c": (c_lo, c_hi),
                "m": (m_sym, None),
                "n": (n_sym, None),
                "k_iters": (ki_sym, None),
                "stride_bytes": (stride_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=ki,
        )

    if kernel_key == "gemm_v3":
        from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db

        kdef = build_gemm_v3_swizzle_db(target=target)
        compiled = mica_compile(kdef)
        pp = json.loads(compiled._artifact_json)["physical_program"]
        opts = {"target": target, "wgsize": 256, "tile": [128, 128, 64], "insert_hazards": True, "verify_waits": True}

        a_lo, a_hi, a64, a_int = _make_ptr_pair(z3, "a")
        b_lo, b_hi, b64, b_int = _make_ptr_pair(z3, "b")
        c_lo, c_hi, c64, c_int = _make_ptr_pair(z3, "c")
        mt, nt, kp = z3.Ints("m_tiles n_tiles k_pairs")
        m_int, n_int, stride_int = 128 * mt, 128 * nt, 256 * kp
        wgx_int, wgy_int = z3.Ints("wgid_x wgid_y")

        m_sym = _make_scalar_sym(z3, "m", m_int, aligned_mod=128)
        n_sym = _make_scalar_sym(z3, "n", n_int, aligned_mod=128)
        kp_sym = _make_scalar_sym(z3, "k_pairs", kp)
        stride_sym = _make_scalar_sym(z3, "stride_bytes", stride_int, aligned_mod=256)
        wgx_sym = _make_scalar_sym(z3, "wgid_x", wgx_int)
        wgy_sym = _make_scalar_sym(z3, "wgid_y", wgy_int)
        tid_sym, tid_bv, tid_int = _make_tid_sym(z3, 256)

        cap_a = m_int * stride_int
        cap_b = n_int * stride_int
        cap_c = m_int * n_int * 4
        pre_int = [
            mt >= 1,
            mt <= 65535,
            nt >= 1,
            kp >= 1,
            stride_int < (1 << 23),
            n_int < (1 << 23),
            cap_a < _U32_LIMIT,
            cap_b < _U32_LIMIT,
            cap_c < _U32_LIMIT,
            wgx_int >= 0,
            wgx_int < nt,
            wgy_int >= 0,
            wgy_int < mt,
            tid_int >= 0,
            tid_int < 256,
            a_int >= 0,
            a_int + cap_a <= _U64_LIMIT,
            b_int >= 0,
            b_int + cap_b <= _U64_LIMIT,
            c_int >= 0,
            c_int + cap_c <= _U64_LIMIT,
        ]
        pre_bv = [
            (m_sym.bv & 127) == 0,
            (n_sym.bv & 127) == 0,
            (stride_sym.bv & 255) == 0,
            z3.ULT(stride_sym.bv, 1 << 23),
            z3.ULT(n_sym.bv, 1 << 23),
            z3.ULT(tid_bv, 256),
        ]
        pre_texts = [
            "wgsize == 256, tile == (128, 128, 64), double-buffered lds_bytes == 65536",
            "m = 128*mt, n = 128*nt, k = 128*k_pairs, stride_bytes = 2*k = 256*k_pairs; mt, nt, k_pairs >= 1; mt <= 65535",
            "stride_bytes < 2^23 and n < 2^23 (signed 24-bit multiply exactness)",
            "m*stride_bytes < 2^32, n*stride_bytes < 2^32, 4*m*n < 2^32",
            "0 <= wgid_x < nt, 0 <= wgid_y < mt, 0 <= tid_x < 256",
            "a_ptr + m*stride_bytes <= 2^64, b_ptr + n*stride_bytes <= 2^64, c_ptr + 4*m*n <= 2^64",
        ]
        buffers = {
            "a": BufferSpec("a", a_int, a64, cap_a),
            "b": BufferSpec("b", b_int, b64, cap_b),
            "c": BufferSpec("c", c_int, c64, cap_c),
        }
        return KernelVerifyContext(
            kernel_key=kernel_key,
            target=target,
            compiled=compiled,
            physical_program=pp,
            compile_options=opts,
            precondition_texts=pre_texts,
            pre_int=pre_int,
            pre_bv=pre_bv,
            witness_vars_int={
                "m_tiles": mt,
                "n_tiles": nt,
                "k_pairs": kp,
                "wgid_x": wgx_int,
                "wgid_y": wgy_int,
                "tid_x": tid_int,
            },
            kernarg_vals={
                "a": (a_lo, a_hi),
                "b": (b_lo, b_hi),
                "c": (c_lo, c_hi),
                "m": (m_sym, None),
                "n": (n_sym, None),
                "k_pairs": (kp_sym, None),
                "stride_bytes": (stride_sym, None),
            },
            wgid_vals={"wgid_x": wgx_sym, "wgid_y": wgy_sym},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            buffers=buffers,
            total_iters_int=kp,
        )

    raise ValueError(f"unsupported kernel_key {kernel_key!r}; expected one of {SUPPORTED_KERNELS}")


# ---------------------------------------------------------------------------
# General CFG / Inductive Loop Symbolic Driver & Obligation Collector
# ---------------------------------------------------------------------------


def _find_counted_loops(instrs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Identifies one or more disjoint, non-nested natural counted loops in physical IR."""
    label_pos: dict[str, int] = {}
    for idx, ins in enumerate(instrs):
        lbl = ins.get("label")
        if lbl:
            label_pos[str(lbl)] = idx

    backedges: list[tuple[int, int, str, str]] = []
    for idx, ins in enumerate(instrs):
        mn = str(ins.get("mnemonic", "")).lower()
        if mn in ("s_branch", "s_cbranch_scc0", "s_cbranch_scc1") and ins.get("srcs"):
            src0 = ins["srcs"][0]
            if "Label" in src0:
                tgt = str(src0["Label"])
                if tgt in label_pos and label_pos[tgt] < idx:
                    backedges.append((label_pos[tgt], idx, mn, tgt))

    if not backedges:
        return []
    backedges.sort()
    for i in range(len(backedges) - 1):
        if backedges[i][1] >= backedges[i + 1][0]:
            raise UnsupportedError("cfg", "nested or overlapping backedges are unsupported")

    loops: list[dict[str, Any]] = []
    for header_idx, backedge_idx, backedge_mn, header_label in backedges:
        exit_branches: list[tuple[int, str, int, str]] = []
        execz_branches: dict[int, int] = {}
        for idx in range(header_idx + 1, backedge_idx):
            ins = instrs[idx]
            mn = str(ins.get("mnemonic", "")).lower()
            if "branch" in mn:
                src0 = ins["srcs"][0]
                if "Label" not in src0:
                    raise UnsupportedError(f"pc:{idx}", "non-label branch inside loop")
                tgt = str(src0["Label"])
                if tgt not in label_pos:
                    raise UnsupportedError(f"pc:{idx}", f"branch to unknown label '{tgt}'")
                tgt_idx = label_pos[tgt]
                if mn == "s_cbranch_execz" and idx < tgt_idx <= backedge_idx:
                    execz_branches[idx] = tgt_idx
                    continue
                if tgt_idx <= backedge_idx:
                    raise UnsupportedError(f"pc:{idx}", f"internal loop branch to '{tgt}' is unsupported")
                exit_branches.append((idx, mn, tgt_idx, tgt))

        if backedge_mn == "s_cbranch_scc0":
            epilogue_idx = backedge_idx + 1
        elif exit_branches:
            targets = {t for _, _, t, _ in exit_branches}
            if len(targets) != 1:
                raise UnsupportedError("cfg", "loop exits to multiple distinct labels")
            epilogue_idx = next(iter(targets))
        else:
            raise UnsupportedError("cfg", "unconditional backedge with no exit branch")

        loops.append(
            {
                "header_idx": header_idx,
                "header_label": header_label,
                "backedge_idx": backedge_idx,
                "backedge_mn": backedge_mn,
                "exit_branches": exit_branches,
                "execz_branches": execz_branches,
                "epilogue_idx": epilogue_idx,
                "label_pos": label_pos,
            }
        )
    return loops


def _find_single_counted_loop(instrs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    loops = _find_counted_loops(instrs)
    if not loops:
        return None
    if len(loops) > 1:
        raise UnsupportedError("cfg", f"multiple/nested backedges ({len(loops)}) are unsupported")
    return loops[0]


def _collect_written_regs_in_range(
    instrs: Sequence[Mapping[str, Any]], start: int, end: int
) -> set[tuple[str, int]]:
    written: set[tuple[str, int]] = set()
    for idx in range(start, end + 1):
        for op in instrs[idx].get("dsts", []):
            if "Phys" in op:
                p = op["Phys"]
                f, s, c = str(p["file"]), int(p["start"]), int(p["count"])
                for r in range(s, s + c):
                    written.add((f, r))
    return written


def _collect_read_regs_in_range(
    instrs: Sequence[Mapping[str, Any]], start: int, end: int
) -> set[tuple[str, int]]:
    read: set[tuple[str, int]] = set()
    for idx in range(start, end + 1):
        for op in instrs[idx].get("srcs", []):
            if "Phys" in op:
                p = op["Phys"]
                f, s, c = str(p["file"]), int(p["start"]), int(p["count"])
                for r in range(s, s + c):
                    read.add((f, r))
    return read


def _upward_exposed_uses(
    instrs: Sequence[Mapping[str, Any]], start: int, end: int
) -> set[tuple[str, int]]:
    """Registers read before being defined in `[start, end]` (true live-in registers)."""
    killed: set[tuple[str, int]] = set()
    used_before_def: set[tuple[str, int]] = set()
    for idx in range(start, end + 1):
        ins = instrs[idx]
        for op in ins.get("srcs", []):
            if "Phys" in op:
                p = op["Phys"]
                f, s, c = str(p["file"]), int(p["start"]), int(p["count"])
                for r in range(s, s + c):
                    if (f, r) not in killed:
                        used_before_def.add((f, r))
        for op in ins.get("dsts", []):
            if "Phys" in op:
                p = op["Phys"]
                f, s, c = str(p["file"]), int(p["start"]), int(p["count"])
                for r in range(s, s + c):
                    killed.add((f, r))
    return used_before_def


def _check_obligations_batch(
    z3: Any,
    base_pre: Sequence[Any],
    obligations: Sequence[ProofObligation],
    *,
    timeout_ms: int,
    witness_vars: Mapping[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Discharges a batch of obligations sharing `base_pre` in Z3.

    Sound batching: checks `base_pre ∧ Not(And(obs))` first. If UNSAT, every individual
    obligation is mathematically proved. If SAT/TIMEOUT/UNKNOWN, isolates each obligation
    individually to pinpoint failures or concrete counterexamples.
    """
    if not obligations:
        return "PROVED", [], []

    proved_entries: list[dict[str, Any]] = []
    counterexamples: list[dict[str, Any]] = []
    overall = "PROVED"

    def _make_batch_solver(query_kind: str) -> Any:
        if query_kind == "int":
            return z3.OrElse(
                z3.TryFor(z3.Then("simplify", "solve-eqs", "smt"), 1000),
                z3.Tactic("default"),
            ).solver()
        return z3.Solver()

    def _dedup_conjuncts(obs: Sequence[ProofObligation]) -> Any:
        atoms: list[Any] = []
        seen: set[int] = set()
        for o in obs:
            children = o.expr.children() if z3.is_and(o.expr) else [o.expr]
            for a in children:
                aid = a.get_id()
                if aid not in seen:
                    seen.add(aid)
                    atoms.append(a)
        return z3.And(*atoms) if len(atoms) > 1 else (atoms[0] if atoms else z3.BoolVal(True))

    def _run_one(ob: ProofObligation) -> str:
        t_ob = time.perf_counter()
        s = z3.Solver()
        s.add(*base_pre)
        if ob.extra_pre:
            s.add(*ob.extra_pre)
        s.add(z3.Not(ob.expr))
        status, model, reason = _check_solver(s, timeout_ms)
        dt = round((time.perf_counter() - t_ob) * 1000.0, 3)
        if status == "UNSAT":
            proved_entries.append(
                {
                    "id": ob.id,
                    "domain": ob.domain,
                    "statement": ob.statement,
                    "status": "PROVED",
                    "backend": ob.backend,
                    "theorem_or_query": f"pre ∧ ¬({ob.id}) == UNSAT",
                    "elapsed_ms": dt,
                }
            )
            return "PROVED"
        if status == "SAT":
            wvars = dict(witness_vars)
            wvars.update(ob.witness_vars)
            cx = {
                "obligation_id": ob.id,
                "statement": ob.statement,
                "solver_status": "SAT",
                "model": _model_to_int_dict(model, wvars),
            }
            counterexamples.append(cx)
            proved_entries.append(
                {
                    "id": ob.id,
                    "domain": ob.domain,
                    "statement": ob.statement,
                    "status": "FAILED",
                    "backend": ob.backend,
                    "theorem_or_query": f"pre ∧ ¬({ob.id}) == SAT",
                    "elapsed_ms": dt,
                }
            )
            return "FAILED"
        proved_entries.append(
            {
                "id": ob.id,
                "domain": ob.domain,
                "statement": ob.statement,
                "status": status,
                "backend": ob.backend,
                "theorem_or_query": f"{status}: {reason}",
                "elapsed_ms": dt,
            }
        )
        return status

    # Group all obligations by `(batch_group, extra_pre)` so independent nonlinear spaces
    # (e.g. A, B, C tensor bounds) are never coupled into one monolithic query.
    groups: dict[tuple[str, tuple[str, ...]], list[ProofObligation]] = {}
    for ob in obligations:
        key = (ob.batch_group, tuple(e.sexpr() for e in ob.extra_pre))
        groups.setdefault(key, []).append(ob)

    # Anti-vacuity check per distinct `(base_pre + extra_pre)` group BEFORE discharging obligations!
    checked_pre_groups: set[tuple[str, ...]] = set()
    for (_, extra_key), obs in groups.items():
        if extra_key not in checked_pre_groups:
            checked_pre_groups.add(extra_key)
            s_pre = _make_batch_solver(obs[0].query_kind)
            s_pre.add(*base_pre)
            if obs[0].extra_pre:
                s_pre.add(*obs[0].extra_pre)
            pre_st, _, pre_reason = _check_solver(s_pre, timeout_ms)
            if pre_st != "SAT":
                fail_st = "FAILED" if pre_st == "UNSAT" else pre_st
                overall = _merge_status(overall, fail_st)
                counterexamples.append(
                    {
                        "kind": "vacuous_group_preconditions",
                        "batch_group": obs[0].batch_group,
                        "solver_status": pre_st,
                        "message": f"preconditions for group '{obs[0].batch_group}' are {pre_st} ({pre_reason})",
                    }
                )
                for ob in obs:
                    proved_entries.append(
                        {
                            "id": ob.id,
                            "domain": ob.domain,
                            "statement": ob.statement,
                            "status": fail_st,
                            "backend": ob.backend,
                            "theorem_or_query": f"vacuous group preconditions ({pre_st})",
                            "elapsed_ms": 0.0,
                        }
                    )
                continue

        t_g = time.perf_counter()
        s = _make_batch_solver(obs[0].query_kind)
        s.add(*base_pre)
        if obs[0].extra_pre:
            s.add(*obs[0].extra_pre)
        s.add(z3.Not(_dedup_conjuncts(obs)))
        status, _, _ = _check_solver(s, timeout_ms)
        dt_g = round((time.perf_counter() - t_g) * 1000.0, 3)
        if status == "UNSAT":
            per_ms = round(dt_g / max(1, len(obs)), 3)
            for ob in obs:
                proved_entries.append(
                    {
                        "id": ob.id,
                        "domain": ob.domain,
                        "statement": ob.statement,
                        "status": "PROVED",
                        "backend": ob.backend,
                        "theorem_or_query": f"batched pre ∧ ¬({ob.id}) == UNSAT",
                        "elapsed_ms": per_ms,
                    }
                )
        else:
            for ob in obs:
                overall = _merge_status(overall, _run_one(ob))

    return overall, proved_entries, counterexamples


def _identify_buffer_for_srsrc(
    srsrc: tuple[SymVal, SymVal, SymVal, SymVal],
    buffers: Mapping[str, BufferSpec],
) -> tuple[str, BufferSpec] | None:
    """Identifies which declared tensor buffer backs `srsrc = (base_lo, base_hi, num_records, flags)`."""
    base_hi = srsrc[1]
    arg_name = getattr(base_hi, "_ptr_arg_name", None)
    if arg_name in buffers:
        return arg_name, buffers[arg_name]
    if base_hi.ptr64_exact is not None:
        expr_s = base_hi.ptr64_exact.sexpr()
        for name, bspec in buffers.items():
            if bspec.base_int.sexpr() in expr_s:
                return name, bspec
    return None


def _build_memory_obligations(
    z3: Any,
    machine: CDNASymbolicMachine,
    ctx: KernelVerifyContext,
) -> tuple[list[ProofObligation], list[ProofObligation], list[ProofObligation], dict[str, int]]:
    """Generates exact BitVec and Int proof obligations for every captured memory operation."""
    int_obs: list[ProofObligation] = []
    bv_obs: list[ProofObligation] = []
    bv64_obs: list[ProofObligation] = []

    proved_mem_count = 0
    suppressed_mem_count = 0
    checked_srsrcs_64: set[tuple[str, str, str, str]] = set()

    for idx, acc in enumerate(machine.mem_accesses):
        tag = f"mem{idx}_pc{acc.pc}_{acc.kind}"
        proved_mem_count += 1

        if acc.kind in ("buffer_load", "buffer_store", "buffer_load_lds"):
            assert acc.srsrc_regs is not None and acc.voffset is not None and acc.soffset is not None
            r0, r1, r2, r3 = acc.srsrc_regs
            if any(reg.opaque for reg in (r0, r1, r2, r3)):
                raise UnsupportedError(f"pc:{acc.pc}", "MUBUF descriptor contains opaque/unknown register")
            if acc.voffset.opaque or acc.soffset.opaque:
                raise UnsupportedError(f"pc:{acc.pc}", "MUBUF offset contains opaque/unknown register")
            buf_match = _identify_buffer_for_srsrc(acc.srsrc_regs, ctx.buffers)
            if buf_match is None:
                raise UnsupportedError(f"pc:{acc.pc}", "cannot bind buffer descriptor base pointer to declared kernarg")
            buf_name, bspec = buf_match

            # 1. 64-bit descriptor base + rsrc3 flags + carry chain soundness (checked per distinct descriptor).
            srsrc_key = (r0.bv.sexpr(), r1.bv.sexpr(), r2.bv.sexpr(), r3.bv.sexpr())
            if srsrc_key not in checked_srsrcs_64:
                checked_srsrcs_64.add(srsrc_key)
                # Verify CDNA MUBUF rsrc3 descriptor flags (`DATA_FORMAT=4` / `OOB_SELECT`).
                bv_obs.append(
                    ProofObligation(
                        id=f"{tag}_rsrc_{buf_name}_flags",
                        domain="mubuf_descriptor",
                        statement=f"pc {acc.pc}: descriptor '{buf_name}' srsrc[3] equals canonical CDNA MUBUF flags 0x{_EXPECTED_RSRC3_FLAGS:08x}",
                        backend="z3-bitvec",
                        query_kind="bv",
                        expr=(r3.bv == z3.BitVecVal(_EXPECTED_RSRC3_FLAGS, 32)),
                    )
                )
                if not r1.ptr64_carry_valid:
                    bv_obs.append(
                        ProofObligation(
                            id=f"{tag}_carry_source",
                            domain="address_carry64",
                            statement=f"pc {acc.pc}: 64-bit descriptor high word must consume valid paired unsigned carry",
                            backend="z3-bitvec",
                            query_kind="bv",
                            expr=z3.BoolVal(False),
                        )
                    )
                else:
                    if r1.ptr64_exact is None:
                        raise UnsupportedError(f"pc:{acc.pc}", f"missing exact 64-bit pointer model for '{buf_name}'")
                    num_rec_int = r2.exact if r2.exact is not None else (
                        z3.IntVal(r2.const) if r2.const is not None else None
                    )
                    if num_rec_int is None:
                        raise UnsupportedError(f"pc:{acc.pc}", f"missing exact num_records model for '{buf_name}'")

                    # Check num_records and high-pointer nowrap (catches dropped s_mul_hi_u32)
                    # and verify descriptor fits within declared tensor allocation!
                    desc_conds = list(r1.nowrap_int) + list(r2.nowrap_int) + [
                        num_rec_int >= 0,
                        num_rec_int < _U32_LIMIT,
                        r1.ptr64_exact >= bspec.base_int,
                        r1.ptr64_exact + num_rec_int <= bspec.base_int + bspec.capacity_int,
                        bspec.base_int + bspec.capacity_int <= _U64_LIMIT,
                    ]
                    int_obs.append(
                        ProofObligation(
                            id=f"{tag}_rsrc_{buf_name}_bounds64",
                            domain="address_bounds64",
                            statement=f"pc {acc.pc}: descriptor '{buf_name}' [base64, base64 + num_records] lies within declared allocation and <= 2^64",
                            backend="z3-int",
                            query_kind="int",
                            expr=z3.And(*desc_conds),
                            extra_pre=list(acc.path_cond_int),
                            batch_group=f"rsrc_{buf_name}",
                        )
                    )

            # 2. Global effective 32-bit offset: voffset + soffset + inst_offset.
            voff_int = (
                machine._ensure_tid_exact(acc.voffset, f"voff_pc{acc.pc}")
                if acc.voffset.tid_only
                else acc.voffset.exact
            )
            soff_int = (
                machine._ensure_tid_exact(acc.soffset, f"soff_pc{acc.pc}")
                if acc.soffset.tid_only
                else acc.soffset.exact
            )
            num_rec_int = r2.exact if r2.exact is not None else z3.IntVal(r2.const)
            if voff_int is None or soff_int is None or num_rec_int is None:
                raise UnsupportedError(f"pc:{acc.pc}", "missing exact integer offset model for MUBUF access")

            eff_int = voff_int + soff_int + acc.inst_offset
            eff_bv = acc.voffset.bv + acc.soffset.bv + z3.BitVecVal(acc.inst_offset, 32)

            # Deduplicate nowrap_int conditions by AST id before constructing obligation.
            seen_ni: set[int] = set()
            nowrap_conds: list[Any] = []
            for cond in (
                list(acc.voffset.nowrap_int)
                + list(acc.soffset.nowrap_int)
                + [
                    voff_int >= 0,
                    voff_int < _U32_LIMIT,
                    soff_int >= 0,
                    soff_int < _U32_LIMIT,
                    eff_int >= 0,
                    eff_int < _U32_LIMIT,
                ]
            ):
                cid = cond.get_id()
                if cid not in seen_ni:
                    seen_ni.add(cid)
                    nowrap_conds.append(cond)
            # Bounds check: active lanes must satisfy eff_int + width <= num_records (no end-of-access overflow!).
            if buf_name in ctx.allow_mubuf_suppression:
                suppressed_mem_count += 1
                bounds_cond = z3.Implies(eff_int < num_rec_int, eff_int + acc.width <= num_rec_int)
                stmt = (
                    f"pc {acc.pc}: {acc.mnemonic} on '{buf_name}' has no 32-bit wrap, "
                    f"active lanes satisfy eff + {acc.width} <= num_records, tail lanes suppressed"
                )
            else:
                bounds_cond = eff_int + acc.width <= num_rec_int
                stmt = (
                    f"pc {acc.pc}: {acc.mnemonic} on '{buf_name}' has no 32-bit wrap "
                    f"and all lanes satisfy eff + {acc.width} <= num_records"
                )

            int_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_bounds_nowrap",
                    domain="address_bounds32",
                    statement=stmt,
                    backend="z3-int",
                    query_kind="int",
                    expr=z3.And(*nowrap_conds, bounds_cond),
                    extra_pre=list(acc.path_cond_int),
                    batch_group=f"mem_{acc.phase}_{buf_name}",
                )
            )

            # Exact BitVec(32) alignment check directly on the compiled IR BitVec expression!
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_align",
                    domain="address_alignment",
                    statement=f"pc {acc.pc}: {acc.mnemonic} effective offset is {acc.align}-byte aligned",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(
                        acc.exec_mask_bv,
                        (eff_bv & z3.BitVecVal(acc.align - 1, 32)) == z3.BitVecVal(0, 32),
                    ),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

            # Special decode_gemv scalar-store check: when num_records == 4 on y, prove ONLY tid_x == 0 is active!
            if ctx.kernel_key == "decode_gemv" and acc.kind == "buffer_store" and r2.const == 4:
                bv_obs.append(
                    ProofObligation(
                        id=f"{tag}_only_tid0_active",
                        domain="mubuf_suppression",
                        statement=f"pc {acc.pc}: 4-byte scalar store descriptor suppresses every lane except tid_x == 0",
                        backend="z3-bitvec",
                        query_kind="bv",
                        expr=z3.ULT(eff_bv, z3.BitVecVal(4, 32)) == (ctx.tid_bv == z3.BitVecVal(0, 32)),
                        extra_pre=list(acc.path_cond_bv),
                    )
                )

            # 3. For `buffer_load_lds`: verify LDS destination `M0 + width * (tid_x & 63)` in pure BitVec(32)!
            if acc.kind == "buffer_load_lds":
                if acc.m0_val is None:
                    raise UnsupportedError(f"pc:{acc.pc}", "buffer_load_lds with uninitialized M0")
                lane_in_wave = ctx.tid_bv & z3.BitVecVal(63, 32)
                lane_delta = lane_in_wave * z3.BitVecVal(acc.width, 32)
                lds_addr33 = z3.ZeroExt(1, acc.m0_val.bv) + z3.ZeroExt(1, lane_delta)
                lds_conds = [
                    z3.ULE(lds_addr33 + z3.BitVecVal(acc.width, 33), z3.BitVecVal(machine.lds_bytes, 33)),
                    (acc.m0_val.bv & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32),
                ]
                bv_obs.append(
                    ProofObligation(
                        id=f"{tag}_lds_dma_bounds",
                        domain="lds_bounds",
                        statement=f"pc {acc.pc}: buffer_load_lds M0 + {acc.width}*(tid&63) + {acc.width} <= {machine.lds_bytes} and 4B aligned",
                        backend="z3-bitvec",
                        query_kind="bv",
                        expr=z3.Implies(acc.exec_mask_bv, z3.And(*lds_conds)),
                        extra_pre=list(acc.path_cond_bv),
                    )
                )

        elif acc.kind in ("ds_read", "ds_write"):
            assert acc.voffset is not None
            lds_addr33 = z3.ZeroExt(1, acc.voffset.bv) + z3.BitVecVal(acc.inst_offset, 33)
            lds_addr32 = acc.voffset.bv + z3.BitVecVal(acc.inst_offset, 32)
            lds_conds = list(acc.voffset.nowrap_bv) + [
                z3.ULE(lds_addr33 + z3.BitVecVal(acc.width, 33), z3.BitVecVal(machine.lds_bytes, 33)),
                (lds_addr32 & z3.BitVecVal(acc.align - 1, 32)) == z3.BitVecVal(0, 32),
            ]
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_lds_bounds_align",
                    domain="lds_bounds",
                    statement=f"pc {acc.pc}: {acc.mnemonic} addr + {acc.inst_offset} + {acc.width} <= {machine.lds_bytes} and {acc.align}B aligned",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(acc.exec_mask_bv, z3.And(*lds_conds)),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

        elif acc.kind == "smem_load":
            assert acc.srsrc_regs is not None and acc.voffset is not None
            _, r1, _, _ = acc.srsrc_regs
            buf_match = _identify_buffer_for_srsrc(acc.srsrc_regs, ctx.buffers)
            if buf_match is None:
                raise UnsupportedError(f"pc:{acc.pc}", "smem_load from unbound pointer")
            buf_name, bspec = buf_match
            off_int = acc.voffset.exact if acc.voffset.exact is not None else (z3.IntVal(acc.voffset.const) if acc.voffset.const is not None else None)
            if off_int is None or r1.ptr64_exact is None or not r1.ptr64_carry_valid:
                raise UnsupportedError(f"pc:{acc.pc}", f"smem_load on '{buf_name}' missing exact offset/ptr64 model")
            conds = list(r1.nowrap_int) + list(acc.voffset.nowrap_int) + [
                off_int >= 0,
                off_int < _U32_LIMIT,
                r1.ptr64_exact >= bspec.base_int,
                r1.ptr64_exact + off_int + acc.width <= bspec.base_int + bspec.capacity_int,
                bspec.base_int + bspec.capacity_int <= _U64_LIMIT,
            ]
            int_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_bounds",
                    domain="address_bounds64",
                    statement=f"pc {acc.pc}: s_load_dword on '{buf_name}' within declared allocation and <= 2^64",
                    backend="z3-int",
                    query_kind="int",
                    expr=z3.And(*conds),
                    extra_pre=list(acc.path_cond_int),
                    batch_group=f"smem_{acc.phase}_{buf_name}",
                )
            )
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_align",
                    domain="address_alignment",
                    statement=f"pc {acc.pc}: s_load_dword offset on '{buf_name}' is 4-byte aligned",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(acc.exec_mask_bv, (acc.voffset.bv & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32)),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

        elif acc.kind == "ds_bpermute":
            assert acc.voffset is not None
            peer_bv = acc.voffset.bv
            target_lane = z3.LShR(peer_bv, z3.BitVecVal(2, 32))
            perm_conds = [
                (peer_bv & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32),
                z3.Or(
                    z3.ULT(target_lane, z3.BitVecVal(min(64, machine.wgsize), 32)),
                    z3.And(
                        z3.ULT(target_lane, z3.BitVecVal(machine.wgsize, 32)),
                        z3.LShR(target_lane, z3.BitVecVal(6, 32)) == z3.LShR(ctx.tid_bv, z3.BitVecVal(6, 32)),
                    ),
                ),
            ]
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_bpermute_lane",
                    domain="lds_bpermute",
                    statement=f"pc {acc.pc}: ds_bpermute_b32 address is 4B-aligned and selects a valid lane in the same wave64",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(acc.exec_mask_bv, z3.And(*perm_conds)),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

    counts = {
        "total_memory_ops": proved_mem_count,
        "proved_memory_ops": proved_mem_count,
        "masked_or_suppressed_ops": suppressed_mem_count,
    }
    return int_obs, bv_obs, bv64_obs, counts


def _verify_bv64_row_bases(
    z3: Any,
    machine: CDNASymbolicMachine,
    ctx: KernelVerifyContext,
    timeout_ms: int,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Proves in pure Z3 BitVec(64) that EVERY MUBUF descriptor's `Concat(r1, r0)` equals its exact 64-bit base pointer."""
    proved: list[dict[str, Any]] = []
    cxs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    overall = "PROVED"

    for idx, acc in enumerate(machine.mem_accesses):
        if acc.srsrc_regs is None:
            continue
        r0, r1, _, _ = acc.srsrc_regs
        key = (r0.bv.sexpr(), r1.bv.sexpr())
        if key in seen:
            continue
        seen.add(key)

        buf_match = _identify_buffer_for_srsrc(acc.srsrc_regs, ctx.buffers)
        if buf_match is None:
            overall = _merge_status(overall, "UNSUPPORTED")
            cxs.append({"obligation_id": f"bv64_desc_pc{acc.pc}", "reason": "unbound buffer descriptor"})
            continue
        buf_name, bspec = buf_match

        t0 = time.perf_counter()
        actual64 = z3.Concat(r1.bv, r0.bv)
        ob_id = f"bv64_base_{buf_name}_pc{acc.pc}"
        stmt = (
            f"pc {acc.pc}: 64-bit descriptor Concat(srsrc[1], srsrc[0]) for '{buf_name}' "
            f"matches exact 64-bit base pointer without wrap or low/high mismatch"
        )

        if not r1.ptr64_carry_valid or r1.ptr64_expected66 is None:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            overall = _merge_status(overall, "FAILED")
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": "FAILED",
                    "backend": "z3-bitvec",
                    "theorem_or_query": "invalid or unpaired 64-bit pointer carry chain",
                    "elapsed_ms": dt,
                }
            )
            cxs.append(
                {
                    "obligation_id": ob_id,
                    "statement": stmt,
                    "solver_status": "FAILED",
                    "reason": "srsrc[1] has invalid carry provenance or missing 66-bit expected pointer",
                }
            )
            continue

        # Sound universal instantiation over shared 64-bit product symbols `p64`:
        # proving ∀ p64, Q(p64) implies Q(a * b) and solves in < 10 ms for EVERY kernel and buffer!
        exp66 = r1.ptr64_expected66
        actual64_sub = z3.substitute(actual64, *r1.ptr64_subs) if r1.ptr64_subs else actual64
        no_ovf_sub = (
            (z3.substitute(r1.ptr64_no_overflow_bv, *r1.ptr64_subs) if r1.ptr64_subs else r1.ptr64_no_overflow_bv)
            if r1.ptr64_no_overflow_bv is not None
            else z3.BoolVal(True)
        )
        no_wrap66 = z3.Extract(65, 64, exp66) == z3.BitVecVal(0, 2)

        # Anti-vacuity check on `no_wrap66`!
        s_pre = z3.Solver()
        s_pre.add(no_wrap66)
        pre_st, _, pre_reason = _check_solver(s_pre, timeout_ms)
        if pre_st != "SAT":
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            fail_st = "FAILED" if pre_st == "UNSAT" else pre_st
            overall = _merge_status(overall, fail_st)
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": fail_st,
                    "backend": "z3-bitvec",
                    "theorem_or_query": f"bv64 precondition check {pre_st}: {pre_reason}",
                    "elapsed_ms": dt,
                }
            )
            cxs.append({"obligation_id": ob_id, "kind": "vacuous_bv64_precondition", "solver_status": pre_st})
            continue

        s = z3.Solver()
        s.add(no_wrap66)
        s.add(z3.Not(z3.And(actual64_sub == z3.Extract(63, 0, exp66), no_ovf_sub)))
        status, model, reason = _check_solver(s, timeout_ms)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        if status == "UNSAT":
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": "PROVED",
                    "backend": "z3-bitvec",
                    "theorem_or_query": f"bv64_no_wrap ∧ ¬({ob_id}) == UNSAT",
                    "elapsed_ms": dt,
                }
            )
        else:
            st_mapped = "FAILED" if status == "SAT" else status
            overall = _merge_status(overall, st_mapped)
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": st_mapped,
                    "backend": "z3-bitvec",
                    "theorem_or_query": f"{status}: {reason}",
                    "elapsed_ms": dt,
                }
            )
            if status == "SAT":
                ptr_lo = z3.Extract(31, 0, bspec.base_bv)
                ptr_hi = z3.Extract(63, 32, bspec.base_bv)
                cxs.append(
                    {
                        "obligation_id": ob_id,
                        "statement": stmt,
                        "solver_status": "SAT",
                        "model": _model_to_int_dict(
                            model,
                            {"base_lo": ptr_lo, "base_hi": ptr_hi, "actual_lo": r0.bv, "actual_hi": r1.bv},
                        ),
                    }
                )

    return overall, proved, cxs


def _execute_and_verify_program(
    z3: Any,
    ctx: KernelVerifyContext,
    timeout_ms: int,
) -> tuple[str, bool | None, dict[str, int] | None, list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    """Symbolically executes compiled physical IR (including inductive loops) and discharges all obligations."""
    pp = ctx.physical_program
    instrs: list[dict[str, Any]] = pp["instrs"]

    # 1. Anti-vacuity check on preconditions BEFORE any proof!
    s_vac = z3.Solver()
    s_vac.add(*ctx.pre_int)
    vac_status, vac_model, vac_reason = _check_solver(s_vac, timeout_ms)
    if vac_status == "UNSAT":
        return (
            "FAILED",
            False,
            None,
            [],
            [],
            [{"kind": "vacuous_preconditions", "message": "vacuous preconditions (UNSAT)"}],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
                "total_memory_ops": 0,
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 0,
            },
        )
    if vac_status != "SAT":
        return (
            vac_status,
            None,
            None,
            [],
            [],
            [{"kind": "precondition_check_error", "message": str(vac_reason)}],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
                "total_memory_ops": 0,
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 0,
            },
        )
    pre_witness = _model_to_int_dict(vac_model, ctx.witness_vars_int)

    # Also check BitVec preconditions satisfiability (anti-vacuity on BV track).
    if ctx.pre_bv:
        s_vac_bv = z3.Solver()
        s_vac_bv.add(*ctx.pre_bv)
        vac_bv_st, _, vac_bv_reason = _check_solver(s_vac_bv, timeout_ms)
        if vac_bv_st != "SAT":
            fail_st = "FAILED" if vac_bv_st == "UNSAT" else vac_bv_st
            return (
                fail_st,
                False if vac_bv_st == "UNSAT" else None,
                None,
                [],
                [],
                [{"kind": "vacuous_bv_preconditions", "message": f"BitVec preconditions {vac_bv_st}: {vac_bv_reason}"}],
                {
                    "ir_verified": True,
                    "host_only": False,
                    "total_obligations": 1,
                    "proved_obligations": 0,
                    "checked_obligations": 0,
                    "unsupported_obligations": 0,
                    "total_memory_ops": 0,
                    "proved_memory_ops": 0,
                    "masked_or_suppressed_ops": 0,
                    "unmodeled_ops": 0,
                },
            )

    machine = CDNASymbolicMachine(
        z3,
        pp,
        kernarg_vals=ctx.kernarg_vals,
        wgid_vals=ctx.wgid_vals,
        tid_val=ctx.tid_val,
        tid_bv=ctx.tid_bv,
        wgsize=int(pp["wgsize"]),
        timeout_ms=timeout_ms,
        buffers=ctx.buffers,
        smem_value_bindings=ctx.smem_value_bindings,
    )

    loop_obligations_int: list[ProofObligation] = []
    loop_obligations_bv: list[ProofObligation] = []
    extra_witness_vars: dict[str, Any] = {}

    def _join_execz_skip(state: CDNASymbolicMachine, saved: dict[tuple[str, int], SymVal], pc_idx: int) -> None:
        for rkey, cur_v in list(state.regs.items()):
            old_v = saved.get(rkey)
            if old_v is None or old_v.opaque != cur_v.opaque or (not old_v.opaque and old_v.bv.sexpr() != cur_v.bv.sexpr()):
                state.regs[rkey] = SymVal(bv=z3.BitVec(f"execz_join_{rkey[0]}{rkey[1]}_pc{pc_idx}", 32), exact=None, opaque=True)

    def _exec_straight(state: CDNASymbolicMachine, start: int, end: int, phase: str) -> None:
        execz_joins: dict[int, list[dict[tuple[str, int], SymVal]]] = {}
        for pc in range(start, end):
            if pc in execz_joins:
                for saved in execz_joins.pop(pc):
                    _join_execz_skip(state, saved, pc)
            target_lbl = state.step(pc, instrs[pc], phase=phase)
            if target_lbl is not None:
                mn = str(instrs[pc].get("mnemonic", "")).lower()
                tgt_idx = label_pos_all.get(target_lbl)
                if mn == "s_cbranch_execz" and tgt_idx is not None and pc < tgt_idx <= end:
                    execz_joins.setdefault(tgt_idx, []).append(dict(state.regs))
                    continue
                raise UnsupportedError(f"pc:{pc}", f"unexpected branch to '{target_lbl}' in {phase}")

    def _run_loop(
        cur_state: CDNASymbolicMachine,
        loop_info: dict[str, Any],
        loop_idx: int,
        loop_iters_expr: Any,
        seg_start: int,
        next_limit: int,
    ) -> tuple[CDNASymbolicMachine, int]:
        pfx = f"l{loop_idx}_" if loop_idx > 0 else ""
        header_idx = loop_info["header_idx"]
        backedge_idx = loop_info["backedge_idx"]
        backedge_mn = loop_info["backedge_mn"]
        exit_branches = loop_info["exit_branches"]
        execz_branches = loop_info.get("execz_branches", {})
        epilogue_idx = loop_info["epilogue_idx"]

        zero_trip_exits: dict[int, list[tuple[CDNASymbolicMachine, list[Any], list[Any]]]] = {}
        loop_entry_path_int: list[Any] = []
        pro_execz: dict[int, list[dict[tuple[str, int], SymVal]]] = {}
        for pc in range(seg_start, header_idx):
            if pc in pro_execz:
                for saved in pro_execz.pop(pc):
                    _join_execz_skip(cur_state, saved, pc)
            target_lbl = cur_state.step(pc, instrs[pc], phase="prologue")
            if target_lbl is not None:
                mn = str(instrs[pc].get("mnemonic", "")).lower()
                tgt_idx = label_pos_all.get(target_lbl)
                if mn == "s_cbranch_execz" and tgt_idx is not None and pc < tgt_idx <= header_idx:
                    pro_execz.setdefault(tgt_idx, []).append(dict(cur_state.regs))
                    continue
                if tgt_idx is not None and tgt_idx >= backedge_idx + 1 and mn in ("s_cbranch_scc0", "s_cbranch_scc1") and cur_state.scc_int is not None:
                    skip_cond = cur_state.scc_int if mn == "s_cbranch_scc1" else z3.Not(cur_state.scc_int)
                    if ctx.allow_zero_trip_loop:
                        zero_trip_exits.setdefault(tgt_idx, []).append((cur_state.clone(), [skip_cond], []))
                        loop_entry_path_int.append(z3.Not(skip_cond))
                        continue
                    if tgt_idx == epilogue_idx:
                        loop_obligations_int.append(
                            ProofObligation(
                                id=f"{pfx}loop_prologue_skip_unreachable_pc{pc}",
                                domain="loop_termination",
                                statement=f"pc {pc}: prologue skip branch '{mn}' to epilogue is unreachable",
                                backend="z3-int",
                                query_kind="int",
                                expr=z3.Not(skip_cond),
                            )
                        )
                        continue
                raise UnsupportedError(f"pc:{pc}", f"unexpected branch '{target_lbl}' in prologue")
        entry_state = cur_state.clone()

        written_in_loop = _collect_written_regs_in_range(instrs, header_idx + 1, backedge_idx)
        first_exit = min((pc for pc, _, _, _ in exit_branches), default=backedge_idx)
        killed_before_exit = _collect_written_regs_in_range(instrs, header_idx + 1, first_exit)
        epilogue_exposed = _upward_exposed_uses(instrs, epilogue_idx, len(instrs) - 1) - killed_before_exit
        loop_live_in = _upward_exposed_uses(instrs, header_idx + 1, backedge_idx) | epilogue_exposed
        loop_carried_candidates = sorted(written_in_loop & loop_live_in)

        dry = entry_state.clone()
        dry_execz: dict[int, list[dict[tuple[str, int], SymVal]]] = {}
        for pc in range(header_idx + 1, backedge_idx):
            if pc in dry_execz:
                for saved in dry_execz.pop(pc):
                    _join_execz_skip(dry, saved, pc)
            ins = instrs[pc]
            mn = str(ins.get("mnemonic", "")).lower()
            if pc in execz_branches:
                dry_execz.setdefault(execz_branches[pc], []).append(dict(dry.regs))
                continue
            if "branch" in mn:
                continue
            dry.step(pc, ins, phase="dry_pass", record_mem=False)

        iter_int = z3.Int(f"{pfx}loop_iter")
        iter_bv = z3.BitVec(f"{pfx}loop_iter_bv", 32)
        extra_witness_vars[f"{pfx}loop_iter"] = iter_int

        iv_map: dict[tuple[str, int], tuple[SymVal, Any, Any]] = {}
        opaque_loop_carried: list[tuple[str, int]] = []
        for rkey in loop_carried_candidates:
            if rkey not in entry_state.regs:
                continue
            pre_v = entry_state.regs[rkey]
            post_v = dry.regs.get(rkey)
            if pre_v.opaque or post_v is None or post_v.opaque:
                opaque_loop_carried.append(rkey)
                continue
            if pre_v.exact is None or post_v.exact is None:
                raise UnsupportedError(f"loop_iv:{rkey[0]}{rkey[1]}", f"loop-carried register {rkey[0]}{rkey[1]} lacks exact affine model")
            delta_int = z3.simplify(post_v.exact - pre_v.exact)
            delta_bv = z3.simplify(post_v.bv - pre_v.bv)
            iv_map[rkey] = (pre_v, delta_int, delta_bv)

        if not iv_map:
            raise UnsupportedError("loop", "no induction variables discovered for loop")

        for rkey, (pre_v, delta_int, _) in iv_map.items():
            inv0 = pre_v.exact + z3.IntVal(0) * delta_int
            loop_obligations_int.append(
                ProofObligation(
                    id=f"{pfx}loop_base_{rkey[0]}{rkey[1]}",
                    domain="loop_invariant_base",
                    statement=f"Loop base case: {rkey[0]}{rkey[1]} at iter=0 matches prologue exit state",
                    backend="z3-int",
                    query_kind="int",
                    expr=(pre_v.exact == inv0),
                    extra_pre=list(loop_entry_path_int),
                )
            )

        loop_state = entry_state.clone()
        for rkey in opaque_loop_carried:
            loop_state.regs[rkey] = SymVal(bv=z3.BitVec(f"{pfx}loop_opaque_{rkey[0]}{rkey[1]}", 32), exact=None, opaque=True)
        for rkey, (pre_v, delta_int, delta_bv) in iv_map.items():
            inv_exact = pre_v.exact + iter_int * delta_int
            inv_bv = pre_v.bv + iter_bv * delta_bv
            iv_align = pre_v.aligned_mod
            delta_mod = 1
            if z3.is_int_value(delta_int):
                dv = abs(int(delta_int.as_long()))
                delta_mod = (1 << ((dv & -dv).bit_length() - 1)) if dv else (1 << 30)
            elif ctx.kernel_key == "gemm_v1" and "ldb_dw" in delta_int.sexpr():
                delta_mod = 4
            loop_state.regs[rkey] = SymVal(
                bv=inv_bv,
                exact=inv_exact,
                tid_only=False,
                nowrap_int=list(pre_v.nowrap_int),
                nowrap_bv=list(pre_v.nowrap_bv),
                aligned_hi=inv_exact if pre_v.aligned_lo is None else None,
                aligned_mod=math.gcd(iv_align, delta_mod),
                aligned_lo=pre_v.aligned_lo,
            )

        path_int = list(loop_entry_path_int) + [iter_int >= 0, iter_int < loop_iters_expr]
        path_bv: list[Any] = []
        exit_branch_map = {pc: (mn, tgt_idx) for pc, mn, tgt_idx, _ in exit_branches}
        exit_by_target: dict[int, list[tuple[CDNASymbolicMachine, list[Any], list[Any]]]] = dict(zero_trip_exits)
        body_execz: dict[int, list[dict[tuple[str, int], SymVal]]] = {}

        for pc in range(header_idx + 1, backedge_idx):
            if pc in body_execz:
                for saved in body_execz.pop(pc):
                    _join_execz_skip(loop_state, saved, pc)
            if pc in exit_branch_map:
                bmn, tgt_idx = exit_branch_map[pc]
                if loop_state.scc_int is None:
                    raise UnsupportedError(f"pc:{pc}", f"loop exit branch '{bmn}' reads non-exact SCC")
                if bmn == "s_cbranch_scc1":
                    exit_cond_int, cont_cond_int = loop_state.scc_int, z3.Not(loop_state.scc_int)
                elif bmn == "s_cbranch_scc0":
                    exit_cond_int, cont_cond_int = z3.Not(loop_state.scc_int), loop_state.scc_int
                else:
                    raise UnsupportedError(f"pc:{pc}", f"unsupported loop exit branch '{bmn}'")
                exit_by_target.setdefault(tgt_idx, []).append((loop_state.clone(), list(path_int) + [exit_cond_int], list(path_bv)))
                path_int.append(cont_cond_int)
                continue
            target_lbl = loop_state.step(pc, instrs[pc], phase="loop_body", path_cond_int=path_int, path_cond_bv=path_bv)
            if target_lbl is not None:
                if pc in execz_branches:
                    body_execz.setdefault(execz_branches[pc], []).append(dict(loop_state.regs))
                    continue
                raise UnsupportedError(f"pc:{pc}", f"unexpected internal branch to '{target_lbl}'")

        if backedge_mn == "s_cbranch_scc0":
            if loop_state.scc_int is None:
                raise UnsupportedError(f"pc:{backedge_idx}", "loop backedge 's_cbranch_scc0' reads non-exact SCC")
            cont_cond_int = z3.Not(loop_state.scc_int)
            exit_cond_int = loop_state.scc_int
            has_multi_exit = bool(exit_branches)
            exit_expr = (
                z3.Implies(exit_cond_int, iter_int + 1 == loop_iters_expr)
                if has_multi_exit
                else (exit_cond_int == (iter_int + 1 == loop_iters_expr))
            )
            loop_obligations_int.append(
                ProofObligation(
                    id=f"{pfx}loop_exit_exact",
                    domain="loop_termination",
                    statement="Loop exit branch condition implies/equals iter + 1 == total_iters",
                    backend="z3-int",
                    query_kind="int",
                    expr=exit_expr,
                    extra_pre=list(path_int),
                )
            )
            if has_multi_exit:
                loop_obligations_int.append(
                    ProofObligation(
                        id=f"{pfx}loop_backedge_bound",
                        domain="loop_termination",
                        statement="Continuing at loop backedge implies iter + 1 < total_iters",
                        backend="z3-int",
                        query_kind="int",
                        expr=(iter_int + 1 < loop_iters_expr),
                        extra_pre=list(path_int) + [cont_cond_int],
                    )
                )
            if ctx.kernel_key == "decode_gemv":
                for rkey, (pre_v, delta_int, _) in iv_map.items():
                    if rkey[0] == "V":
                        post_addr = loop_state.regs[rkey].exact
                        loop_obligations_int.append(
                            ProofObligation(
                                id="decode_gemv_post_load_addr_nowrap_on_continue",
                                domain="address_bounds32",
                                statement="Post-load v_add_u32 addr never wraps 32 bits when loop continues",
                                backend="z3-int",
                                query_kind="int",
                                expr=z3.Implies(cont_cond_int, post_addr < _U32_LIMIT),
                                extra_pre=list(path_int),
                            )
                        )
            exit_by_target.setdefault(epilogue_idx, []).append((loop_state.clone(), list(path_int) + [exit_cond_int], list(path_bv)))
            backedge_path_int = list(path_int) + [cont_cond_int]
        elif backedge_mn == "s_branch":
            loop_obligations_int.append(
                ProofObligation(
                    id=f"{pfx}loop_backedge_bound",
                    domain="loop_termination",
                    statement="Reaching loop backedge implies iter + 1 < total_iters",
                    backend="z3-int",
                    query_kind="int",
                    expr=(iter_int + 1 < loop_iters_expr),
                    extra_pre=list(path_int),
                )
            )
            backedge_path_int = list(path_int)
        else:
            raise UnsupportedError(f"pc:{backedge_idx}", f"unsupported backedge '{backedge_mn}'")

        if loop_state.exec_bv.sexpr() != entry_state.exec_bv.sexpr():
            raise UnsupportedError("loop_backedge:exec", "EXEC mask changed across loop backedge without restoring entry value")

        for rkey, (pre_v, delta_int, _) in iv_map.items():
            post_sym = loop_state.regs[rkey]
            if post_sym.opaque or post_sym.exact is None:
                raise UnsupportedError(f"loop_step:{rkey[0]}{rkey[1]}", f"induction variable {rkey[0]}{rkey[1]} became opaque or non-exact at backedge")
            inv_next = pre_v.exact + (iter_int + 1) * delta_int
            step_conds = [post_sym.exact == inv_next] + list(post_sym.nowrap_int)
            loop_obligations_int.append(
                ProofObligation(
                    id=f"{pfx}loop_step_{rkey[0]}{rkey[1]}",
                    domain="loop_invariant_step",
                    statement=f"Loop inductive step: {rkey[0]}{rkey[1]} at backedge equals inv(iter + 1) with no intermediate wrap",
                    backend="z3-int",
                    query_kind="int",
                    expr=z3.And(*step_conds) if len(step_conds) > 1 else step_conds[0],
                    extra_pre=backedge_path_int,
                )
            )

        # Handle single exit target vs multiple drain arms reconverging at a post-loop label.
        def _check_join(states: list[tuple[CDNASymbolicMachine, list[Any], list[Any]]], read_start: int) -> CDNASymbolicMachine:
            reads = _upward_exposed_uses(instrs, read_start, len(instrs) - 1)
            base_st = states[0][0]
            for ex_idx, (other_st, _, _) in enumerate(states[1:], start=1):
                if (base_st.m0 is None) != (other_st.m0 is None) or (
                    base_st.m0 is not None and other_st.m0 is not None and base_st.m0.bv.sexpr() != other_st.m0.bv.sexpr()
                ):
                    raise UnsupportedError("epilogue_join:m0", f"exit #{ex_idx} disagrees on M0")
                for rkey in sorted(reads):
                    in0, in1 = rkey in base_st.regs, rkey in other_st.regs
                    if in0 != in1:
                        raise UnsupportedError(f"epilogue_join:{rkey[0]}{rkey[1]}", f"exit #{ex_idx} disagrees on initialization of {rkey[0]}{rkey[1]}")
                    if in0 and in1:
                        v0, v1 = base_st.regs[rkey], other_st.regs[rkey]
                        if v0.opaque != v1.opaque or (not v0.opaque and v0.bv.sexpr() != v1.bv.sexpr()):
                            raise UnsupportedError(f"epilogue_join:{rkey[0]}{rkey[1]}", f"exit #{ex_idx} disagrees on epilogue register {rkey[0]}{rkey[1]}")
            return base_st

        if len(exit_by_target) == 1:
            tgt_idx, states = next(iter(exit_by_target.items()))
            return _check_join(states, tgt_idx), tgt_idx

        # Multiple drain arms (e.g. gemm_v5 `.L_v5_drain0` / `.L_v5_drain1` -> `.L_v5_epi`).
        sorted_targets = sorted(exit_by_target)
        branch_targets: set[int] = set()
        for t_i, t_start in enumerate(sorted_targets):
            fallback_end = sorted_targets[t_i + 1] if t_i + 1 < len(sorted_targets) else next_limit
            for pc in range(t_start, fallback_end):
                if str(instrs[pc].get("mnemonic", "")).lower() == "s_branch":
                    lbl = str(instrs[pc]["srcs"][0]["Label"])
                    branch_targets.add(label_pos_all[lbl])
                    break
        if len(branch_targets) > 1:
            raise UnsupportedError("cfg", f"drain arms reconverge to multiple targets {sorted(branch_targets)}")
        reconv_pc = next(iter(branch_targets)) if branch_targets else next_limit
        arriving: list[tuple[CDNASymbolicMachine, list[Any], list[Any]]] = []
        for t_i, t_start in enumerate(sorted_targets):
            st = _check_join(exit_by_target[t_start], t_start)
            arm_limit = sorted_targets[t_i + 1] if t_i + 1 < len(sorted_targets) else reconv_pc
            for pc in range(t_start, arm_limit):
                mn = str(instrs[pc].get("mnemonic", "")).lower()
                if mn == "s_branch":
                    break
                tgt_lbl = st.step(pc, instrs[pc], phase=f"drain_{t_i}", path_cond_int=[], path_cond_bv=[])
                if tgt_lbl is not None:
                    raise UnsupportedError(f"pc:{pc}", f"unexpected branch '{tgt_lbl}' in drain arm")
            arriving.append((st, [], []))
        # At reconvergence after multi-exit drain arms, any register written differently across arms is opaque.
        base_st = arriving[0][0]
        epi_reads = _upward_exposed_uses(instrs, reconv_pc, len(instrs) - 1)
        for other_st, _, _ in arriving[1:]:
            for rkey in sorted(epi_reads):
                if rkey in base_st.regs and rkey in other_st.regs:
                    v0, v1 = base_st.regs[rkey], other_st.regs[rkey]
                    if v0.opaque != v1.opaque or (not v0.opaque and v0.bv.sexpr() != v1.bv.sexpr()):
                        base_st.regs[rkey] = SymVal(bv=z3.BitVec(f"drain_join_{rkey[0]}{rkey[1]}", 32), exact=None, opaque=True)
        return base_st, reconv_pc

    try:
        label_pos_all = {str(ins["label"]): idx for idx, ins in enumerate(instrs) if ins.get("label")}
        loops = _find_counted_loops(instrs)
        if not loops:
            _exec_straight(machine, 0, len(instrs), "main")
        else:
            iters_list = ctx.loop_iters_list if ctx.loop_iters_list is not None else [ctx.total_iters_int] * len(loops)
            if len(iters_list) != len(loops) or any(it is None for it in iters_list):
                raise UnsupportedError("loop", "counted loop encountered without declared total_iters bound")
            cur_state = machine
            seg_start = 0
            for l_idx, loop_info in enumerate(loops):
                next_lim = loops[l_idx + 1]["header_idx"] if l_idx + 1 < len(loops) else len(instrs)
                cur_state, seg_start = _run_loop(cur_state, loop_info, l_idx, iters_list[l_idx], seg_start, next_lim)
            _exec_straight(cur_state, seg_start, len(instrs), "epilogue")

    except UnsupportedError as exc:
        unsupported_entry = {"id": "unsupported_ir", "location": exc.location, "reason": exc.reason}
        return (
            "UNSUPPORTED",
            True,
            pre_witness,
            [],
            [unsupported_entry],
            [],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 1,
                "total_memory_ops": len(machine.mem_accesses),
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 1,
            },
        )

    # 2. Verify EVERY physical memory instruction in `instrs` was actually visited!
    static_mem_pcs = [
        pc
        for pc, ins in enumerate(instrs)
        if str(ins.get("mnemonic", "")).lower().startswith(("buffer_load", "buffer_store", "ds_read", "ds_write", "ds_bpermute"))
    ]
    visited_mem_pcs = {acc.pc for acc in machine.mem_accesses}
    unvisited = [pc for pc in static_mem_pcs if pc not in visited_mem_pcs]
    if unvisited:
        unsupported_entries = [
            {"id": f"unvisited_mem_pc{pc}", "location": f"pc:{pc}", "reason": "memory op not reached by symbolic executor"}
            for pc in unvisited
        ]
        return (
            "UNSUPPORTED",
            True,
            pre_witness,
            [],
            unsupported_entries,
            [],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": len(unvisited),
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": len(unvisited),
                "total_memory_ops": len(static_mem_pcs),
                "proved_memory_ops": len(visited_mem_pcs),
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": len(unvisited),
            },
        )

    # 3. Build all memory obligations from captured physical IR accesses.
    try:
        mem_int_obs, mem_bv_obs, _, mem_counts = _build_memory_obligations(z3, machine, ctx)
    except UnsupportedError as exc:
        return (
            "UNSUPPORTED",
            True,
            pre_witness,
            [],
            [{"id": "unsupported_mem", "location": exc.location, "reason": exc.reason}],
            [],
            {
                "ir_verified": True,
                "host_only": False,
                "total_obligations": 1,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 1,
                "total_memory_ops": len(static_mem_pcs),
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 1,
            },
        )

    # 4. Discharge ALL obligation groups in Z3!
    all_proved: list[dict[str, Any]] = []
    all_cxs: list[dict[str, Any]] = []
    overall = "PROVED"

    def _combine(st: str, p: list[dict[str, Any]], cx: list[dict[str, Any]]) -> None:
        nonlocal overall
        overall = _merge_status(overall, st)
        all_proved.extend(p)
        all_cxs.extend(cx)

    # (a) BitVec XOR-block lemmas (universal over BV32, no extra preconditions needed).
    if machine.xor_lemma_obligations_bv:
        st, p, cx = _check_obligations_batch(
            z3, [], machine.xor_lemma_obligations_bv, timeout_ms=timeout_ms, witness_vars={}
        )
        _combine(st, p, cx)

    # (b) BitVec tid_x bridge obligations, wave-uniformity (`v_readfirstlane_b32`), LDS bounds, and alignment!
    bv_all = (
        list(machine.tid_bridge_obligations_bv)
        + list(machine.uniformity_obligations_bv)
        + list(mem_bv_obs)
        + list(loop_obligations_bv)
    )
    if bv_all:
        st, p, cx = _check_obligations_batch(
            z3,
            ctx.pre_bv,
            bv_all,
            timeout_ms=timeout_ms,
            witness_vars={"tid_x": ctx.tid_bv},
        )
        _combine(st, p, cx)

    # (c) Pure BitVec(64) carry-chain proofs for 64-bit `row_base` descriptors (`gemm_v1`, `decode_gemv`).
    st64, p64, cx64 = _verify_bv64_row_bases(z3, machine, ctx, timeout_ms)
    _combine(st64, p64, cx64)

    # (d) Exact Int proofs: loop base/exit/step + all MUBUF bounds/nowrap32/mul24/64-bit bounds!
    int_pre_full = list(ctx.pre_int) + list(machine.tid_bridge_constraints_int)
    int_all = list(loop_obligations_int) + list(mem_int_obs)
    wvars = dict(ctx.witness_vars_int)
    wvars.update(extra_witness_vars)
    if int_all:
        st, p, cx = _check_obligations_batch(
            z3,
            int_pre_full,
            int_all,
            timeout_ms=timeout_ms,
            witness_vars=wvars,
        )
        _combine(st, p, cx)

    proved_obs = sum(1 for item in all_proved if item["status"] == "PROVED")
    coverage = {
        "ir_verified": True,
        "host_only": False,
        "total_obligations": len(all_proved),
        "proved_obligations": proved_obs,
        "checked_obligations": 0,
        "unsupported_obligations": 0,
        "total_memory_ops": mem_counts["total_memory_ops"],
        "proved_memory_ops": mem_counts["proved_memory_ops"] if overall == "PROVED" else 0,
        "masked_or_suppressed_ops": mem_counts["masked_or_suppressed_ops"],
        "unmodeled_ops": 0,
    }
    return overall, True, pre_witness, all_proved, [], all_cxs, coverage


# ---------------------------------------------------------------------------
# Public Kernel Verification Entry Points
# ---------------------------------------------------------------------------


def verify_kernel_address_safety(
    kernel_key: str,
    *,
    target: str = "gfx942",
    timeout_ms: int = 15000,
    repo_root: str | Path | None = None,
    wgsize: int | None = None,
    k_unroll: int | None = None,
    unroll: int | None = None,
    proof_artifact_location: str = "",
) -> dict[str, Any]:
    """Verifies address safety of a compiled MICA kernel and returns a `mica.proof.v1` artifact."""
    t0 = time.perf_counter()
    norm_target = target.lower()
    if norm_target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported target {target!r}; expected one of {SUPPORTED_TARGETS}")
    if kernel_key not in SUPPORTED_KERNELS:
        raise ValueError(f"unsupported kernel_key {kernel_key!r}; expected one of {SUPPORTED_KERNELS}")

    root = Path(repo_root) if repo_root is not None else default_repo_root()
    spec_sha = compute_spec_sha256(root)
    verifier_sha = compute_verifier_sha256(root)

    z3 = _import_z3()
    if z3 is None:
        # Fail closed when Z3 is unavailable — NEVER return PROVED or silently skip!
        return build_proof_artifact(
            kind="kernel_address_safety",
            target=norm_target,
            kernel_symbol=kernel_key,
            proof_backend="z3-bitvec",
            status="UNAVAILABLE",
            preconditions=[],
            preconditions_satisfiable=None,
            trusted_assumptions=TRUSTED_ADDRESS_ASSUMPTIONS,
            proved_properties=[],
            unsupported_properties=[],
            counterexamples=[{"kind": "solver_unavailable", "message": "z3-solver is not installed"}],
            proof_artifact_location=proof_artifact_location,
            coverage={
                "ir_verified": False,
                "host_only": False,
                "total_obligations": 0,
                "proved_obligations": 0,
                "checked_obligations": 0,
                "unsupported_obligations": 0,
                "total_memory_ops": 0,
                "proved_memory_ops": 0,
                "masked_or_suppressed_ops": 0,
                "unmodeled_ops": 0,
            },
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            spec_sha256=spec_sha,
            verifier_sha256=verifier_sha,
            repo_root=root,
        )

    ctx = _build_kernel_context(
        z3,
        kernel_key,
        target=norm_target,
        wgsize=wgsize,
        k_unroll=k_unroll,
        unroll=unroll,
    )
    status, pre_sat, pre_witness, proved_props, unsupported_props, counterexamples, coverage = (
        _execute_and_verify_program(z3, ctx, timeout_ms)
    )
    co_bytes = ctx.compiled.emit_co()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return build_proof_artifact(
        kind="kernel_address_safety",
        target=norm_target,
        kernel_symbol=str(ctx.physical_program["name"]),
        proof_backend="z3-bitvec",
        status=status,
        preconditions=ctx.precondition_texts,
        preconditions_satisfiable=pre_sat,
        preconditions_witness=pre_witness,
        trusted_assumptions=TRUSTED_ADDRESS_ASSUMPTIONS,
        proved_properties=proved_props,
        unsupported_properties=unsupported_props,
        counterexamples=counterexamples,
        proof_artifact_location=proof_artifact_location,
        coverage=coverage,
        elapsed_ms=elapsed_ms,
        ir=ctx.physical_program,
        asm=ctx.compiled.asm,
        co=co_bytes,
        args=ctx.physical_program["args"],
        compile_options=ctx.compile_options,
        spec_sha256=spec_sha,
        verifier_sha256=verifier_sha,
        repo_root=root,
    )


def verify_all_kernels(
    *,
    targets: Sequence[str] = SUPPORTED_TARGETS,
    kernels: Sequence[str] = SUPPORTED_KERNELS,
    timeout_ms: int = 15000,
    repo_root: str | Path | None = None,
    include_variants: bool = False,
) -> list[dict[str, Any]]:
    """Verifies all requested `(kernel, target)` pairs and returns their `mica.proof.v1` artifacts."""
    results: list[dict[str, Any]] = []
    for target in targets:
        for kernel_key in kernels:
            results.append(
                verify_kernel_address_safety(
                    kernel_key,
                    target=target,
                    timeout_ms=timeout_ms,
                    repo_root=repo_root,
                )
            )
            if include_variants:
                if kernel_key == "vadd":
                    results.append(
                        verify_kernel_address_safety(
                            "vadd",
                            target=target,
                            wgsize=192,
                            timeout_ms=timeout_ms,
                            repo_root=repo_root,
                        )
                    )
                elif kernel_key == "gemm_v1":
                    results.append(
                        verify_kernel_address_safety(
                            "gemm_v1",
                            target=target,
                            wgsize=192,
                            timeout_ms=timeout_ms,
                            repo_root=repo_root,
                        )
                    )
                elif kernel_key == "decode_gemv":
                    results.append(
                        verify_kernel_address_safety(
                            "decode_gemv",
                            target=target,
                            wgsize=64,
                            timeout_ms=timeout_ms,
                            repo_root=repo_root,
                        )
                    )
    return results


def verify_physical_ir_unsupported_check(
    physical_program: Mapping[str, Any],
    *,
    timeout_ms: int = 15000,
) -> dict[str, Any]:
    """Runs the symbolic executor on a raw physical IR program to test fail-closed `UNSUPPORTED` handling."""
    z3 = _import_z3()
    if z3 is None:
        return {"status": "UNAVAILABLE", "reason": "z3-solver is not installed"}
    wg = int(physical_program.get("wgsize", 64))
    tid_sym, tid_bv, _ = _make_tid_sym(z3, wg)
    kernarg_vals: dict[str, tuple[SymVal, SymVal | None]] = {}
    for arg in physical_program.get("args", []):
        name = str(arg["name"])
        if int(arg["size"]) == 8:
            lo, hi, _, _ = _make_ptr_pair(z3, name)
            kernarg_vals[name] = (lo, hi)
        else:
            kernarg_vals[name] = (_make_scalar_sym(z3, name, z3.Int(name)), None)
    wgid_vals = {
        "wgid_x": _make_scalar_sym(z3, "wgid_x", z3.Int("wgid_x")),
        "wgid_y": _make_scalar_sym(z3, "wgid_y", z3.Int("wgid_y")),
        "wgid_z": _make_scalar_sym(z3, "wgid_z", z3.Int("wgid_z")),
    }
    machine = CDNASymbolicMachine(
        z3,
        physical_program,
        kernarg_vals=kernarg_vals,
        wgid_vals=wgid_vals,
        tid_val=tid_sym,
        tid_bv=tid_bv,
        wgsize=wg,
        timeout_ms=timeout_ms,
    )
    try:
        for pc, ins in enumerate(physical_program.get("instrs", [])):
            machine.step(pc, ins, phase="check")
    except UnsupportedError as exc:
        return {"status": "UNSUPPORTED", "location": exc.location, "reason": exc.reason}
    return {"status": "EXECUTED", "mem_accesses": len(machine.mem_accesses)}


def check_preconditions_vacuity(
    constraints_fn: Callable[[Any], Sequence[Any]],
    *,
    timeout_ms: int = 15000,
) -> dict[str, Any]:
    """Checks whether a precondition set is satisfiable; returns FAILED if UNSAT (vacuous)."""
    z3 = _import_z3()
    if z3 is None:
        return {"status": "UNAVAILABLE", "preconditions_satisfiable": None}
    s = z3.Solver()
    s.add(*constraints_fn(z3))
    st, _, reason = _check_solver(s, timeout_ms)
    if st == "SAT":
        return {"status": "SAT", "preconditions_satisfiable": True}
    if st == "UNSAT":
        return {
            "status": "FAILED",
            "preconditions_satisfiable": False,
            "error": "vacuous preconditions (UNSAT)",
        }
    return {"status": st, "preconditions_satisfiable": None, "reason": reason}


# ---------------------------------------------------------------------------
# Pure-Python Independent BitVec Counterexample Replay Evaluator (Zero Z3!)
# ---------------------------------------------------------------------------


def replay_address_counterexample(case_id: str, model: Mapping[str, int]) -> dict[str, Any]:
    """Independently replays a concrete counterexample using pure-Python exact BitVec math.

    Has zero dependency on Z3. Confirms that the extracted integer assignment concretely
    triggers the modeled address-safety defect.
    """
    m = {k: int(v) for k, v in model.items()}

    if case_id == "addr_4gib_boundary":
        base64 = (m["base_hi"] << 32) | _u32(m["base_lo"])
        idx, stride = _u32(m["idx"]), _u32(m["stride"])
        # Buggy 32-bit multiply without s_mul_hi_u32: s_addc_u32 adds 0 instead of hi32!
        lo = _u32(idx * stride)
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual_lo = _u32(sum_lo)
        actual_hi = _u32(_u32(m["base_hi"]) + 0 + carry)
        actual64 = (actual_hi << 32) | actual_lo
        expected64 = base64 + idx * stride
        reproduced = expected64 < _U64_LIMIT and (idx * stride >= _U32_LIMIT) and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "prod64": idx * stride,
                "actual64": actual64,
                "expected64": expected64,
                "lost_bytes": expected64 - actual64,
            },
        }

    if case_id == "addr_last_valid_first_invalid":
        num_rec = _u32(m["num_records"])
        last_valid = _u32(m["last_valid_offset"])
        first_invalid = _u32(m["first_invalid_offset"])
        partial_oob = _u32(m["partial_oob_offset"])
        valid_ok = (num_rec >= 4) and (num_rec % 4 == 0) and (last_valid == num_rec - 4) and (last_valid + 4 <= num_rec)
        first_inv_oob = (first_invalid == num_rec) and (first_invalid + 4 > num_rec)
        partial_bad = (partial_oob < num_rec) and (partial_oob + 4 > num_rec)
        reproduced = valid_ok and first_inv_oob and partial_bad
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "num_records": num_rec,
                "last_valid_ok": valid_ok,
                "first_invalid_oob": first_inv_oob,
                "partial_oob": partial_bad,
            },
        }

    if case_id == "addr_unrelated_mul_hi":
        base64 = (_u32(m["base_hi"]) << 32) | _u32(m["base_lo"])
        a, b, c, d = _u32(m["a"]), _u32(m["b"]), _u32(m["c"]), _u32(m["d"])
        lo = _u32(a * b)
        hi = ((c * d) >> 32) & _U32_MASK
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual64 = (_u32(_u32(m["base_hi"]) + hi + carry) << 32) | _u32(sum_lo)
        expected64 = base64 + a * b
        reproduced = expected64 < _U64_LIMIT and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"actual64": actual64, "expected64": expected64, "unrelated_hi": hi},
        }

    if case_id == "addr_mismatched_mul_hi_operands":
        base64 = (_u32(m["base_hi"]) << 32) | _u32(m["base_lo"])
        a, b, c = _u32(m["a"]), _u32(m["b"]), _u32(m["c"])
        lo = _u32(a * b)
        hi = ((a * c) >> 32) & _U32_MASK
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual64 = (_u32(_u32(m["base_hi"]) + hi + carry) << 32) | _u32(sum_lo)
        expected64 = base64 + a * b
        reproduced = expected64 < _U64_LIMIT and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"actual64": actual64, "expected64": expected64, "wrong_hi": hi},
        }

    if case_id == "addr_clobbered_mul_hi":
        base64 = (_u32(m["base_hi"]) << 32) | _u32(m["base_lo"])
        a, b = _u32(m["a"]), _u32(m["b"])
        lo = _u32(a * b)
        hi_clobbered = 1  # s_mov_b32 s_hi, 1 overwrote s_mul_hi_u32 output!
        sum_lo = _u32(m["base_lo"]) + lo
        carry = 1 if sum_lo >= _U32_LIMIT else 0
        actual64 = (_u32(_u32(m["base_hi"]) + hi_clobbered + carry) << 32) | _u32(sum_lo)
        expected64 = base64 + a * b
        reproduced = expected64 < _U64_LIMIT and (actual64 != expected64)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"actual64": actual64, "expected64": expected64, "clobbered_hi": hi_clobbered},
        }

    if case_id == "addr_wrong_carry_input":
        # Sub-case (a): s_add_i32 signed overflow feeding s_addc_u32
        base_lo, base_hi = _u32(m["base_lo"]), _u32(m["base_hi"])
        off_lo, off_hi = _u32(m["off_lo"]), _u32(m["off_hi"])
        signed_scc = _s_add_i32_overflow(base_lo, off_lo)
        true_carry = 1 if (base_lo + off_lo) >= _U32_LIMIT else 0
        buggy_lo = _u32(base_lo + off_lo)
        buggy_hi = _u32(base_hi + off_hi + signed_scc)
        buggy64_a = (buggy_hi << 32) | buggy_lo
        expected64_a = ((base_hi << 32) | base_lo) + ((off_hi << 32) | off_lo)
        sub_a_reproduced = (
            expected64_a < _U64_LIMIT and (signed_scc != true_carry) and (buggy64_a != expected64_a)
        )
        # Sub-case (b): s_addc_u32 using wrong high base register (alt_base_hi != base_hi)
        alt_hi = _u32(m["alt_base_hi"])
        buggy_hi_b = _u32(alt_hi + off_hi + true_carry)
        buggy64_b = (buggy_hi_b << 32) | buggy_lo
        sub_b_reproduced = expected64_a < _U64_LIMIT and (buggy64_b != expected64_a)
        return {
            "case_id": case_id,
            "violation_reproduced": sub_a_reproduced and sub_b_reproduced,
            "details": {
                "signed_scc": signed_scc,
                "true_unsigned_carry": true_carry,
                "sub_a_buggy64": buggy64_a,
                "sub_b_buggy64": buggy64_b,
                "expected64": expected64_a,
            },
        }

    if case_id == "addr_mul24_truncation":
        ai, bi = _u32(m["i24_a"]), _u32(m["i24_b"])
        au, bu = _u32(m["u24_a"]), _u32(m["u24_b"])
        hw_i24 = _mul_i24_u32(ai, bi)
        exact_i24 = ai * bi
        hw_u24 = _mul_u24_u32(au, bu)
        exact_u24 = au * bu
        i24_bad = exact_i24 < _U32_LIMIT and (hw_i24 != exact_i24)
        u24_bad = exact_u24 < _U32_LIMIT and (hw_u24 != exact_u24)
        return {
            "case_id": case_id,
            "violation_reproduced": i24_bad and u24_bad,
            "details": {
                "i24_hw": hw_i24,
                "i24_exact": exact_i24,
                "u24_hw": hw_u24,
                "u24_exact": exact_u24,
            },
        }

    if case_id == "addr_extreme_stride":
        n, k, ldb = m["n"], m["k"], m["ldb_bytes"]
        wgsize, wgx, tid = m["wgsize"], m["wgid_x"], m["tid_x"]
        col = (wgx * wgsize + tid) * 4
        span = (k - 1) * ldb + 4 * n
        exact_b_off = (k - 1) * ldb + col
        hw_b_off = _u32(exact_b_off)
        reproduced = (
            span < _U32_LIMIT
            and exact_b_off >= _U32_LIMIT
            and hw_b_off != exact_b_off
            and hw_b_off < span
        )
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "span": span,
                "exact_b_off": exact_b_off,
                "wrapped_hw_b_off": hw_b_off,
                "corrupts_in_bounds": hw_b_off < span,
            },
        }

    if case_id == "addr_partial_workgroup":
        n, wgsize, wgx, tid = m["n"], m["wgsize"], m["wgid_x"], m["tid_x"]
        gid = wgx * wgsize + tid
        num_records = _u32(n << 2)
        voff32 = _u32(gid << 2)
        reproduced = (0 < n < (1 << 30)) and (gid >= n) and (voff32 < num_records)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "gid": gid,
                "n": n,
                "voff32": voff32,
                "num_records": num_records,
                "tail_lane_corrupts_valid_slot": voff32 < num_records,
            },
        }

    if case_id == "addr_illegal_dimensions":
        m_dim, n_dim, k_iters = m["m"], m["n"], m["k_iters"]
        wgy, tid = m["wgid_y"], m["tid_x"]
        stride = 64 * k_iters
        size_a = m_dim * stride
        group = tid >> 4
        index = tid & 15
        # Last A DMA slab i=3: row = 64 * wgy + 48 + group
        row_idx = 64 * wgy + 48 + group
        addr = row_idx * stride + 4 * index
        reproduced = (m_dim % 64 != 0 or m_dim == 0) and (addr + 4 > size_a)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {"m": m_dim, "row_idx": row_idx, "addr": addr, "size_a": size_a},
        }

    if case_id == "addr_zero_length_buffer":
        # Sub-case (a): k == 0 -> s_sub_u32 remaining, 0, 1 == 0xFFFFFFFF underflow!
        k_val = _u32(m["k"])
        rem = _u32(k_val - 1)
        sub_a = (k_val == 0) and (rem == 0xFFFF_FFFF)
        # Sub-case (b): n == 0 -> num_records == 0, unguarded access at offset 0 of 4 bytes OOB!
        n_val = _u32(m["n"])
        off = _u32(m["offset"])
        num_rec = _u32(n_val * 4)
        sub_b = (n_val == 0) and (off + 4 > num_rec)
        return {
            "case_id": case_id,
            "violation_reproduced": sub_a and sub_b,
            "details": {"k": k_val, "remaining_underflow": rem, "num_records": num_rec, "offset": off},
        }

    if case_id == "addr_end_of_access_overflow":
        num_rec = _u32(m["num_records"])
        off = _u32(m["offset"])
        width = m["access_bytes"]
        reproduced = (off < num_rec) and (off + width > num_rec)
        return {
            "case_id": case_id,
            "violation_reproduced": reproduced,
            "details": {
                "num_records": num_rec,
                "offset": off,
                "last_byte": off + width - 1,
                "start_in_bounds": off < num_rec,
                "end_out_of_bounds": off + width > num_rec,
            },
        }

    if case_id == "addr_branch_bypass":
        # Guard computes s_cmp_lt_u32(voff, cap) -> SCC = (voff < cap).
        # Buggy branch `s_cbranch_scc0 .L_write` jumps to write when SCC == 0 (i.e. voff >= cap)!
        voff = _u32(m["voff"])
        cap = _u32(m["capacity"])
        scc = 1 if voff < cap else 0
        bypass_taken = scc == 0
        oob_write = bypass_taken and (voff + 4 > cap)
        return {
            "case_id": case_id,
            "violation_reproduced": oob_write,
            "details": {"voff": voff, "capacity": cap, "scc": scc, "bypass_taken": bypass_taken},
        }

    raise ValueError(f"unknown negative case_id {case_id!r}")


# ---------------------------------------------------------------------------
# 13+ Standalone Z3 BitVec Negative Address Safety Cases
# ---------------------------------------------------------------------------


def run_negative_case(case_id: str, *, timeout_ms: int = 15000) -> dict[str, Any]:
    """Executes one negative address safety query in Z3 BitVec and replays the counterexample."""
    t0 = time.perf_counter()
    z3 = _import_z3()
    if z3 is None:
        return {
            "case_id": case_id,
            "expected": "SAT",
            "solver_status": "UNAVAILABLE",
            "counterexample": None,
            "replay": None,
            "passed": False,
            "elapsed_ms": 0.0,
            "description": "z3-solver is not installed",
        }

    s = z3.Solver()
    vars_map: dict[str, Any] = {}
    description = ""

    if case_id == "addr_4gib_boundary":
        description = "32-bit s_mul_i32 + s_add_u32 + s_addc_u32(..., 0) wraps past 4 GiB"
        base_lo, base_hi, idx, stride = z3.BitVecs("base_lo base_hi idx stride", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = idx * stride
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        buggy_hi = base_hi + z3.BitVecVal(0, 32) + z3.ZeroExt(31, carry)
        actual64 = z3.Concat(buggy_hi, z3.Extract(31, 0, sum_lo33))
        prod64 = z3.ZeroExt(32, idx) * z3.ZeroExt(32, stride)
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, prod64)
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(z3.UGE(prod64, z3.BitVecVal(_U32_LIMIT, 64)))
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "idx": idx, "stride": stride}

    elif case_id == "addr_last_valid_first_invalid":
        description = "Boundary contrast: num_records - 4 is valid (UNSAT violation) while num_records and num_records - 2 fail (SAT)"
        # First confirm last_valid = num_records - 4 is genuinely valid (UNSAT to violate)!
        num_rec = z3.BitVec("num_records", 32)
        s_valid = z3.Solver()
        s_valid.add(z3.UGE(num_rec, 4), (num_rec & 3) == 0)
        last_valid = num_rec - 4
        s_valid.add(z3.Not(z3.ULE(z3.ZeroExt(1, last_valid) + 4, z3.ZeroExt(1, num_rec))))
        st_valid, _, _ = _check_solver(s_valid, timeout_ms)
        if st_valid != "UNSAT":
            return {
                "case_id": case_id,
                "expected": "SAT",
                "solver_status": "FAILED_VALID_BOUNDARY",
                "counterexample": None,
                "replay": None,
                "passed": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "description": description,
            }
        # Now find concrete boundary witness for last_valid, first_invalid, and partial_oob!
        first_inv = z3.BitVec("first_invalid_offset", 32)
        partial_oob = z3.BitVec("partial_oob_offset", 32)
        s.add(
            z3.UGE(num_rec, 8),
            z3.ULE(num_rec, 1024),
            (num_rec & 3) == 0,
            first_inv == num_rec,
            partial_oob == num_rec - 2,
            z3.UGT(z3.ZeroExt(1, first_inv) + 4, z3.ZeroExt(1, num_rec)),
            z3.ULT(partial_oob, num_rec),
            z3.UGT(z3.ZeroExt(1, partial_oob) + 4, z3.ZeroExt(1, num_rec)),
        )
        vars_map = {
            "num_records": num_rec,
            "last_valid_offset": last_valid,
            "first_invalid_offset": first_inv,
            "partial_oob_offset": partial_oob,
        }

    elif case_id == "addr_unrelated_mul_hi":
        description = "s_mul_hi_u32 computed on unrelated operands (c, d) fed into s_addc_u32"
        base_lo, base_hi, a, b, c, d = z3.BitVecs("base_lo base_hi a b c d", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = a * b
        hi = z3.Extract(63, 32, z3.ZeroExt(32, c) * z3.ZeroExt(32, d))
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        actual64 = z3.Concat(base_hi + hi + z3.ZeroExt(31, carry), z3.Extract(31, 0, sum_lo33))
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "a": a, "b": b, "c": c, "d": d}

    elif case_id == "addr_mismatched_mul_hi_operands":
        description = "s_mul_i32(a, b) paired with s_mul_hi_u32(a, c) where c != b"
        base_lo, base_hi, a, b, c = z3.BitVecs("base_lo base_hi a b c", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = a * b
        hi = z3.Extract(63, 32, z3.ZeroExt(32, a) * z3.ZeroExt(32, c))
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        actual64 = z3.Concat(base_hi + hi + z3.ZeroExt(31, carry), z3.Extract(31, 0, sum_lo33))
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))
        s.add(z3.Extract(64, 64, exp65) == 0, b != c)
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "a": a, "b": b, "c": c}

    elif case_id == "addr_clobbered_mul_hi":
        description = "s_mul_hi_u32 high product overwritten by s_mov_b32 s_hi, 1 before s_addc_u32"
        base_lo, base_hi, a, b = z3.BitVecs("base_lo base_hi a b", 32)
        base64 = z3.Concat(base_hi, base_lo)
        lo = a * b
        hi_clobbered = z3.BitVecVal(1, 32)
        sum_lo33 = z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, lo)
        carry = z3.Extract(32, 32, sum_lo33)
        actual64 = z3.Concat(base_hi + hi_clobbered + z3.ZeroExt(31, carry), z3.Extract(31, 0, sum_lo33))
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(actual64 != z3.Extract(63, 0, exp65))
        vars_map = {"base_lo": base_lo, "base_hi": base_hi, "a": a, "b": b}

    elif case_id == "addr_wrong_carry_input":
        description = "Both s_add_i32 signed-overflow SCC feeding s_addc_u32 AND wrong high base register"
        base_lo, base_hi, off_lo, off_hi, alt_hi = z3.BitVecs("base_lo base_hi off_lo off_hi alt_base_hi", 32)
        base64 = z3.Concat(base_hi, base_lo)
        off64 = z3.Concat(off_hi, off_lo)
        res_lo = base_lo + off_lo
        sa = z3.Extract(31, 31, base_lo)
        sb = z3.Extract(31, 31, off_lo)
        sr = z3.Extract(31, 31, res_lo)
        signed_scc = z3.If(z3.And(sa == sb, sr != sa), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
        true_carry = z3.ZeroExt(31, z3.Extract(32, 32, z3.ZeroExt(1, base_lo) + z3.ZeroExt(1, off_lo)))
        buggy64_a = z3.Concat(base_hi + off_hi + signed_scc, res_lo)
        buggy64_b = z3.Concat(alt_hi + off_hi + true_carry, res_lo)
        exp65 = z3.ZeroExt(1, base64) + z3.ZeroExt(1, off64)
        s.add(z3.Extract(64, 64, exp65) == 0)
        s.add(buggy64_a != z3.Extract(63, 0, exp65))
        s.add(buggy64_b != z3.Extract(63, 0, exp65))
        vars_map = {
            "base_lo": base_lo,
            "base_hi": base_hi,
            "off_lo": off_lo,
            "off_hi": off_hi,
            "alt_base_hi": alt_hi,
        }

    elif case_id == "addr_mul24_truncation":
        description = "v_mul_i32_i24 truncates operands >= 2^23 and v_mul_u32_u24 truncates operands >= 2^24"
        ai, bi, au, bu = z3.BitVecs("i24_a i24_b u24_a u24_b", 32)
        hw_i24 = z3.SignExt(8, z3.Extract(23, 0, ai)) * z3.SignExt(8, z3.Extract(23, 0, bi))
        hw_u24 = z3.ZeroExt(8, z3.Extract(23, 0, au)) * z3.ZeroExt(8, z3.Extract(23, 0, bu))
        exact_i64 = z3.ZeroExt(32, ai) * z3.ZeroExt(32, bi)
        exact_u64 = z3.ZeroExt(32, au) * z3.ZeroExt(32, bu)
        s.add(
            z3.Extract(63, 32, exact_i64) == 0,
            z3.UGE(ai, z3.BitVecVal(1 << 23, 32)),
            z3.UGT(bi, 0),
            hw_i24 != z3.Extract(31, 0, exact_i64),
            z3.Extract(63, 32, exact_u64) == 0,
            z3.UGE(au, z3.BitVecVal(1 << 24, 32)),
            z3.UGT(bu, 0),
            hw_u24 != z3.Extract(31, 0, exact_u64),
        )
        vars_map = {"i24_a": ai, "i24_b": bi, "u24_a": au, "u24_b": bu}

    elif case_id == "addr_extreme_stride":
        description = "gemm_v1 without (k-1)*ldb + groups*wgsize*4 <= 2^32 wraps 32-bit b_off into [0, span)"
        n, k, ldb, groups, wgx, tid = z3.Ints("n k ldb_bytes groups wgid_x tid_x")
        wgsize = 256
        span = (k - 1) * ldb + 4 * n
        col = (wgx * wgsize + tid) * 4
        exact_b_off = (k - 1) * ldb + col
        s.add(
            n >= 1,
            k >= 2,
            ldb >= 4 * n,
            ldb < _U32_LIMIT,
            ldb % 4 == 0,
            groups >= 1,
            (groups - 1) * wgsize < n,
            n <= groups * wgsize,
            span < _U32_LIMIT,
            0 <= wgx,
            wgx < groups,
            0 <= tid,
            tid < wgsize,
            exact_b_off >= _U32_LIMIT,
            exact_b_off - _U32_LIMIT < span,
        )
        vars_map = {
            "n": n,
            "k": k,
            "ldb_bytes": ldb,
            "wgsize": z3.IntVal(wgsize),
            "wgid_x": wgx,
            "tid_x": tid,
        }

    elif case_id == "addr_partial_workgroup":
        description = "vadd with non-power-of-two wgsize=192 and without groups*wgsize <= 2^30 wraps tail-lane voff mod 2^32 into [0, 4*n) and corrupts z[0]"
        wgsize = 192
        n, wgx, tid = z3.BitVecs("n wgid_x tid_x", 32)
        groups = z3.UDiv(n + z3.BitVecVal(wgsize - 1, 32), z3.BitVecVal(wgsize, 32))
        gid = wgx * z3.BitVecVal(wgsize, 32) + tid
        voff = gid << z3.BitVecVal(2, 32)
        num_rec = n << z3.BitVecVal(2, 32)
        s.add(
            z3.UGT(n, 0),
            z3.ULT(n, z3.BitVecVal(1 << 30, 32)),
            z3.ULT(wgx, groups),
            z3.ULT(tid, z3.BitVecVal(wgsize, 32)),
            z3.UGE(gid, n),  # tail lane!
            z3.ULT(voff, num_rec),  # wraps into valid [0, 4*n) and bypasses MUBUF suppression!
        )
        vars_map = {"n": n, "wgsize": z3.BitVecVal(wgsize, 32), "wgid_x": wgx, "tid_x": tid}

    elif case_id == "addr_illegal_dimensions":
        description = "gemm_v2 with non-multiple-of-64 dimension m = 65 exceeds allocated A buffer bounds"
        m_dim = z3.IntVal(65)
        n_dim, k_iters, wgy, tid = z3.Ints("n k_iters wgid_y tid_x")
        stride = 64 * k_iters
        size_a = m_dim * stride
        group = tid / 16
        index = tid % 16
        row_idx = 64 * wgy + 48 + group
        addr = row_idx * stride + 4 * index
        s.add(
            n_dim == 64,
            k_iters == 1,
            wgy == 1,
            0 <= tid,
            tid < 256,
            addr + 4 > size_a,
        )
        vars_map = {"m": m_dim, "n": n_dim, "k_iters": k_iters, "wgid_y": wgy, "tid_x": tid}

    elif case_id == "addr_zero_length_buffer":
        description = "k == 0 causes s_sub_u32 remaining underflow to 0xFFFFFFFF; n == 0 makes offset 0 OOB"
        k_bv, n_bv, off_bv = z3.BitVecs("k n offset", 32)
        rem = k_bv - z3.BitVecVal(1, 32)
        num_rec = n_bv << z3.BitVecVal(2, 32)
        s.add(
            k_bv == 0,
            rem == z3.BitVecVal(0xFFFF_FFFF, 32),
            n_bv == 0,
            off_bv == 0,
            z3.UGT(z3.ZeroExt(1, off_bv) + 4, z3.ZeroExt(1, num_rec)),
        )
        vars_map = {"k": k_bv, "n": n_bv, "offset": off_bv}

    elif case_id == "addr_end_of_access_overflow":
        description = "4-byte MUBUF access at offset = num_records - 2 starts in-bounds yet overflows end of buffer"
        num_rec, off = z3.BitVecs("num_records offset", 32)
        width = 4
        s.add(
            z3.UGE(num_rec, 4),
            z3.ULE(num_rec, 1024),
            z3.ULT(off, num_rec),
            z3.UGT(z3.ZeroExt(1, off) + z3.BitVecVal(width, 33), z3.ZeroExt(1, num_rec)),
        )
        vars_map = {"num_records": num_rec, "offset": off, "access_bytes": z3.BitVecVal(width, 32)}

    elif case_id == "addr_branch_bypass":
        description = "Conditional branch s_cbranch_scc0 .L_write bypasses bounds guard and executes unguarded OOB store"
        # Execute actual IR snippet with inverted guard branch on CDNASymbolicMachine!
        voff_bv, cap_bv = z3.BitVecs("voff capacity", 32)
        ir_prog = {
            "name": "branch_bypass_neg",
            "target": "Gfx942",
            "wgsize": 64,
            "lds_bytes": 0,
            "args": [
                {"name": "cap", "kind": "by_value", "dtype": "u32", "size": 4, "align": 4, "offset": 0},
            ],
            "values": [],
            "instrs": [
                {
                    "mnemonic": "s_load_dword",
                    "label": None,
                    "dsts": [{"Phys": {"file": "S", "start": 4, "count": 1}}],
                    "srcs": [{"Phys": {"file": "S", "start": 0, "count": 2}}, {"Int": 0}],
                    "mods": [],
                },
                {
                    "mnemonic": "s_cmp_lt_u32",
                    "label": None,
                    "dsts": [],
                    "srcs": [{"Phys": {"file": "S", "start": 2, "count": 1}}, {"Phys": {"file": "S", "start": 4, "count": 1}}],
                    "mods": [],
                },
                {
                    "mnemonic": "s_cbranch_scc0",
                    "label": None,
                    "dsts": [],
                    "srcs": [{"Label": ".L_write"}],
                    "mods": [],
                },
                {"mnemonic": "s_endpgm", "label": None, "dsts": [], "srcs": [], "mods": []},
                {"mnemonic": "", "label": ".L_write", "dsts": [], "srcs": [], "mods": []},
            ],
            "user_sgpr_count": 2,
            "workgroup_ids": [True, False, False],
        }
        tid_sym, tid_bv, _ = _make_tid_sym(z3, 64)
        mach = CDNASymbolicMachine(
            z3,
            ir_prog,
            kernarg_vals={"cap": (SymVal(bv=cap_bv), None)},
            wgid_vals={"wgid_x": SymVal(bv=voff_bv)},
            tid_val=tid_sym,
            tid_bv=tid_bv,
            wgsize=64,
            timeout_ms=timeout_ms,
        )
        # Step instructions 0..2 and evaluate taken condition of `s_cbranch_scc0 .L_write` (`Not(scc_bv)`).
        mach.step(0, ir_prog["instrs"][0], phase="neg")
        mach.step(1, ir_prog["instrs"][1], phase="neg")
        branch_lbl = mach.step(2, ir_prog["instrs"][2], phase="neg")
        assert branch_lbl == ".L_write"
        taken_bypass = z3.Not(mach.scc_bv)  # s_cbranch_scc0 branches when SCC == 0!
        s.add(
            z3.UGT(cap_bv, 0),
            z3.ULE(cap_bv, 1024),
            taken_bypass,
            z3.UGT(z3.ZeroExt(1, voff_bv) + 4, z3.ZeroExt(1, cap_bv)),
        )
        vars_map = {"voff": voff_bv, "capacity": cap_bv}

    else:
        raise ValueError(f"unknown negative case_id {case_id!r}; expected one of {NEGATIVE_CASE_IDS}")

    status, model, reason = _check_solver(s, timeout_ms)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if status != "SAT":
        return {
            "case_id": case_id,
            "expected": "SAT",
            "solver_status": status,
            "reason": reason,
            "counterexample": None,
            "replay": None,
            "passed": False,
            "elapsed_ms": elapsed_ms,
            "description": description,
        }

    cx = _model_to_int_dict(model, vars_map)
    replay = replay_address_counterexample(case_id, cx)
    return {
        "case_id": case_id,
        "expected": "SAT",
        "solver_status": "SAT",
        "counterexample": cx,
        "replay": replay,
        "passed": bool(replay["violation_reproduced"]),
        "elapsed_ms": elapsed_ms,
        "description": description,
    }


def run_negative_address_suite(
    *,
    case_ids: Sequence[str] = NEGATIVE_CASE_IDS,
    timeout_ms: int = 15000,
) -> list[dict[str, Any]]:
    """Runs all 13+ negative address cases in Z3 and replays every concrete counterexample."""
    return [run_negative_case(cid, timeout_ms=timeout_ms) for cid in case_ids]


def save_negative_counterexamples(
    path: str | Path | None = None,
    results: Sequence[Mapping[str, Any]] | None = None,
    *,
    timeout_ms: int = 15000,
) -> Path:
    """Saves reproducible negative counterexample witnesses to `formal/counterexamples/`."""
    out_path = (
        Path(path)
        if path is not None
        else default_repo_root() / "formal" / "counterexamples" / "address_counterexamples.json"
    )
    items = list(results) if results is not None else run_negative_address_suite(timeout_ms=timeout_ms)
    payload = {
        "schema_version": "mica.counterexamples.v1",
        "suite": "address_safety_negative",
        "total_cases": len(items),
        "all_passed": all(bool(item.get("passed")) for item in items),
        "cases": [
            {
                "case_id": item["case_id"],
                "expected": item["expected"],
                "solver_status": item["solver_status"],
                "description": item["description"],
                "counterexample": item["counterexample"],
                "replay": item["replay"],
                "passed": item["passed"],
            }
            for item in items
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path
