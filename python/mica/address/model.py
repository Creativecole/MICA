"""Symbolic values, launch parameters and proof obligations shared by the address verifier."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


_U32_LIMIT = 1 << 32
_U64_LIMIT = 1 << 64
_U32_MASK = 0xFFFF_FFFF
_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF
_EXPECTED_RSRC3_FLAGS = 0x0002_0000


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


def _identify_buffer_for_srsrc(
    srsrc: Sequence[SymVal],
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
