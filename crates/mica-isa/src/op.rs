//! Canonical instruction table and architectural semantics for CDNA 3 & CDNA 4.
//!
//! Every instruction recognized by the compiler and auditor has an explicit entry
//! recording its execution unit, asynchronous wait counter, hardware hazard latency,
//! and static-audit traits. Unrecognized mnemonics are rejected explicitly rather
//! than guessed.

use serde::{Deserialize, Serialize};

use crate::target::Target;

/// Broad functional class of a CDNA instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpClass {
    /// Scalar ALU operation (`SOP1`, `SOP2`, `SOPK`, `SOPC`).
    Salu,
    /// Scalar memory load/store (`SMEM`).
    Smem,
    /// Vector memory load (`MUBUF`/`GLOBAL`/`FLAT` without `lds`).
    VmemLoad,
    /// Vector memory store or atomic (`MUBUF`/`GLOBAL`/`FLAT`).
    VmemStore,
    /// Direct global/buffer-to-LDS DMA load (`buffer_load_* ... lds`).
    VmemLdsDma,
    /// Scratch memory load (typically indicates register spill).
    ScratchLoad,
    /// Scratch memory store (typically indicates register spill).
    ScratchStore,
    /// Local Data Share (LDS) read (`ds_read*`).
    DsRead,
    /// Local Data Share (LDS) write (`ds_write*`).
    DsWrite,
    /// Vector ALU instruction (`VOP1`, `VOP2`, `VOP3`, `VOP3P`).
    Valu,
    /// Matrix Fused Multiply-Add (`v_mfma_*`).
    Mfma,
    /// Conditional or unconditional branch (`s_branch`, `s_cbranch_*`).
    Branch,
    /// Asynchronous counter wait (`s_waitcnt`).
    Wait,
    /// Workgroup barrier (`s_barrier`).
    Barrier,
    /// Explicit stall / wait-state padding (`s_nop`).
    Nop,
    /// Hardware shader-clock read (`s_memtime` / `s_memrealtime`).
    Clock,
    /// Kernel termination (`s_endpgm`).
    Endpgm,
}

/// Asynchronous hardware counter queue incremented by an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WaitQueue {
    /// Synchronous or non-queued instruction.
    None,
    /// Vector memory queue (`vmcnt`): global/buffer loads, stores, and VMEM-to-LDS DMAs.
    Vmcnt,
    /// LDS / scalar memory / message queue (`lgkmcnt`): `ds_read`, `ds_write`, `s_load_*`, `s_memtime`.
    Lgkmcnt,
    /// Export / GDS queue (`expcnt`).
    Expcnt,
}

/// Architectural properties of one canonical CDNA instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpSpec {
    /// Canonical lowercase mnemonic (without `_e32`/`_e64` encoding suffix).
    pub mnemonic: &'static str,
    /// Functional instruction class.
    pub class: OpClass,
    /// Asynchronous counter queue incremented on issue.
    pub queue: WaitQueue,
    /// Number of MFMA pass groups (0 for non-MFMA; 2/4/8/16 for CDNA MFMA shapes).
    pub mfma_passes: u8,
    /// Wait states required between this MFMA and a dependent VALU/DS/VMEM consumer.
    pub mfma_to_valu_states: u8,
    /// Wait states required between this MFMA and a dependent MFMA reading its accumulator as A/B.
    pub mfma_to_mfma_ab_states: u8,
    /// Wait states required between this MFMA and a dependent MFMA reading its accumulator as C.
    pub mfma_to_mfma_c_states: u8,
    /// True if instruction reads `m0` (subject to gfx9 SALU-to-M0 wait-state hazard).
    pub reads_m0: bool,
    /// True if instruction implicitly writes `scc`.
    pub writes_scc: bool,
    /// True if instruction implicitly reads `scc`.
    pub reads_scc: bool,
    /// True if this is a 32-bit multiply prone to >4 GiB byte-offset wraparound if unguarded.
    pub is_mul32: bool,
    /// True if this instruction is a rounding-toward-zero conversion that can introduce numerical bias.
    pub is_truncating_cvt: bool,
    /// True if instruction is only available on CDNA 4 (`gfx950`) and newer.
    pub gfx950_only: bool,
}

impl OpSpec {
    /// Waits for a dependent VALU, matrix A/B, or overlapping C respectively.
    /// CDNA3 (`gfx942`) and CDNA4 (`gfx950`) ISA "Manually Inserted Wait States" XDL rows.
    /// Leave SGEMM (`*_f32`) and unknown opcodes on the existing model until specified here.
    pub fn matrix_waits(&self, target: Target) -> (u32, u32, u32) {
        if target == Target::Gfx950 && self.is_mfma() && !self.mnemonic.ends_with("_f32") {
            match self.mfma_passes {
                4 => return (8, 8, 6),
                8 => return (12, 12, 10),
                _ => {}
            }
        }
        (
            self.mfma_to_valu_states.into(),
            self.mfma_to_mfma_ab_states.into(),
            self.mfma_to_mfma_c_states.into(),
        )
    }

    /// Returns true if the instruction is supported on `target`.
    pub const fn supported_on(self, target: Target) -> bool {
        !self.gfx950_only || matches!(target, Target::Gfx950)
    }

    /// True if this instruction is a matrix operation.
    pub const fn is_mfma(self) -> bool {
        matches!(self.class, OpClass::Mfma)
    }
}

const fn base_op(mnemonic: &'static str, class: OpClass, queue: WaitQueue) -> OpSpec {
    OpSpec {
        mnemonic,
        class,
        queue,
        mfma_passes: 0,
        mfma_to_valu_states: 0,
        mfma_to_mfma_ab_states: 0,
        mfma_to_mfma_c_states: 0,
        reads_m0: false,
        writes_scc: false,
        reads_scc: false,
        is_mul32: false,
        is_truncating_cvt: false,
        gfx950_only: false,
    }
}

const fn salu(mnemonic: &'static str, writes_scc: bool, reads_scc: bool, is_mul32: bool) -> OpSpec {
    OpSpec {
        writes_scc,
        reads_scc,
        is_mul32,
        ..base_op(mnemonic, OpClass::Salu, WaitQueue::None)
    }
}

const fn valu(mnemonic: &'static str, is_mul32: bool, is_truncating_cvt: bool) -> OpSpec {
    OpSpec {
        is_mul32,
        is_truncating_cvt,
        ..base_op(mnemonic, OpClass::Valu, WaitQueue::None)
    }
}

const fn mfma(
    mnemonic: &'static str,
    passes: u8,
    to_valu: u8,
    to_ab: u8,
    to_c: u8,
    gfx950_only: bool,
) -> OpSpec {
    OpSpec {
        mfma_passes: passes,
        mfma_to_valu_states: to_valu,
        mfma_to_mfma_ab_states: to_ab,
        mfma_to_mfma_c_states: to_c,
        gfx950_only,
        ..base_op(mnemonic, OpClass::Mfma, WaitQueue::None)
    }
}

const fn ds_op(mnemonic: &'static str, class: OpClass, gfx950_only: bool) -> OpSpec {
    OpSpec {
        gfx950_only,
        ..base_op(mnemonic, class, WaitQueue::Lgkmcnt)
    }
}

/// Complete table of canonical CDNA 3 & CDNA 4 instructions modeled by `mica`.
pub const OP_TABLE: &[OpSpec] = &[
    // --- Control flow, synchronization, timing ---
    base_op("s_nop", OpClass::Nop, WaitQueue::None),
    base_op("s_endpgm", OpClass::Endpgm, WaitQueue::None),
    base_op("s_barrier", OpClass::Barrier, WaitQueue::None),
    base_op("s_waitcnt", OpClass::Wait, WaitQueue::None),
    base_op("s_branch", OpClass::Branch, WaitQueue::None),
    OpSpec {
        reads_scc: true,
        ..base_op("s_cbranch_scc0", OpClass::Branch, WaitQueue::None)
    },
    OpSpec {
        reads_scc: true,
        ..base_op("s_cbranch_scc1", OpClass::Branch, WaitQueue::None)
    },
    base_op("s_cbranch_vccz", OpClass::Branch, WaitQueue::None),
    base_op("s_cbranch_vccnz", OpClass::Branch, WaitQueue::None),
    base_op("s_cbranch_execz", OpClass::Branch, WaitQueue::None),
    base_op("s_cbranch_execnz", OpClass::Branch, WaitQueue::None),
    base_op("s_memtime", OpClass::Clock, WaitQueue::Lgkmcnt),
    base_op("s_memrealtime", OpClass::Clock, WaitQueue::Lgkmcnt),
    base_op("s_setprio", OpClass::Salu, WaitQueue::None),
    base_op("s_sleep", OpClass::Salu, WaitQueue::None),
    base_op("s_clause", OpClass::Salu, WaitQueue::None),
    // --- Scalar ALU ---
    salu("s_mov_b32", false, false, false),
    salu("s_mov_b64", false, false, false),
    salu("s_movk_i32", false, false, false),
    salu("s_add_u32", true, false, false),
    salu("s_add_i32", true, false, false),
    salu("s_addc_u32", true, true, false),
    salu("s_sub_u32", true, false, false),
    salu("s_sub_i32", true, false, false),
    salu("s_subb_u32", true, true, false),
    salu("s_mul_i32", false, false, true),
    salu("s_mul_hi_u32", false, false, false),
    salu("s_mul_hi_i32", false, false, false),
    salu("s_lshl_b32", true, false, false),
    salu("s_lshr_b32", true, false, false),
    salu("s_ashr_i32", true, false, false),
    salu("s_and_b32", true, false, false),
    salu("s_and_b64", true, false, false),
    salu("s_or_b32", true, false, false),
    salu("s_or_b64", true, false, false),
    salu("s_xor_b32", true, false, false),
    salu("s_xor_b64", true, false, false),
    salu("s_andn2_b64", true, false, false),
    salu("s_orn2_b64", true, false, false),
    salu("s_and_saveexec_b64", true, false, false),
    salu("s_andn2_saveexec_b64", true, false, false),
    salu("s_cmp_lt_u32", true, false, false),
    salu("s_cmp_lt_i32", true, false, false),
    salu("s_cmp_le_u32", true, false, false),
    salu("s_cmp_le_i32", true, false, false),
    salu("s_cmp_gt_u32", true, false, false),
    salu("s_cmp_gt_i32", true, false, false),
    salu("s_cmp_ge_u32", true, false, false),
    salu("s_cmp_ge_i32", true, false, false),
    salu("s_cmp_eq_u32", true, false, false),
    salu("s_cmp_eq_i32", true, false, false),
    salu("s_cmp_lg_u32", true, false, false),
    salu("s_cmp_lg_i32", true, false, false),
    salu("s_cselect_b32", false, true, false),
    salu("s_cselect_b64", false, true, false),
    // --- Scalar Memory (SMEM -> lgkmcnt) ---
    base_op("s_load_dword", OpClass::Smem, WaitQueue::Lgkmcnt),
    base_op("s_load_dwordx2", OpClass::Smem, WaitQueue::Lgkmcnt),
    base_op("s_load_dwordx4", OpClass::Smem, WaitQueue::Lgkmcnt),
    base_op("s_load_dwordx8", OpClass::Smem, WaitQueue::Lgkmcnt),
    base_op("s_load_dwordx16", OpClass::Smem, WaitQueue::Lgkmcnt),
    // --- Vector Memory Loads / Stores / Atomics (VMEM -> vmcnt) ---
    base_op("global_load_dword", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("global_load_dwordx2", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("global_load_dwordx3", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("global_load_dwordx4", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("global_load_ushort", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("global_load_ubyte", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("global_store_dword", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("global_store_dwordx2", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("global_store_dwordx4", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("global_store_short", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("global_store_byte", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op(
        "global_atomic_add_f32",
        OpClass::VmemStore,
        WaitQueue::Vmcnt,
    ),
    base_op("buffer_load_dword", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_load_dwordx2", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_load_dwordx3", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_load_dwordx4", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_load_ushort", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_load_sshort", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_load_ubyte", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_load_sbyte", OpClass::VmemLoad, WaitQueue::Vmcnt),
    base_op("buffer_store_dword", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("buffer_store_dwordx2", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("buffer_store_dwordx4", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("buffer_store_short", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op("buffer_store_byte", OpClass::VmemStore, WaitQueue::Vmcnt),
    base_op(
        "buffer_atomic_add_f32",
        OpClass::VmemStore,
        WaitQueue::Vmcnt,
    ),
    // Explicit VMEM-to-LDS DMA pseudo-names (and modifier-promoted buffer_load ... lds).
    OpSpec {
        reads_m0: true,
        ..base_op(
            "buffer_load_dword_lds",
            OpClass::VmemLdsDma,
            WaitQueue::Vmcnt,
        )
    },
    OpSpec {
        reads_m0: true,
        gfx950_only: true,
        ..base_op(
            "buffer_load_dwordx4_lds",
            OpClass::VmemLdsDma,
            WaitQueue::Vmcnt,
        )
    },
    OpSpec {
        reads_m0: true,
        ..base_op(
            "global_load_lds_dword",
            OpClass::VmemLdsDma,
            WaitQueue::Vmcnt,
        )
    },
    OpSpec {
        reads_m0: true,
        gfx950_only: true,
        ..base_op(
            "global_load_lds_dwordx4",
            OpClass::VmemLdsDma,
            WaitQueue::Vmcnt,
        )
    },
    // --- Scratch Memory (register spill indicators) ---
    base_op("scratch_load_dword", OpClass::ScratchLoad, WaitQueue::Vmcnt),
    base_op(
        "scratch_load_dwordx2",
        OpClass::ScratchLoad,
        WaitQueue::Vmcnt,
    ),
    base_op(
        "scratch_load_dwordx4",
        OpClass::ScratchLoad,
        WaitQueue::Vmcnt,
    ),
    base_op(
        "scratch_store_dword",
        OpClass::ScratchStore,
        WaitQueue::Vmcnt,
    ),
    base_op(
        "scratch_store_dwordx2",
        OpClass::ScratchStore,
        WaitQueue::Vmcnt,
    ),
    base_op(
        "scratch_store_dwordx4",
        OpClass::ScratchStore,
        WaitQueue::Vmcnt,
    ),
    // --- LDS Operations (DS -> lgkmcnt) ---
    // Wave-local gather uses the DS pipeline and its result waits on LGKM.
    ds_op("ds_bpermute_b32", OpClass::DsRead, false),
    ds_op("ds_read_b32", OpClass::DsRead, false),
    ds_op("ds_read_b64", OpClass::DsRead, false),
    ds_op("ds_read_b128", OpClass::DsRead, false),
    ds_op("ds_read2_b32", OpClass::DsRead, false),
    ds_op("ds_read2_b64", OpClass::DsRead, false),
    ds_op("ds_read_b64_tr_b16", OpClass::DsRead, true),
    ds_op("ds_read_b64_tr_b8", OpClass::DsRead, true),
    ds_op("ds_read_b96_tr_b6", OpClass::DsRead, true),
    ds_op("ds_write_b32", OpClass::DsWrite, false),
    ds_op("ds_write_b64", OpClass::DsWrite, false),
    ds_op("ds_write_b128", OpClass::DsWrite, false),
    ds_op("ds_write2_b32", OpClass::DsWrite, false),
    ds_op("ds_write2_b64", OpClass::DsWrite, false),
    ds_op("ds_add_u32", OpClass::DsWrite, false),
    ds_op("ds_add_f32", OpClass::DsWrite, false),
    ds_op("ds_min_f32", OpClass::DsWrite, false),
    ds_op("ds_max_f32", OpClass::DsWrite, false),
    // --- Vector ALU & Conversions ---
    valu("v_mov_b32", false, false),
    valu("v_accvgpr_read", false, false),
    valu("v_accvgpr_read_b32", false, false),
    valu("v_accvgpr_write", false, false),
    valu("v_accvgpr_write_b32", false, false),
    valu("v_add_u32", false, false),
    valu("v_add_co_u32", false, false),
    valu("v_addc_co_u32", false, false),
    valu("v_sub_u32", false, false),
    valu("v_subrev_u32", false, false),
    valu("v_add_f32", false, false),
    valu("v_sub_f32", false, false),
    valu("v_subrev_f32", false, false),
    valu("v_mul_f32", false, false),
    valu("v_fma_f32", false, false),
    valu("v_fmac_f32", false, false),
    valu("v_max_f32", false, false),
    valu("v_min_f32", false, false),
    valu("v_min3_f32", false, false),
    valu("v_max3_f32", false, false),
    valu("v_med3_f32", false, false),
    valu("v_floor_f32", false, false),
    valu("v_ceil_f32", false, false),
    valu("v_trunc_f32", false, false),
    valu("v_sqrt_f32", false, false),
    valu("v_sin_f32", false, false),
    valu("v_cos_f32", false, false),
    valu("v_rcp_f32", false, false),
    valu("v_rsq_f32", false, false),
    valu("v_exp_f32", false, false),
    valu("v_log_f32", false, false),
    valu("v_pk_add_f16", false, false),
    valu("v_pk_mul_f16", false, false),
    valu("v_pk_fma_f16", false, false),
    valu("v_pk_add_f32", false, false),
    valu("v_pk_mul_f32", false, false),
    valu("v_pk_fma_f32", false, false),
    valu("v_mul_lo_u32", true, false),
    valu("v_mul_hi_u32", false, false),
    valu("v_mul_u32_u24", true, false),
    valu("v_mul_i32_i24", true, false),
    valu("v_mad_u32_u24", true, false),
    valu("v_mad_u64_u32", false, false),
    valu("v_lshlrev_b32", false, false),
    valu("v_lshrrev_b32", false, false),
    valu("v_ashrrev_i32", false, false),
    valu("v_lshl_add_u32", false, false),
    valu("v_lshl_or_b32", false, false),
    valu("v_and_or_b32", false, false),
    valu("v_add3_u32", false, false),
    valu("v_and_b32", false, false),
    valu("v_or_b32", false, false),
    valu("v_xor_b32", false, false),
    valu("v_perm_b32", false, false),
    valu("v_bfe_u32", false, false),
    valu("v_bfe_i32", false, false),
    valu("v_bfi_b32", false, false),
    valu("v_mbcnt_lo_u32_b32", false, false),
    valu("v_mbcnt_hi_u32_b32", false, false),
    valu("v_ffbl_b32", false, false),
    valu("v_cndmask_b32", false, false),
    valu("v_cmp_lt_u32", false, false),
    valu("v_cmp_lt_i32", false, false),
    valu("v_cmp_le_u32", false, false),
    valu("v_cmp_le_i32", false, false),
    valu("v_cmp_gt_u32", false, false),
    valu("v_cmp_gt_i32", false, false),
    valu("v_cmp_ge_u32", false, false),
    valu("v_cmp_ge_i32", false, false),
    valu("v_cmp_eq_u32", false, false),
    valu("v_cmp_eq_i32", false, false),
    valu("v_cmp_ne_u32", false, false),
    valu("v_cmp_ne_i32", false, false),
    valu("v_cmp_lt_f32", false, false),
    valu("v_cmp_le_f32", false, false),
    valu("v_cmp_gt_f32", false, false),
    valu("v_cmp_ge_f32", false, false),
    valu("v_cmp_eq_f32", false, false),
    valu("v_cmp_neq_f32", false, false),
    valu("v_readfirstlane_b32", false, false),
    valu("v_readlane_b32", false, false),
    valu("v_writelane_b32", false, false),
    valu("v_cvt_f32_i32", false, false),
    valu("v_cvt_f32_u32", false, false),
    valu("v_cvt_f32_f16", false, false),
    valu("v_cvt_f16_f32", false, false),
    valu("v_cvt_i32_f32", false, true),
    valu("v_rndne_f32", false, false),
    valu("v_cvt_pkrtz_f16_f32", false, true),
    OpSpec {
        gfx950_only: true,
        ..valu("v_cvt_pk_f16_f32", false, false)
    },
    OpSpec {
        gfx950_only: true,
        ..valu("v_cvt_pk_bf16_f32", false, false)
    },
    valu("v_cvt_pk_fp8_f32", false, false),
    valu("v_cvt_pk_bf8_f32", false, false),
    valu("v_add_lshl_u32", false, false),
    // --- Matrix FMA (CDNA 3 & CDNA 4 XDLOPs) ---
    // Base wait-state latencies follow CDNA3 (gfx942) ISA Table "Manually Inserted Wait States":
    // 4-pass: 7 states to VALU, 7 states to dependent MFMA A/B, 5 states to overlapping C.
    // 8-pass: 11 states to VALU, 11 states to dependent MFMA A/B, 9 states to overlapping C.
    // `matrix_waits(Target::Gfx950)` promotes non-FP32 XDL forms to (8, 8, 6) / (12, 12, 10).
    mfma("v_mfma_f32_16x16x16_bf16", 4, 7, 7, 5, false),
    mfma("v_mfma_f32_16x16x16_f16", 4, 7, 7, 5, false),
    mfma("v_mfma_f32_32x32x8_bf16", 8, 11, 11, 9, false),
    mfma("v_mfma_f32_32x32x8_f16", 8, 11, 11, 9, false),
    mfma("v_mfma_f32_16x16x32_fp8_fp8", 4, 7, 7, 5, false),
    mfma("v_mfma_f32_16x16x32_fp8_bf8", 4, 7, 7, 5, false),
    mfma("v_mfma_f32_16x16x32_bf8_fp8", 4, 7, 7, 5, false),
    mfma("v_mfma_f32_16x16x32_bf8_bf8", 4, 7, 7, 5, false),
    mfma("v_mfma_f32_32x32x16_fp8_fp8", 8, 11, 11, 9, false),
    mfma("v_mfma_f32_32x32x16_fp8_bf8", 8, 11, 11, 9, false),
    mfma("v_mfma_f32_32x32x16_bf8_fp8", 8, 11, 11, 9, false),
    mfma("v_mfma_f32_32x32x16_bf8_bf8", 8, 11, 11, 9, false),
    mfma("v_mfma_i32_16x16x32_i8", 4, 7, 7, 5, false),
    mfma("v_mfma_i32_32x32x16_i8", 8, 11, 11, 9, false),
    mfma("v_mfma_f32_16x16x4_f32", 4, 5, 4, 2, false),
    // CDNA 4 doubled-K & MX-scaled MFMA forms:
    mfma("v_mfma_f32_16x16x32_f16", 4, 7, 7, 5, true),
    mfma("v_mfma_f32_32x32x16_f16", 8, 11, 11, 9, true),
    mfma("v_mfma_f32_16x16x32_bf16", 4, 7, 7, 5, true),
    mfma("v_mfma_f32_32x32x16_bf16", 8, 11, 11, 9, true),
    mfma("v_mfma_f32_16x16x128_f8f6f4", 4, 7, 7, 5, true),
    mfma("v_mfma_f32_32x32x64_f8f6f4", 8, 11, 11, 9, true),
    mfma("v_mfma_scale_f32_16x16x128_f8f6f4", 4, 7, 7, 5, true),
    mfma("v_mfma_scale_f32_32x32x64_f8f6f4", 8, 11, 11, 9, true),
];

/// Strips standard AMDGCN encoding suffixes (`_e32`, `_e64`, `_dpp`, `_sdwa`) to canonicalize a mnemonic.
pub fn normalize_mnemonic(raw: &str) -> &str {
    let s = raw.trim();
    for suffix in ["_e32", "_e64", "_dpp", "_sdwa"] {
        if let Some(base) = s.strip_suffix(suffix) {
            return base;
        }
    }
    s
}

/// Returns whether a raw mnemonic string uses DPP encoding (`*_dpp`).
pub fn is_dpp_mnemonic(raw: &str) -> bool {
    raw.trim().ends_with("_dpp")
}

fn op_table_map() -> &'static std::collections::HashMap<&'static str, &'static OpSpec> {
    static MAP: std::sync::OnceLock<std::collections::HashMap<&'static str, &'static OpSpec>> =
        std::sync::OnceLock::new();
    MAP.get_or_init(|| OP_TABLE.iter().map(|spec| (spec.mnemonic, spec)).collect())
}

/// Looks up an instruction specification by mnemonic (case-insensitive, stripping `_e32`/`_e64`/`_dpp`).
///
/// When `has_lds_mod` is true on a `buffer_load_*` or `global_load_*` instruction,
/// promotes the lookup to the corresponding VMEM-to-LDS DMA entry so `m0` hazard
/// tracking and `vmcnt` semantics apply accurately.
pub fn lookup_op(raw_mnemonic: &str, has_lds_mod: bool) -> Option<&'static OpSpec> {
    let trimmed = raw_mnemonic.trim();
    let lower: std::borrow::Cow<'_, str> = if trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
        std::borrow::Cow::Owned(trimmed.to_ascii_lowercase())
    } else {
        std::borrow::Cow::Borrowed(trimmed)
    };
    let norm = normalize_mnemonic(&lower);
    let table = op_table_map();
    if has_lds_mod {
        if norm == "buffer_load_dword" || norm == "buffer_load_ushort" {
            return table.get("buffer_load_dword_lds").copied();
        }
        if norm == "buffer_load_dwordx4" || norm == "buffer_load_dwordx3" {
            return table.get("buffer_load_dwordx4_lds").copied();
        }
        if norm == "global_load_dword" || norm == "global_load_lds_dword" {
            return table.get("global_load_lds_dword").copied();
        }
        if norm == "global_load_dwordx4" || norm == "global_load_lds_dwordx4" {
            return table.get("global_load_lds_dwordx4").copied();
        }
    }
    if let Some(&exact) = table.get(norm) {
        // An exact load entry must not hide a modifier-directed LDS destination.
        if has_lds_mod && matches!(exact.class, OpClass::VmemLoad | OpClass::ScratchLoad) {
            return Some(classify_xml_mnemonic(norm, true));
        }
        return Some(exact);
    }

    // Fallback for any official CDNA 3 / CDNA 4 ISA instruction present in the embedded
    // AMD XML tables so full-binary decoding classifies every instruction accurately
    // while still refusing unknown/non-ISA mnemonics.
    if crate::table::is_known_isa_mnemonic(norm) {
        return Some(classify_xml_mnemonic(norm, has_lds_mod));
    }
    None
}

fn classify_xml_mnemonic(norm: &str, has_lds_mod: bool) -> &'static OpSpec {
    static FALLBACK_DS_READ: OpSpec = ds_op("<ds_read>", OpClass::DsRead, false);
    static FALLBACK_DS_READ_950: OpSpec = ds_op("<ds_read_gfx950>", OpClass::DsRead, true);
    static FALLBACK_DS_WRITE: OpSpec = ds_op("<ds_write>", OpClass::DsWrite, false);
    static FALLBACK_DS_WRITE_950: OpSpec = ds_op("<ds_write_gfx950>", OpClass::DsWrite, true);
    static FALLBACK_VMEM_LOAD: OpSpec = base_op("<vmem_load>", OpClass::VmemLoad, WaitQueue::Vmcnt);
    static FALLBACK_VMEM_STORE: OpSpec =
        base_op("<vmem_store>", OpClass::VmemStore, WaitQueue::Vmcnt);
    static FALLBACK_VMEM_LDS_DMA: OpSpec = OpSpec {
        reads_m0: true,
        ..base_op("<vmem_lds_dma>", OpClass::VmemLdsDma, WaitQueue::Vmcnt)
    };
    static FALLBACK_SCRATCH_LOAD: OpSpec =
        base_op("<scratch_load>", OpClass::ScratchLoad, WaitQueue::Vmcnt);
    static FALLBACK_SCRATCH_STORE: OpSpec =
        base_op("<scratch_store>", OpClass::ScratchStore, WaitQueue::Vmcnt);
    static FALLBACK_SMEM: OpSpec = base_op("<smem>", OpClass::Smem, WaitQueue::Lgkmcnt);
    static FALLBACK_MFMA_2: OpSpec = mfma("<mfma_2p>", 2, 5, 5, 3, false);
    static FALLBACK_MFMA_4: OpSpec = mfma("<mfma_4p>", 4, 7, 7, 5, false);
    static FALLBACK_MFMA_8: OpSpec = mfma("<mfma_8p>", 8, 11, 11, 9, false);
    static FALLBACK_MFMA_4_950: OpSpec = mfma("<mfma_4p_950>", 4, 7, 7, 5, true);
    static FALLBACK_MFMA_8_950: OpSpec = mfma("<mfma_8p_950>", 8, 11, 11, 9, true);
    static FALLBACK_BRANCH: OpSpec = base_op("<branch>", OpClass::Branch, WaitQueue::None);
    static FALLBACK_ENDPGM: OpSpec = base_op("<endpgm>", OpClass::Endpgm, WaitQueue::None);
    static FALLBACK_SALU: OpSpec = salu("<salu>", false, false, false);
    static FALLBACK_SALU_MUL32: OpSpec = salu("<salu_mul32>", false, false, true);
    static FALLBACK_VALU: OpSpec = valu("<valu>", false, false);
    static FALLBACK_VALU_TRUNC: OpSpec = valu("<valu_trunc>", false, true);

    static FALLBACK_DS_WRITE_M0: OpSpec = OpSpec {
        reads_m0: true,
        ..ds_op("<ds_write_m0>", OpClass::DsWrite, false)
    };
    static FALLBACK_SENDMSG: OpSpec = OpSpec {
        reads_m0: true,
        ..base_op("<sendmsg>", OpClass::Salu, WaitQueue::Lgkmcnt)
    };
    static FALLBACK_MFMA_16: OpSpec = mfma("<mfma_16p>", 16, 19, 19, 17, false);
    static FALLBACK_MFMA_16_950: OpSpec = mfma("<mfma_16p_950>", 16, 20, 20, 18, true);

    let is_950_only = crate::table::is_gfx950_only_mnemonic(norm);

    if norm.starts_with("ds_") {
        if norm.starts_with("ds_gws_")
            || matches!(norm, "ds_append" | "ds_consume" | "ds_ordered_count")
        {
            return &FALLBACK_DS_WRITE_M0;
        }
        let is_read_only = norm.starts_with("ds_read")
            || matches!(
                norm,
                "ds_bpermute_b32" | "ds_permute_b32" | "ds_swizzle_b32" | "ds_nop"
            );
        return match (is_read_only, is_950_only) {
            (true, true) => &FALLBACK_DS_READ_950,
            (true, false) => &FALLBACK_DS_READ,
            (false, true) => &FALLBACK_DS_WRITE_950,
            (false, false) => &FALLBACK_DS_WRITE,
        };
    }
    if norm.starts_with("scratch_load") {
        if has_lds_mod || norm.contains("_lds") {
            return &FALLBACK_VMEM_LDS_DMA;
        }
        return &FALLBACK_SCRATCH_LOAD;
    }
    if norm.starts_with("scratch_store") || norm.starts_with("scratch_") {
        return &FALLBACK_SCRATCH_STORE;
    }
    if norm.starts_with("buffer_load")
        || norm.starts_with("global_load")
        || norm.starts_with("flat_load")
        || norm.starts_with("tbuffer_load")
    {
        if has_lds_mod || norm.contains("_lds") {
            return &FALLBACK_VMEM_LDS_DMA;
        }
        return &FALLBACK_VMEM_LOAD;
    }
    if norm.starts_with("buffer_")
        || norm.starts_with("global_")
        || norm.starts_with("flat_")
        || norm.starts_with("tbuffer_")
    {
        return &FALLBACK_VMEM_STORE;
    }
    if norm.starts_with("s_load_")
        || norm.starts_with("s_buffer_load_")
        || norm.starts_with("s_store_")
        || norm.starts_with("s_buffer_store_")
        || norm.starts_with("s_atomic_")
        || norm.starts_with("s_buffer_atomic_")
        || norm.starts_with("s_scratch_load_")
        || norm.starts_with("s_scratch_store_")
        || norm.starts_with("s_dcache_")
        || norm.starts_with("s_atc_probe")
        || norm.starts_with("s_mem")
    {
        return &FALLBACK_SMEM;
    }
    if norm.starts_with("v_mfma_") || norm.starts_with("v_smfmac_") {
        let is_2pass = norm.contains("_4x4x4_16b_") || norm.contains("_4x4x1_16b_");
        let is_16pass = norm.contains("_32x32x1_2b_")
            || norm.contains("_32x32x4_2b_")
            || norm.contains("_32x32x2_f32")
            || norm.contains("_32x32x1_f32");
        let is_8pass = !is_16pass && norm.contains("_32x32x");
        if is_2pass {
            return &FALLBACK_MFMA_2;
        }
        return match (is_16pass, is_8pass, is_950_only) {
            (true, _, true) => &FALLBACK_MFMA_16_950,
            (true, _, false) => &FALLBACK_MFMA_16,
            (false, true, true) => &FALLBACK_MFMA_8_950,
            (false, true, false) => &FALLBACK_MFMA_8,
            (false, false, true) => &FALLBACK_MFMA_4_950,
            (false, false, false) => &FALLBACK_MFMA_4,
        };
    }
    if norm.starts_with("s_sendmsg") {
        return &FALLBACK_SENDMSG;
    }
    if norm.starts_with("s_cbranch_")
        || norm == "s_branch"
        || norm.starts_with("s_setpc_")
        || norm.starts_with("s_swappc_")
        || norm.starts_with("s_call_")
    {
        return &FALLBACK_BRANCH;
    }
    if norm.starts_with("s_endpgm") {
        return &FALLBACK_ENDPGM;
    }
    if norm.starts_with("s_") {
        if norm.starts_with("s_mulk_i32") {
            return &FALLBACK_SALU_MUL32;
        }
        return &FALLBACK_SALU;
    }
    if norm.starts_with("v_cvt_pkrtz_") {
        return &FALLBACK_VALU_TRUNC;
    }
    &FALLBACK_VALU
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_load_with_lds_mod_promotes_to_dma() {
        let normal = lookup_op("buffer_load_dwordx4", false).unwrap();
        assert_eq!(normal.class, OpClass::VmemLoad);
        assert!(!normal.reads_m0);
        assert_eq!(normal.queue, WaitQueue::Vmcnt);

        let dma = lookup_op("buffer_load_dwordx4", true).unwrap();
        assert_eq!(dma.class, OpClass::VmemLdsDma);
        assert!(dma.reads_m0);
        assert_eq!(dma.queue, WaitQueue::Vmcnt);

        let scratch_dma = lookup_op("scratch_load_lds_dword", false).unwrap();
        assert_eq!(scratch_dma.class, OpClass::VmemLdsDma);
        assert!(scratch_dma.reads_m0);
        assert_eq!(scratch_dma.queue, WaitQueue::Vmcnt);
    }

    #[test]
    fn dpp_and_e32_suffixes_normalize() {
        assert!(is_dpp_mnemonic("v_mov_b32_dpp"));
        assert_eq!(
            lookup_op("v_mov_b32_dpp", false).unwrap().mnemonic,
            "v_mov_b32"
        );
        assert_eq!(
            lookup_op("v_lshrrev_b32_e32", false).unwrap().mnemonic,
            "v_lshrrev_b32"
        );
    }

    #[test]
    fn target_gating_for_cdna4_ops() {
        let op = lookup_op("v_mfma_f32_16x16x128_f8f6f4", false).unwrap();
        assert!(!op.supported_on(Target::Gfx942));
        assert!(op.supported_on(Target::Gfx950));
    }

    #[test]
    fn mfma_wait_states_match_cdna3_and_cdna4() {
        for name in [
            "v_mfma_f32_16x16x16_bf16",
            "v_mfma_f32_16x16x32_fp8_fp8",
            "v_mfma_i32_16x16x32_i8",
        ] {
            let op = lookup_op(name, false).unwrap();
            assert_eq!(op.matrix_waits(Target::Gfx942), (7, 7, 5), "{name}");
            assert_eq!(op.matrix_waits(Target::Gfx950), (8, 8, 6), "{name}");
        }
        for name in [
            "v_mfma_f32_32x32x8_bf16",
            "v_mfma_f32_32x32x16_fp8_fp8",
            "v_mfma_i32_32x32x16_i8",
        ] {
            let op = lookup_op(name, false).unwrap();
            assert_eq!(op.matrix_waits(Target::Gfx942), (11, 11, 9), "{name}");
            assert_eq!(op.matrix_waits(Target::Gfx950), (12, 12, 10), "{name}");
        }
        let sgemm = lookup_op("v_mfma_f32_16x16x4_f32", false).unwrap();
        assert_eq!(sgemm.matrix_waits(Target::Gfx942), (5, 4, 2));
        assert_eq!(sgemm.matrix_waits(Target::Gfx950), (5, 4, 2));
        let m2 = lookup_op("v_mfma_f32_4x4x4_16b_bf16", false).unwrap();
        assert_eq!(m2.mfma_passes, 2);
        assert_eq!(m2.matrix_waits(Target::Gfx942), (5, 5, 3));
        assert_eq!(m2.matrix_waits(Target::Gfx950), (5, 5, 3));
    }

    #[test]
    fn ds_mutating_and_smem_ops_classify_accurately() {
        for name in [
            "ds_sub_u32",
            "ds_add_rtn_u32",
            "ds_append",
            "ds_gws_barrier",
        ] {
            let op = lookup_op(name, false).unwrap();
            assert_eq!(op.class, OpClass::DsWrite, "{name}");
            assert_eq!(op.queue, WaitQueue::Lgkmcnt, "{name}");
        }
        for name in ["ds_read_b32", "ds_bpermute_b32"] {
            assert_eq!(lookup_op(name, false).unwrap().class, OpClass::DsRead);
        }
        for name in [
            "s_buffer_atomic_add",
            "s_scratch_load_dword",
            "s_scratch_store_dword",
            "s_atc_probe",
        ] {
            let op = lookup_op(name, false).unwrap();
            assert_eq!(op.class, OpClass::Smem, "{name}");
            assert_eq!(op.queue, WaitQueue::Lgkmcnt, "{name}");
        }
    }
}
