//! Full explicit and implicit register read/write model for binary rewriting.

use mica_isa::{
    asm::{ParsedInstruction, ParsedOperand},
    lookup_op, OpClass,
};

use crate::waitcnt::{physical_rw_sets, PhysReg, PhysRegMask};

pub(crate) const SPEC_SCC: u8 = 1 << 0;
pub(crate) const SPEC_VCC: u8 = 1 << 1;
pub(crate) const SPEC_EXEC: u8 = 1 << 2;
pub(crate) const SPEC_M0: u8 = 1 << 3;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FullRw {
    pub(crate) reads: Vec<PhysReg>,
    pub(crate) writes: Vec<PhysReg>,
    pub(crate) read_mask: PhysRegMask,
    pub(crate) write_mask: PhysRegMask,
    pub(crate) spec_reads: u8,
    pub(crate) spec_writes: u8,
    pub(crate) is_fence: bool,
}

fn named_special(op: &ParsedOperand) -> u8 {
    let ParsedOperand::Named(name) = op else {
        return 0;
    };
    match name.as_str() {
        "scc" => SPEC_SCC,
        "vcc" | "vcc_lo" | "vcc_hi" => SPEC_VCC,
        "exec" | "exec_lo" | "exec_hi" => SPEC_EXEC,
        "m0" => SPEC_M0,
        _ => 0,
    }
}

fn writes_implicit_scc(mnem: &str) -> bool {
    mnem.starts_with("s_cmp_")
        || mnem.starts_with("s_cmpk_")
        || mnem.starts_with("s_bitcmp")
        || mnem.starts_with("s_and_saveexec_")
        || mnem.starts_with("s_andn2_saveexec_")
        || mnem.starts_with("s_or_saveexec_")
        || mnem.starts_with("s_xor_saveexec_")
        || matches!(
            mnem,
            "s_add_u32"
                | "s_add_i32"
                | "s_addk_i32"
                | "s_addc_u32"
                | "s_sub_u32"
                | "s_sub_i32"
                | "s_subb_u32"
                | "s_and_b32"
                | "s_and_b64"
                | "s_andn2_b32"
                | "s_andn2_b64"
                | "s_or_b32"
                | "s_or_b64"
                | "s_orn2_b32"
                | "s_orn2_b64"
                | "s_xor_b32"
                | "s_xor_b64"
                | "s_lshl_b32"
                | "s_lshl_b64"
                | "s_lshr_b32"
                | "s_lshr_b64"
                | "s_ashr_i32"
                | "s_ashr_i64"
                | "s_min_i32"
                | "s_min_u32"
                | "s_max_i32"
                | "s_max_u32"
                | "s_lshl1_add_u32"
                | "s_lshl2_add_u32"
                | "s_lshl3_add_u32"
                | "s_lshl4_add_u32"
        )
}

fn reads_implicit_scc(mnem: &str) -> bool {
    mnem.starts_with("s_addc_")
        || mnem.starts_with("s_subb_")
        || mnem.starts_with("s_cselect_")
        || mnem.starts_with("s_cmov_")
        || mnem.starts_with("s_cbranch_scc")
}

/// Computes explicit and implicit physical/special register accesses and fence flags.
pub(crate) fn full_rw(ins: &ParsedInstruction) -> FullRw {
    let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
    let class = spec.map(|s| s.class);
    let mnem = ins.mnemonic.as_str();
    let base = mnem
        .strip_suffix("_e64")
        .or_else(|| mnem.strip_suffix("_e32"))
        .unwrap_or(mnem);
    let (mut writes, mut reads) = physical_rw_sets(ins, class);
    // Keep swap & returning-atomic rw sets exact in case physical_rw_sets is queried standalone too.
    if matches!(
        base,
        "v_swap_b32" | "v_permlane16_swap_b32" | "v_permlane32_swap_b32"
    ) {
        for op in ins.operands.iter().take(2) {
            if let ParsedOperand::Reg { file, start, count } = op {
                for k in 0..*count {
                    let pr = PhysReg {
                        file: *file,
                        idx: start + k,
                    };
                    if !writes.contains(&pr) {
                        writes.push(pr);
                    }
                    if !reads.contains(&pr) {
                        reads.push(pr);
                    }
                }
            }
        }
    }

    let mut spec_reads = 0u8;
    let mut spec_writes = 0u8;

    let read_all_ops = mnem.starts_with("s_cmp_")
        || mnem.starts_with("s_cmpk_")
        || mnem.starts_with("s_bitcmp")
        || mnem.starts_with("s_setreg_")
        || mnem.starts_with("s_sendmsg")
        || mnem.starts_with("s_store_")
        || mnem.starts_with("s_buffer_store_")
        || mnem.starts_with("s_scratch_store_")
        || mnem.starts_with("s_atomic_")
        || mnem.starts_with("s_buffer_atomic_")
        || mnem.starts_with("s_dcache_")
        || mnem.starts_with("s_atc_probe")
        || matches!(
            class,
            Some(
                OpClass::VmemStore | OpClass::DsWrite | OpClass::ScratchStore | OpClass::VmemLdsDma
            )
        );
    let has_sdst_op1 = (mnem == "v_add_co_u32_e64" && ins.operands.len() == 4)
        || (mnem == "v_addc_co_u32_e64" && ins.operands.len() == 5)
        || (mnem == "v_sub_co_u32_e64" && ins.operands.len() == 4)
        || (mnem == "v_subb_co_u32_e64" && ins.operands.len() == 5);
    let is_rmw = mnem.starts_with("s_addk_")
        || mnem.starts_with("s_mulk_")
        || mnem.starts_with("s_cmov_")
        || mnem.starts_with("v_fmac_")
        || mnem.starts_with("v_mac_")
        || mnem.starts_with("v_pk_fmac_")
        || mnem.starts_with("v_dot")
        || mnem.starts_with("v_cvt_pk_fp8_")
        || mnem.starts_with("v_cvt_pk_bf8_")
        || base == "v_writelane_b32"
        || mnem.contains("_d16");

    for (idx, op) in ins.operands.iter().enumerate() {
        let mask = named_special(op);
        if mask == 0 {
            continue;
        }
        if read_all_ops {
            spec_reads |= mask;
        } else if idx == 0 {
            spec_writes |= mask;
            if is_rmw {
                spec_reads |= mask;
            }
        } else if idx == 1 && has_sdst_op1 {
            spec_writes |= mask;
        } else {
            spec_reads |= mask;
        }
    }

    if reads_implicit_scc(mnem) {
        spec_reads |= SPEC_SCC;
    }
    if writes_implicit_scc(mnem) {
        spec_writes |= SPEC_SCC;
    }

    // Implicit VCC accesses for VOP2/VOPC carry and select forms.
    let vop2_carry = matches!(base, "v_add_co_u32" | "v_sub_co_u32") && ins.operands.len() == 3;
    let vop2_carry_in =
        matches!(base, "v_addc_co_u32" | "v_subb_co_u32") && ins.operands.len() == 3;
    let vop2_cndmask = base == "v_cndmask_b32" && ins.operands.len() == 3;
    if vop2_carry {
        spec_writes |= SPEC_VCC;
    }
    if vop2_carry_in {
        spec_reads |= SPEC_VCC;
        spec_writes |= SPEC_VCC;
    }
    if vop2_cndmask || mnem.starts_with("s_cbranch_vcc") {
        spec_reads |= SPEC_VCC;
    }
    if mnem.starts_with("v_cmp_") && ins.operands.len() == 2 {
        spec_writes |= SPEC_VCC;
    }

    // Implicit EXEC accesses.
    if mnem.starts_with("v_cmpx_")
        || mnem.starts_with("s_and_saveexec_")
        || mnem.starts_with("s_andn2_saveexec_")
        || mnem.starts_with("s_or_saveexec_")
        || mnem.starts_with("s_xor_saveexec_")
    {
        spec_reads |= SPEC_EXEC;
        spec_writes |= SPEC_EXEC;
    }
    if mnem.starts_with("s_cbranch_exec")
        || matches!(
            class,
            Some(
                OpClass::Valu
                    | OpClass::Mfma
                    | OpClass::VmemLoad
                    | OpClass::VmemStore
                    | OpClass::VmemLdsDma
                    | OpClass::DsRead
                    | OpClass::DsWrite
                    | OpClass::ScratchLoad
                    | OpClass::ScratchStore
            )
        )
    {
        spec_reads |= SPEC_EXEC;
    }

    // Implicit M0 accesses.
    if matches!(
        class,
        Some(OpClass::VmemLdsDma | OpClass::DsRead | OpClass::DsWrite)
    ) || mnem.starts_with("s_sendmsg")
    {
        spec_reads |= SPEC_M0;
    }

    let is_fence = spec.is_none()
        || matches!(
            class,
            Some(
                OpClass::Branch | OpClass::Wait | OpClass::Barrier | OpClass::Nop | OpClass::Endpgm
            )
        )
        || mnem.starts_with("s_set_gpr_idx")
        || mnem.starts_with("s_setreg_")
        || mnem.starts_with("s_sendmsg")
        || matches!(
            mnem,
            "s_code_end"
                | "s_clause"
                | "s_setprio"
                | "s_sleep"
                | "s_trap"
                | "s_sethalt"
                | "s_setkill"
                | "buffer_inv"
                | "buffer_wbl2"
                | "s_icache_inv"
        )
        || mnem.starts_with("s_dcache_")
        || mnem.starts_with("s_atc_probe")
        || mnem.starts_with("ds_gws_")
        || base == "v_readlane_b32"
        || base == "v_writelane_b32"
        || mnem.starts_with("s_getpc_")
        || mnem.starts_with("s_setpc_")
        || mnem.starts_with("s_swappc_")
        || mnem.starts_with("s_call")
        || mnem.starts_with("s_rfe");

    let read_mask = PhysRegMask::from_slice(&reads);
    let write_mask = PhysRegMask::from_slice(&writes);
    FullRw {
        reads,
        writes,
        read_mask,
        write_mask,
        spec_reads,
        spec_writes,
        is_fence,
    }
}

/// Returns true if `src` writes any physical register read by `dst`.
#[inline]
pub(crate) fn has_raw_dep(src: &FullRw, dst: &FullRw) -> bool {
    src.write_mask.intersects(&dst.read_mask)
}

/// Returns true if reordering `a` and `b` would violate any register RAW/WAR/WAW hazard.
#[inline]
pub(crate) fn regs_conflict(a: &FullRw, b: &FullRw) -> bool {
    if ((a.spec_writes & b.spec_reads)
        | (a.spec_reads & b.spec_writes)
        | (a.spec_writes & b.spec_writes))
        != 0
    {
        return true;
    }
    a.write_mask.intersects(&b.read_mask)
        || a.write_mask.intersects(&b.write_mask)
        || a.read_mask.intersects(&b.write_mask)
}
