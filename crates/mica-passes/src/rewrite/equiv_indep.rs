//! Independent XML-backed dependency classifier for `equiv.rs`.
//!
//! Intentionally shares zero code or types with `rewrite::dep`, `rewrite::alias`, or
//! `waitcnt::physical_rw_sets` so optimizer bugs cannot simultaneously silence equivalence checks.

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile},
    lookup_isa_operand_dirs, lookup_op, OpClass, Target,
};

const IND_SCC: u8 = 1 << 0;
const IND_VCC: u8 = 1 << 1;
pub(super) const IND_EXEC: u8 = 1 << 2;
const IND_M0: u8 = 1 << 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct IndepRegMask {
    v: [u64; 4],
    a: [u64; 4],
    s: [u64; 2],
}

impl IndepRegMask {
    #[inline]
    pub(super) fn set_range(&mut self, file: RegFile, start: u16, count: u16) {
        for k in 0..count {
            let idx = usize::from(start) + usize::from(k);
            let word = idx / 64;
            let bit = 1u64 << (idx % 64);
            match file {
                RegFile::V if word < 4 => self.v[word] |= bit,
                RegFile::A if word < 4 => self.a[word] |= bit,
                RegFile::S if word < 2 => self.s[word] |= bit,
                _ => {}
            }
        }
    }

    #[inline]
    pub(super) fn has(&self, file: RegFile, idx: u16) -> bool {
        let i = usize::from(idx);
        let word = i / 64;
        let bit = 1u64 << (i % 64);
        match file {
            RegFile::V if word < 4 => (self.v[word] & bit) != 0,
            RegFile::A if word < 4 => (self.a[word] & bit) != 0,
            RegFile::S if word < 2 => (self.s[word] & bit) != 0,
            _ => false,
        }
    }

    #[inline]
    pub(super) fn intersects(&self, other: &Self) -> bool {
        ((self.v[0] & other.v[0])
            | (self.v[1] & other.v[1])
            | (self.v[2] & other.v[2])
            | (self.v[3] & other.v[3])
            | (self.a[0] & other.a[0])
            | (self.a[1] & other.a[1])
            | (self.a[2] & other.a[2])
            | (self.a[3] & other.a[3])
            | (self.s[0] & other.s[0])
            | (self.s[1] & other.s[1]))
            != 0
    }

    #[inline]
    pub(super) fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, b) in self.v.iter_mut().zip(&other.v) {
            let next = *a | *b;
            changed |= next != *a;
            *a = next;
        }
        for (a, b) in self.a.iter_mut().zip(&other.a) {
            let next = *a | *b;
            changed |= next != *a;
            *a = next;
        }
        for (a, b) in self.s.iter_mut().zip(&other.s) {
            let next = *a | *b;
            changed |= next != *a;
            *a = next;
        }
        changed
    }

    #[inline]
    pub(super) fn subtract(&mut self, other: &Self) {
        for (a, b) in self.v.iter_mut().zip(&other.v) {
            *a &= !*b;
        }
        for (a, b) in self.a.iter_mut().zip(&other.a) {
            *a &= !*b;
        }
        for (a, b) in self.s.iter_mut().zip(&other.s) {
            *a &= !*b;
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        (self.v[0]
            | self.v[1]
            | self.v[2]
            | self.v[3]
            | self.a[0]
            | self.a[1]
            | self.a[2]
            | self.a[3]
            | self.s[0]
            | self.s[1])
            == 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct IndepRw {
    pub(super) reads: IndepRegMask,
    pub(super) writes: IndepRegMask,
    pub(super) spec_reads: u8,
    pub(super) spec_writes: u8,
    pub(super) is_fence: bool,
}

impl IndepRw {
    #[inline]
    pub(super) fn conflicts_with(&self, other: &Self) -> bool {
        if ((self.spec_writes & other.spec_reads)
            | (self.spec_reads & other.spec_writes)
            | (self.spec_writes & other.spec_writes))
            != 0
        {
            return true;
        }
        self.writes.intersects(&other.reads)
            || self.writes.intersects(&other.writes)
            || self.reads.intersects(&other.writes)
    }
}

fn named_spec_bit(op: &ParsedOperand) -> u8 {
    let ParsedOperand::Named(name) = op else {
        return 0;
    };
    match name.strip_prefix("src_").unwrap_or(name) {
        "scc" => IND_SCC,
        "vcc" | "vcc_lo" | "vcc_hi" | "vccz" => IND_VCC,
        "exec" | "exec_lo" | "exec_hi" | "execz" => IND_EXEC,
        "m0" => IND_M0,
        _ => 0,
    }
}

fn record_operand(
    op: &ParsedOperand,
    is_in: bool,
    is_out: bool,
    reads: &mut IndepRegMask,
    writes: &mut IndepRegMask,
    spec_reads: &mut u8,
    spec_writes: &mut u8,
) {
    match op {
        ParsedOperand::Reg { file, start, count } => {
            if is_in {
                reads.set_range(*file, *start, *count);
            }
            if is_out {
                writes.set_range(*file, *start, *count);
            }
        }
        ParsedOperand::Named(_) => {
            let bit = named_spec_bit(op);
            if is_in {
                *spec_reads |= bit;
            }
            if is_out {
                *spec_writes |= bit;
            }
        }
        _ => {}
    }
}

pub(super) fn base_mnem(mnem: &str) -> &str {
    mnem.strip_suffix("_e64")
        .or_else(|| mnem.strip_suffix("_e32"))
        .or_else(|| mnem.strip_suffix("_dpp"))
        .or_else(|| mnem.strip_suffix("_sdwa"))
        .unwrap_or(mnem)
}

fn has_glc_mod(ins: &ParsedInstruction) -> bool {
    ins.mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "glc" || f == "sc0"))
}

fn is_salu_writes_scc(mnem: &str) -> bool {
    const EXACT: &[&str] = &[
        "s_add_u32",
        "s_add_i32",
        "s_addk_i32",
        "s_addc_u32",
        "s_sub_u32",
        "s_sub_i32",
        "s_subb_u32",
        "s_and_b32",
        "s_and_b64",
        "s_andn2_b32",
        "s_andn2_b64",
        "s_or_b32",
        "s_or_b64",
        "s_orn2_b32",
        "s_orn2_b64",
        "s_xor_b32",
        "s_xor_b64",
        "s_lshl_b32",
        "s_lshl_b64",
        "s_lshr_b32",
        "s_lshr_b64",
        "s_ashr_i32",
        "s_ashr_i64",
        "s_min_i32",
        "s_min_u32",
        "s_max_i32",
        "s_max_u32",
        "s_lshl1_add_u32",
        "s_lshl2_add_u32",
        "s_lshl3_add_u32",
        "s_lshl4_add_u32",
        "s_abs_i32",
        "s_absdiff_i32",
        "s_bfe_u32",
        "s_bfe_i32",
        "s_bfe_u64",
        "s_bfe_i64",
        "s_not_b32",
        "s_not_b64",
        "s_wqm_b32",
        "s_wqm_b64",
        "s_quadmask_b32",
        "s_quadmask_b64",
        "s_bcnt0_i32_b32",
        "s_bcnt0_i32_b64",
        "s_bcnt1_i32_b32",
        "s_bcnt1_i32_b64",
        "s_bitreplicate_b64_b32",
        "s_nand_b32",
        "s_nand_b64",
        "s_nor_b32",
        "s_nor_b64",
        "s_xnor_b32",
        "s_xnor_b64",
    ];
    mnem.starts_with("s_cmp_")
        || mnem.starts_with("s_cmpk_")
        || mnem.starts_with("s_bitcmp")
        || mnem.contains("_saveexec_")
        || mnem.contains("_wrexec_")
        || EXACT.contains(&mnem)
}

/// Independent XML-backed explicit/implicit register read/write and fence classifier.
pub(super) fn indep_rw(ins: &ParsedInstruction, target: Target) -> IndepRw {
    let mnem = ins.mnemonic.as_str();
    let base = base_mnem(mnem);
    let spec = lookup_op(mnem, ins.has_lds_mod());
    let class = spec.map(|s| s.class);

    let mut reads = IndepRegMask::default();
    let mut writes = IndepRegMask::default();
    let mut spec_reads = 0u8;
    let mut spec_writes = 0u8;
    let mut xml_matched = false;

    let is_lds_dma =
        ins.has_lds_mod() || mnem.contains("_lds_") || class == Some(OpClass::VmemLdsDma);

    if is_lds_dma {
        xml_matched = true;
        for op in &ins.operands {
            record_operand(
                op,
                true,
                false,
                &mut reads,
                &mut writes,
                &mut spec_reads,
                &mut spec_writes,
            );
        }
    } else if mnem.contains("_atomic_") && !has_glc_mod(ins) {
        // Non-returning global/flat/scratch/buffer atomics read all explicit operands (and in
        // buffer_atomic_* without glc, vdata is still input-only; global_atomic_* omits vdst).
        xml_matched = true;
        for op in &ins.operands {
            record_operand(
                op,
                true,
                false,
                &mut reads,
                &mut writes,
                &mut spec_reads,
                &mut spec_writes,
            );
        }
    } else if let Some(dirs) = lookup_isa_operand_dirs(target, mnem, ins.operands.len()) {
        xml_matched = true;
        for (idx, (op, dir)) in ins.operands.iter().zip(&dirs).enumerate() {
            let mut is_in = dir.input;
            let is_out = dir.output;
            // Conservative overlays for hardware semantics omitted by XML operand direction flags:
            // 1. `_d16` destination preserves the untouched 16-bit half (RMW).
            if is_out && idx == 0 && mnem.contains("_d16") {
                is_in = true;
            }
            // 2. Lane swap ops read & write both operands.
            if idx < 2
                && matches!(
                    base,
                    "v_swap_b32" | "v_permlane16_swap_b32" | "v_permlane32_swap_b32"
                )
            {
                is_in = true;
            }
            // 3. Buffer and scalar atomics reuse their input data register.
            if is_out
                && idx == 0
                && (mnem.starts_with("buffer_atomic_")
                    || mnem.starts_with("s_atomic_")
                    || mnem.starts_with("s_buffer_atomic_"))
                && has_glc_mod(ins)
            {
                is_in = true;
            }
            // Conditional writes and byte/lane inserts preserve part of the old destination.
            if is_out
                && idx == 0
                && (matches!(
                    base,
                    "s_addk_i32" | "s_mulk_i32" | "s_cmovk_i32" | "v_writelane_b32"
                ) || base.starts_with("s_bitset")
                    || base.starts_with("s_cmov_")
                    || base == "v_cvt_pkaccum_u8_f32"
                    || base.starts_with("v_smfmac_")
                    || ins.mods.iter().any(|m| matches!(m, mica_isa::asm::ParsedMod::KeyValue {key,value} if matches!(key.as_str(), "row_mask" | "bank_mask" | "bound_ctrl") || (key == "dst_unused" && value.eq_ignore_ascii_case("unused_preserve"))))
                    || base.starts_with("v_fmac_")
                    || base.starts_with("v_mac_")
                    || base.starts_with("v_pk_fmac_")
                    || base.starts_with("v_dot")
                    || base.starts_with("v_cvt_pk_fp8_")
                    || base.starts_with("v_cvt_pk_bf8_")
                    || base.starts_with("v_cvt_sr_fp8_")
                    || base.starts_with("v_cvt_sr_bf8_")
                    || base.starts_with("v_cvt_scalef32_sr_")
                    || mnem.ends_with("_dpp")
                    || mnem.ends_with("_sdwa"))
            {
                is_in = true;
            }
            record_operand(
                op,
                is_in,
                is_out,
                &mut reads,
                &mut writes,
                &mut spec_reads,
                &mut spec_writes,
            );
        }
    } else {
        // Explicit-VCC VOP2 spellings (e.g. `v_add_co_u32_e32 v0, vcc, v1, v2`, `v_cndmask_b32_e32 v0, v1, v2, vcc`)
        // or aliases like `v_accvgpr_read` / `v_accvgpr_write`: handle conservatively by checking base dirs or RMW fallback.
        let vop2_explicit_vcc = matches!(
            base,
            "v_add_co_u32"
                | "v_sub_co_u32"
                | "v_subrev_co_u32"
                | "v_addc_co_u32"
                | "v_subb_co_u32"
                | "v_subbrev_co_u32"
        ) && ins.operands.len() >= 4
            && matches!(ins.operands.get(1), Some(ParsedOperand::Named(n)) if n == "vcc");
        if vop2_explicit_vcc {
            xml_matched = true;
            for (idx, op) in ins.operands.iter().enumerate() {
                let is_out = idx == 0 || idx == 1;
                let is_in = idx >= 2
                    || (idx == 1
                        && matches!(base, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32"));
                record_operand(
                    op,
                    is_in,
                    is_out,
                    &mut reads,
                    &mut writes,
                    &mut spec_reads,
                    &mut spec_writes,
                );
            }
        } else if base == "v_cndmask_b32" && ins.operands.len() == 4 {
            xml_matched = true;
            for (idx, op) in ins.operands.iter().enumerate() {
                record_operand(
                    op,
                    idx > 0,
                    idx == 0,
                    &mut reads,
                    &mut writes,
                    &mut spec_reads,
                    &mut spec_writes,
                );
            }
        } else if matches!(base, "v_accvgpr_read" | "v_accvgpr_write") && ins.operands.len() == 2 {
            xml_matched = true;
            record_operand(
                &ins.operands[0],
                false,
                true,
                &mut reads,
                &mut writes,
                &mut spec_reads,
                &mut spec_writes,
            );
            record_operand(
                &ins.operands[1],
                true,
                false,
                &mut reads,
                &mut writes,
                &mut spec_reads,
                &mut spec_writes,
            );
        } else if (mnem.starts_with("v_cmp_") || mnem.starts_with("v_cmpx_"))
            && ins.operands.len() == 3
            && matches!(ins.operands.first(), Some(ParsedOperand::Named(n)) if n == "vcc" || n == "exec")
        {
            xml_matched = true;
            for (idx, op) in ins.operands.iter().enumerate() {
                record_operand(
                    op,
                    idx > 0,
                    idx == 0,
                    &mut reads,
                    &mut writes,
                    &mut spec_reads,
                    &mut spec_writes,
                );
            }
        } else if matches!(
            class,
            Some(OpClass::VmemStore | OpClass::DsWrite | OpClass::ScratchStore)
        ) {
            xml_matched = true;
            for op in &ins.operands {
                record_operand(
                    op,
                    true,
                    false,
                    &mut reads,
                    &mut writes,
                    &mut spec_reads,
                    &mut spec_writes,
                );
            }
        } else {
            // Fail-closed fallback: treat operand 0 as RMW, remaining operands as reads, AND mark fence below.
            for (idx, op) in ins.operands.iter().enumerate() {
                record_operand(
                    op,
                    true,
                    idx == 0,
                    &mut reads,
                    &mut writes,
                    &mut spec_reads,
                    &mut spec_writes,
                );
            }
        }
    }

    // Implicit SCC.
    if mnem.starts_with("s_addc_")
        || mnem.starts_with("s_subb_")
        || mnem.starts_with("s_cselect_")
        || mnem.starts_with("s_cmov_")
        || base == "s_cmovk_i32"
        || mnem.starts_with("s_cbranch_scc")
    {
        spec_reads |= IND_SCC;
    }
    if is_salu_writes_scc(mnem) {
        spec_writes |= IND_SCC;
    }

    // Implicit VCC.
    if matches!(base, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32")
        && ins.operands.len() == 3
    {
        spec_writes |= IND_VCC;
    }
    if matches!(base, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32")
        && ins.operands.len() == 3
    {
        spec_reads |= IND_VCC;
        spec_writes |= IND_VCC;
    }
    if (base == "v_cndmask_b32" && ins.operands.len() == 3) || mnem.starts_with("s_cbranch_vcc") {
        spec_reads |= IND_VCC;
    }
    if mnem.starts_with("v_cmp_") && ins.operands.len() == 2 {
        spec_writes |= IND_VCC;
    }

    // Implicit EXEC.
    if mnem.starts_with("v_cmpx_") || mnem.contains("_saveexec_") || mnem.contains("_wrexec_") {
        spec_reads |= IND_EXEC;
        spec_writes |= IND_EXEC;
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
        spec_reads |= IND_EXEC;
    }

    // Implicit M0.
    if is_lds_dma
        || matches!(class, Some(OpClass::DsRead | OpClass::DsWrite))
        || mnem.starts_with("s_sendmsg")
    {
        spec_reads |= IND_M0;
    }

    let is_fence = !xml_matched
        || spec.is_none()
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
                | "s_decperflevel"
                | "s_incperflevel"
                | "s_set_valu_coexec_mode"
                | "s_setvskip"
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

    IndepRw {
        reads,
        writes,
        spec_reads,
        spec_writes,
        is_fence,
    }
}

/// Independent check that the AMDHSA kernarg pointer `s[0:1]` is never overwritten in the kernel.
pub(super) fn indep_kernarg_unmodified(instrs: &[ParsedInstruction], target: Target) -> bool {
    for ins in instrs {
        let rw = indep_rw(ins, target);
        if rw.writes.has(RegFile::S, 0) || rw.writes.has(RegFile::S, 1) {
            return false;
        }
    }
    true
}
