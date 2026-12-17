//! Compile-time and post-disassembly static safety checks:
//! - Target instruction compatibility (`gfx942` vs `gfx950`)
//! - Cross-wavefront LDS epoch race detection (overlapping write/read without `s_barrier`)
//! - 32-bit address multiply wraparound risk (`>4 GiB` silent corruption audit)
//! - Systematic round-toward-zero conversion lint (`v_cvt_pkrtz_f16_f32` / `v_cvt_i32_f32`)
//! - Register spill detection (`scratch_load_*` / `scratch_store_*`)

use std::collections::{HashMap, HashSet};

use cdna_ir::{Diag, DiagKind, Operand, RegFile, Severity, Snapshot};
use cdna_isa::{
    asm::{parse_asm, AsmItem, ParsedInstruction, ParsedOperand, RegFile as AsmRegFile},
    lookup_op, OpClass, Target,
};

/// Options controlling optional warning lints during compilation or auditing.
#[derive(Clone, Copy, Debug)]
pub struct StaticAuditOptions {
    /// Emit warnings for 32-bit multiplies flowing into address arithmetic without 64-bit carry.
    pub check_addr_overflow32: bool,
    /// Emit warnings for truncating (round-toward-zero) conversions.
    pub check_truncating_cvt: bool,
    /// Check annotated LDS regions for cross-wavefront races without `s_barrier`.
    pub check_lds_races: bool,
}

impl Default for StaticAuditOptions {
    fn default() -> Self {
        Self {
            check_addr_overflow32: true,
            check_truncating_cvt: true,
            check_lds_races: true,
        }
    }
}

/// Runs all static safety checks over an immutable IR [`Snapshot`].
pub fn audit_program(snap: &Snapshot, opts: StaticAuditOptions) -> Vec<Diag> {
    let mut diags = Vec::new();
    let prog = &snap.program;

    // 1. Target architecture support & spill check.
    for (idx, ins) in prog.instrs.iter().enumerate() {
        if ins.is_label() || ins.wait_directive.is_some() {
            continue;
        }
        let text = ins.render(&prog.values).trim().to_owned();
        if let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) {
            if !spec.supported_on(prog.target) {
                diags.push(Diag {
                    severity: Severity::Error,
                    kind: DiagKind::TargetUnsupported,
                    instr_index: Some(idx),
                    byte_offset: None,
                    line: ins.source_line.map(|l| l as usize),
                    instr_text: text.clone(),
                    message: format!(
                        "`{}` is not supported on target {}",
                        ins.mnemonic,
                        prog.target.name()
                    ),
                });
            }
            if matches!(spec.class, OpClass::ScratchLoad | OpClass::ScratchStore) {
                diags.push(Diag {
                    severity: Severity::Warning,
                    kind: DiagKind::RegisterSpill,
                    instr_index: Some(idx),
                    byte_offset: None,
                    line: ins.source_line.map(|l| l as usize),
                    instr_text: text,
                    message: "scratch memory access indicates VGPR register spilling".to_owned(),
                });
            }
        } else {
            diags.push(Diag {
                severity: Severity::Error,
                kind: DiagKind::TargetUnsupported,
                instr_index: Some(idx),
                byte_offset: None,
                line: ins.source_line.map(|l| l as usize),
                instr_text: text,
                message: format!("unrecognized CDNA instruction `{}`", ins.mnemonic),
            });
        }
    }

    // 2. Cross-wavefront LDS epoch race check (for annotated LDS regions when wgsize > 64).
    if opts.check_lds_races && prog.wgsize > prog.target.spec().wave_size {
        check_ir_lds_races(snap, &mut diags);
    }

    // 3. 32-bit multiply address-wraparound lint and truncating conversion lint.
    if opts.check_addr_overflow32 || opts.check_truncating_cvt {
        check_ir_numeric_and_addr(snap, opts, &mut diags);
    }

    diags
}

type EpochAccess = (usize, bool, Option<(u32, u32)>);

fn check_ir_lds_races(snap: &Snapshot, diags: &mut Vec<Diag>) {
    let prog = &snap.program;
    // Track per-region accesses in the current barrier epoch: (instr_index, is_write, byte_range).
    let mut epoch_accesses: HashMap<String, Vec<EpochAccess>> = HashMap::new();

    for (idx, ins) in prog.instrs.iter().enumerate() {
        if ins.is_label() {
            continue;
        }
        if ins.mnemonic == "s_barrier" {
            epoch_accesses.clear();
            continue;
        }
        if let Some(acc) = &ins.lds_access {
            let entry = epoch_accesses.entry(acc.region.clone()).or_default();
            for &(prev_idx, prev_write, prev_range) in entry.iter() {
                if (acc.is_write || prev_write) && ranges_may_overlap(acc.byte_range, prev_range) {
                    let prev_text = prog.instrs[prev_idx].render(&prog.values).trim().to_owned();
                    diags.push(Diag {
                        severity: Severity::Error,
                        kind: DiagKind::LdsRace,
                        instr_index: Some(idx),
                        byte_offset: None,
                        line: ins.source_line.map(|l| l as usize),
                        instr_text: ins.render(&prog.values).trim().to_owned(),
                        message: format!(
                            "potential cross-wavefront LDS race on region '{}': {} conflicts with \
                             earlier {} `{prev_text}` (instr {prev_idx}) with no intervening `s_barrier`",
                            acc.region,
                            if acc.is_write { "write" } else { "read" },
                            if prev_write { "write" } else { "read" }
                        ),
                    });
                    break;
                }
            }
            entry.push((idx, acc.is_write, acc.byte_range));
        }
    }
}

fn ranges_may_overlap(a: Option<(u32, u32)>, b: Option<(u32, u32)>) -> bool {
    match (a, b) {
        (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
        _ => true,
    }
}

fn check_ir_numeric_and_addr(snap: &Snapshot, opts: StaticAuditOptions, diags: &mut Vec<Diag>) {
    let prog = &snap.program;
    // Track registers tainted by 32-bit multiply without a matching high-word mul_hi.
    let mut mul32_taint: HashMap<(RegFile, u16), usize> = HashMap::new();
    let mut has_mul_hi = false;
    let mut prev_rndne: HashSet<(RegFile, u16)> = HashSet::new();

    for ins in &prog.instrs {
        if matches!(
            ins.mnemonic.as_str(),
            "s_mul_hi_u32" | "s_mul_hi_i32" | "v_mul_hi_u32" | "v_mad_u64_u32"
        ) {
            has_mul_hi = true;
        }
    }

    for (idx, ins) in prog.instrs.iter().enumerate() {
        let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
            continue;
        };
        let text = ins.render(&prog.values).trim().to_owned();

        if opts.check_truncating_cvt {
            if ins.mnemonic == "v_rndne_f32" {
                for op in &ins.dsts {
                    if let Operand::Phys { file, start, .. } = op {
                        prev_rndne.insert((*file, *start));
                    }
                }
            } else if spec.is_truncating_cvt {
                let guarded = ins.srcs.first().is_some_and(|op| {
                    matches!(op, Operand::Phys { file, start, .. } if prev_rndne.contains(&(*file, *start)))
                });
                if !guarded {
                    diags.push(Diag {
                        severity: Severity::Warning,
                        kind: DiagKind::TruncatingCvt,
                        instr_index: Some(idx),
                        byte_offset: None,
                        line: ins.source_line.map(|l| l as usize),
                        instr_text: text.clone(),
                        message: format!(
                            "`{}` rounds toward zero (truncation), introducing systematic magnitude bias; \
                             prefer round-to-nearest (`v_rndne_f32` or `v_cvt_pk_f16_f32`)",
                            ins.mnemonic
                        ),
                    });
                }
            }
        }

        if opts.check_addr_overflow32 && !has_mul_hi {
            if spec.is_mul32 {
                for op in &ins.dsts {
                    if let Operand::Phys { file, start, .. } = op {
                        mul32_taint.insert((*file, *start), idx);
                    }
                }
            } else if matches!(
                spec.class,
                OpClass::VmemLoad | OpClass::VmemStore | OpClass::VmemLdsDma
            ) {
                for op in &ins.srcs {
                    if let Operand::Phys { file, start, .. } = op {
                        if let Some(&mul_idx) = mul32_taint.get(&(*file, *start)) {
                            diags.push(Diag {
                                severity: Severity::Warning,
                                kind: DiagKind::AddrOverflow32,
                                instr_index: Some(idx),
                                byte_offset: None,
                                line: ins.source_line.map(|l| l as usize),
                                instr_text: text.clone(),
                                message: format!(
                                    "memory offset {}{start} comes from 32-bit multiply at instr {mul_idx} \
                                     with no 64-bit `mul_hi`/`mad_u64` in kernel; offsets >= 4 GiB will wrap silently",
                                    file.letter()
                                ),
                            });
                            break;
                        }
                    }
                }
            } else if matches!(ins.mnemonic.as_str(), "s_add_u32" | "v_add_u32") {
                // Propagate 32-bit multiply taint through address offset additions.
                let src_taint = ins.srcs.iter().find_map(|op| match op {
                    Operand::Phys { file, start, .. } => mul32_taint.get(&(*file, *start)).copied(),
                    _ => None,
                });
                if let Some(mul_idx) = src_taint {
                    for op in &ins.dsts {
                        if let Operand::Phys { file, start, .. } = op {
                            mul32_taint.insert((*file, *start), mul_idx);
                        }
                    }
                }
            }
        }
    }
}

/// Audits raw AMDGCN assembly text for target support, register spills, 32-bit address wraparound,
/// and truncating conversions.
pub fn audit_asm_static(asm_text: &str, target: Target, opts: StaticAuditOptions) -> Vec<Diag> {
    let items = match parse_asm(asm_text) {
        Ok(it) => it,
        Err(_) => return Vec::new(),
    };
    let instrs: Vec<ParsedInstruction> = items
        .into_iter()
        .filter_map(|it| match it {
            AsmItem::Instruction(ins) => Some(ins),
            _ => None,
        })
        .collect();

    let mut diags = Vec::new();
    let has_mul_hi = instrs.iter().any(|ins| {
        matches!(
            ins.mnemonic.as_str(),
            "s_mul_hi_u32" | "s_mul_hi_i32" | "v_mul_hi_u32" | "v_mad_u64_u32"
        )
    });
    let mut mul32_taint: HashMap<(AsmRegFile, u16), (usize, String)> = HashMap::new();
    let mut rndne_ready: HashSet<(AsmRegFile, u16)> = HashSet::new();

    for (idx, ins) in instrs.iter().enumerate() {
        let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
            continue;
        };

        if !spec.supported_on(target) {
            diags.push(Diag {
                severity: Severity::Error,
                kind: DiagKind::TargetUnsupported,
                instr_index: Some(idx),
                byte_offset: ins.byte_offset,
                line: Some(ins.line),
                instr_text: ins.text.clone(),
                message: format!(
                    "`{}` requires gfx950+, unsupported on {}",
                    ins.mnemonic,
                    target.name()
                ),
            });
        }

        if matches!(spec.class, OpClass::ScratchLoad | OpClass::ScratchStore) {
            diags.push(Diag {
                severity: Severity::Warning,
                kind: DiagKind::RegisterSpill,
                instr_index: Some(idx),
                byte_offset: ins.byte_offset,
                line: Some(ins.line),
                instr_text: ins.text.clone(),
                message: "scratch memory operation indicates VGPR spilling".to_owned(),
            });
        }

        if opts.check_truncating_cvt {
            if ins.mnemonic == "v_rndne_f32" {
                if let Some(ParsedOperand::Reg { file, start, .. }) = ins.operands.first() {
                    rndne_ready.insert((*file, *start));
                }
            } else if spec.is_truncating_cvt {
                let guarded = ins.operands.get(1).is_some_and(|op| {
                    matches!(op, ParsedOperand::Reg { file, start, .. } if rndne_ready.contains(&(*file, *start)))
                });
                if !guarded {
                    diags.push(Diag {
                        severity: Severity::Warning,
                        kind: DiagKind::TruncatingCvt,
                        instr_index: Some(idx),
                        byte_offset: ins.byte_offset,
                        line: Some(ins.line),
                        instr_text: ins.text.clone(),
                        message: format!(
                            "`{}` rounds toward zero; verify whether round-to-nearest is required",
                            ins.mnemonic
                        ),
                    });
                }
            }
        }

        if opts.check_addr_overflow32 && !has_mul_hi {
            if spec.is_mul32 {
                if let Some(ParsedOperand::Reg { file, start, .. }) = ins.operands.first() {
                    mul32_taint.insert((*file, *start), (ins.line, ins.text.clone()));
                }
            } else if matches!(
                ins.mnemonic.as_str(),
                "s_add_u32" | "v_add_u32" | "s_add_i32"
            ) {
                let found = ins.operands.iter().skip(1).find_map(|op| match op {
                    ParsedOperand::Reg { file, start, .. } => {
                        mul32_taint.get(&(*file, *start)).cloned()
                    }
                    _ => None,
                });
                if let Some((src_line, src_txt)) = found {
                    if let Some(ParsedOperand::Reg { file, start, .. }) = ins.operands.first() {
                        // Flag when a 32-bit multiply result is added into an address/base register
                        // followed by `s_addc_u32 ..., 0, ...` (missing high 32-bit carry).
                        if instrs
                            .get(idx + 1)
                            .is_some_and(|next| next.mnemonic == "s_addc_u32")
                        {
                            diags.push(Diag {
                                severity: Severity::Warning,
                                kind: DiagKind::AddrOverflow32,
                                instr_index: Some(idx),
                                byte_offset: ins.byte_offset,
                                line: Some(ins.line),
                                instr_text: ins.text.clone(),
                                message: format!(
                                    "64-bit base add uses 32-bit multiply `{src_txt}` (line {src_line}) \
                                     with zero high-word carry; offsets >= 4 GiB will wrap around"
                                ),
                            });
                        }
                        mul32_taint.insert((*file, *start), (src_line, src_txt));
                    }
                }
            } else if matches!(
                spec.class,
                OpClass::VmemLoad | OpClass::VmemStore | OpClass::VmemLdsDma
            ) {
                for op in &ins.operands {
                    if let ParsedOperand::Reg { file, start, .. } = op {
                        if let Some((src_line, src_txt)) = mul32_taint.get(&(*file, *start)) {
                            diags.push(Diag {
                                severity: Severity::Warning,
                                kind: DiagKind::AddrOverflow32,
                                instr_index: Some(idx),
                                byte_offset: ins.byte_offset,
                                line: Some(ins.line),
                                instr_text: ins.text.clone(),
                                message: format!(
                                    "memory offset uses 32-bit multiply `{src_txt}` (line {src_line}) \
                                     without 64-bit address calculation; offsets >= 4 GiB will wrap around"
                                ),
                            });
                            break;
                        }
                    }
                }
            }
        }
    }

    diags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_4gib_32bit_mul_overflow_pattern() {
        let asm = r#"
            s_mul_i32 s61, s5, s72
            s_add_u32 s24, s61, s24
            s_addc_u32 s25, 0, s25
            s_endpgm
        "#;
        let diags = audit_asm_static(asm, Target::Gfx942, StaticAuditOptions::default());
        assert!(diags.iter().any(|d| d.kind == DiagKind::AddrOverflow32));

        let fixed = r#"
            s_mul_i32 s61, s5, s72
            s_mul_hi_u32 s62, s5, s72
            s_add_u32 s24, s61, s24
            s_addc_u32 s25, s62, s25
            s_endpgm
        "#;
        let diags_ok = audit_asm_static(fixed, Target::Gfx942, StaticAuditOptions::default());
        assert!(diags_ok.is_empty());
    }
}
