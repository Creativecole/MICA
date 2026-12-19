//! Compile-time and post-disassembly static safety checks:
//! - Target instruction compatibility (`gfx942` vs `gfx950`)
//! - Cross-wavefront LDS epoch race detection (overlapping write/read without `s_barrier`)
//! - 32-bit address multiply wraparound risk (`>4 GiB` silent corruption audit)
//! - Systematic round-toward-zero conversion lint (`v_cvt_pkrtz_f16_f32` / `v_cvt_i32_f32`)
//! - Register spill detection (`scratch_load_*` / `scratch_store_*`)

use std::collections::{HashMap, HashSet};

use mica_ir::{Diag, DiagKind, Operand, RegFile, Severity, Snapshot};
use mica_isa::{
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

fn check_ir_lds_races(snap: &Snapshot, diags: &mut Vec<Diag>) {
    let prog = &snap.program;
    for (idx, ins) in prog.instrs.iter().enumerate() {
        let Some(acc) = &ins.lds_access else {
            continue;
        };
        if !snap.reachable[idx] {
            continue;
        }
        // Stop each path at its own barrier. A backedge may bring a
        // previous iteration's write to the same static instruction.
        let mut work = snap.preds[idx].clone();
        let mut visited = HashSet::new();
        while let Some(prev_idx) = work.pop() {
            let prev = &prog.instrs[prev_idx];
            if !snap.reachable[prev_idx]
                || !visited.insert(prev_idx)
                || prev.mnemonic == "s_barrier"
            {
                continue;
            }
            if let Some(other) = &prev.lds_access {
                if other.region == acc.region
                    && (acc.is_write || other.is_write)
                    && ranges_may_overlap(acc.byte_range, other.byte_range)
                {
                    diags.push(Diag {
                        severity: Severity::Error,
                        kind: DiagKind::LdsRace,
                        instr_index: Some(idx),
                        byte_offset: None,
                        line: ins.source_line.map(|l| l as usize),
                        instr_text: ins.render(&prog.values).trim().to_owned(),
                        message: format!(
                            "potential cross-wavefront LDS race on region '{}' with instr {prev_idx} on a path without s_barrier",
                            acc.region
                        ),
                    });
                    break;
                }
            }
            work.extend(snap.preds[prev_idx].iter().copied());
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
    let mut prev_rndne: HashSet<(RegFile, u16)> = HashSet::new();
    if opts.check_addr_overflow32 {
        let text = prog
            .instrs
            .iter()
            .map(|i| i.render(&prog.values))
            .collect::<Vec<_>>()
            .join("\n");
        for mut d in audit_asm_static(&text, prog.target, opts)
            .into_iter()
            .filter(|d| d.kind == DiagKind::AddrOverflow32)
        {
            let index = d.line.and_then(|n| n.checked_sub(1));
            d.instr_index = index;
            d.line = index.and_then(|i| prog.instrs.get(i)?.source_line.map(|n| n as usize));
            diags.push(d);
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
    }
}

fn reg(op: &ParsedOperand) -> Option<(AsmRegFile, u16)> {
    if let ParsedOperand::Reg { file, start, .. } = op {
        Some((*file, *start))
    } else {
        None
    }
}

// A high half only protects the corresponding product when the carry
// consumes that very definition. Refuse to infer a pair across branches.
fn paired(code: &[ParsedInstruction], mul: usize, add: usize) -> bool {
    let Some(carry) = code.get(add + 1).filter(|i| i.mnemonic == "s_addc_u32") else {
        return false;
    };
    let low = &code[mul];
    if low.operands.len() != 3 || low.mnemonic != "s_mul_i32" {
        return false;
    }
    if !matches!((code[add].operands.first().and_then(reg),carry.operands.first().and_then(reg)),
        (Some((AsmRegFile::S,lo)),Some((AsmRegFile::S,hi))) if lo.checked_add(1)==Some(hi))
    {
        return false;
    }
    let mut high = None;
    let mut inputs_live = true;
    for (i, ins) in code[mul..=add].iter().enumerate() {
        if lookup_op(&ins.mnemonic, ins.has_lds_mod()).is_some_and(|op| op.class == OpClass::Branch)
        {
            return false;
        }
        if let Some(dst) = ins.operands.first().and_then(reg) {
            if high == Some(dst) {
                high = None;
            }
            if inputs_live
                && matches!(ins.mnemonic.as_str(), "s_mul_hi_u32" | "s_mul_hi_i32")
                && ins.operands[1..] == low.operands[1..]
            {
                high = Some(dst);
            }
            if low.operands[1..].iter().any(|o| reg(o) == Some(dst)) {
                inputs_live = false;
            }
            if i > 0 && i + mul < add && reg(&low.operands[0]) == Some(dst) {
                return false;
            }
        }
    }
    high.is_some_and(|h| carry.operands.iter().skip(1).any(|o| reg(o) == Some(h)))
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
    let mut mul32_taint: HashMap<(AsmRegFile, u16), usize> = HashMap::new();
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

        if opts.check_addr_overflow32 {
            let memory = matches!(
                spec.class,
                OpClass::VmemLoad | OpClass::VmemStore | OpClass::VmemLdsDma
            );
            let add = matches!(
                mica_isa::op::normalize_mnemonic(&ins.mnemonic),
                "s_add_u32" | "v_add_u32" | "s_add_i32"
            );
            let mut propagate = None;
            if memory || add {
                let skip = if matches!(spec.class, OpClass::VmemLdsDma)
                    || ins.mnemonic.starts_with("global_store")
                    || ins.mnemonic.starts_with("flat_store")
                {
                    0
                } else {
                    1
                };
                for source in ins.operands.iter().skip(skip).filter_map(reg) {
                    let Some(&mul) = mul32_taint.get(&source) else {
                        continue;
                    };
                    if add && paired(&instrs, mul, idx) {
                        continue;
                    }
                    if add {
                        propagate = Some(mul);
                    }
                    if memory
                        || instrs
                            .get(idx + 1)
                            .is_some_and(|i| i.mnemonic == "s_addc_u32")
                    {
                        let src = &instrs[mul];
                        diags.push(Diag {
                            severity: Severity::Warning,
                            kind: DiagKind::AddrOverflow32,
                            instr_index: Some(idx),
                            byte_offset: ins.byte_offset,
                            line: Some(ins.line),
                            instr_text: ins.text.clone(),
                            message: format!(
                                "address uses 32-bit multiply `{}` (line {}) without a matching high half, offsets >= 4 GiB may wrap",
                                src.text, src.line
                            ),
                        });
                        break;
                    }
                }
            }
            if !matches!(
                spec.class,
                OpClass::VmemStore | OpClass::VmemLdsDma | OpClass::DsWrite | OpClass::Branch
            ) && !ins.mnemonic.starts_with("s_cmp")
            {
                if let Some(ParsedOperand::Reg { file, start, count }) = ins.operands.first() {
                    for n in 0..*count {
                        mul32_taint.remove(&(*file, start.saturating_add(n)));
                    }
                    if let Some(origin) = if spec.is_mul32 { Some(idx) } else { propagate } {
                        mul32_taint.insert((*file, *start), origin);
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
