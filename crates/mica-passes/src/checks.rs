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
        if let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) {
            if !spec.supported_on(prog.target) {
                diags.push(Diag {
                    severity: Severity::Error,
                    kind: DiagKind::TargetUnsupported,
                    instr_index: Some(idx),
                    byte_offset: None,
                    line: ins.source_line.map(|l| l as usize),
                    instr_text: ins.render(&prog.values).trim().to_owned(),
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
                    instr_text: ins.render(&prog.values).trim().to_owned(),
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
                instr_text: ins.render(&prog.values).trim().to_owned(),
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
    let mut touched = vec![usize::MAX; snap.program.instrs.len()];
    let mut work = Vec::new();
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
        work.clear();
        work.extend(snap.preds[idx].iter().copied());
        while let Some(prev_idx) = work.pop() {
            let prev = &prog.instrs[prev_idx];
            if !snap.reachable[prev_idx] || touched[prev_idx] == idx || prev.mnemonic == "s_barrier"
            {
                continue;
            }
            touched[prev_idx] = idx;
            if let Some(other) = &prev.lds_access {
                let overlap = match (acc.abs_range, other.abs_range) {
                    (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
                    _ => {
                        other.region == acc.region
                            && ranges_may_overlap(acc.byte_range, other.byte_range)
                    }
                };
                if (acc.is_write || other.is_write) && overlap {
                    let detail = if other.region == acc.region {
                        format!("on region '{}'", acc.region)
                    } else {
                        format!(
                            "between overlapping LDS union regions '{}' and '{}'",
                            acc.region, other.region
                        )
                    };
                    diags.push(Diag {
                        severity: Severity::Error,
                        kind: DiagKind::LdsRace,
                        instr_index: Some(idx),
                        byte_offset: None,
                        line: ins.source_line.map(|l| l as usize),
                        instr_text: ins.render(&prog.values).trim().to_owned(),
                        message: format!(
                            "potential cross-wavefront LDS race {detail} with instr {prev_idx} on a path without s_barrier"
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

        if opts.check_truncating_cvt {
            if ins.mnemonic == "v_rndne_f32" {
                for op in &ins.dsts {
                    if let Operand::Phys { file, start, count } = op {
                        for k in 0..*count {
                            prev_rndne.insert((*file, start + k));
                        }
                    }
                }
            } else {
                if spec.is_truncating_cvt {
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
                            instr_text: ins.render(&prog.values).trim().to_owned(),
                            message: format!(
                                "`{}` rounds toward zero (truncation), introducing systematic magnitude bias; \
                                 prefer round-to-nearest (`v_rndne_f32` or `v_cvt_pk_f16_f32`)",
                                ins.mnemonic
                            ),
                        });
                    }
                }
                for op in &ins.dsts {
                    if let Operand::Phys { file, start, count } = op {
                        for k in 0..*count {
                            prev_rndne.remove(&(*file, start + k));
                        }
                    }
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

fn reg_writes_target(ins: &ParsedInstruction, target: (AsmRegFile, u16)) -> bool {
    let class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class);
    let mut hits = false;
    crate::operands::asm_accesses(ins, class, |_, op, _, write| {
        if write {
            if let ParsedOperand::Reg { file, start, count } = op {
                if *file == target.0
                    && target.1 >= *start
                    && target.1 < start.saturating_add(*count)
                {
                    hits = true;
                }
            }
        }
    });
    hits
}

fn is_matching_mul_hi(ins: &ParsedInstruction, low: &ParsedInstruction) -> bool {
    mica_isa::op::normalize_mnemonic(&ins.mnemonic) == "s_mul_hi_u32"
        && ins.operands.len() == 3
        && (ins.operands[1..] == low.operands[1..]
            || (ins.operands[1] == low.operands[2] && ins.operands[2] == low.operands[1]))
}

// A high half only protects the corresponding product when an unsigned `s_add_u32`
// consumes that exact low product and feeds `s_addc_u32` with the matching `s_mul_hi_u32`.
// Refuse to infer a pair across branches or through signed carry (`s_add_i32`) / signed high-half.
fn paired(code: &[ParsedInstruction], mul: usize, add: usize) -> bool {
    let Some(carry) = code
        .get(add + 1)
        .filter(|i| mica_isa::op::normalize_mnemonic(&i.mnemonic) == "s_addc_u32")
    else {
        return false;
    };
    if mica_isa::op::normalize_mnemonic(&code[add].mnemonic) != "s_add_u32" {
        return false;
    }
    let low = &code[mul];
    if low.operands.len() != 3 || mica_isa::op::normalize_mnemonic(&low.mnemonic) != "s_mul_i32" {
        return false;
    }
    let Some(low_dst) = low.operands.first().and_then(reg) else {
        return false;
    };
    if !code[add]
        .operands
        .iter()
        .skip(1)
        .any(|o| reg(o) == Some(low_dst))
    {
        return false;
    }
    if !matches!(
        (
            code[add].operands.first().and_then(reg),
            carry.operands.first().and_then(reg)
        ),
        (Some((AsmRegFile::S, lo)), Some((AsmRegFile::S, hi))) if lo.checked_add(1) == Some(hi)
    ) {
        return false;
    }
    // Check if a matching `s_mul_hi_u32` preceded `s_mul_i32` in the same basic block
    // without clobbering either its inputs or its high-half destination before `mul`.
    let mut high = None;
    for prev in code[..mul].iter().rev() {
        if lookup_op(&prev.mnemonic, prev.has_lds_mod())
            .is_some_and(|op| op.class == OpClass::Branch)
        {
            break;
        }
        if is_matching_mul_hi(prev, low) {
            if let Some(h) = prev.operands.first().and_then(reg) {
                high = Some(h);
            }
            break;
        }
        if low.operands[1..]
            .iter()
            .filter_map(reg)
            .any(|inp| reg_writes_target(prev, inp))
        {
            break;
        }
    }
    if let Some(h) = high {
        // Ensure `high` wasn't overwritten between the preceding `s_mul_hi_u32` and `mul`.
        for prev in code[..mul].iter().rev() {
            if is_matching_mul_hi(prev, low) {
                break;
            }
            if reg_writes_target(prev, h) {
                high = None;
                break;
            }
        }
    }
    let mut inputs_live = true;
    for (i, ins) in code[mul..=add].iter().enumerate() {
        if lookup_op(&ins.mnemonic, ins.has_lds_mod()).is_some_and(|op| op.class == OpClass::Branch)
        {
            return false;
        }
        if let Some(h) = high {
            if reg_writes_target(ins, h) {
                high = None;
            }
        }
        if inputs_live && is_matching_mul_hi(ins, low) {
            high = ins.operands.first().and_then(reg);
        }
        if low.operands[1..]
            .iter()
            .filter_map(reg)
            .any(|inp| reg_writes_target(ins, inp))
        {
            inputs_live = false;
        }
        if i > 0 && i + mul < add && reg_writes_target(ins, low_dst) {
            return false;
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
                if let Some(ParsedOperand::Reg { file, start, count }) = ins.operands.first() {
                    for k in 0..*count {
                        rndne_ready.insert((*file, start + k));
                    }
                }
            } else {
                if spec.is_truncating_cvt {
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
                if writes_first_operand(ins, spec.class) {
                    if let Some(ParsedOperand::Reg { file, start, count }) = ins.operands.first() {
                        for k in 0..*count {
                            rndne_ready.remove(&(*file, start + k));
                        }
                    }
                }
            }
        }

        if opts.check_addr_overflow32 {
            let memory = matches!(
                spec.class,
                OpClass::VmemLoad | OpClass::VmemStore | OpClass::VmemLdsDma
            );
            let norm = mica_isa::op::normalize_mnemonic(&ins.mnemonic);
            let add = matches!(
                norm,
                "s_add_u32" | "v_add_u32" | "v_add_co_u32" | "s_add_i32"
            );
            let shift = matches!(
                norm,
                "s_lshl_b32"
                    | "v_lshlrev_b32"
                    | "v_add_lshl_u32"
                    | "v_lshl_or_b32"
                    | "v_lshl_add_u32"
                    | "v_add3_u32"
            );
            let mut propagate = None;
            if memory || add || shift {
                let is_addr_first_store = ins.mnemonic.starts_with("global_store")
                    || ins.mnemonic.starts_with("flat_store");
                let addr_sources: Vec<(AsmRegFile, u16)> = if is_addr_first_store {
                    ins.operands
                        .first()
                        .into_iter()
                        .chain(ins.operands.get(2))
                        .filter_map(reg)
                        .collect()
                } else {
                    let skip = if matches!(spec.class, OpClass::VmemLdsDma) {
                        0
                    } else if mica_isa::facts::has_vop_carry_sdst(&ins.mnemonic, ins.operands.len())
                    {
                        2
                    } else {
                        1
                    };
                    ins.operands.iter().skip(skip).filter_map(reg).collect()
                };
                for source in addr_sources {
                    let Some(&mul) = mul32_taint.get(&source) else {
                        continue;
                    };
                    if add && paired(&instrs, mul, idx) {
                        continue;
                    }
                    if add || shift {
                        propagate = Some(mul);
                    }
                    if memory
                        || (add
                            && instrs.get(idx + 1).is_some_and(|i| {
                                mica_isa::op::normalize_mnemonic(&i.mnemonic) == "s_addc_u32"
                            }))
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
            if writes_first_operand(ins, spec.class) {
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

fn writes_first_operand(ins: &ParsedInstruction, class: OpClass) -> bool {
    let mut writes_zero = false;
    crate::operands::asm_accesses(ins, Some(class), |i, _, _, write| {
        if i == 0 && write {
            writes_zero = true;
        }
    });
    writes_zero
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

    #[test]
    fn rejects_signed_add_and_signed_mul_hi_with_unsigned_addc() {
        // `s_add_i32` sets SCC to signed overflow, NOT unsigned carry for `s_addc_u32`.
        let bad_signed_add = r#"
            s_mul_i32 s61, s5, s72
            s_mul_hi_u32 s62, s5, s72
            s_add_i32 s24, s61, s24
            s_addc_u32 s25, s62, s25
            s_endpgm
        "#;
        let diags = audit_asm_static(
            bad_signed_add,
            Target::Gfx942,
            StaticAuditOptions::default(),
        );
        assert!(
            diags.iter().any(|d| d.kind == DiagKind::AddrOverflow32),
            "s_add_i32 + s_addc_u32 must be flagged as AddrOverflow32"
        );

        // `s_mul_hi_i32` produces signed high bits, mismatched with unsigned `s_add_u32`/`s_addc_u32`.
        let bad_signed_hi = r#"
            s_mul_i32 s61, s5, s72
            s_mul_hi_i32 s62, s5, s72
            s_add_u32 s24, s61, s24
            s_addc_u32 s25, s62, s25
            s_endpgm
        "#;
        let diags_hi =
            audit_asm_static(bad_signed_hi, Target::Gfx942, StaticAuditOptions::default());
        assert!(
            diags_hi.iter().any(|d| d.kind == DiagKind::AddrOverflow32),
            "s_mul_hi_i32 must not satisfy unsigned 64-bit address pair check"
        );
    }

    #[test]
    fn propagates_mul32_taint_through_shifts_and_requires_direct_low_use() {
        // Shifted 32-bit multiply feeding a memory offset must retain taint.
        let shifted_vec = r#"
            v_mul_lo_u32 v3, v1, v2
            v_lshlrev_b32 v4, 2, v3
            buffer_load_dword v5, v4, s[8:11], 0 offen
            s_endpgm
        "#;
        let diags = audit_asm_static(shifted_vec, Target::Gfx942, StaticAuditOptions::default());
        assert!(
            diags.iter().any(|d| d.kind == DiagKind::AddrOverflow32),
            "v_lshlrev_b32 must propagate mul32 taint into buffer_load"
        );

        // Scalar shift after s_mul_i32 means s_add_u32 no longer consumes low product directly,
        // so pairing with unshifted s_mul_hi_u32 must be rejected.
        let shifted_scalar = r#"
            s_mul_i32 s61, s5, s72
            s_mul_hi_u32 s62, s5, s72
            s_lshl_b32 s63, s61, 2
            s_add_u32 s24, s63, s24
            s_addc_u32 s25, s62, s25
            s_endpgm
        "#;
        let diags_s = audit_asm_static(
            shifted_scalar,
            Target::Gfx942,
            StaticAuditOptions::default(),
        );
        assert!(
            diags_s.iter().any(|d| d.kind == DiagKind::AddrOverflow32),
            "s_lshl_b32 must propagate taint and prevent false pairing when low product is not consumed"
        );
    }

    #[test]
    fn catches_overlapping_lds_union_arms_and_allows_barrier_or_disjoint() {
        use mica_ir::{Instr, LdsAccess, Program};

        let make_prog = |with_barrier: bool, second_abs: (u32, u32)| -> Program {
            let mut instrs = vec![Instr {
                mnemonic: "ds_write_b32".to_owned(),
                dsts: vec![],
                srcs: vec![
                    Operand::Phys {
                        file: RegFile::V,
                        start: 0,
                        count: 1,
                    },
                    Operand::Phys {
                        file: RegFile::V,
                        start: 1,
                        count: 1,
                    },
                ],
                mods: vec![],
                label: None,
                wait_directive: None,
                store_order: false,
                lds_access: Some(LdsAccess {
                    region: "arm_a".to_owned(),
                    is_write: true,
                    byte_range: Some((0, 512)),
                    abs_range: Some((0, 512)),
                }),
                comment: None,
                source_line: Some(1),
            }];
            if with_barrier {
                instrs.push(Instr {
                    mnemonic: "s_barrier".to_owned(),
                    dsts: vec![],
                    srcs: vec![],
                    mods: vec![],
                    label: None,
                    wait_directive: None,
                    store_order: false,
                    lds_access: None,
                    comment: None,
                    source_line: Some(2),
                });
            }
            instrs.push(Instr {
                mnemonic: "ds_read_b32".to_owned(),
                dsts: vec![Operand::Phys {
                    file: RegFile::V,
                    start: 2,
                    count: 1,
                }],
                srcs: vec![Operand::Phys {
                    file: RegFile::V,
                    start: 0,
                    count: 1,
                }],
                mods: vec![],
                label: None,
                wait_directive: None,
                store_order: false,
                lds_access: Some(LdsAccess {
                    region: "arm_b".to_owned(),
                    is_write: false,
                    byte_range: Some((0, 512)),
                    abs_range: Some(second_abs),
                }),
                comment: None,
                source_line: Some(3),
            });
            instrs.push(Instr {
                mnemonic: "s_endpgm".to_owned(),
                dsts: vec![],
                srcs: vec![],
                mods: vec![],
                label: None,
                wait_directive: None,
                store_order: false,
                lds_access: None,
                comment: None,
                source_line: Some(4),
            });
            Program {
                name: "union_race".to_owned(),
                target: Target::Gfx942,
                wgsize: 128,
                lds_bytes: 1024,
                args: vec![],
                values: vec![],
                instrs,
                user_sgpr_count: 2,
                workgroup_ids: [true, false, false],
            }
        };

        // Overlapping physical byte range across distinct union arms without barrier -> LdsRace.
        let snap_race = Snapshot::build(make_prog(false, (256, 768))).unwrap();
        let diags_race = audit_program(&snap_race, StaticAuditOptions::default());
        assert!(
            diags_race.iter().any(|d| d.kind == DiagKind::LdsRace),
            "overlapping union arms without s_barrier must trigger LdsRace, got {diags_race:?}"
        );

        // Same overlapping union arms separated by s_barrier -> clean.
        let snap_bar = Snapshot::build(make_prog(true, (256, 768))).unwrap();
        let diags_bar = audit_program(&snap_bar, StaticAuditOptions::default());
        assert!(
            !diags_bar.iter().any(|d| d.kind == DiagKind::LdsRace),
            "s_barrier must separate LDS union epochs, got {diags_bar:?}"
        );

        // Disjoint physical byte ranges without barrier -> clean.
        let snap_disjoint = Snapshot::build(make_prog(false, (512, 1024))).unwrap();
        let diags_disjoint = audit_program(&snap_disjoint, StaticAuditOptions::default());
        assert!(
            !diags_disjoint.iter().any(|d| d.kind == DiagKind::LdsRace),
            "disjoint physical LDS ranges must not trigger LdsRace, got {diags_disjoint:?}"
        );
    }
}
