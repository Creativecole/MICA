//! Check metadata and match each physical instruction to its virtual source.

use super::{push_violation, RegAllocClaim, RegAllocViolation, ValueIndex};
use mica_ir::{Instr, Operand, Program};

fn is_inserted_nop_body(ins: &Instr) -> bool {
    ins.mnemonic == "s_nop"
        && ins.wait_directive.is_none()
        && ins.dsts.is_empty()
        && ins.mods.is_empty()
        && ins.lds_access.is_none()
        && !ins.store_order
        && matches!(ins.srcs.as_slice(), [Operand::Int(v)] if (0..=15).contains(v))
}

fn is_pure_inserted_nop(ins: &Instr) -> bool {
    ins.label.is_none() && is_inserted_nop_body(ins)
}

fn is_exact_matching_nop(v_ins: &Instr, p_ins: &Instr) -> bool {
    v_ins.mnemonic == "s_nop"
        && v_ins.label == p_ins.label
        && v_ins.wait_directive == p_ins.wait_directive
        && v_ins.dsts == p_ins.dsts
        && v_ins.srcs == p_ins.srcs
        && v_ins.mods == p_ins.mods
        && v_ins.lds_access == p_ins.lds_access
        && v_ins.store_order == p_ins.store_order
}

pub(super) fn check_ir_correspondence(
    virtual_prog: &Program,
    physical_prog: &Program,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    allow_inserted_nops: bool,
    violations: &mut Vec<RegAllocViolation>,
) {
    // Metadata equality checks.
    if virtual_prog.name != physical_prog.name {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "kernel name mismatch: virtual '{}' vs physical '{}'",
                virtual_prog.name, physical_prog.name
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.target != physical_prog.target {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "target mismatch: virtual {} vs physical {}",
                virtual_prog.target, physical_prog.target
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.wgsize != physical_prog.wgsize {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "wgsize mismatch: virtual {} vs physical {}",
                virtual_prog.wgsize, physical_prog.wgsize
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.lds_bytes != physical_prog.lds_bytes {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "lds_bytes mismatch: virtual {} vs physical {}",
                virtual_prog.lds_bytes, physical_prog.lds_bytes
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.args != physical_prog.args {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            "kernel args metadata differs between virtual and physical programs".to_owned(),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.user_sgpr_count != physical_prog.user_sgpr_count {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "user_sgpr_count mismatch: virtual {} vs physical {}",
                virtual_prog.user_sgpr_count, physical_prog.user_sgpr_count
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.workgroup_ids != physical_prog.workgroup_ids {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "workgroup_ids mismatch: virtual {:?} vs physical {:?}",
                virtual_prog.workgroup_ids, physical_prog.workgroup_ids
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.values != physical_prog.values {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            "value table differs between virtual and physical programs".to_owned(),
            None,
            vec![],
            None,
        );
    }

    // Check every physical instruction for leftover virtual operands upfront.
    for (pi, p_ins) in physical_prog.instrs.iter().enumerate() {
        for op in p_ins.dsts.iter().chain(&p_ins.srcs) {
            if let Some(id) = op.virt_id() {
                push_violation(
                    violations,
                    "UNRESOLVED_VIRTUAL_OPERAND",
                    format!(
                        "physical instruction {pi} (`{}`) still contains virtual operand for value id {}",
                        p_ins.mnemonic, id.0
                    ),
                    Some(pi),
                    vec![id.0],
                    None,
                );
            }
        }
    }

    let v_len = virtual_prog.instrs.len();
    let p_len = physical_prog.instrs.len();

    if !allow_inserted_nops && v_len != p_len {
        push_violation(
            violations,
            "IR_LENGTH_MISMATCH",
            format!(
                "instruction count mismatch: virtual has {v_len}, physical has {p_len} (inserted nops disallowed)"
            ),
            None,
            vec![],
            None,
        );
    }

    let mut vi = 0usize;
    let mut pi = 0usize;
    while vi < v_len && pi < p_len {
        let v_ins = &virtual_prog.instrs[vi];
        let p_ins = &physical_prog.instrs[pi];
        if allow_inserted_nops
            && is_pure_inserted_nop(p_ins)
            && !is_exact_matching_nop(v_ins, p_ins)
        {
            pi += 1;
            continue;
        }
        // `insert_hazards` transfers a non-empty instruction's label onto the first inserted
        // `s_nop` so incoming branches also execute the wait-state padding.
        if allow_inserted_nops
            && !v_ins.is_label()
            && v_ins.label.is_some()
            && is_inserted_nop_body(p_ins)
            && p_ins.label == v_ins.label
            && !is_exact_matching_nop(v_ins, p_ins)
        {
            pi += 1;
            while pi < p_len && is_pure_inserted_nop(&physical_prog.instrs[pi]) {
                pi += 1;
            }
            if pi < p_len {
                compare_instruction(
                    vi,
                    v_ins,
                    &physical_prog.instrs[pi],
                    None,
                    val_index,
                    claim,
                    violations,
                );
                vi += 1;
                pi += 1;
                continue;
            }
            break;
        }
        compare_instruction(
            vi,
            v_ins,
            p_ins,
            v_ins.label.as_deref(),
            val_index,
            claim,
            violations,
        );
        vi += 1;
        pi += 1;
    }

    if allow_inserted_nops {
        while pi < p_len && is_pure_inserted_nop(&physical_prog.instrs[pi]) {
            pi += 1;
        }
    }

    if (vi != v_len || pi != p_len) && (allow_inserted_nops || v_len == p_len) {
        push_violation(
            violations,
            "IR_LENGTH_MISMATCH",
            format!(
                "instruction stream alignment failed: matched {vi}/{v_len} virtual vs {pi}/{p_len} physical instructions"
            ),
            Some(vi.min(v_len)),
            vec![],
            None,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_instruction(
    vi: usize,
    v_ins: &Instr,
    p_ins: &Instr,
    expected_label: Option<&str>,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    violations: &mut Vec<RegAllocViolation>,
) {
    if v_ins.mnemonic != p_ins.mnemonic
        || expected_label != p_ins.label.as_deref()
        || v_ins.wait_directive != p_ins.wait_directive
        || v_ins.mods != p_ins.mods
        || v_ins.lds_access != p_ins.lds_access
        || v_ins.store_order != p_ins.store_order
        || v_ins.dsts.len() != p_ins.dsts.len()
        || v_ins.srcs.len() != p_ins.srcs.len()
    {
        push_violation(
            violations,
            "IR_REWRITE_MISMATCH",
            format!(
                "instruction {vi} structural mismatch: virtual `{}` (label={:?}, dsts={}, srcs={}) vs physical `{}` (label={:?}, dsts={}, srcs={})",
                v_ins.mnemonic,
                v_ins.label,
                v_ins.dsts.len(),
                v_ins.srcs.len(),
                p_ins.mnemonic,
                p_ins.label,
                p_ins.dsts.len(),
                p_ins.srcs.len()
            ),
            Some(vi),
            vec![],
            None,
        );
        return;
    }

    for (pos, (v_op, p_op)) in v_ins.dsts.iter().zip(&p_ins.dsts).enumerate() {
        compare_operand(vi, "dst", pos, v_op, p_op, val_index, claim, violations);
    }
    for (pos, (v_op, p_op)) in v_ins.srcs.iter().zip(&p_ins.srcs).enumerate() {
        compare_operand(vi, "src", pos, v_op, p_op, val_index, claim, violations);
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_operand(
    vi: usize,
    role: &str,
    pos: usize,
    v_op: &Operand,
    p_op: &Operand,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    violations: &mut Vec<RegAllocViolation>,
) {
    match v_op {
        Operand::Virt(id) => {
            let (Some(def), Some(&start)) = (val_index.get(id.0), claim.assignments.get(&id.0))
            else {
                return;
            };
            let expected = Operand::Phys {
                file: def.file,
                start,
                count: def.dwords,
            };
            if p_op != &expected {
                if let Operand::Phys {
                    file: pf,
                    start: ps,
                    count: pc,
                } = p_op
                {
                    let code = if *pf != def.file {
                        "REG_FILE_MISMATCH"
                    } else {
                        "OPERAND_REWRITE_MISMATCH"
                    };
                    push_violation(
                        violations,
                        code,
                        format!(
                            "instruction {vi} {role}[{pos}] for '{}' (id {}) expected {}[{start}:+{}], found {}[{ps}:+{pc}]",
                            def.name,
                            id.0,
                            def.file.letter(),
                            def.dwords,
                            pf.letter()
                        ),
                        Some(vi),
                        vec![id.0],
                        Some((*pf, *ps, *pc)),
                    );
                } else {
                    push_violation(
                        violations,
                        "OPERAND_REWRITE_MISMATCH",
                        format!(
                            "instruction {vi} {role}[{pos}] for '{}' (id {}) expected {expected:?}, found {p_op:?}",
                            def.name, id.0
                        ),
                        Some(vi),
                        vec![id.0],
                        None,
                    );
                }
            }
        }
        Operand::VirtSlice { id, offset, dwords } => {
            let (Some(def), Some(&base)) = (val_index.get(id.0), claim.assignments.get(&id.0))
            else {
                return;
            };
            let Some(start) = base.checked_add(*offset) else {
                return;
            };
            let expected = Operand::Phys {
                file: def.file,
                start,
                count: *dwords,
            };
            if p_op != &expected {
                if let Operand::Phys {
                    file: pf,
                    start: ps,
                    count: pc,
                } = p_op
                {
                    let code = if *pf != def.file {
                        "REG_FILE_MISMATCH"
                    } else {
                        "OPERAND_REWRITE_MISMATCH"
                    };
                    push_violation(
                        violations,
                        code,
                        format!(
                            "instruction {vi} {role}[{pos}] slice of '{}' (id {}) expected {}[{start}:+{dwords}], found {}[{ps}:+{pc}]",
                            def.name,
                            id.0,
                            def.file.letter(),
                            pf.letter()
                        ),
                        Some(vi),
                        vec![id.0],
                        Some((*pf, *ps, *pc)),
                    );
                } else {
                    push_violation(
                        violations,
                        "OPERAND_REWRITE_MISMATCH",
                        format!(
                            "instruction {vi} {role}[{pos}] slice of '{}' (id {}) expected {expected:?}, found {p_op:?}",
                            def.name, id.0
                        ),
                        Some(vi),
                        vec![id.0],
                        None,
                    );
                }
            }
        }
        Operand::Named(name) => {
            if p_op != v_op {
                push_violation(
                    violations,
                    "NAMED_REG_MISMATCH",
                    format!(
                        "instruction {vi} {role}[{pos}] special register `{name}` changed to {p_op:?}"
                    ),
                    Some(vi),
                    vec![],
                    None,
                );
            }
        }
        _ => {
            if p_op != v_op {
                push_violation(
                    violations,
                    "OPERAND_REWRITE_MISMATCH",
                    format!(
                        "instruction {vi} {role}[{pos}] expected unchanged operand {v_op:?}, found {p_op:?}"
                    ),
                    Some(vi),
                    vec![],
                    None,
                );
            }
        }
    }
}
