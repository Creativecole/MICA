//! Reconstruct control flow and track EXEC independently of the optimizer.

use super::{push_violation, ranges_overlap, LocalCfg, RegAllocViolation};
use mica_ir::{Instr, Operand, Program, RegFile};
use mica_isa::{lookup_op, op::normalize_mnemonic, OpClass};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SaveKey {
    Virt(u32),
    PhysS(u16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExecState {
    Full,
    NarrowedFrom(Option<SaveKey>),
    NarrowedUnknown,
}

fn operand_save_key(op: &Operand) -> Option<SaveKey> {
    match op {
        Operand::Virt(id) => Some(SaveKey::Virt(id.0)),
        Operand::Phys {
            file: RegFile::S,
            start,
            count: 2,
        } => Some(SaveKey::PhysS(*start)),
        _ => None,
    }
}

pub(super) fn compute_exec_narrowed(prog: &Program, cfg: &LocalCfg) -> Vec<bool> {
    let n = prog.instrs.len();
    if n == 0 {
        return Vec::new();
    }
    // A queue entry is a reachable program point with new evidence. Each
    // point changes at most twice: first arrival, then loss of agreement.
    let mut inputs = vec![None; n];
    inputs[0] = Some(ExecState::Full);
    let mut queue = VecDeque::from([0]);
    while let Some(pc) = queue.pop_front() {
        let Some(state) = inputs[pc] else { continue };
        let after = step_exec_state(state, &prog.instrs[pc], prog.target);
        for &succ in &cfg.succs[pc] {
            let next = match inputs[succ] {
                None => after,
                Some(ExecState::NarrowedUnknown) => continue,
                Some(old) if old == after => continue,
                Some(_) => ExecState::NarrowedUnknown,
            };
            inputs[succ] = Some(next);
            queue.push_back(succ);
        }
    }
    inputs
        .into_iter()
        .map(|s| !matches!(s, Some(ExecState::Full)))
        .collect()
}

fn step_exec_state(state: ExecState, ins: &Instr, target: mica_isa::Target) -> ExecState {
    let lower = ins.mnemonic.trim().to_ascii_lowercase();
    let norm = normalize_mnemonic(&lower);
    let is_saveexec = norm.contains("_saveexec_");
    if is_saveexec {
        if state == ExecState::Full {
            return ExecState::NarrowedFrom(ins.dsts.first().and_then(operand_save_key));
        }
        return ExecState::NarrowedUnknown;
    }
    if norm.starts_with("v_cmpx_") || norm.contains("_wrexec_") {
        return ExecState::NarrowedUnknown;
    }
    let writes_exec = super::effects::writes(ins, target).any(|op| {
        matches!(op, Operand::Named(n) if matches!(n.to_ascii_lowercase().as_str(), "exec" | "exec_lo" | "exec_hi"))
    });
    if writes_exec {
        let dst_is_exec =
            matches!(ins.dsts.as_slice(), [Operand::Named(n)] if n.eq_ignore_ascii_case("exec"));
        if dst_is_exec && norm == "s_mov_b64" {
            if matches!(ins.srcs.first(), Some(Operand::Int(-1))) {
                return ExecState::Full;
            }
            if let ExecState::NarrowedFrom(Some(k)) = state {
                if ins.srcs.first().and_then(operand_save_key) == Some(k) {
                    return ExecState::Full;
                }
            }
        }
        if dst_is_exec && matches!(norm, "s_xor_b64" | "s_or_b64") {
            if let ExecState::NarrowedFrom(Some(k)) = state {
                let has_exec = ins
                    .srcs
                    .iter()
                    .any(|op| matches!(op, Operand::Named(n) if n.eq_ignore_ascii_case("exec")));
                let has_saved = ins.srcs.iter().any(|op| operand_save_key(op) == Some(k));
                if has_exec && has_saved {
                    return if norm == "s_or_b64" {
                        ExecState::Full
                    } else {
                        ExecState::NarrowedFrom(Some(k))
                    };
                }
            }
        }
        return ExecState::NarrowedUnknown;
    }
    if let ExecState::NarrowedFrom(Some(k)) = state {
        let clobbers = super::effects::writes(ins, target).any(|op| match (k, op) {
            (SaveKey::Virt(id), Operand::Virt(d) | Operand::VirtSlice { id: d, .. }) => d.0 == id,
            (
                SaveKey::PhysS(s),
                Operand::Phys {
                    file: RegFile::S,
                    start,
                    count,
                },
            ) => ranges_overlap(s, 2, *start, *count),
            _ => false,
        });
        if clobbers {
            return ExecState::NarrowedUnknown;
        }
    }
    state
}

pub(super) fn build_independent_cfg(
    instrs: &[Instr],
    violations: &mut Vec<RegAllocViolation>,
) -> LocalCfg {
    let n = instrs.len();
    let mut labels = BTreeMap::new();
    for (i, ins) in instrs.iter().enumerate() {
        if let Some(lbl) = &ins.label {
            if labels.insert(lbl.clone(), i).is_some() {
                push_violation(
                    violations,
                    "CFG_DUPLICATE_LABEL",
                    format!("duplicate label '{lbl}' at instruction {i}"),
                    Some(i),
                    vec![],
                    None,
                );
            }
        }
    }

    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];

    let mut add_edge = |u: usize, v: usize| {
        if !succs[u].contains(&v) {
            succs[u].push(v);
        }
        if !preds[v].contains(&u) {
            preds[v].push(u);
        }
    };

    for (i, ins) in instrs.iter().enumerate() {
        if ins.is_label() || ins.wait_directive.is_some() {
            if i + 1 < n {
                add_edge(i, i + 1);
            }
            continue;
        }
        let op_class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class);
        match op_class {
            Some(OpClass::Endpgm) => {}
            Some(OpClass::Branch) => {
                let target_lbl = ins.srcs.iter().chain(&ins.dsts).find_map(|o| match o {
                    Operand::Label(l) => Some(l.as_str()),
                    _ => None,
                });
                if let Some(lbl) = target_lbl {
                    if let Some(&dst) = labels.get(lbl) {
                        add_edge(i, dst);
                    } else {
                        push_violation(
                            violations,
                            "CFG_UNRESOLVED_BRANCH",
                            format!(
                                "instruction {i} (`{}`) branches to undefined label '{lbl}'",
                                ins.mnemonic
                            ),
                            Some(i),
                            vec![],
                            None,
                        );
                    }
                } else {
                    push_violation(
                        violations,
                        "CFG_UNRESOLVED_BRANCH",
                        format!(
                            "branch instruction {i} (`{}`) has no label operand",
                            ins.mnemonic
                        ),
                        Some(i),
                        vec![],
                        None,
                    );
                }
                let lower = ins.mnemonic.trim().to_ascii_lowercase();
                if normalize_mnemonic(&lower) != "s_branch" && i + 1 < n {
                    add_edge(i, i + 1);
                }
            }
            _ => {
                if i + 1 < n {
                    add_edge(i, i + 1);
                }
            }
        }
    }

    let mut reachable = vec![false; n];
    if n > 0 {
        let mut q = VecDeque::new();
        reachable[0] = true;
        q.push_back(0);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    q.push_back(v);
                }
            }
        }
    }

    LocalCfg {
        succs,
        preds,
        reachable,
    }
}
