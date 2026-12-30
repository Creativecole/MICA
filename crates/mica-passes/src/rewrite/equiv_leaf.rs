//! Independent checks for fixed-PC scheduling and wait elimination.

use super::{equiv::EquivalenceReport, equiv_indep::indep_rw, leaf};
use crate::flow::{Flow, Instruction};
use mica_isa::{asm::ParsedMod, lookup_op, OpClass, Target};

/// Verify each inversion of the original instruction sequence before
/// compaction. Memory operations retain their relative order even when
/// their addresses appear disjoint. No alias assumption is needed.
pub(super) fn check_order(cfg: &Flow, order: &[usize], target: Target) -> Result<(), String> {
    const MAX_MOVE: usize = 32;
    let code = &cfg.instrs;
    let mut seen = vec![false; code.len()];
    for (i, &j) in order.iter().enumerate() {
        if j >= code.len() || seen[j] || i.abs_diff(j) > MAX_MOVE {
            return Err("invalid local instruction permutation".into());
        }
        if (i.min(j)..i.max(j)).any(|k| cfg.succs[k] != [k + 1] || cfg.preds[k + 1] != [k]) {
            return Err("local reorder crosses a control-flow edge".into());
        }
        seen[j] = true;
    }
    if order.len() != code.len() {
        return Err("missing instruction in permutation".into());
    }
    // A later position j can contain a source before a only if j - MAX_MOVE < a.
    for (i, &a) in order.iter().enumerate() {
        for &b in &order[i + 1..(a + MAX_MOVE).min(code.len()).max(i + 1)] {
            if b < a {
                check_pair(&code[a], &code[b], target)?;
            }
        }
    }
    Ok(())
}

fn check_pair(a: &Instruction, b: &Instruction, target: Target) -> Result<(), String> {
    let class = |op: &Instruction| lookup_op(&op.mnemonic, op.has_lds_mod()).map(|s| s.class);
    let alu = |op: &Instruction| {
        matches!(
            class(op),
            Some(OpClass::Valu | OpClass::Mfma | OpClass::Salu)
        )
    };
    let x = indep_rw(a, target);
    let y = indep_rw(b, target);
    let m0_gap = a.text.starts_with("s_mov_b32 m0, ") && b.text == "s_nop 1";
    if (!alu(a) && !alu(b)) || x.conflicts_with(&y) || ((x.is_fence || y.is_fence) && !m0_gap) {
        return Err(format!(
            "unverified local reorder: {} across {}",
            a.text, b.text
        ));
    }
    Ok(())
}

/// An explicit VM/LGKM wait immediately followed by an unchanged drain
/// of both queues has no effect on the state after the pair.
/// Keeping every other instruction identical fixes every register and
/// memory dependency as well as each saved PC and branch displacement.
pub(super) fn verify(
    original: &str,
    candidate: &str,
    target: Target,
) -> Result<EquivalenceReport, String> {
    let a = leaf::Listing::parse(original)?;
    let b = leaf::Listing::parse(candidate)?;
    let x = &a.cfg;
    let y = &b.cfg;
    if a.labels != b.labels
        || x.instrs.len() != y.instrs.len()
        || !x.succs.iter().eq(y.succs.iter())
    {
        return Err("packed leaf control flow changed".into());
    }
    let mut removed = 0;
    for (i, (u, v)) in x.instrs.iter().zip(&y.instrs).enumerate() {
        if u.text == v.text {
            continue;
        }
        if u.mnemonic!="s_waitcnt" || !u.operands.is_empty() || u.mods.is_empty()
            || !u.mods.iter().all(|m|matches!(m,ParsedMod::WaitCount{counter,..} if counter=="vmcnt" || counter=="lgkmcnt"))
            || v.text != "s_nop 0" || x.succs[i]!=[i+1]
            || x.instrs[i+1].text!="s_waitcnt vmcnt(0) lgkmcnt(0)"
            || y.instrs[i+1].text!=x.instrs[i+1].text {
            return Err(format!("unverified change at packed leaf instruction {i}"));
        }
        removed += 1;
    }
    leaf::audit(original, x, target)?;
    if removed > 0 {
        leaf::audit(candidate, y, target)?;
    }
    let count = |m: &str| x.instrs.iter().filter(|ins| ins.mnemonic == m).count();
    let waits = count("s_waitcnt");
    let nops = count("s_nop");
    let ops = x.instrs.len() - waits - nops;
    Ok(EquivalenceReport {
        verified: true,
        target: target.name().into(),
        kernels_checked: 1,
        scope: "cfg+dependency-dag+audit".into(),
        blocks_checked: x.block_cfg().blocks.len(),
        ops_checked: ops,
        dep_edges_checked: 0,
        reordered_ops: 0,
        cross_block_moves: 0,
        waits_before: waits,
        waits_after: waits - removed,
        nops_before: nops,
        nops_after: nops + removed,
    })
}
