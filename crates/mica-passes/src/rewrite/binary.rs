//! Cross-basic-block wait motion, wait relaxation, and incremental NOP elimination/shrinking.

use std::collections::HashMap;

use crate::{hazards::HazardModel, waitcnt::analyze_asm_queues};
use mica_isa::{asm::ParsedOperand, OpClass};

use super::*;

fn wait_covers(outer: (Option<u8>, Option<u8>), inner: (Option<u8>, Option<u8>)) -> bool {
    let vm_ok = match outer.0 {
        None => true,
        Some(ov) => inner.0.is_some_and(|iv| iv <= ov),
    };
    let lgkm_ok = match outer.1 {
        None => true,
        Some(ol) => inner.1.is_some_and(|il| il <= ol),
    };
    vm_ok && lgkm_ok
}

fn wait_has_pending_side_effect(
    st: &crate::waitcnt::AsmQueueState,
    vm: Option<u8>,
    lgkm: Option<u8>,
) -> bool {
    if vm.is_some()
        && (st.vm_saturated
            || st.vm.iter().any(|op| {
                matches!(
                    op.class,
                    OpClass::VmemLdsDma | OpClass::VmemStore | OpClass::ScratchStore
                )
            }))
    {
        return true;
    }
    if lgkm.is_some()
        && (st.lgkm_saturated || st.lgkm.iter().any(|op| op.class == OpClass::DsWrite))
    {
        return true;
    }
    false
}

/// Relaxes over-conservative explicit `vmcnt(v)` / `lgkmcnt(l)` waits to the largest count
/// that still passes independent wait and hazard checks across the entire CFG.
pub(super) fn relax_waits_in_blocks(
    items: &mut [Item],
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let f = items_to_flow(items)?;
    let in_q = analyze_asm_queues(&f, target)?;
    let mut fast_meta = crate::waitcnt::precompute_fast_wait_meta(&f);
    let protected = clause_protected(items);
    let max_vm = target.spec().max_vmcnt.min(14);
    let max_lgkm = target.spec().max_lgkmcnt.min(14);

    let mut changed = false;
    let mut instr_idx = 0usize;
    let mut item_to_instr = vec![None; items.len()];
    for (p, it) in items.iter().enumerate() {
        if matches!(it, Item::Instr(_)) {
            item_to_instr[p] = Some(instr_idx);
            instr_idx += 1;
        }
    }
    let has_later_lds_hazard = |slice: &[Item]| -> bool {
        for it in slice {
            let Item::Instr(next) = it else { break };
            if next.mnemonic == "s_waitcnt" {
                if let Some((_, Some(0))) = explicit_vm_lgkm_wait(next) {
                    return false;
                }
            }
            let spec = lookup_op(&next.mnemonic, next.has_lds_mod());
            match spec.map(|s| s.class) {
                Some(OpClass::Barrier | OpClass::Branch | OpClass::Endpgm) => return true,
                Some(OpClass::DsWrite | OpClass::VmemLdsDma) => return true,
                _ => {}
            }
        }
        false
    };
    let has_later_vm_store = |slice: &[Item]| -> bool {
        for it in slice {
            let Item::Instr(next) = it else { break };
            if next.mnemonic == "s_waitcnt" {
                if let Some((Some(0), _)) = explicit_vm_lgkm_wait(next) {
                    return false;
                }
            }
            let spec = lookup_op(&next.mnemonic, next.has_lds_mod());
            match spec.map(|s| s.class) {
                Some(OpClass::Barrier | OpClass::Branch | OpClass::Endpgm) => return true,
                Some(OpClass::VmemStore | OpClass::ScratchStore) => return true,
                _ => {}
            }
        }
        false
    };

    for pos in 0..items.len() {
        let Some(cur) = item_to_instr[pos] else {
            continue;
        };
        let Item::Instr(ins) = &items[pos] else {
            continue;
        };
        if protected.contains(&pos) {
            continue;
        }
        let Some((vm, lgkm)) = explicit_vm_lgkm_wait(ins) else {
            continue;
        };
        let st = &in_q[cur];
        let mut best_vm = vm;
        let mut best_lgkm = lgkm;

        // Only relax `vmcnt` when no store or LDS DMA is in flight and no store follows a pending load.
        if let Some(v) = vm {
            let side_fx = st.vm.iter().any(|op| {
                matches!(
                    op.class,
                    OpClass::VmemLdsDma | OpClass::VmemStore | OpClass::ScratchStore
                )
            });
            let war_risk = st.vm.iter().any(|op| op.class == OpClass::VmemLoad)
                && has_later_vm_store(&items[pos + 1..]);
            if !st.vm_saturated && !side_fx && !war_risk && st.vm.len() > usize::from(v) + 1 {
                let top = (st.vm.len() - 1).min(usize::from(max_vm)) as u8;
                let mut lo = v;
                let mut hi = top;
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    fast_meta[cur].wait_vm = Some(mid);
                    fast_meta[cur].wait_lgkm = best_lgkm;
                    if crate::waitcnt::verify_flow_waits_clean_with_meta(&f, &fast_meta, target) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                fast_meta[cur].wait_vm = Some(lo);
                fast_meta[cur].wait_lgkm = best_lgkm;
                if lo > v {
                    items[pos] = Item::Instr(make_wait_instr(Some(lo), best_lgkm).unwrap());
                    best_vm = Some(lo);
                }
            }
        }

        // Only relax `lgkmcnt` when no unordered SMEM/Clock or DsWrite is in flight, and no
        // barrier/DsWrite/LDS DMA can overwrite LDS before an in-flight DsRead completes (WAR).
        if let Some(l) = lgkm {
            let side_fx = st
                .lgkm
                .iter()
                .any(|op| matches!(op.class, OpClass::Smem | OpClass::Clock | OpClass::DsWrite));
            let war_risk = st.lgkm.iter().any(|op| op.class == OpClass::DsRead)
                && has_later_lds_hazard(&items[pos + 1..]);
            if !st.lgkm_saturated && !side_fx && !war_risk && st.lgkm.len() > usize::from(l) + 1 {
                let top = (st.lgkm.len() - 1).min(usize::from(max_lgkm)) as u8;
                let mut lo = l;
                let mut hi = top;
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    fast_meta[cur].wait_vm = best_vm;
                    fast_meta[cur].wait_lgkm = Some(mid);
                    if crate::waitcnt::verify_flow_waits_clean_with_meta(&f, &fast_meta, target) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                fast_meta[cur].wait_vm = best_vm;
                fast_meta[cur].wait_lgkm = Some(lo);
                if lo > l {
                    items[pos] = Item::Instr(make_wait_instr(best_vm, Some(lo)).unwrap());
                    best_lgkm = Some(lo);
                }
            }
        }

        if best_vm != vm || best_lgkm != lgkm {
            stats.waits_relaxed += 1;
            changed = true;
        }
    }
    Ok(changed)
}

/// Moves waits across unconditional single-predecessor branches and conditional exits
/// where the alternate arm already drains the same wait.
pub(super) fn move_across_branches(
    items: &mut Vec<Item>,
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let cfg = items_to_flow(items)?;
    let in_q = analyze_asm_queues(&cfg, target)?;
    let protected = clause_protected(items);

    let mut positions = Vec::with_capacity(cfg.instrs.len());
    for (pos, item) in items.iter().enumerate() {
        if matches!(item, Item::Instr(_)) {
            positions.push(pos);
        }
    }

    let mut moved: HashMap<usize, Item> = HashMap::new();
    let mut removed: HashSet<usize> = HashSet::new();

    // Pass 1: unconditional s_branch -> single-predecessor target (forward or backward, dst > 0).
    for (dst, preds) in cfg.preds.iter().enumerate().skip(1) {
        let &[src] = preds.as_slice() else { continue };
        let branch = &cfg.instrs[src];
        if src == dst
            || branch.mnemonic != "s_branch"
            || !cfg.reachable[src]
            || !matches!(branch.operands.first(), Some(ParsedOperand::Symbol(_)))
        {
            continue;
        }
        let i = positions[src];
        if i == 0 || removed.contains(&(i - 1)) || protected.contains(&(i - 1)) {
            continue;
        }
        if let Item::Instr(w) = &items[i - 1] {
            if explicit_vm_lgkm_wait(w).is_some() && !protected.contains(&positions[dst]) {
                moved.insert(positions[dst], items[i - 1].clone());
                removed.insert(i - 1);
            }
        }
    }

    // Pass 2: conditional s_cbranch_* where one single-pred arm already covers the wait
    // (or exits via s_endpgm with no pending stores/DMAs); move the wait into the other arm.
    for (src, branch) in cfg.instrs.iter().enumerate() {
        if !cfg.reachable[src]
            || !branch.mnemonic.starts_with("s_cbranch_")
            || cfg.succs[src].len() != 2
        {
            continue;
        }
        let i = positions[src];
        if i == 0 || removed.contains(&(i - 1)) || protected.contains(&(i - 1)) {
            continue;
        }
        let Item::Instr(wait_ins) = &items[i - 1] else {
            continue;
        };
        let Some(wait_spec) = explicit_vm_lgkm_wait(wait_ins) else {
            continue;
        };
        let s0 = cfg.succs[src][0];
        let s1 = cfg.succs[src][1];
        if s0 == src || s1 == src || cfg.preds[s0] != [src] || cfg.preds[s1] != [src] {
            continue;
        }
        if src == 0 {
            continue;
        }
        // `items[i - 1]` is the wait instruction right before the branch, whose incoming queue
        // snapshot is `in_q[src - 1]` (not `in_q[src]`, which is post-wait).
        let side_fx = wait_has_pending_side_effect(&in_q[src - 1], wait_spec.0, wait_spec.1);
        let covers = |idx: usize| -> bool {
            let ins = &cfg.instrs[idx];
            if let Some(inner) = explicit_vm_lgkm_wait(ins) {
                wait_covers(wait_spec, inner)
            } else {
                !side_fx && ins.mnemonic == "s_endpgm"
            }
        };
        let target_arm = if covers(s0) && !covers(s1) {
            Some(s1)
        } else if covers(s1) && !covers(s0) {
            Some(s0)
        } else {
            None
        };
        if let Some(arm) = target_arm {
            if !moved.contains_key(&positions[arm])
                && arm > src
                && !protected.contains(&positions[arm])
            {
                moved.insert(positions[arm], items[i - 1].clone());
                removed.insert(i - 1);
            }
        }
    }

    let count = moved.len();
    if count > 0 {
        let mut trial = Vec::with_capacity(items.len());
        for (pos, item) in items.iter().enumerate() {
            if let Some(m) = moved.remove(&pos) {
                trial.push(m);
            }
            if !removed.contains(&pos) {
                trial.push(item.clone());
            }
        }
        if is_verified_clean(&trial, target) {
            *items = trial;
            stats.branch_waits_moved += count;
            return Ok(true);
        }
        return Ok(false);
    }

    // Pass 3: conditional s_cbranch_* where neither arm starts with a covering wait or s_endpgm,
    // yet only one arm actually consumes the awaited register(s) (verified by full CFG wait+hazard check).
    let build_single_arm_trial = |remove_pos: usize, insert_before: usize| -> Vec<Item> {
        let wait_item = items[remove_pos].clone();
        let mut trial = Vec::with_capacity(items.len());
        for (pos, item) in items.iter().enumerate() {
            if pos == insert_before {
                trial.push(wait_item.clone());
            }
            if pos != remove_pos {
                trial.push(item.clone());
            }
        }
        trial
    };
    for (src, branch) in cfg.instrs.iter().enumerate() {
        if src == 0
            || !cfg.reachable[src]
            || !branch.mnemonic.starts_with("s_cbranch_")
            || cfg.succs[src].len() != 2
        {
            continue;
        }
        let i = positions[src];
        if i == 0 || protected.contains(&(i - 1)) {
            continue;
        }
        let Item::Instr(wait_ins) = &items[i - 1] else {
            continue;
        };
        let Some(wait_spec) = explicit_vm_lgkm_wait(wait_ins) else {
            continue;
        };
        let s0 = cfg.succs[src][0];
        let s1 = cfg.succs[src][1];
        if s0 <= src || s1 <= src || cfg.preds[s0] != [src] || cfg.preds[s1] != [src] {
            continue;
        }
        if wait_has_pending_side_effect(&in_q[src - 1], wait_spec.0, wait_spec.1) {
            continue;
        }
        let p0 = positions[s0];
        let p1 = positions[s1];
        let t0 = if !protected.contains(&p0) {
            let trial = build_single_arm_trial(i - 1, p0);
            is_verified_clean(&trial, target).then_some(trial)
        } else {
            None
        };
        let t1 = if !protected.contains(&p1) {
            let trial = build_single_arm_trial(i - 1, p1);
            is_verified_clean(&trial, target).then_some(trial)
        } else {
            None
        };
        match (t0, t1) {
            (Some(trial), None) | (None, Some(trial)) => {
                *items = trial;
                stats.branch_waits_moved += 1;
                return Ok(true);
            }
            _ => {}
        }
    }
    Ok(false)
}

/// Removes fully redundant `s_nop` instructions and shrinks oversized `s_nop k` using an
/// incremental local 16-state window hazard model (zero text re-parsing).
pub(super) fn eliminate_and_shrink_nops(
    items: &mut Vec<Item>,
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let protected = clause_protected(items);
    let f = items_to_flow(items)?;
    let mut model = HazardModel::new(&f);

    let mut nop_sites: Vec<(usize, usize, u8)> = Vec::new();
    let mut instr_idx = 0usize;
    for (pos, it) in items.iter().enumerate() {
        let Item::Instr(ins) = it else { continue };
        let cur = instr_idx;
        instr_idx += 1;
        if ins.mnemonic == "s_nop" && !protected.contains(&pos) {
            if let Some(ParsedOperand::Int(v)) = ins.operands.first() {
                nop_sites.push((pos, cur, (*v).clamp(0, 15) as u8));
            }
        }
    }

    let mut edits: Vec<(usize, Option<u8>)> = Vec::new();
    for (pos, idx, orig_imm) in nop_sites.into_iter().rev() {
        model.set_step(idx, 0);
        if model.check_local_window(idx, target) {
            stats.nops_removed += 1;
            stats.nop_wait_states_saved += usize::from(orig_imm) + 1;
            edits.push((pos, None));
            continue;
        }
        if orig_imm == 0 {
            model.set_step(idx, 1);
            continue;
        }
        let mut lo = 0u8;
        let mut hi = orig_imm;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            model.set_step(idx, u32::from(mid) + 1);
            if model.check_local_window(idx, target) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        if lo < orig_imm {
            model.set_step(idx, u32::from(lo) + 1);
            stats.nops_shrunk += 1;
            stats.nop_wait_states_saved += usize::from(orig_imm - lo);
            edits.push((pos, Some(lo)));
        } else {
            model.set_step(idx, u32::from(orig_imm) + 1);
        }
    }

    let changed = !edits.is_empty();
    for (pos, next) in edits {
        match next {
            None => {
                items.remove(pos);
            }
            Some(imm) => {
                items[pos] = Item::Instr(parse_wait_instr(&format!("s_nop {imm}"))?);
            }
        }
    }
    Ok(changed)
}
