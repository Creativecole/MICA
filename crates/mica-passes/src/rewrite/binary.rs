//! Cross-basic-block wait motion, wait relaxation, and incremental NOP elimination/shrinking.

use std::collections::HashMap;

use crate::{
    hazards::HazardModel,
    waitcnt::{analyze_asm_queues_fast, verify_flow_waits_clean_with_cfg},
};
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
        && (st.lgkm_saturated
            || st
                .lgkm
                .iter()
                .any(|op| matches!(op.class, OpClass::DsWrite | OpClass::Smem)))
    {
        return true;
    }
    false
}

/// Computes backward CFG reachability of LDS WAR hazards (`DsWrite | VmemLdsDma | Barrier`
/// before `lgkmcnt(0)`) and VMEM WAR hazards (`VmemStore | ScratchStore | Barrier` before
/// `vmcnt(0)`) starting at each instruction, or just after it for wait relaxation.
fn compute_war_reachability(
    f: &crate::flow::Flow,
    include_current: bool,
) -> (Vec<bool>, Vec<bool>) {
    let n = f.instrs.len();
    let mut lds_gen = vec![false; n];
    let mut lds_kill = vec![false; n];
    let mut vm_gen = vec![false; n];
    let mut vm_kill = vec![false; n];

    for (i, ins) in f.instrs.iter().enumerate() {
        if ins.mnemonic == "s_waitcnt" {
            let (w_vm, w_lgkm, _) = ins.wait_counts();
            if w_lgkm == Some(0) {
                lds_kill[i] = true;
            }
            if w_vm == Some(0) {
                vm_kill[i] = true;
            }
            continue;
        }
        let mnem = ins.mnemonic.as_str();
        let class = lookup_op(mnem, ins.has_lds_mod()).map(|s| s.class);
        if mica_isa::facts::is_mem_fence(mnem) || class == Some(OpClass::Barrier) {
            lds_gen[i] = true;
            vm_gen[i] = true;
            continue;
        }
        if mica_isa::facts::is_smem_store_or_atomic(mnem) {
            vm_gen[i] = true;
            continue;
        }
        match class {
            Some(OpClass::DsWrite | OpClass::VmemLdsDma) => {
                lds_gen[i] = true;
            }
            Some(OpClass::VmemStore | OpClass::ScratchStore) => {
                vm_gen[i] = true;
                if mnem.starts_with("flat_") {
                    lds_gen[i] = true;
                }
            }
            _ => {}
        }
    }

    // `after[i]` = hazard reachable along some path starting from a successor of `i`.
    // `at[i]` = hazard reachable starting at `i` itself.
    let mut lds_after = vec![false; n];
    let mut lds_at = lds_gen.clone();
    let mut vm_after = vec![false; n];
    let mut vm_at = vm_gen.clone();

    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            if !f.reachable[i] {
                continue;
            }
            let la = f.succs[i].iter().any(|&s| f.reachable[s] && lds_at[s]);
            let lat = lds_gen[i] || (!lds_kill[i] && la);
            let va = f.succs[i].iter().any(|&s| f.reachable[s] && vm_at[s]);
            let vat = vm_gen[i] || (!vm_kill[i] && va);
            if la != lds_after[i] || lat != lds_at[i] || va != vm_after[i] || vat != vm_at[i] {
                lds_after[i] = la;
                lds_at[i] = lat;
                vm_after[i] = va;
                vm_at[i] = vat;
                changed = true;
            }
        }
    }
    if include_current {
        (lds_at, vm_at)
    } else {
        (lds_after, vm_after)
    }
}

/// Relaxes over-conservative explicit `vmcnt(v)` / `lgkmcnt(l)` waits to the largest count
/// that still passes independent wait and hazard checks across the entire CFG.
pub(super) fn relax_waits_in_blocks(
    items: &mut [Item],
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let f = items_to_flow(items)?;
    let bcfg = f.block_cfg();
    let in_q = analyze_asm_queues_fast(&f, target)?;
    let (lds_war_after, vm_war_after) = compute_war_reachability(&f, false);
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

        // Only relax `vmcnt` when no store or LDS DMA is in flight and no store/barrier is
        // reachable along any CFG path before the next `vmcnt(0)` drain.
        if let Some(v) = vm {
            let side_fx = st.vm.iter().any(|op| {
                matches!(
                    op.class,
                    OpClass::VmemLdsDma | OpClass::VmemStore | OpClass::ScratchStore
                )
            });
            let has_flat_load = st
                .vm
                .iter()
                .any(|op| f.instrs[op.producer_idx].mnemonic.starts_with("flat_"));
            let war_risk = (st
                .vm
                .iter()
                .any(|op| matches!(op.class, OpClass::VmemLoad | OpClass::ScratchLoad))
                && vm_war_after[cur])
                || (has_flat_load && lds_war_after[cur]);
            if !st.vm_saturated && !side_fx && !war_risk && st.vm.len() > usize::from(v) + 1 {
                let top = (st.vm.len() - 1).min(usize::from(max_vm)) as u8;
                let mut lo = v;
                let mut hi = top;
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    fast_meta[cur].wait_vm = Some(mid);
                    fast_meta[cur].wait_lgkm = best_lgkm;
                    if verify_flow_waits_clean_with_cfg(&bcfg, &fast_meta, target) {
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
        // barrier/DsWrite/LDS DMA is reachable before the next `lgkmcnt(0)` drain.
        if let Some(l) = lgkm {
            let side_fx = st
                .lgkm
                .iter()
                .any(|op| matches!(op.class, OpClass::Smem | OpClass::Clock | OpClass::DsWrite));
            let war_risk =
                st.lgkm.iter().any(|op| op.class == OpClass::DsRead) && lds_war_after[cur];
            if !st.lgkm_saturated && !side_fx && !war_risk && st.lgkm.len() > usize::from(l) + 1 {
                let top = (st.lgkm.len() - 1).min(usize::from(max_lgkm)) as u8;
                let mut lo = l;
                let mut hi = top;
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    fast_meta[cur].wait_vm = best_vm;
                    fast_meta[cur].wait_lgkm = Some(mid);
                    if verify_flow_waits_clean_with_cfg(&bcfg, &fast_meta, target) {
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
    // Branch and label motion require an adjacent wait. Loop hoisting
    // also accepts interior waits, so check actual edges, including numeric targets.
    let adjacent = items.windows(2).any(|pair| {
        matches!(&pair[0], Item::Instr(ins) if ins.mnemonic == "s_waitcnt")
            && match &pair[1] {
                Item::Label(_) => true,
                Item::Instr(ins) => {
                    ins.mnemonic == "s_branch" || ins.mnemonic.starts_with("s_cbranch_")
                }
            }
    });
    if !adjacent
        && !cfg
            .succs
            .iter()
            .enumerate()
            .any(|(i, edges)| edges.iter().any(|&j| j <= i))
    {
        return Ok(false);
    }
    let in_q = analyze_asm_queues_fast(&cfg, target)?;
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

    // Pass 3: conditional s_cbranch_* (including loop-latch backedges!) where one single-pred arm
    // consumes the awaited register(s) while the alternate arm (e.g. loop backedge or cold path)
    // does not need the wait, verified by full CFG wait+hazard check.
    let (lds_at, vm_at) = compute_war_reachability(&cfg, true);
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
        if s0 == src || s1 == src {
            continue;
        }
        let st_before = &in_q[src - 1];
        if wait_has_pending_side_effect(st_before, wait_spec.0, wait_spec.1) {
            continue;
        }
        // The chosen arm still starts with the wait. Only the bypass must
        // be free of conflicting writes, including those after reconvergence.
        let needs_vm = wait_spec.0.is_some()
            && st_before
                .vm
                .iter()
                .any(|op| matches!(op.class, OpClass::VmemLoad | OpClass::ScratchLoad));
        let needs_flat_lds = wait_spec.0.is_some()
            && st_before
                .vm
                .iter()
                .any(|op| cfg.instrs[op.producer_idx].mnemonic.starts_with("flat_"));
        let needs_lds = needs_flat_lds
            || (wait_spec.1.is_some()
                && st_before.lgkm.iter().any(|op| op.class == OpClass::DsRead));
        let safe_bypass = |arm: usize| !(needs_vm && vm_at[arm] || needs_lds && lds_at[arm]);

        let p0 = positions[s0];
        let p1 = positions[s1];
        let s0_single = cfg.preds[s0] == [src] && !protected.contains(&p0);
        let s1_single = cfg.preds[s1] == [src] && !protected.contains(&p1);
        let t0 = if s0_single && s0 != src - 1 && safe_bypass(s1) {
            let trial = build_single_arm_trial(i - 1, p0);
            is_verified_clean(&trial, target).then_some(trial)
        } else {
            None
        };
        let t1 = if s1_single && s1 != src - 1 && safe_bypass(s0) {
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

    // Pass 4: single-predecessor fallthrough label crossing (`s_waitcnt ...; .Lnext: op` where
    // `.Lnext` has only the wait as predecessor -> move wait after `.Lnext:` so sinking can cross).
    for (src, ins) in cfg.instrs.iter().enumerate() {
        if !cfg.reachable[src] || explicit_vm_lgkm_wait(ins).is_none() {
            continue;
        }
        let &[dst] = cfg.succs[src].as_slice() else {
            continue;
        };
        if dst != src + 1 || cfg.preds[dst] != [src] {
            continue;
        }
        let pos = positions[src];
        let dst_pos = positions[dst];
        if dst_pos <= pos + 1 || protected.contains(&pos) || protected.contains(&dst_pos) {
            continue;
        }
        // Only cross when strictly labels sit between `pos` and `dst_pos`.
        if !items[(pos + 1)..dst_pos]
            .iter()
            .all(|it| matches!(it, Item::Label(_)))
        {
            continue;
        }
        let trial = build_single_arm_trial(pos, dst_pos);
        if is_verified_clean(&trial, target) {
            *items = trial;
            stats.branch_waits_moved += 1;
            return Ok(true);
        }
    }

    // Pass 5: loop-invariant wait hoisting to a single unconditional preheader when the loop body
    // issues zero producers on the wait's counter queue(s).
    for latch in 0..cfg.instrs.len() {
        if !cfg.reachable[latch] {
            continue;
        }
        for &header in &cfg.succs[latch] {
            if header > latch || !cfg.reachable[header] {
                continue;
            }
            // Collect natural loop body by backward reachability from `latch` stopping at `header`.
            let mut in_loop = vec![false; cfg.instrs.len()];
            in_loop[header] = true;
            let mut stack = Vec::new();
            if !in_loop[latch] {
                in_loop[latch] = true;
                stack.push(latch);
            }
            while let Some(u) = stack.pop() {
                for &p in &cfg.preds[u] {
                    if cfg.reachable[p] && !in_loop[p] {
                        in_loop[p] = true;
                        stack.push(p);
                    }
                }
            }
            // Reject irreducible multi-entry loops where an alternate entry can bypass `pre`.
            if header != 0 && in_loop[0] {
                continue;
            }
            let single_entry = (0..cfg.instrs.len()).all(|u| {
                !in_loop[u]
                    || u == header
                    || cfg.preds[u]
                        .iter()
                        .all(|&p| !cfg.reachable[p] || in_loop[p])
            });
            if !single_entry {
                continue;
            }
            // Require a single outside entry predecessor (preheader) whose sole successor is `header`.
            let outside_preds: Vec<usize> = cfg.preds[header]
                .iter()
                .copied()
                .filter(|&p| cfg.reachable[p] && !in_loop[p])
                .collect();
            let &[pre] = outside_preds.as_slice() else {
                continue;
            };
            if cfg.succs[pre] != [header] {
                continue;
            }
            let pre_pos = positions[pre];
            let insert_pos = if cfg.instrs[pre].mnemonic == "s_branch" {
                pre_pos
            } else {
                pre_pos + 1
            };
            if protected.contains(&pre_pos) || protected.contains(&insert_pos) {
                continue;
            }

            let mut loop_has_vm = false;
            let mut loop_has_lgkm = false;
            for (idx, ins) in cfg.instrs.iter().enumerate() {
                if !in_loop[idx] {
                    continue;
                }
                if let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) {
                    match spec.queue {
                        mica_isa::WaitQueue::Vmcnt => loop_has_vm = true,
                        mica_isa::WaitQueue::Lgkmcnt => loop_has_lgkm = true,
                        _ => {}
                    }
                }
            }

            for (idx, ins) in cfg.instrs.iter().enumerate() {
                if !in_loop[idx] {
                    continue;
                }
                let Some((vm, lgkm)) = explicit_vm_lgkm_wait(ins) else {
                    continue;
                };
                let vm_inv = vm.is_none() || !loop_has_vm;
                let lgkm_inv = lgkm.is_none() || !loop_has_lgkm;
                if !vm_inv || !lgkm_inv {
                    continue;
                }
                let wait_pos = positions[idx];
                if protected.contains(&wait_pos) || insert_pos >= wait_pos {
                    continue;
                }
                let trial = build_single_arm_trial(wait_pos, insert_pos);
                if is_verified_clean(&trial, target) {
                    *items = trial;
                    stats.branch_waits_moved += 1;
                    return Ok(true);
                }
            }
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

    if nop_sites.is_empty() {
        return Ok(false);
    }
    let f = items_to_flow(items)?;
    let mut model = HazardModel::new(&f);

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
    // Edits are in descending order. Compact the listing once even when
    // thousands of NOPs disappear from the same large kernel.
    let mut removed = Vec::new();
    for (pos, next) in edits {
        match next {
            None => removed.push(pos),
            Some(imm) => items[pos] = Item::Instr(parse_wait_instr(&format!("s_nop {imm}"))?),
        }
    }
    if !removed.is_empty() {
        let mut pos = 0;
        items.retain(|_| {
            let keep = removed.last() != Some(&pos);
            if !keep {
                removed.pop();
            }
            pos += 1;
            keep
        });
    }
    Ok(changed)
}
