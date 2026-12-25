//! Wait elimination, intra-block wait sinking, and adjacent wait merging passes.

use std::collections::HashSet;

use mica_ir::{Instr, InstrMod};
use mica_isa::{
    asm::{ParsedInstruction, ParsedMod},
    lookup_op, OpClass, Target, WaitQueue,
};

use super::{
    alias, clause_protected, dep, explicit_vm_lgkm_wait, format_wait, is_block_boundary,
    items_to_flow, make_wait_instr, parse_wait_instr, Item, WaitOptStats,
};
use crate::{
    hazards::HazardModel,
    waitcnt::{
        analyze_asm_queues_fast, fold_waits, precompute_fast_wait_meta,
        verify_flow_waits_clean_with_cfg, PhysReg,
    },
};

pub(super) fn eliminate_redundant_waits(
    items: &mut Vec<Item>,
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let f = items_to_flow(items)?;
    let in_q = analyze_asm_queues_fast(&f, target)?;
    let protected = clause_protected(items);

    let mut updates = Vec::new();
    let mut instr_idx = 0usize;
    for (pos, item) in items.iter().enumerate() {
        let Item::Instr(ins) = item else { continue };
        let cur = instr_idx;
        instr_idx += 1;
        if protected.contains(&pos) {
            continue;
        }
        let Some((vm, lgkm)) = explicit_vm_lgkm_wait(ins) else {
            continue;
        };
        let st = &in_q[cur];
        let next_vm = vm.filter(|&v| st.vm_saturated || st.vm.len() > usize::from(v));
        let next_lgkm = lgkm.filter(|&l| st.lgkm_saturated || st.lgkm.len() > usize::from(l));
        if next_vm != vm || next_lgkm != lgkm {
            updates.push((pos, cur, next_vm, next_lgkm));
        }
    }

    if updates.is_empty() {
        return Ok(false);
    }

    let mut haz_model = HazardModel::new(&f);
    let mut to_remove: Vec<usize> = Vec::new();
    let mut changed = false;

    // Wait coverage is unchanged by construction when dropping clauses whose queue is already
    // within threshold; only deleting a whole `s_waitcnt` removes 1 wait-state step (checked
    // locally in the 16-state hazard window without rebuilding `Flow`).
    for (pos, cur, next_vm, next_lgkm) in updates.into_iter().rev() {
        if let Some(ins) = make_wait_instr(next_vm, next_lgkm) {
            items[pos] = Item::Instr(ins);
            changed = true;
        } else {
            haz_model.set_step(cur, 0);
            if haz_model.check_local_window(cur, target) {
                to_remove.push(pos);
                stats.waits_eliminated += 1;
                changed = true;
            } else {
                haz_model.set_step(cur, 1);
            }
        }
    }

    if !to_remove.is_empty() {
        let remove_set: HashSet<usize> = to_remove.into_iter().collect();
        let mut idx = 0usize;
        items.retain(|_| {
            let keep = !remove_set.contains(&idx);
            idx += 1;
            keep
        });
    }
    Ok(changed)
}

pub(super) fn sink_waits_in_blocks(
    items: &mut [Item],
    target: Target,
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let whole_gpr_idx = items.iter().any(|it| {
        matches!(
            it,
            Item::Instr(ins)
                if matches!(ins.mnemonic.as_str(), "s_set_gpr_idx_on" | "s_set_gpr_idx_mode")
        )
    });
    if whole_gpr_idx {
        return Ok(false);
    }

    let f = items_to_flow(items)?;
    let bcfg = f.block_cfg();
    let in_q = analyze_asm_queues_fast(&f, target)?;
    let mut fast_meta = precompute_fast_wait_meta(&f);
    let mut haz_model = HazardModel::new(&f);
    let protected = clause_protected(items);

    let mut item_to_instr = vec![None; items.len()];
    let mut idx = 0usize;
    for (pos, item) in items.iter().enumerate() {
        if matches!(item, Item::Instr(_)) {
            item_to_instr[pos] = Some(idx);
            idx += 1;
        }
    }

    let mut blocks = Vec::new();
    let mut start = 0usize;
    for (pos, item) in items.iter().enumerate() {
        if is_block_boundary(item) {
            if start < pos {
                blocks.push(start..pos);
            }
            start = pos + 1;
        }
    }
    if start < items.len() {
        blocks.push(start..items.len());
    }

    let mut changed = false;
    for block in blocks {
        let block_refs: Vec<&ParsedInstruction> = items[block.clone()]
            .iter()
            .filter_map(|it| match it {
                Item::Instr(ins) => Some(ins),
                Item::Label(_) => None,
            })
            .collect();
        let mut block_mems = alias::analyze_block_memory(&block_refs, kernarg_ok);
        let mut prod_to_local = std::collections::HashMap::<usize, usize>::new();
        for (local_i, pos) in block.clone().enumerate() {
            if let Some(gi) = item_to_instr[pos] {
                prod_to_local.insert(gi, local_i);
            }
        }

        // Iterate backwards so sinking an earlier wait respects the final position of later waits.
        for pos in block.clone().rev() {
            let Item::Instr(wait_ins) = &items[pos] else {
                continue;
            };
            if protected.contains(&pos) {
                continue;
            }
            let Some((vm, lgkm)) = explicit_vm_lgkm_wait(wait_ins) else {
                continue;
            };
            let Some(instr_idx) = item_to_instr[pos] else {
                continue;
            };
            let st = &in_q[instr_idx];

            let mut awaited_regs = HashSet::<PhysReg>::new();
            let mut awaited_mem = Vec::<alias::MemoryAccess>::new();
            let mut awaited_special = false;

            let push_mem = |out: &mut Vec<alias::MemoryAccess>, op: &crate::waitcnt::InFlightOp| {
                if let Some(&li) = prod_to_local.get(&op.producer_idx) {
                    if let Some(m) = block_mems.get(li).and_then(|m| m.clone()) {
                        out.push(m);
                        return;
                    }
                }
                if let Some((space, kind)) =
                    alias::classify_space(&f.instrs[op.producer_idx], kernarg_ok)
                {
                    out.push(alias::MemoryAccess {
                        space,
                        kind,
                        base: None,
                        ranges: Vec::new(),
                        xor_mask: 0,
                    });
                } else if op.class != OpClass::VmemLoad && op.class != OpClass::ScratchLoad {
                    out.push(alias::MemoryAccess {
                        space: alias::AddressSpace::Unknown,
                        kind: alias::MemKind::Store,
                        base: None,
                        ranges: Vec::new(),
                        xor_mask: 0,
                    });
                }
            };

            if let Some(v) = vm {
                if st.vm_saturated {
                    awaited_special = true;
                }
                for op in &st.vm {
                    if matches!(
                        op.class,
                        OpClass::VmemLdsDma | OpClass::VmemStore | OpClass::ScratchStore
                    ) {
                        push_mem(&mut awaited_mem, op);
                    }
                    if st.vm_saturated || op.younger >= usize::from(v) {
                        awaited_regs.extend(op.writes.iter().copied());
                    }
                }
            }
            if let Some(l) = lgkm {
                if st.lgkm_saturated {
                    awaited_special = true;
                }
                for op in &st.lgkm {
                    if matches!(op.class, OpClass::Smem | OpClass::DsRead | OpClass::DsWrite) {
                        push_mem(&mut awaited_mem, op);
                    }
                    if st.lgkm_saturated || op.younger >= usize::from(l) {
                        awaited_regs.extend(op.writes.iter().copied());
                    }
                }
            }
            if awaited_special {
                continue;
            }

            let mut target_pos = pos;
            for (scan, item) in items.iter().enumerate().take(block.end).skip(pos + 1) {
                let Item::Instr(next) = item else {
                    break;
                };
                if protected.contains(&scan) || next.mnemonic == "s_waitcnt" {
                    break;
                }
                let Some(next_spec) = lookup_op(&next.mnemonic, next.has_lds_mod()) else {
                    break;
                };
                if (vm.is_some() && next_spec.queue == WaitQueue::Vmcnt)
                    || (lgkm.is_some() && next_spec.queue == WaitQueue::Lgkmcnt)
                {
                    break;
                }
                if next_spec.class == OpClass::Barrier
                    && awaited_mem.iter().any(|m| {
                        m.kind == alias::MemKind::LdsDma || m.space == alias::AddressSpace::Lds
                    })
                {
                    break;
                }
                let next_local = scan - block.start;
                if let Some(next_mem) = block_mems.get(next_local).and_then(|m| m.as_ref()) {
                    let mut blocked = false;
                    for am in &awaited_mem {
                        stats.alias_queries += 1;
                        if alias::may_alias(am, next_mem) == alias::AliasResult::MayAlias {
                            blocked = true;
                            break;
                        }
                        stats.no_alias_proven += 1;
                    }
                    if blocked {
                        break;
                    }
                }
                let next_rw = dep::full_rw(next);
                if next_rw.is_fence
                    || next_rw
                        .writes
                        .iter()
                        .chain(&next_rw.reads)
                        .any(|r| awaited_regs.contains(r))
                {
                    break;
                }
                target_pos = scan;
            }

            if target_pos <= pos {
                continue;
            }
            // Binary-search the farthest legal slot by rotating `fast_meta` and `haz_model`
            // directly in-place (zero `Flow` rebuilds inside the straight-line basic block).
            let i_pos = instr_idx;
            let mut best = pos;
            let mut lo = pos + 1;
            let mut hi = target_pos;
            // Try the farthest legal slot first. Most moves need one check.
            while lo <= hi {
                let mid = if hi == target_pos {
                    hi
                } else {
                    lo + (hi - lo) / 2
                };
                let i_mid = i_pos + (mid - pos);
                fast_meta[i_pos..=i_mid].rotate_left(1);
                haz_model.rotate_left(i_pos, i_mid);
                let ok = haz_model.check_local_window_range(i_pos, i_mid + 1, target)
                    && verify_flow_waits_clean_with_cfg(&bcfg, &fast_meta, target);
                fast_meta[i_pos..=i_mid].rotate_right(1);
                haz_model.rotate_right(i_pos, i_mid);
                if ok {
                    best = mid;
                    lo = mid + 1;
                } else {
                    if mid == 0 {
                        break;
                    }
                    hi = mid - 1;
                }
            }
            if best > pos {
                let i_best = i_pos + (best - pos);
                items[pos..=best].rotate_left(1);
                fast_meta[i_pos..=i_best].rotate_left(1);
                haz_model.rotate_left(i_pos, i_best);
                let local_pos = pos - block.start;
                let local_best = best - block.start;
                if local_best < block_mems.len() {
                    block_mems[local_pos..=local_best].rotate_left(1);
                }
                for li in prod_to_local.values_mut() {
                    if *li == local_pos {
                        *li = local_best;
                    } else if *li > local_pos && *li <= local_best {
                        *li -= 1;
                    }
                }
                stats.instructions_sunk += best - pos;
                changed = true;
            }
        }
    }
    Ok(changed)
}

pub(super) fn merge_adjacent_waits(
    items: &mut Vec<Item>,
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let protected = clause_protected(items);
    let mut item_to_instr = vec![None; items.len()];
    let mut idx = 0usize;
    for (pos, item) in items.iter().enumerate() {
        if matches!(item, Item::Instr(_)) {
            item_to_instr[pos] = Some(idx);
            idx += 1;
        }
    }

    // Collect candidate adjacent explicit wait runs before mutating.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos + 1 < items.len() {
        let Item::Instr(first) = &items[pos] else {
            pos += 1;
            continue;
        };
        if protected.contains(&pos) || explicit_vm_lgkm_wait(first).is_none() {
            pos += 1;
            continue;
        }
        let mut end = pos + 1;
        while end < items.len() {
            match &items[end] {
                Item::Instr(ins)
                    if !protected.contains(&end) && explicit_vm_lgkm_wait(ins).is_some() =>
                {
                    end += 1
                }
                _ => break,
            }
        }
        if end > pos + 1 {
            runs.push((pos, end));
        }
        pos = end;
    }
    if runs.is_empty() {
        return Ok(false);
    }

    let f = items_to_flow(items)?;
    let mut haz_model = HazardModel::new(&f);
    let mut remove_set = HashSet::new();
    let mut changed = false;

    for (start, end) in runs.into_iter().rev() {
        let mut run = Vec::with_capacity(end - start);
        for item in &items[start..end] {
            let Item::Instr(ins) = item else {
                unreachable!()
            };
            let mods = ins
                .mods
                .iter()
                .map(|m| match m {
                    ParsedMod::WaitCount { counter, value } => Ok(InstrMod::WaitCnt {
                        counter: counter.clone(),
                        value: *value,
                    }),
                    _ => Err("unexpected wait modifier".to_owned()),
                })
                .collect::<Result<Vec<_>, _>>()?;
            run.push(Instr::op(ins.mnemonic.clone(), vec![], vec![], mods));
        }
        if let Some(folded) = fold_waits(&run) {
            let replacement = Item::Instr(parse_wait_instr(&folded.render(&[]))?);
            let i_start = item_to_instr[start].unwrap();
            let i_end = item_to_instr[end - 1].unwrap() + 1;
            for k in (i_start + 1)..i_end {
                haz_model.set_step(k, 0);
            }
            if haz_model.check_local_window_range(i_start, i_end, target) {
                items[start] = replacement;
                for p in (start + 1)..end {
                    remove_set.insert(p);
                }
                stats.waits_merged += (end - start) - 1;
                changed = true;
            } else {
                for k in (i_start + 1)..i_end {
                    haz_model.set_step(k, 1);
                }
            }
        }
    }

    if !remove_set.is_empty() {
        let mut i = 0usize;
        items.retain(|_| {
            let keep = !remove_set.contains(&i);
            i += 1;
            keep
        });
    }
    let _ = format_wait;
    Ok(changed)
}

/// Splits combined `s_waitcnt vmcnt(v) lgkmcnt(l)` instructions when prior wait/NOP elimination
/// has freed `.text` instruction slack (`slack_instrs > 0`) and at least one queue can sink past
/// the immediately following instruction while the other cannot.
pub(super) fn split_combined_waits_with_slack(
    items: &mut Vec<Item>,
    target: Target,
    slack_instrs: usize,
) -> Result<bool, String> {
    if slack_instrs == 0 {
        return Ok(false);
    }
    let f = items_to_flow(items)?;
    let in_q = analyze_asm_queues_fast(&f, target)?;
    let protected = clause_protected(items);

    let mut item_to_instr = vec![None; items.len()];
    let mut idx = 0usize;
    for (pos, item) in items.iter().enumerate() {
        if matches!(item, Item::Instr(_)) {
            item_to_instr[pos] = Some(idx);
            idx += 1;
        }
    }

    let mut splits: Vec<(usize, u8, u8)> = Vec::new();
    let mut remaining = slack_instrs;
    for pos in 0..items.len().saturating_sub(1) {
        if remaining == 0 {
            break;
        }
        if protected.contains(&pos) || protected.contains(&(pos + 1)) {
            continue;
        }
        let Item::Instr(wait_ins) = &items[pos] else {
            continue;
        };
        let Some((Some(v), Some(l))) = explicit_vm_lgkm_wait(wait_ins) else {
            continue;
        };
        let Item::Instr(next) = &items[pos + 1] else {
            continue;
        };
        if next.mnemonic == "s_waitcnt" {
            continue;
        }
        let Some(next_spec) = lookup_op(&next.mnemonic, next.has_lds_mod()) else {
            continue;
        };
        if matches!(
            next_spec.class,
            OpClass::Branch | OpClass::Barrier | OpClass::Endpgm
        ) {
            continue;
        }
        let next_rw = dep::full_rw(next);
        if next_rw.is_fence {
            continue;
        }
        let Some(cur_idx) = item_to_instr[pos] else {
            continue;
        };
        let st = &in_q[cur_idx];
        if st.vm_saturated || st.lgkm_saturated {
            continue;
        }

        let vm_blocks_next = next_spec.queue == WaitQueue::Vmcnt
            || st.vm.iter().any(|op| {
                matches!(
                    op.class,
                    OpClass::VmemLdsDma | OpClass::VmemStore | OpClass::ScratchStore
                ) || (op.younger >= usize::from(v)
                    && op
                        .writes
                        .iter()
                        .any(|r| next_rw.reads.contains(r) || next_rw.writes.contains(r)))
            });
        let lgkm_blocks_next = next_spec.queue == WaitQueue::Lgkmcnt
            || st.lgkm.iter().any(|op| {
                op.class == OpClass::DsWrite
                    || (op.younger >= usize::from(l)
                        && op
                            .writes
                            .iter()
                            .any(|r| next_rw.reads.contains(r) || next_rw.writes.contains(r)))
            });

        // Split only when exactly one half is pinned by `next` so the other half can sink past it.
        if vm_blocks_next != lgkm_blocks_next {
            splits.push((pos, v, l));
            remaining -= 1;
        }
    }

    if splits.is_empty() {
        return Ok(false);
    }

    for (pos, v, l) in splits.into_iter().rev() {
        let vm_ins = Item::Instr(make_wait_instr(Some(v), None).unwrap());
        let lgkm_ins = Item::Instr(make_wait_instr(None, Some(l)).unwrap());
        items[pos] = vm_ins;
        items.insert(pos + 1, lgkm_ins);
    }
    Ok(true)
}
