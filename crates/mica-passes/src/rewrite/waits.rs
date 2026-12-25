//! Wait elimination, intra-block wait sinking, and adjacent wait merging passes.

use std::collections::HashSet;

use mica_ir::{Instr, InstrMod};
use mica_isa::{
    asm::{ParsedInstruction, ParsedMod},
    lookup_op, OpClass, Target, WaitQueue,
};

use super::{
    alias, clause_protected, dep, explicit_vm_lgkm_wait, format_wait, is_block_boundary,
    is_verified_clean, items_to_flow, parse_wait_instr, Item, WaitOptStats,
};
use crate::waitcnt::{analyze_asm_queues, fold_waits, PhysReg};

pub(super) fn eliminate_redundant_waits(
    items: &mut Vec<Item>,
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let f = items_to_flow(items)?;
    let in_q = analyze_asm_queues(&f, target)?;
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
            updates.push((pos, next_vm, next_lgkm));
        }
    }

    let mut changed = false;
    // Apply backwards so earlier indices stay valid when removing instructions.
    for (pos, next_vm, next_lgkm) in updates.into_iter().rev() {
        if let Some(text) = format_wait(next_vm, next_lgkm) {
            let old = items[pos].clone();
            items[pos] = Item::Instr(parse_wait_instr(&text)?);
            if is_verified_clean(items, target) {
                changed = true;
            } else {
                items[pos] = old;
            }
        } else {
            let removed = items.remove(pos);
            if is_verified_clean(items, target) {
                stats.waits_eliminated += 1;
                changed = true;
            } else {
                items.insert(pos, removed);
            }
        }
    }
    Ok(changed)
}

pub(super) fn sink_waits_in_blocks(
    items: &mut [Item],
    target: Target,
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let f = items_to_flow(items)?;
    let in_q = analyze_asm_queues(&f, target)?;
    let protected = clause_protected(items);

    // Map each item position to its instruction index in `f.instrs`.
    let mut item_to_instr = vec![None; items.len()];
    let mut idx = 0usize;
    for (pos, item) in items.iter().enumerate() {
        if matches!(item, Item::Instr(_)) {
            item_to_instr[pos] = Some(idx);
            idx += 1;
        }
    }

    // Collect basic-block spans (start..end inclusive of non-boundary instructions).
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

    let mut changed = false;
    for block in blocks {
        // Precompute intra-block value-versioned memory accesses for alias queries.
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

            // At a CFG join, younger is the minimum over paths. A partial wait
            // may order a memory access on just one path, so check all aliases.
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
            // Binary-search the farthest legal slot passing both wait and hazard checks.
            let mut best = pos;
            let mut lo = pos + 1;
            let mut hi = target_pos;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                items[pos..=mid].rotate_left(1);
                let ok = is_verified_clean(items, target);
                items[pos..=mid].rotate_right(1);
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
                items[pos..=best].rotate_left(1);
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
    let mut changed = false;
    let mut pos = 0usize;
    while pos + 1 < items.len() {
        let Item::Instr(first) = &items[pos] else {
            pos += 1;
            continue;
        };
        if protected.contains(&pos) {
            pos += 1;
            continue;
        }
        if explicit_vm_lgkm_wait(first).is_none() {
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
        if end == pos + 1 {
            pos += 1;
            continue;
        }

        let mut run = Vec::with_capacity(end - pos);
        for item in &items[pos..end] {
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
            let saved: Vec<Item> = items.splice(pos..end, [replacement]).collect();
            if is_verified_clean(items, target) {
                stats.waits_merged += saved.len() - 1;
                changed = true;
            } else {
                items.splice(pos..pos + 1, saved);
            }
        }
        pos += 1;
    }
    Ok(changed)
}
