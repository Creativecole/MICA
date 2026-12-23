//! Dependency-DAG basic-block list scheduler and hazard-slot filler.

use mica_isa::{asm::ParsedOperand, lookup_op, OpClass, Target, WaitQueue};

use super::{
    alias::{self, AliasResult},
    clause_protected, dep, is_block_boundary, is_flow_verified_clean, is_verified_clean,
    items_to_flow,
    latency::{op_profile, ExecPipe, OpProfile},
    make_nop_instr, pressure, Item, WaitOptStats,
};

fn is_load_class(class: Option<OpClass>) -> bool {
    matches!(
        class,
        Some(OpClass::VmemLoad | OpClass::Smem | OpClass::DsRead | OpClass::ScratchLoad)
    )
}

fn has_gpr_idx(items: &[Item]) -> bool {
    items.iter().any(|it| {
        matches!(
            it,
            Item::Instr(ins)
                if matches!(ins.mnemonic.as_str(), "s_set_gpr_idx_on" | "s_set_gpr_idx_mode")
        )
    })
}

fn collect_blocks(items: &[Item]) -> Vec<std::ops::Range<usize>> {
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
    blocks
}

fn has_raw_dep(src: &dep::FullRw, dst: &dep::FullRw) -> bool {
    src.writes.iter().any(|r| dst.reads.contains(r))
}

fn schedule_region(
    region: &[mica_isa::asm::ParsedInstruction],
    target: Target,
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Option<Vec<usize>> {
    let n = region.len();
    if n < 2 {
        return None;
    }
    let refs: Vec<_> = region.iter().collect();
    let rws: Vec<_> = region.iter().map(dep::full_rw).collect();
    let mems = alias::analyze_block_memory(&refs, kernarg_ok);
    let specs: Vec<_> = region
        .iter()
        .map(|ins| lookup_op(&ins.mnemonic, ins.has_lds_mod()))
        .collect();
    let classes: Vec<_> = specs.iter().map(|s| s.map(|x| x.class)).collect();
    let queues: Vec<_> = specs.iter().map(|s| s.map(|x| x.queue)).collect();
    let profiles: Vec<OpProfile> = region
        .iter()
        .zip(&classes)
        .map(|(ins, &cls)| op_profile(target, cls, &ins.mnemonic))
        .collect();

    let interesting = classes
        .iter()
        .zip(&profiles)
        .any(|(&c, p)| is_load_class(c) || c == Some(OpClass::Mfma) || p.pipe == ExecPipe::Trans);
    if !interesting {
        return None;
    }

    let mut succs = vec![Vec::<(usize, u32)>::new(); n];
    let mut indeg = vec![0usize; n];
    let mut alias_queries = 0usize;
    let mut no_alias_proven = 0usize;

    for i in 0..n {
        for j in (i + 1)..n {
            let mut must_order = dep::regs_conflict(&rws[i], &rws[j]);
            let mut edge_lat = if must_order && has_raw_dep(&rws[i], &rws[j]) {
                profiles[i].result_latency
            } else {
                4
            };
            if !must_order
                && queues[i].is_some()
                && queues[i] == queues[j]
                && matches!(queues[i], Some(WaitQueue::Vmcnt | WaitQueue::Lgkmcnt))
            {
                // Preserve FIFO issue order on the same wait counter queue.
                must_order = true;
                edge_lat = 4;
            }
            if !must_order {
                if let (Some(ma), Some(mb)) = (&mems[i], &mems[j]) {
                    alias_queries += 1;
                    match alias::may_alias(ma, mb) {
                        AliasResult::MayAlias => {
                            must_order = true;
                            edge_lat = 4;
                        }
                        AliasResult::NoAlias => no_alias_proven += 1,
                    }
                }
            }
            if must_order {
                succs[i].push((j, edge_lat));
                indeg[j] += 1;
            }
        }
    }

    // Critical-path height using target-specific result latencies.
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let self_lat = profiles[i].result_latency;
        let child = succs[i].iter().map(|&(j, _)| height[j]).max().unwrap_or(0);
        height[i] = self_lat + child;
    }

    // Pipe- and latency-aware list scheduler: avoid issuing into occupied MFMA/Trans pipes
    // while independent VALU/SALU/LDS/VMEM instructions are ready to fill the shadow cycles.
    let mut cycle = 0u32;
    let mut pipe_free = [0u32; ExecPipe::PIPE_COUNT];
    let mut node_ready = vec![0u32; n];
    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while !ready.is_empty() {
        let best_pos = ready
            .iter()
            .enumerate()
            .min_by_key(|&(_, &idx)| {
                let earliest = node_ready[idx]
                    .max(pipe_free[profiles[idx].pipe.index()])
                    .max(cycle);
                let load_pri = usize::from(!is_load_class(classes[idx]));
                (earliest, load_pri, std::cmp::Reverse(height[idx]), idx)
            })
            .map(|(p, _)| p)
            .unwrap();
        let node = ready.swap_remove(best_pos);
        let p_idx = profiles[node].pipe.index();
        let issue = node_ready[node].max(pipe_free[p_idx]).max(cycle);
        pipe_free[p_idx] = issue + profiles[node].issue_cycles;
        cycle = issue + 4;
        order.push(node);
        for &(s, edge_lat) in &succs[node] {
            let ready_at = issue + edge_lat;
            if ready_at > node_ready[s] {
                node_ready[s] = ready_at;
            }
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(s);
            }
        }
    }

    stats.alias_queries += alias_queries;
    stats.no_alias_proven += no_alias_proven;
    if order.len() != n
        || order
            .iter()
            .enumerate()
            .all(|(new_i, &old_i)| new_i == old_i)
    {
        return None;
    }
    Some(order)
}

/// Schedules dependency-DAG regions inside basic blocks without increasing live register pressure.
pub(super) fn schedule_blocks(
    items: &mut [Item],
    target: Target,
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Result<(), String> {
    if has_gpr_idx(items) {
        return Ok(());
    }
    let before_flow = items_to_flow(items)?;
    let before_pressure = pressure::analyze_register_pressure_flow(&before_flow, target);
    let protected = clause_protected(items);

    for block in collect_blocks(items) {
        // Split basic block at fence instructions and protected `s_clause` bundles.
        let mut r_start = block.start;
        while r_start < block.end {
            let mut r_end = r_start;
            while r_end < block.end {
                if protected.contains(&r_end) {
                    break;
                }
                let Item::Instr(ins) = &items[r_end] else {
                    break;
                };
                if dep::full_rw(ins).is_fence {
                    break;
                }
                r_end += 1;
            }
            if r_end > r_start + 1 {
                let region_instrs: Vec<_> = items[r_start..r_end]
                    .iter()
                    .filter_map(|it| match it {
                        Item::Instr(ins) => Some(ins.clone()),
                        Item::Label(_) => None,
                    })
                    .collect();
                if let Some(order) = schedule_region(&region_instrs, target, kernarg_ok, stats) {
                    let saved: Vec<Item> = items[r_start..r_end].to_vec();
                    let mut load_hoist = 0usize;
                    let mut moved = 0usize;
                    for (new_i, &old_i) in order.iter().enumerate() {
                        items[r_start + new_i] = saved[old_i].clone();
                        if new_i != old_i {
                            moved += 1;
                        }
                        if old_i > new_i {
                            if let Item::Instr(ins) = &saved[old_i] {
                                let class =
                                    lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
                                if is_load_class(class) {
                                    load_hoist += old_i - new_i;
                                }
                            }
                        }
                    }
                    let ok = items_to_flow(items).is_ok_and(|f| {
                        let p = pressure::analyze_register_pressure_flow(&f, target);
                        p.peak_live_vgprs <= before_pressure.peak_live_vgprs
                            && p.peak_live_sgprs <= before_pressure.peak_live_sgprs
                            && is_flow_verified_clean(&f, target)
                    });
                    if ok {
                        stats.load_slots_hoisted += load_hoist;
                        stats.scheduled_ops_moved += moved;
                    } else {
                        items[r_start..r_end].clone_from_slice(&saved);
                    }
                }
            }
            r_start = r_end + 1;
        }
    }
    Ok(())
}

fn can_cross(
    a_rw: &dep::FullRw,
    a_q: Option<WaitQueue>,
    a_mem: Option<&alias::MemoryAccess>,
    b_rw: &dep::FullRw,
    b_q: Option<WaitQueue>,
    b_mem: Option<&alias::MemoryAccess>,
) -> bool {
    if a_rw.is_fence || b_rw.is_fence || dep::regs_conflict(a_rw, b_rw) {
        return false;
    }
    if a_q.is_some() && a_q == b_q && matches!(a_q, Some(WaitQueue::Vmcnt | WaitQueue::Lgkmcnt)) {
        return false;
    }
    if let (Some(ma), Some(mb)) = (a_mem, b_mem) {
        if alias::may_alias(ma, mb) == AliasResult::MayAlias {
            return false;
        }
    }
    true
}

/// Moves independent instructions into `s_nop` hazard windows when doing so removes or shrinks
/// the `s_nop` without violating waits, hazards, or live register pressure.
pub(super) fn fill_nop_slots(
    items: &mut Vec<Item>,
    target: Target,
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    if has_gpr_idx(items) {
        return Ok(false);
    }
    let before_flow = items_to_flow(items)?;
    let before_pressure = pressure::analyze_register_pressure_flow(&before_flow, target);
    let mut changed = false;

    let nop_positions: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| match it {
            Item::Instr(ins) if ins.mnemonic == "s_nop" => Some(i),
            _ => None,
        })
        .collect();

    let mut protected = clause_protected(items);
    let mut blocks = collect_blocks(items);
    let mut cached_block: Option<std::ops::Range<usize>> = None;
    let mut block_rws: Vec<dep::FullRw> = Vec::new();
    let mut block_qs: Vec<Option<WaitQueue>> = Vec::new();
    let mut block_mems: Vec<Option<alias::MemoryAccess>> = Vec::new();
    let mut block_len: usize = 0;

    for orig_nop_pos in nop_positions.into_iter().rev() {
        let mut nop_pos = orig_nop_pos;
        if nop_pos >= items.len() {
            continue;
        }
        let mut fills_left = 3usize;
        while fills_left > 0 {
            fills_left -= 1;
            if protected.contains(&nop_pos) {
                break;
            }
            let Some(orig_imm) = (match items.get(nop_pos) {
                Some(Item::Instr(ins)) if ins.mnemonic == "s_nop" => match ins.operands.first() {
                    Some(ParsedOperand::Int(v)) => Some((*v).clamp(0, 15) as u8),
                    _ => None,
                },
                _ => None,
            }) else {
                break;
            };

            let Some(block) = blocks.iter().find(|b| b.contains(&nop_pos)).cloned() else {
                break;
            };

            if cached_block.as_ref() != Some(&block) {
                let block_refs: Vec<&mica_isa::asm::ParsedInstruction> = items[block.clone()]
                    .iter()
                    .filter_map(|it| match it {
                        Item::Instr(ins) => Some(ins),
                        Item::Label(_) => None,
                    })
                    .collect();
                block_len = block_refs.len();
                block_rws = block_refs.iter().map(|ins| dep::full_rw(ins)).collect();
                block_qs = block_refs
                    .iter()
                    .map(|ins| lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.queue))
                    .collect();
                block_mems = alias::analyze_block_memory(&block_refs, kernarg_ok);
                cached_block = Some(block.clone());
            }
            let p_local = nop_pos - block.start;

            // Search forward first (pulling independent ALU after the hazard consumer),
            // then backward (pushing independent ALU before the hazard producer).
            let mut best_cand: Option<usize> = None;
            let fwd_hi = block_len.min(p_local + 14);
            for q in (p_local + 2)..fwd_hi {
                let gq = block.start + q;
                if protected.contains(&gq) || block_rws[q].is_fence {
                    continue;
                }
                let ok = ((p_local + 1)..q).all(|m| {
                    !protected.contains(&(block.start + m))
                        && can_cross(
                            &block_rws[m],
                            block_qs[m],
                            block_mems[m].as_ref(),
                            &block_rws[q],
                            block_qs[q],
                            block_mems[q].as_ref(),
                        )
                });
                if ok {
                    best_cand = Some(q);
                    break;
                }
            }
            if best_cand.is_none() && p_local >= 2 {
                let bwd_lo = p_local.saturating_sub(12);
                for q in (bwd_lo..(p_local - 1)).rev() {
                    let gq = block.start + q;
                    if protected.contains(&gq) || block_rws[q].is_fence {
                        continue;
                    }
                    let ok = ((q + 1)..p_local).all(|m| {
                        !protected.contains(&(block.start + m))
                            && can_cross(
                                &block_rws[q],
                                block_qs[q],
                                block_mems[q].as_ref(),
                                &block_rws[m],
                                block_qs[m],
                                block_mems[m].as_ref(),
                            )
                    });
                    if ok {
                        best_cand = Some(q);
                        break;
                    }
                }
            }
            let Some(q_local) = best_cand else {
                break;
            };

            let gq = block.start + q_local;
            // Mutate in-place and restore on reject to avoid cloning the entire `items` vector.
            let (cand_saved, new_nop_pos, restore_kind) = if gq > nop_pos {
                let cand = items.remove(gq);
                let c = cand.clone();
                items.insert(nop_pos, cand);
                (c, nop_pos + 1, true)
            } else {
                let cand = items.remove(gq);
                let c = cand.clone();
                items.insert(nop_pos - 1, cand);
                (c, nop_pos, false)
            };
            let _ = cand_saved;

            // Helper closure to undo the in-place move.
            let undo_move = |vec: &mut Vec<Item>| {
                if restore_kind {
                    let cand = vec.remove(nop_pos);
                    vec.insert(gq, cand);
                } else {
                    let cand = vec.remove(nop_pos - 1);
                    vec.insert(gq, cand);
                }
            };

            // Accept only if `s_nop` can now be deleted or strictly shrunk.
            let saved_nop = items.remove(new_nop_pos);
            let mut improved = None;
            let mut accepted_flow_ok = false;
            if let Ok(f) = items_to_flow(items) {
                if crate::hazards::audit_flow_hazards_clean(&f, target)
                    && crate::waitcnt::verify_flow_waits_clean(&f, target)
                {
                    let p = pressure::analyze_register_pressure_flow(&f, target);
                    if p.peak_live_vgprs <= before_pressure.peak_live_vgprs
                        && p.peak_live_sgprs <= before_pressure.peak_live_sgprs
                    {
                        improved = Some(None);
                        accepted_flow_ok = true;
                    }
                }
            }
            if improved.is_none() && orig_imm > 0 {
                items.insert(new_nop_pos, saved_nop.clone());
                let mut lo = 0u8;
                let mut hi = orig_imm;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    items[new_nop_pos] = Item::Instr(make_nop_instr(mid));
                    if is_verified_clean(items, target) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                if lo < orig_imm {
                    items[new_nop_pos] = Item::Instr(make_nop_instr(lo));
                    if let Ok(f) = items_to_flow(items) {
                        let p = pressure::analyze_register_pressure_flow(&f, target);
                        if p.peak_live_vgprs <= before_pressure.peak_live_vgprs
                            && p.peak_live_sgprs <= before_pressure.peak_live_sgprs
                        {
                            improved = Some(Some(lo));
                            accepted_flow_ok = true;
                        }
                    }
                    if !accepted_flow_ok {
                        items[new_nop_pos] = saved_nop.clone();
                    }
                } else {
                    items[new_nop_pos] = saved_nop.clone();
                }
            } else if improved.is_none() {
                items.insert(new_nop_pos, saved_nop.clone());
            }

            let Some(outcome) = improved else {
                undo_move(items);
                break;
            };
            let _ = accepted_flow_ok;

            protected = clause_protected(items);
            blocks = collect_blocks(items);
            cached_block = None;
            stats.hazard_slots_filled += 1;
            stats.scheduled_ops_moved += 1;
            changed = true;
            match outcome {
                None => {
                    stats.nops_removed += 1;
                    stats.nop_wait_states_saved += usize::from(orig_imm) + 1;
                    break;
                }
                Some(new_imm) => {
                    stats.nops_shrunk += 1;
                    stats.nop_wait_states_saved += usize::from(orig_imm - new_imm);
                    nop_pos = new_nop_pos;
                }
            }
        }
    }

    Ok(changed)
}
