//! Dependency-DAG basic-block list scheduler and hazard-slot filler.

use mica_isa::{
    asm::{ParsedOperand, RegFile as AsmRegFile},
    lookup_op, OpClass, Target, WaitQueue,
};

use super::{
    alias::{self, AliasResult},
    clause_protected, dep, is_block_boundary, items_to_flow,
    latency::{op_profile, ExecPipe, OpProfile},
    make_nop_instr, pressure, Item, WaitOptStats,
};
use crate::{
    hazards::HazardModel,
    waitcnt::{precompute_fast_wait_meta, verify_flow_waits_clean_with_cfg, PhysReg},
};

const REG_SLOTS: usize = 256 + 256 + 128;

#[inline]
fn reg_slot(r: PhysReg) -> Option<usize> {
    let idx = usize::from(r.idx);
    match r.file {
        AsmRegFile::V if idx < 256 => Some(idx),
        AsmRegFile::A if idx < 256 => Some(256 + idx),
        AsmRegFile::S if idx < 128 => Some(512 + idx),
        _ => None,
    }
}

pub(super) fn is_load_class(class: Option<OpClass>) -> bool {
    matches!(
        class,
        Some(OpClass::VmemLoad | OpClass::Smem | OpClass::DsRead | OpClass::ScratchLoad)
    )
}

pub(super) fn has_gpr_idx(items: &[Item]) -> bool {
    items.iter().any(|it| {
        matches!(
            it,
            Item::Instr(ins) if mica_isa::facts::is_gpr_idx_enable(ins.mnemonic.as_str())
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

pub(super) fn build_item_to_instr(items: &[Item]) -> Vec<Option<usize>> {
    let mut out = vec![None; items.len()];
    let mut idx = 0usize;
    for (pos, it) in items.iter().enumerate() {
        if matches!(it, Item::Instr(_)) {
            out[pos] = Some(idx);
            idx += 1;
        }
    }
    out
}

pub(super) fn schedule_region(
    region: &[crate::flow::Instruction],
    rws: &[dep::FullRw],
    target: Target,
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Option<Vec<usize>> {
    let n = region.len();
    if n < 2 {
        return None;
    }
    let refs: Vec<_> = region.iter().map(AsRef::as_ref).collect();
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

    // Build a transitive-reduced sparse dependency DAG in O(R + M^2) via per-register last-writer
    // and reader lists, special-register trackers, same-queue FIFO chains, and pairwise mem alias.
    let mut succs = vec![Vec::<(usize, u32)>::new(); n];
    let mut indeg = vec![0usize; n];
    let mut alias_queries = 0usize;
    let mut no_alias_proven = 0usize;

    let mut last_writer: [Option<usize>; REG_SLOTS] = [None; REG_SLOTS];
    let mut readers_since_write: Vec<Vec<usize>> = vec![Vec::new(); REG_SLOTS];
    let mut last_spec_writer: [Option<usize>; 4] = [None; 4];
    let mut readers_since_spec: [Vec<usize>; 4] = Default::default();
    let mut last_queue: [Option<usize>; 2] = [None; 2];
    let mut mem_indices: Vec<usize> = Vec::new();

    // Per-destination edge deduplication keeping the maximum edge latency.
    let mut edge_mark = vec![usize::MAX; n];
    let mut edge_pos = vec![0usize; n];

    #[allow(clippy::too_many_arguments)]
    fn push_edge(
        i: usize,
        j: usize,
        lat: u32,
        edge_mark: &mut [usize],
        edge_pos: &mut [usize],
        succs: &mut [Vec<(usize, u32)>],
        indeg: &mut [usize],
    ) {
        if edge_mark[i] == j {
            let slot = edge_pos[i];
            if lat > succs[i][slot].1 {
                succs[i][slot].1 = lat;
            }
        } else {
            edge_mark[i] = j;
            edge_pos[i] = succs[i].len();
            succs[i].push((j, lat));
            indeg[j] += 1;
        }
    }

    for j in 0..n {
        let rw = &rws[j];

        // 1. Register RAW (last_writer -> j)
        for &r in &rw.reads {
            if let Some(slot) = reg_slot(r) {
                if let Some(w) = last_writer[slot] {
                    // Respect CDNA 2-wait-state manual hazard (3 issue slots = 12 cycles)
                    // for VALU -> MFMA / DPP so the list scheduler emits hazard-clean orders.
                    let hazard_lat = if classes[w] == Some(OpClass::Valu)
                        && (classes[j] == Some(OpClass::Mfma)
                            || mica_isa::op::is_dpp_mnemonic(&region[j].mnemonic))
                    {
                        12
                    } else {
                        0
                    };
                    push_edge(
                        w,
                        j,
                        profiles[w].result_latency.max(hazard_lat),
                        &mut edge_mark,
                        &mut edge_pos,
                        &mut succs,
                        &mut indeg,
                    );
                }
            }
        }
        // 2. Register WAW & WAR
        for &r in &rw.writes {
            if let Some(slot) = reg_slot(r) {
                if let Some(w) = last_writer[slot] {
                    let lat = if dep::has_raw_dep(&rws[w], rw) {
                        profiles[w].result_latency
                    } else {
                        4
                    };
                    push_edge(
                        w,
                        j,
                        lat,
                        &mut edge_mark,
                        &mut edge_pos,
                        &mut succs,
                        &mut indeg,
                    );
                }
                for &rd in &readers_since_write[slot] {
                    if rd != j {
                        push_edge(
                            rd,
                            j,
                            4,
                            &mut edge_mark,
                            &mut edge_pos,
                            &mut succs,
                            &mut indeg,
                        );
                    }
                }
            }
        }
        // Update register tracking state after processing both reads and writes of `j`.
        for &r in &rw.reads {
            if let Some(slot) = reg_slot(r) {
                if readers_since_write[slot].last().copied() != Some(j) {
                    readers_since_write[slot].push(j);
                }
            }
        }
        for &r in &rw.writes {
            if let Some(slot) = reg_slot(r) {
                last_writer[slot] = Some(j);
                readers_since_write[slot].clear();
            }
        }

        // 3. Special registers (SCC, VCC, EXEC, M0)
        for bit in 0..4usize {
            let mask = 1u8 << bit;
            if (rw.spec_reads & mask) != 0 {
                if let Some(w) = last_spec_writer[bit] {
                    push_edge(
                        w,
                        j,
                        4,
                        &mut edge_mark,
                        &mut edge_pos,
                        &mut succs,
                        &mut indeg,
                    );
                }
            }
            if (rw.spec_writes & mask) != 0 {
                if let Some(w) = last_spec_writer[bit] {
                    push_edge(
                        w,
                        j,
                        4,
                        &mut edge_mark,
                        &mut edge_pos,
                        &mut succs,
                        &mut indeg,
                    );
                }
                for &rd in &readers_since_spec[bit] {
                    if rd != j {
                        push_edge(
                            rd,
                            j,
                            4,
                            &mut edge_mark,
                            &mut edge_pos,
                            &mut succs,
                            &mut indeg,
                        );
                    }
                }
            }
        }
        for bit in 0..4usize {
            let mask = 1u8 << bit;
            if (rw.spec_reads & mask) != 0 && readers_since_spec[bit].last().copied() != Some(j) {
                readers_since_spec[bit].push(j);
            }
            if (rw.spec_writes & mask) != 0 {
                last_spec_writer[bit] = Some(j);
                readers_since_spec[bit].clear();
            }
        }

        // 4. Preserve FIFO issue order on the same wait counter queue.
        let qslot = match queues[j] {
            Some(WaitQueue::Vmcnt) => Some(0usize),
            Some(WaitQueue::Lgkmcnt) => Some(1usize),
            _ => None,
        };
        if let Some(qs) = qslot {
            if let Some(prev) = last_queue[qs] {
                push_edge(
                    prev,
                    j,
                    4,
                    &mut edge_mark,
                    &mut edge_pos,
                    &mut succs,
                    &mut indeg,
                );
            }
            last_queue[qs] = Some(j);
        }

        // 5. Pairwise alias checks only among memory operations.
        if let Some(mb) = &mems[j] {
            for &i in &mem_indices {
                if edge_mark[i] == j {
                    continue;
                }
                if let Some(ma) = &mems[i] {
                    alias_queries += 1;
                    match alias::may_alias(ma, mb) {
                        AliasResult::MayAlias => {
                            push_edge(
                                i,
                                j,
                                4,
                                &mut edge_mark,
                                &mut edge_pos,
                                &mut succs,
                                &mut indeg,
                            );
                        }
                        AliasResult::NoAlias => no_alias_proven += 1,
                    }
                }
            }
            mem_indices.push(j);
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
    let identity: Vec<usize> = (0..n).collect();
    if score_region_order(&order, &profiles, &classes, &succs)
        >= score_region_order(&identity, &profiles, &classes, &succs)
    {
        return None;
    }
    Some(order)
}

/// Evaluates `(final_issue_cycle, load_issue_cycle_sum)` under the pipe/latency scoreboard.
fn score_region_order(
    order: &[usize],
    profiles: &[OpProfile],
    classes: &[Option<OpClass>],
    succs: &[Vec<(usize, u32)>],
) -> (u32, u32) {
    let n = order.len();
    let mut cycle = 0u32;
    let mut pipe_free = [0u32; ExecPipe::PIPE_COUNT];
    let mut node_ready = vec![0u32; n];
    let mut load_issue_sum = 0u32;
    for &node in order {
        let p_idx = profiles[node].pipe.index();
        let issue = node_ready[node].max(pipe_free[p_idx]).max(cycle);
        pipe_free[p_idx] = issue + profiles[node].issue_cycles;
        cycle = issue + 4;
        if is_load_class(classes[node]) {
            load_issue_sum = load_issue_sum.saturating_add(issue);
        }
        for &(s, edge_lat) in &succs[node] {
            let ready_at = issue + edge_lat;
            if ready_at > node_ready[s] {
                node_ready[s] = ready_at;
            }
        }
    }
    (cycle, load_issue_sum)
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
    let saved_stats = stats.clone();
    let flow = items_to_flow(items)?;
    let mut permutations = Vec::new();
    let bcfg = flow.block_cfg();
    let liveness = pressure::analyze_flow_liveness(&flow, target);
    let max_v = liveness.report.peak_live_vgprs;
    let max_s = liveness.report.peak_live_sgprs;
    let mut fast_meta = precompute_fast_wait_meta(&flow);
    let mut haz_model = HazardModel::new(&flow);
    let protected = clause_protected(items);
    let item_to_instr = build_item_to_instr(items);
    let all_rws: Vec<dep::FullRw> = flow.instrs.iter().map(|ins| dep::full_rw(ins)).collect();

    for block in collect_blocks(items) {
        let mut r_start = block.start;
        while r_start < block.end {
            let mut r_end = r_start;
            while r_end < block.end {
                if protected.contains(&r_end) {
                    break;
                }
                let Some(i_idx) = item_to_instr[r_end] else {
                    break;
                };
                if all_rws[i_idx].is_fence {
                    break;
                }
                r_end += 1;
            }
            if r_end > r_start + 1 {
                let i_start = item_to_instr[r_start].unwrap();
                let i_end = item_to_instr[r_end - 1].unwrap() + 1;
                let region_instrs = &flow.instrs[i_start..i_end];
                let region_rws = &all_rws[i_start..i_end];
                if let Some(order) =
                    schedule_region(region_instrs, region_rws, target, kernarg_ok, stats)
                {
                    // Fast O(|R|) local pressure check before touching wait/hazard state.
                    if pressure::region_peak_within(
                        liveness.instr_live_out[i_end - 1],
                        region_rws,
                        &order,
                        max_v,
                        max_s,
                    ) {
                        let saved_meta = fast_meta[i_start..i_end].to_vec();
                        for (new_i, &old_i) in order.iter().enumerate() {
                            fast_meta[i_start + new_i] = saved_meta[old_i].clone();
                        }
                        haz_model.permute_range(i_start, &order);

                        let ok = haz_model.check_local_window_range(i_start, i_end, target);
                        if ok {
                            let mut load_hoist = 0usize;
                            let mut moved = 0usize;
                            for (new_i, &old_i) in order.iter().enumerate() {
                                if new_i != old_i {
                                    moved += 1;
                                }
                                if old_i > new_i {
                                    if let Item::Instr(ins) = &items[r_start + old_i] {
                                        let class = lookup_op(&ins.mnemonic, ins.has_lds_mod())
                                            .map(|s| s.class);
                                        if is_load_class(class) {
                                            load_hoist += old_i - new_i;
                                        }
                                    }
                                }
                            }
                            permutations.push((r_start, i_start, order));
                            stats.load_slots_hoisted += load_hoist;
                            stats.scheduled_ops_moved += moved;
                        } else {
                            // Restore wait metadata and hazard state via inverse permutation.
                            fast_meta[i_start..i_end].clone_from_slice(&saved_meta);
                            let mut inv = vec![0usize; order.len()];
                            for (new_i, &old_i) in order.iter().enumerate() {
                                inv[old_i] = new_i;
                            }
                            haz_model.permute_range(i_start, &inv);
                        }
                    }
                }
            }
            r_start = r_end + 1;
        }
    }
    // Regions are disjoint, with unchanged control flow and no waits inside.
    // Validate the proposed permutation as a batch before publishing any moves.
    if !permutations.is_empty() && !verify_flow_waits_clean_with_cfg(&bcfg, &fast_meta, target) {
        *stats = saved_stats;
        return Ok(());
    }
    for (start, instr, order) in permutations {
        for (dst, src) in order.into_iter().enumerate() {
            items[start + dst] = Item::Instr(flow.instrs[instr + src].clone());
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
    let nop_positions: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| match it {
            Item::Instr(ins) if ins.mnemonic == "s_nop" => Some(i),
            _ => None,
        })
        .collect();
    if nop_positions.is_empty() {
        return Ok(false);
    }

    let flow = items_to_flow(items)?;
    let bcfg = flow.block_cfg();
    let mut liveness = pressure::analyze_flow_liveness(&flow, target);
    let max_v = liveness.report.peak_live_vgprs;
    let max_s = liveness.report.peak_live_sgprs;
    let mut fast_meta = precompute_fast_wait_meta(&flow);
    let mut haz_model = HazardModel::new(&flow);
    let item_to_instr = build_item_to_instr(items);
    let mut protected = clause_protected(items);
    let blocks = collect_blocks(items);
    let mut changed = false;
    let mut removed = vec![false; items.len()];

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
                        Item::Instr(ins) => Some(ins.as_ref()),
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
            let (lo_local, hi_local, span_order, new_nop_pos) = if gq > nop_pos {
                // Move q_local right before p_local -> rotate_right(1) on [p_local..=q_local].
                let len = q_local - p_local + 1;
                let mut ord = Vec::with_capacity(len);
                ord.push(len - 1);
                ord.extend(0..(len - 1));
                (p_local, q_local, ord, nop_pos + 1)
            } else {
                // Move q_local right before p_local -> rotate_left(1) on [q_local..p_local].
                let len = p_local - q_local;
                let mut ord = Vec::with_capacity(len);
                ord.extend(1..len);
                ord.push(0);
                (q_local, p_local - 1, ord, nop_pos)
            };

            let lo_i = item_to_instr[block.start + lo_local].unwrap();
            let hi_i = item_to_instr[block.start + hi_local].unwrap();
            let nop_i = item_to_instr[nop_pos].unwrap();
            let new_nop_i = if gq > nop_pos { nop_i + 1 } else { nop_i };

            // Check O(dist) local register pressure before mutating wait/hazard models.
            if !pressure::region_peak_within(
                liveness.instr_live_out[hi_i],
                &block_rws[lo_local..=hi_local],
                &span_order,
                max_v,
                max_s,
            ) {
                break;
            }

            if gq > nop_pos {
                haz_model.rotate_right(lo_i, hi_i);
            } else {
                haz_model.rotate_left(lo_i, hi_i);
            }
            let win_lo = lo_i.min(new_nop_i);
            let win_hi = hi_i.max(new_nop_i) + 1;

            haz_model.set_step(new_nop_i, 0);
            let mut improved: Option<Option<u8>> = None;
            if haz_model.check_local_window_range(win_lo, win_hi, target) {
                improved = Some(None);
            } else if orig_imm > 0 {
                let mut lo = 0u8;
                let mut hi = orig_imm;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    haz_model.set_step(new_nop_i, u32::from(mid) + 1);
                    if haz_model.check_local_window_range(win_lo, win_hi, target) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                if lo < orig_imm {
                    improved = Some(Some(lo));
                }
            }

            // A rejected hazard probe never needs a CFG-wide queue check.
            if improved.is_some() {
                if gq > nop_pos {
                    fast_meta[lo_i..=hi_i].rotate_right(1);
                } else {
                    fast_meta[lo_i..=hi_i].rotate_left(1);
                }
                if !verify_flow_waits_clean_with_cfg(&bcfg, &fast_meta, target) {
                    if gq > nop_pos {
                        fast_meta[lo_i..=hi_i].rotate_left(1);
                    } else {
                        fast_meta[lo_i..=hi_i].rotate_right(1);
                    }
                    improved = None;
                }
            }

            let Some(outcome) = improved else {
                haz_model.set_step(new_nop_i, u32::from(orig_imm) + 1);
                if gq > nop_pos {
                    haz_model.rotate_left(lo_i, hi_i);
                } else {
                    haz_model.rotate_right(lo_i, hi_i);
                }
                break;
            };

            pressure::refresh_region(
                &mut liveness.instr_live_out[lo_i..=hi_i],
                &block_rws[lo_local..=hi_local],
                &span_order,
            );
            if gq > nop_pos {
                items[nop_pos..=gq].rotate_right(1);
            } else {
                items[gq..nop_pos].rotate_left(1);
            }
            match outcome {
                None => {
                    // Keep a zero-cycle slot until the end so CFG and instruction
                    // indices stay valid. Later moves cannot cross the slot.
                    removed[new_nop_pos] = true;
                    protected.insert(new_nop_pos);
                    stats.nops_removed += 1;
                    stats.nop_wait_states_saved += usize::from(orig_imm) + 1;
                }
                Some(new_imm) => {
                    haz_model.set_step(new_nop_i, u32::from(new_imm) + 1);
                    items[new_nop_pos] = Item::Instr(make_nop_instr(new_imm));
                    stats.nops_shrunk += 1;
                    stats.nop_wait_states_saved += usize::from(orig_imm - new_imm);
                }
            }

            stats.hazard_slots_filled += 1;
            stats.scheduled_ops_moved += 1;
            changed = true;

            cached_block = None;

            if outcome.is_none() {
                break;
            }
            nop_pos = new_nop_pos;
        }
    }

    let mut flags = removed.into_iter();
    items.retain(|_| !flags.next().unwrap());
    Ok(changed)
}
