//! Cross-block binary rewrite passes: LICM, linear superblock scheduling, and branch sinking.
//!
//! Every transformation preserves wait/hazard validity via full CFG `is_flow_verified_clean` checks
//! and avoids `s_clause` bundles and `s_set_gpr_idx_*` regions.

use mica_isa::{
    asm::{ParsedInstruction, ParsedOperand, RegFile},
    lookup_op, OpClass, Target,
};

use super::{
    clause_protected, dep, is_flow_verified_clean, items_to_flow,
    pressure::{self, RegBits},
    schedule, Item, WaitOptStats,
};
use crate::{
    hazards::HazardModel,
    waitcnt::{precompute_fast_wait_meta, verify_flow_waits_clean_with_cfg},
};

// Only full-width writes to numbered registers are candidates. New opcodes,
// partial writes, lane permutations and conditional destinations need a proof
// before they can participate in motion or kill an earlier definition.
fn is_pure_movable_op(ins: &ParsedInstruction, rw: &dep::FullRw) -> bool {
    if rw.is_fence
        || rw.spec_writes != 0
        || rw.spec_reads & !dep::SPEC_EXEC != 0
        || !ins.mods.is_empty()
        || ins.op_neg | ins.op_abs | ins.op_sext != 0
        || ins
            .operands
            .iter()
            .any(|o| matches!(o, ParsedOperand::Named(_) | ParsedOperand::Symbol(_)))
    {
        return false;
    }
    let m = ins.mnemonic.as_str();
    let base = m
        .strip_suffix("_e32")
        .or_else(|| m.strip_suffix("_e64"))
        .unwrap_or(m);
    let (dst, width, arity) = match base {
        "s_mov_b32" => (RegFile::S, 1, 2),
        "s_mov_b64" => (RegFile::S, 2, 2),
        "s_mul_i32" => (RegFile::S, 1, 3),
        "v_mov_b32" => (RegFile::V, 1, 2),
        "v_add_u32" | "v_sub_u32" | "v_subrev_u32" | "v_mul_lo_u32" | "v_mul_hi_u32"
        | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" | "v_and_b32" | "v_or_b32"
        | "v_xor_b32" | "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" => {
            (RegFile::V, 1, 3)
        }
        _ => return false,
    };
    ins.operands.len() == arity
        && matches!(ins.operands[0], ParsedOperand::Reg { file, count, .. } if file == dst && count == width)
        && rw.writes.len() == usize::from(width)
}

fn is_valu(ins: &ParsedInstruction) -> bool {
    lookup_op(&ins.mnemonic, ins.has_lds_mod()).is_some_and(|s| s.class == OpClass::Valu)
}

#[derive(Default)]
struct BlockEffects {
    uses: RegBits,
    kills: RegBits,
    vector_reads: RegBits,
    changes_exec: bool,
}

// Only headers and branch successors are queried. A vector kill is valid for
// the lanes active at block entry until the first EXEC write. Beyond that
// point, even a full-width overwrite can leave some of those lanes untouched.
fn block_entry_liveness(f: &crate::flow::Flow, rws: &[dep::FullRw]) -> Vec<RegBits> {
    let cfg = f.block_cfg();
    let effects: Vec<_> = cfg
        .blocks
        .iter()
        .map(|b| {
            let mut effect = BlockEffects::default();
            for (ins, rw) in f.instrs[b.start..b.end].iter().zip(&rws[b.start..b.end]) {
                for r in &rw.reads {
                    if !effect.kills.has(r.file, r.idx) {
                        effect.uses.set(r.file, r.idx);
                    }
                    if r.file != RegFile::S {
                        effect.vector_reads.set(r.file, r.idx);
                    }
                }
                effect.changes_exec |= rw.spec_writes & dep::SPEC_EXEC != 0;
                if is_pure_movable_op(ins, rw) {
                    for r in &rw.writes {
                        if r.file == RegFile::S || !effect.changes_exec {
                            effect.kills.set(r.file, r.idx);
                        }
                    }
                }
            }
            effect
        })
        .collect();
    let mut live = vec![RegBits::default(); f.instrs.len()];
    let mut all_vector_reads = vec![RegBits::default(); cfg.blocks.len()];
    loop {
        let mut changed = false;
        for &id in cfg.rpo.iter().rev() {
            let block = &cfg.blocks[id];
            let effect = &effects[id];
            let mut out = RegBits::default();
            let mut reads = effect.vector_reads;
            for &s in &block.succs {
                out.union_with(&live[cfg.blocks[s].start]);
                reads.union_with(&all_vector_reads[s]);
                if effect.changes_exec {
                    out.union_with(&all_vector_reads[s]);
                }
            }
            let next = RegBits::transfer(&effect.kills, &effect.uses, &out);
            changed |= live[block.start] != next || all_vector_reads[id] != reads;
            live[block.start] = next;
            all_vector_reads[id] = reads;
        }
        if !changed {
            return live;
        }
    }
}

fn instr_positions(items: &[Item]) -> Vec<usize> {
    let mut out = Vec::new();
    for (pos, it) in items.iter().enumerate() {
        if matches!(it, Item::Instr(_)) {
            out.push(pos);
        }
    }
    out
}

// Keep the verified CFG for the next round. Only the moved span needs
// restoring when the new order fails a wait or pipeline check.
fn try_move(
    items: &mut [Item],
    from: usize,
    before: usize,
    target: Target,
) -> Option<crate::flow::Flow> {
    if from < before {
        items[from..before].rotate_left(1);
    } else {
        items[before..=from].rotate_right(1);
    }
    let next = items_to_flow(items)
        .ok()
        .filter(|f| is_flow_verified_clean(f, target));
    if next.is_none() {
        if from < before {
            items[from..before].rotate_right(1);
        } else {
            items[before..=from].rotate_left(1);
        }
    }
    next
}

/// Hoists pure loop-invariant VALU/SALU ops from single-entry loop headers into unique preheaders.
pub(super) fn hoist_loop_invariant_ops(
    items: &mut [Item],
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    if schedule::has_gpr_idx(items) {
        return Ok(false);
    }
    let mut any_changed = false;
    let mut cfg = items_to_flow(items)?;
    for _round in 0..8 {
        if !cfg.succs.iter().enumerate().any(|(latch, edges)| {
            cfg.reachable[latch] && edges.iter().any(|&header| header != 0 && header <= latch)
        }) {
            break;
        }
        let n = cfg.instrs.len();
        let rws: Vec<dep::FullRw> = cfg.instrs.iter().map(|ins| dep::full_rw(ins)).collect();
        let live_in = block_entry_liveness(&cfg, &rws);
        let positions = instr_positions(items);
        let protected = clause_protected(items);
        let mut hoisted = false;

        'loops: for latch in 0..n {
            if !cfg.reachable[latch] {
                continue;
            }
            for &header in &cfg.succs[latch] {
                if header > latch || !cfg.reachable[header] || header == 0 {
                    continue;
                }
                let mut in_loop = vec![false; n];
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
                if in_loop[0] {
                    continue;
                }
                let single_entry = (0..n).all(|u| {
                    !in_loop[u]
                        || u == header
                        || cfg.preds[u]
                            .iter()
                            .all(|&p| !cfg.reachable[p] || in_loop[p])
                });
                if !single_entry {
                    continue;
                }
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
                let pre_cls = lookup_op(&cfg.instrs[pre].mnemonic, cfg.instrs[pre].has_lds_mod())
                    .map(|s| s.class);
                let pre_is_branch = cfg.instrs[pre].mnemonic == "s_branch";
                if !pre_is_branch
                    && (rws[pre].is_fence
                        || matches!(
                            pre_cls,
                            Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
                        ))
                {
                    continue;
                }
                let pre_pos = positions[pre];
                let insert_pos = if pre_is_branch { pre_pos } else { pre_pos + 1 };
                if protected.contains(&pre_pos) || protected.contains(&insert_pos) {
                    continue;
                }

                // Collect loop write summary and EXEC clobber bit.
                let mut loop_writes = RegBits::default();
                let mut loop_writes_exec = false;
                for (u, rw) in rws.iter().enumerate() {
                    if !in_loop[u] {
                        continue;
                    }
                    for r in &rw.writes {
                        loop_writes.set(r.file, r.idx);
                    }
                    if (rw.spec_writes & dep::SPEC_EXEC) != 0 {
                        loop_writes_exec = true;
                    }
                }

                // Scan only the leading basic block of `header`.
                let mut cur = header;
                loop {
                    if !in_loop[cur] {
                        break;
                    }
                    let ins = &cfg.instrs[cur];
                    let rw = &rws[cur];
                    let cur_pos = positions[cur];
                    let cls = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
                    if rw.is_fence
                        || matches!(
                            cls,
                            Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
                        )
                    {
                        break;
                    }
                    if !protected.contains(&cur_pos)
                        && is_pure_movable_op(ins, rw)
                        && cur_pos > insert_pos
                    {
                        let reads_inv = rw.reads.iter().all(|r| !loop_writes.has(r.file, r.idx));
                        let unique_def = (0..n).all(|u| {
                            !in_loop[u] || u == cur || !rws[u].write_mask.intersects(&rw.write_mask)
                        });
                        let not_live_in = rw
                            .writes
                            .iter()
                            .all(|r| !live_in[header].has(r.file, r.idx));
                        let exec_ok = !is_valu(ins) || !loop_writes_exec;
                        let no_prior_conflict = (header..cur)
                            .all(|p| !rws[p].is_fence && !dep::regs_conflict(&rws[p], rw));
                        if reads_inv && unique_def && not_live_in && exec_ok && no_prior_conflict {
                            if let Some(next) = try_move(items, cur_pos, insert_pos, target) {
                                cfg = next;
                                stats.licm_ops_hoisted += 1;
                                stats.cross_block_ops_moved += 1;
                                hoisted = true;
                                any_changed = true;
                                break 'loops;
                            }
                        }
                    }
                    if cur + 1 >= n || cfg.preds[cur + 1] != [cur] || cfg.succs[cur] != [cur + 1] {
                        break;
                    }
                    if positions[cur + 1] != cur_pos + 1 {
                        break;
                    }
                    cur += 1;
                }
            }
        }
        if !hoisted {
            break;
        }
    }
    Ok(any_changed)
}

pub(super) fn has_linear_label(items: &[Item], cfg: &crate::flow::Flow) -> bool {
    // A scheduling window must cross at least one single-predecessor
    // fallthrough label. Branch targets at joins cannot qualify.
    let mut next = 0;
    items.iter().any(|item| match item {
        Item::Instr(_) => {
            next += 1;
            false
        }
        Item::Label(_) => {
            next > 0
                && next < cfg.instrs.len()
                && cfg.succs[next - 1] == [next]
                && cfg.preds[next] == [next - 1]
        }
    })
}

/// Schedules dependency-DAG regions across contiguous single-predecessor fallthrough labels.
pub(super) fn schedule_linear_superblocks(
    items: &mut [Item],
    target: Target,
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Result<(), String> {
    if schedule::has_gpr_idx(items) {
        return Ok(());
    }
    if !items.iter().any(|it| matches!(it, Item::Label(_))) {
        return Ok(());
    }
    let cfg = items_to_flow(items)?;
    if !has_linear_label(items, &cfg) {
        return Ok(());
    }
    let bcfg = cfg.block_cfg();
    let protected = clause_protected(items);
    let item_to_instr = schedule::build_item_to_instr(items);
    let all_rws: Vec<dep::FullRw> = cfg.instrs.iter().map(|ins| dep::full_rw(ins)).collect();
    let liveness = pressure::analyze_flow_liveness(&cfg, target);
    let max_v = liveness.report.peak_live_vgprs;
    let max_s = liveness.report.peak_live_sgprs;
    let mut fast_meta = precompute_fast_wait_meta(&cfg);
    let mut haz_model = HazardModel::new(&cfg);

    let mut pos = 0usize;
    while pos < items.len() {
        // Collect a maximal wait/nop-free run of instructions + single-pred fallthrough labels.
        let mut instr_positions: Vec<usize> = Vec::new();
        let mut instr_indices: Vec<usize> = Vec::new();
        let mut saw_label = false;
        let mut scan = pos;
        let mut prev_instr: Option<usize> = None;

        while scan < items.len() {
            if protected.contains(&scan) {
                break;
            }
            match &items[scan] {
                Item::Label(_) => {
                    let Some(pi) = prev_instr else {
                        break;
                    };
                    let next_i = pi + 1;
                    if next_i >= cfg.instrs.len()
                        || cfg.succs[pi] != [next_i]
                        || cfg.preds[next_i] != [pi]
                    {
                        break;
                    }
                    saw_label = true;
                    scan += 1;
                }
                Item::Instr(ins) => {
                    let idx = item_to_instr[scan].unwrap();
                    let cls = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
                    if all_rws[idx].is_fence
                        || matches!(
                            ins.mnemonic.as_str(),
                            "s_waitcnt" | "s_nop" | "s_code_end" | "s_clause"
                        )
                        || matches!(
                            cls,
                            Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
                        )
                    {
                        break;
                    }
                    if let Some(pi) = prev_instr {
                        if idx != pi + 1 {
                            break;
                        }
                    }
                    instr_positions.push(scan);
                    instr_indices.push(idx);
                    prev_instr = Some(idx);
                    scan += 1;
                }
            }
        }

        if saw_label && instr_indices.len() >= 2 {
            let i_start = instr_indices[0];
            let i_end = *instr_indices.last().unwrap() + 1;
            let region_instrs = &cfg.instrs[i_start..i_end];
            let region_rws = &all_rws[i_start..i_end];
            let saved_stats = stats.clone();
            if let Some(order) =
                schedule::schedule_region(region_instrs, region_rws, target, kernarg_ok, stats)
            {
                if pressure::region_peak_within(
                    liveness.instr_live_out[i_end - 1],
                    region_rws,
                    &order,
                    max_v,
                    max_s,
                ) {
                    let mut moved = 0usize;
                    let mut crossed_label = 0usize;
                    let mut load_hoist = 0usize;
                    for (new_i, &old_i) in order.iter().enumerate() {
                        let dst_pos = instr_positions[new_i];
                        let src_pos = instr_positions[old_i];
                        if new_i != old_i {
                            moved += 1;
                            let (lo, hi) = if dst_pos < src_pos {
                                (dst_pos, src_pos)
                            } else {
                                (src_pos, dst_pos)
                            };
                            if items[lo..=hi].iter().any(|it| matches!(it, Item::Label(_))) {
                                crossed_label += 1;
                            }
                        }
                        if old_i > new_i {
                            let cls = lookup_op(
                                &cfg.instrs[i_start + old_i].mnemonic,
                                cfg.instrs[i_start + old_i].has_lds_mod(),
                            )
                            .map(|s| s.class);
                            if schedule::is_load_class(cls) {
                                load_hoist += old_i - new_i;
                            }
                        }
                    }
                    if crossed_label > 0 {
                        let saved_meta = fast_meta[i_start..i_end].to_vec();
                        for (new_i, &old_i) in order.iter().enumerate() {
                            fast_meta[i_start + new_i] = saved_meta[old_i].clone();
                        }
                        haz_model.permute_range(i_start, &order);
                        let ok = haz_model.check_local_window_range(i_start, i_end, target)
                            && verify_flow_waits_clean_with_cfg(&bcfg, &fast_meta, target);
                        if ok {
                            for (new_i, &old_i) in order.iter().enumerate() {
                                let dst_pos = instr_positions[new_i];
                                items[dst_pos] = Item::Instr(cfg.instrs[i_start + old_i].clone());
                            }
                            stats.scheduled_ops_moved += moved;
                            stats.load_slots_hoisted += load_hoist;
                            stats.cross_block_ops_moved += crossed_label;
                        } else {
                            fast_meta[i_start..i_end].clone_from_slice(&saved_meta);
                            let mut inv = vec![0usize; order.len()];
                            for (new_i, &old_i) in order.iter().enumerate() {
                                inv[old_i] = new_i;
                            }
                            haz_model.permute_range(i_start, &inv);
                            *stats = saved_stats;
                        }
                    } else {
                        *stats = saved_stats;
                    }
                } else {
                    *stats = saved_stats;
                }
            }
        }
        pos = if scan > pos { scan } else { pos + 1 };
    }
    Ok(())
}

/// Sinks pure VALU/SALU ops before a conditional branch into the single-predecessor arm
/// where their destination register is live when dead on the sibling arm.
pub(super) fn sink_pure_ops_into_single_pred_arm(
    items: &mut [Item],
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    if !items
        .iter()
        .any(|it| matches!(it, Item::Instr(ins) if ins.mnemonic.starts_with("s_cbranch_")))
    {
        return Ok(false);
    }
    if schedule::has_gpr_idx(items) {
        return Ok(false);
    }
    let mut any_changed = false;
    let mut cfg = items_to_flow(items)?;
    for _round in 0..8 {
        let n = cfg.instrs.len();
        let rws: Vec<dep::FullRw> = cfg.instrs.iter().map(|ins| dep::full_rw(ins)).collect();
        let live_in = block_entry_liveness(&cfg, &rws);
        let positions = instr_positions(items);
        let protected = clause_protected(items);
        let mut sunk = false;

        'branches: for br in 1..n {
            if !cfg.reachable[br]
                || !cfg.instrs[br].mnemonic.starts_with("s_cbranch_")
                || cfg.succs[br].len() != 2
            {
                continue;
            }
            let s0 = cfg.succs[br][0];
            let s1 = cfg.succs[br][1];
            if s0 == s1 || s0 == br || s1 == br || s0 == 0 || s1 == 0 {
                continue;
            }

            // Walk backward within `br`'s basic block.
            let mut cur = br;
            let mut later_writes_exec = false;
            while cur > 0 {
                let prev = cur - 1;
                if positions[prev] + 1 != positions[cur] || protected.contains(&positions[prev]) {
                    break;
                }
                if cfg.succs[prev] != [cur] || cfg.preds[cur] != [prev] {
                    break;
                }
                let ins = &cfg.instrs[prev];
                let rw = &rws[prev];
                let cls = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
                if rw.is_fence
                    || matches!(
                        cls,
                        Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
                    )
                {
                    break;
                }
                if is_pure_movable_op(ins, rw) && (!is_valu(ins) || !later_writes_exec) {
                    let no_later_conflict =
                        ((prev + 1)..=br).all(|k| !dep::regs_conflict(rw, &rws[k]));
                    if no_later_conflict {
                        let dead_s0 = rw.writes.iter().all(|r| !live_in[s0].has(r.file, r.idx));
                        let dead_s1 = rw.writes.iter().all(|r| !live_in[s1].has(r.file, r.idx));
                        let target_arm = if dead_s0 && !dead_s1 && cfg.preds[s1] == [br] {
                            Some(s1)
                        } else if dead_s1 && !dead_s0 && cfg.preds[s0] == [br] {
                            Some(s0)
                        } else {
                            None
                        };
                        if let Some(arm) = target_arm {
                            let dst_pos = positions[arm];
                            let src_pos = positions[prev];
                            // Sinking identical read-modify-writes along an unrolled
                            // chain can cancel the per-block multiset differences
                            // needed to prove the order of intervening uses.
                            // Barriers end verifier blocks even on fallthrough.
                            let same_region =
                                |i: &&crate::flow::Instruction| i.mnemonic != "s_barrier";
                            let repeated_update = rw.read_mask.intersects(&rw.write_mask)
                                && cfg.instrs[..prev]
                                    .iter()
                                    .rev()
                                    .take_while(same_region)
                                    .chain(cfg.instrs[prev + 1..].iter().take_while(same_region))
                                    .any(|op| op.text == ins.text);
                            if !repeated_update && !protected.contains(&dst_pos) {
                                if let Some(next) = try_move(items, src_pos, dst_pos, target) {
                                    cfg = next;
                                    stats.cross_block_ops_moved += 1;
                                    sunk = true;
                                    any_changed = true;
                                    break 'branches;
                                }
                            }
                        }
                    }
                }
                if (rw.spec_writes & dep::SPEC_EXEC) != 0 {
                    later_writes_exec = true;
                }
                cur = prev;
            }
        }
        if !sunk {
            break;
        }
    }
    Ok(any_changed)
}
