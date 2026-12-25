//! Independent cross-block rewrite verifier for `equiv.rs`.
//!
//! Validates linear superblock scheduling across single-predecessor fallthrough labels,
//! loop-invariant hoisting into unique preheaders, and pure-op sinking into single-predecessor
//! conditional branch arms using only `equiv_indep` and `equiv_alias`.

use std::collections::{HashMap, VecDeque};

use mica_isa::{asm::ParsedInstruction, lookup_op, OpClass, Target};

use super::{
    equiv::{verify_block_pair, NormBlock},
    equiv_indep::{indep_rw, IndepRegMask, IndepRw, IND_EXEC},
};

fn indep_is_pure_movable(ins: &ParsedInstruction, rw: &IndepRw) -> bool {
    if rw.is_fence || rw.writes.is_empty() || rw.spec_writes != 0 {
        return false;
    }
    if (rw.spec_reads & !IND_EXEC) != 0 {
        return false;
    }
    let class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
    if !matches!(class, Some(OpClass::Valu | OpClass::Salu)) {
        return false;
    }
    let m = ins.mnemonic.as_str();
    if m.ends_with("_dpp") || m.ends_with("_sdwa") || m.contains("_dpp_") || m.contains("_sdwa_") {
        return false;
    }
    !(m.starts_with("v_readfirstlane")
        || m.starts_with("v_readlane")
        || m.starts_with("v_writelane")
        || m.starts_with("v_accvgpr")
        || m.starts_with("v_cmp")
        || m.starts_with("s_cmp")
        || m.starts_with("s_cselect")
        || m.starts_with("v_cndmask")
        || m.starts_with("v_add_co")
        || m.starts_with("v_sub_co")
        || m.starts_with("v_addc_co")
        || m.starts_with("v_subb_co")
        || m.starts_with("s_addc")
        || m.starts_with("s_subb")
        || m.starts_with("s_getpc")
        || m.starts_with("s_setpc")
        || m.starts_with("s_swappc"))
}

fn indep_is_valu(ins: &ParsedInstruction) -> bool {
    lookup_op(&ins.mnemonic, ins.has_lds_mod()).is_some_and(|s| s.class == OpClass::Valu)
}

fn indep_is_term(ins: &ParsedInstruction) -> bool {
    matches!(
        lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class),
        Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
    )
}

fn build_preds(blocks: &[NormBlock]) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); blocks.len()];
    for (bid, b) in blocks.iter().enumerate() {
        for &s in &b.succs {
            if s < preds.len() {
                preds[s].push(bid);
            }
        }
    }
    preds
}

fn compute_block_live_in(blocks: &[NormBlock], rws: &[Vec<IndepRw>]) -> Vec<IndepRegMask> {
    let n = blocks.len();
    let mut gen = vec![IndepRegMask::default(); n];
    let mut kill = vec![IndepRegMask::default(); n];
    for bid in 0..n {
        let mut killed = IndepRegMask::default();
        let mut used = IndepRegMask::default();
        for rw in &rws[bid] {
            let mut r = rw.reads;
            r.subtract(&killed);
            used.union_with(&r);
            killed.union_with(&rw.writes);
        }
        gen[bid] = used;
        kill[bid] = killed;
    }
    let mut live_in = vec![IndepRegMask::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for bid in (0..n).rev() {
            let mut out = IndepRegMask::default();
            for &s in &blocks[bid].succs {
                if s < n {
                    out.union_with(&live_in[s]);
                }
            }
            out.subtract(&kill[bid]);
            out.union_with(&gen[bid]);
            if out != live_in[bid] {
                live_in[bid] = out;
                changed = true;
            }
        }
    }
    live_in
}

fn multiset_eq(a: &[String], b: &[String]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut counts: HashMap<&str, isize> = HashMap::new();
    for t in a {
        *counts.entry(t.as_str()).or_insert(0) += 1;
    }
    for t in b {
        let e = counts.entry(t.as_str()).or_insert(0);
        *e -= 1;
        if *e < 0 {
            return false;
        }
    }
    true
}

fn multiset_diff(orig: &[String], cand: &[String]) -> (Vec<usize>, Vec<String>) {
    let mut buckets: HashMap<&str, VecDeque<usize>> = HashMap::new();
    for (i, t) in orig.iter().enumerate() {
        buckets.entry(t.as_str()).or_default().push_back(i);
    }
    let mut added = Vec::new();
    for t in cand {
        if buckets
            .get_mut(t.as_str())
            .and_then(VecDeque::pop_front)
            .is_none()
        {
            added.push(t.clone());
        }
    }
    let mut removed: Vec<usize> = buckets.into_values().flatten().collect();
    removed.sort_unstable();
    (removed, added)
}

fn natural_loop_blocks(
    blocks: &[NormBlock],
    preds: &[Vec<usize>],
    header: usize,
) -> Option<Vec<bool>> {
    if header == 0 {
        return None;
    }
    let n = blocks.len();
    let latches: Vec<usize> = preds[header]
        .iter()
        .copied()
        .filter(|&p| p >= header)
        .collect();
    if latches.is_empty() {
        return None;
    }
    let mut in_loop = vec![false; n];
    in_loop[header] = true;
    let mut stack = Vec::new();
    for l in latches {
        if !in_loop[l] {
            in_loop[l] = true;
            stack.push(l);
        }
    }
    while let Some(u) = stack.pop() {
        for &p in &preds[u] {
            if !in_loop[p] {
                in_loop[p] = true;
                stack.push(p);
            }
        }
    }
    if header != 0 && in_loop[0] {
        return None;
    }
    let single_entry =
        (0..n).all(|u| !in_loop[u] || u == header || preds[u].iter().all(|&p| in_loop[p]));
    single_entry.then_some(in_loop)
}

fn validate_licm_move(
    blocks: &[NormBlock],
    preds: &[Vec<usize>],
    rws: &[Vec<IndepRw>],
    live_in: &[IndepRegMask],
    src_b: usize,
    src_pos: usize,
    dst_b: usize,
) -> bool {
    let Some(in_loop) = natural_loop_blocks(blocks, preds, src_b) else {
        return false;
    };
    let outside: Vec<usize> = preds[src_b]
        .iter()
        .copied()
        .filter(|&p| !in_loop[p])
        .collect();
    if outside.as_slice() != [dst_b] || blocks[dst_b].succs != [src_b] {
        return false;
    }
    if let Some(last) = blocks[dst_b].ops.last() {
        let last_cls = lookup_op(&last.mnemonic, last.has_lds_mod()).map(|s| s.class);
        let is_uncond_br = last.mnemonic == "s_branch";
        if !is_uncond_br
            && (matches!(
                last_cls,
                Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
            ) || rws[dst_b].last().is_some_and(|rw| rw.is_fence))
        {
            return false;
        }
    }
    let ins = &blocks[src_b].ops[src_pos];
    let rw = &rws[src_b][src_pos];
    if !indep_is_pure_movable(ins, rw) {
        return false;
    }
    // Check loop-invariant inputs, unique def in loop, and EXEC safety.
    let mut loop_writes = IndepRegMask::default();
    let mut loop_writes_exec = false;
    for (bid, brws) in rws.iter().enumerate() {
        if !in_loop[bid] {
            continue;
        }
        for (k, orw) in brws.iter().enumerate() {
            loop_writes.union_with(&orw.writes);
            if (orw.spec_writes & IND_EXEC) != 0 {
                loop_writes_exec = true;
            }
            if (bid != src_b || k != src_pos) && orw.writes.intersects(&rw.writes) {
                return false;
            }
        }
    }
    if rw.reads.intersects(&loop_writes) || rw.writes.intersects(&live_in[src_b]) {
        return false;
    }
    if indep_is_valu(ins) && loop_writes_exec {
        return false;
    }
    // Must not cross any conflicting op or fence earlier in `src_b`.
    (0..src_pos).all(|k| !rws[src_b][k].is_fence && !rws[src_b][k].conflicts_with(rw))
}

fn validate_sink_move(
    blocks: &[NormBlock],
    preds: &[Vec<usize>],
    rws: &[Vec<IndepRw>],
    live_in: &[IndepRegMask],
    src_b: usize,
    src_pos: usize,
    dst_b: usize,
) -> bool {
    let ins = &blocks[src_b].ops[src_pos];
    let rw = &rws[src_b][src_pos];
    if !indep_is_pure_movable(ins, rw) {
        return false;
    }
    // Walk backward from `dst_b` through unique single-predecessor links back to `src_b`.
    let mut path = vec![dst_b];
    let mut cur = dst_b;
    let mut visited = vec![false; blocks.len()];
    visited[dst_b] = true;
    while cur != src_b {
        if cur == 0 || path.len() > blocks.len() {
            return false;
        }
        let &[p] = preds[cur].as_slice() else {
            return false;
        };
        if p == cur || (p != src_b && visited[p]) {
            return false;
        }
        visited[p] = true;
        path.push(p);
        cur = p;
    }
    if path.len() < 2 {
        return false;
    }
    path.reverse();

    let is_v = indep_is_valu(ins);
    for h in 0..(path.len() - 1) {
        let u = path[h];
        let next = path[h + 1];
        if next == 0 || next == u || blocks[u].succs.len() != 2 || preds[next].as_slice() != [u] {
            return false;
        }
        let Some(term) = blocks[u].ops.last() else {
            return false;
        };
        if !term.mnemonic.starts_with("s_cbranch_") {
            return false;
        }
        let other = if blocks[u].succs[0] == next {
            blocks[u].succs[1]
        } else if blocks[u].succs[1] == next {
            blocks[u].succs[0]
        } else {
            return false;
        };
        if other == next || other == u || rw.writes.intersects(&live_in[other]) {
            return false;
        }
        let start = if h == 0 { src_pos + 1 } else { 0 };
        let len = blocks[u].ops.len();
        let hop_ok = (start..len).all(|k| {
            let later = &rws[u][k];
            !later.conflicts_with(rw)
                && (k + 1 == len || !later.is_fence)
                && (!is_v || (later.spec_writes & IND_EXEC) == 0)
        });
        if !hop_ok {
            return false;
        }
    }
    true
}

/// Independently verifies a candidate whose basic blocks differ from original due to
/// linear superblock scheduling, LICM hoisting, or single-predecessor branch sinking.
pub(super) fn verify_cross_block_blocks(
    oblocks: &[NormBlock],
    cblocks: &[NormBlock],
    target: Target,
    kernarg_ok: bool,
    has_gpr_idx: bool,
) -> Result<(usize, usize, usize, usize), String> {
    if has_gpr_idx {
        return Err("cross-block motion disallowed while s_set_gpr_idx is active".into());
    }
    let n = oblocks.len();
    let preds = build_preds(oblocks);
    let mut adj: Vec<NormBlock> = oblocks.to_vec();
    let mut block_verified = vec![false; n];
    let mut ops_checked = 0usize;
    let mut dep_edges_checked = 0usize;
    let mut reordered_ops = 0usize;
    let mut cross_block_moves = 0usize;

    // 1. Validate contiguous linear fallthrough superblocks whose combined multiset matches.
    let mut bid = 0usize;
    while bid < n {
        if multiset_eq(&adj[bid].norm_text, &cblocks[bid].norm_text) {
            bid += 1;
            continue;
        }
        let mut end = bid;
        let mut fused = false;
        while end + 1 < n
            && adj[end].succs == [end + 1]
            && preds[end + 1] == [end]
            && !adj[end].ops.last().is_some_and(indep_is_term)
            && !cblocks[end].ops.last().is_some_and(indep_is_term)
        {
            end += 1;
            let o_cat: Vec<String> = (bid..=end)
                .flat_map(|b| adj[b].norm_text.iter().cloned())
                .collect();
            let c_cat: Vec<String> = (bid..=end)
                .flat_map(|b| cblocks[b].norm_text.iter().cloned())
                .collect();
            if multiset_eq(&o_cat, &c_cat) {
                let ob_fused = NormBlock {
                    ops: (bid..=end)
                        .flat_map(|b| adj[b].ops.iter().cloned())
                        .collect(),
                    norm_text: o_cat,
                    succs: adj[end].succs.clone(),
                    pending: (bid..=end)
                        .flat_map(|b| adj[b].pending.iter().copied())
                        .collect(),
                };
                let cb_fused = NormBlock {
                    ops: (bid..=end)
                        .flat_map(|b| cblocks[b].ops.iter().cloned())
                        .collect(),
                    norm_text: c_cat,
                    succs: cblocks[end].succs.clone(),
                    pending: (bid..=end)
                        .flat_map(|b| cblocks[b].pending.iter().copied())
                        .collect(),
                };
                let (oc, dc, ro) =
                    verify_block_pair(bid, &ob_fused, &cb_fused, target, kernarg_ok, false)?;
                let mut moved_across = 0usize;
                for b in bid..=end {
                    let (_, added) = multiset_diff(&adj[b].norm_text, &cblocks[b].norm_text);
                    moved_across += added.len();
                    block_verified[b] = true;
                }
                ops_checked += oc;
                dep_edges_checked += dc;
                reordered_ops += ro;
                cross_block_moves += moved_across;
                bid = end + 1;
                fused = true;
                break;
            }
        }
        if !fused {
            bid += 1;
        }
    }

    // 2. Independently validate LICM hoists and single-pred branch sinks to a fixpoint so
    // chained hoists/sinks verify cleanly while preserving exact dependency semantics.
    let mut adj_rws: Vec<Vec<IndepRw>> = adj
        .iter()
        .map(|b| b.ops.iter().map(|ins| indep_rw(ins, target)).collect())
        .collect();
    let mut pending: Vec<(usize, usize, String)> = Vec::new();
    let mut added_by_text: HashMap<String, VecDeque<usize>> = HashMap::new();
    for b in 0..n {
        if block_verified[b] {
            continue;
        }
        let (rem, add) = multiset_diff(&adj[b].norm_text, &cblocks[b].norm_text);
        for pos in rem {
            pending.push((b, pos, adj[b].norm_text[pos].clone()));
        }
        for t in add {
            added_by_text.entry(t).or_default().push_back(b);
        }
    }

    // Track original indices per block so removals and insertions stay exact across fixpoint rounds.
    let mut adj_orig: Vec<Vec<Option<usize>>> = adj
        .iter()
        .map(|b| (0..b.ops.len()).map(Some).collect())
        .collect();
    while !pending.is_empty() {
        let live_in = compute_block_live_in(&adj, &adj_rws);
        let mut matched_idx: Option<(usize, usize, bool)> = None;
        for (p_idx, (src_b, orig_pos, text)) in pending.iter().enumerate() {
            let Some(cur_pos) = adj_orig[*src_b].iter().position(|&x| x == Some(*orig_pos)) else {
                return Err(format!(
                    "block {src_b} lost tracked cross-block instruction `{text}`"
                ));
            };
            let Some(q) = added_by_text.get(text) else {
                return Err(format!(
                    "block {src_b} unmatched cross-block instruction `{text}`"
                ));
            };
            for (q_idx, &dst_b) in q.iter().enumerate() {
                if validate_licm_move(&adj, &preds, &adj_rws, &live_in, *src_b, cur_pos, dst_b) {
                    matched_idx = Some((p_idx, q_idx, true));
                    break;
                }
                if validate_sink_move(&adj, &preds, &adj_rws, &live_in, *src_b, cur_pos, dst_b) {
                    matched_idx = Some((p_idx, q_idx, false));
                    break;
                }
            }
            if matched_idx.is_some() {
                break;
            }
        }
        let Some((p_idx, q_idx, is_hoist)) = matched_idx else {
            let (src_b, _, ref text) = pending[0];
            return Err(format!(
                "block {src_b} illegal cross-block move of `{text}`"
            ));
        };
        let (src_b, orig_pos, text) = pending.remove(p_idx);
        let dst_b = added_by_text.get_mut(&text).unwrap().remove(q_idx).unwrap();
        let cur_pos = adj_orig[src_b]
            .iter()
            .position(|&x| x == Some(orig_pos))
            .unwrap();
        adj_orig[src_b].remove(cur_pos);
        let ins = adj[src_b].ops.remove(cur_pos);
        let txt = adj[src_b].norm_text.remove(cur_pos);
        let pnd = adj[src_b].pending.remove(cur_pos);
        let rw = adj_rws[src_b].remove(cur_pos);
        if is_hoist {
            let insert_at = if adj[dst_b]
                .ops
                .last()
                .is_some_and(|ins| ins.mnemonic == "s_branch")
            {
                adj[dst_b].ops.len() - 1
            } else {
                adj[dst_b].ops.len()
            };
            adj[dst_b].ops.insert(insert_at, ins);
            adj[dst_b].norm_text.insert(insert_at, txt);
            adj[dst_b].pending.insert(insert_at, pnd);
            adj_rws[dst_b].insert(insert_at, rw);
            adj_orig[dst_b].insert(insert_at, None);
        } else {
            adj[dst_b].ops.insert(0, ins);
            adj[dst_b].norm_text.insert(0, txt);
            adj[dst_b].pending.insert(0, pnd);
            adj_rws[dst_b].insert(0, rw);
            adj_orig[dst_b].insert(0, None);
        }
        cross_block_moves += 1;
    }

    if let Some((txt, q)) = added_by_text.iter().find(|(_, q)| !q.is_empty()) {
        return Err(format!(
            "block {} unmatched added instruction `{txt}`",
            q[0]
        ));
    }

    for b in 0..n {
        if block_verified[b] {
            continue;
        }
        let (oc, dc, ro) = verify_block_pair(b, &adj[b], &cblocks[b], target, kernarg_ok, false)?;
        ops_checked += oc;
        dep_edges_checked += dc;
        reordered_ops += ro;
    }

    Ok((
        ops_checked,
        dep_edges_checked,
        reordered_ops,
        cross_block_moves,
    ))
}
