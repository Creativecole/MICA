//! Recompute live intervals and interference for virtual and explicit physical registers.

use super::cfg::compute_exec_narrowed;
use super::effects;
use super::{
    file_index, file_limit, push_violation, ranges_overlap, LocalCfg, RegAllocClaim,
    RegAllocViolation, ValueIndex,
};
use mica_ir::{Operand, Program, RegFile, ValueDef, WaitTarget};
use mica_isa::TargetSpec;
use std::collections::{BTreeMap, BTreeSet};

use crate::bitset::BitSet;

pub(super) fn check_liveness_and_interference(
    virtual_prog: &Program,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    cfg: &LocalCfg,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> ([u32; 3], usize) {
    let n = virtual_prog.instrs.len();
    let exec_narrowed = compute_exec_narrowed(virtual_prog, cfg);

    // Map unique sorted virtual value IDs from `val_index` to dense slots `0..m` so malformed
    // sparse IDs cannot allocate huge bitsets while preserving deterministic ascending ID order.
    let m = val_index.by_id.len();
    let words = m.div_ceil(64);
    let mut slot_defs: Vec<&ValueDef> = Vec::with_capacity(m);
    let mut id_to_slot: BTreeMap<u32, usize> = BTreeMap::new();
    let mut slot_file: Vec<usize> = Vec::with_capacity(m);
    let mut file_mask = [BitSet::new(words), BitSet::new(words), BitSet::new(words)];
    for (&vid, &vdef) in &val_index.by_id {
        let s = slot_defs.len();
        let fi = file_index(vdef.file);
        slot_defs.push(vdef);
        id_to_slot.insert(vid, s);
        slot_file.push(fi);
        file_mask[fi].set(s);
    }

    let mut defs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut whole_defs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut uses: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, ins) in virtual_prog.instrs.iter().enumerate() {
        if !cfg.reachable[i] {
            continue;
        }
        let rmw = effects::reads_dst(ins);
        let name = ins.mnemonic.trim().to_ascii_lowercase();
        if name.starts_with("v_mfma_") || name.starts_with("v_smfmac_") {
            check_matrix_inputs(ins, i, val_index, claim, violations);
        }
        for op in effects::writes(ins, virtual_prog.target) {
            if let Some(id) = op.virt_id() {
                if let Some(&s) = id_to_slot.get(&id.0) {
                    let partial_exec =
                        exec_narrowed[i] && matches!(slot_defs[s].file, RegFile::V | RegFile::A);
                    defs[i].push(s);
                    if rmw || partial_exec {
                        uses[i].push(s);
                    } else if matches!(op, Operand::Virt(_)) {
                        whole_defs[i].push(s);
                    }
                }
            }
        }
        for op in &ins.srcs {
            if let Some(id) = op.virt_id() {
                if let Some(&s) = id_to_slot.get(&id.0) {
                    uses[i].push(s);
                }
            }
        }
        if let Some(WaitTarget::Values(vs)) = &ins.wait_directive {
            for &id in vs {
                if let Some(&s) = id_to_slot.get(&id.0) {
                    uses[i].push(s);
                }
            }
        }
    }

    let mut live_in: Vec<BitSet> = (0..n).map(|_| BitSet::new(words)).collect();
    let mut live_out: Vec<BitSet> = (0..n).map(|_| BitSet::new(words)).collect();
    let mut out_buf = BitSet::new(words);
    let mut in_buf = BitSet::new(words);

    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            out_buf.clear_all();
            for &s in &cfg.succs[i] {
                out_buf.or_assign(&live_in[s]);
            }
            in_buf.copy_from(&out_buf);
            for &d in &whole_defs[i] {
                in_buf.clear(d);
            }
            for &u in &uses[i] {
                in_buf.set(u);
            }
            if out_buf != live_out[i] || in_buf != live_in[i] {
                live_out[i].copy_from(&out_buf);
                live_in[i].copy_from(&in_buf);
                changed = true;
            }
        }
    }

    // Entry-live values are live before instruction 0 and must be pairwise disjoint at entry.
    let mut entry_bits = BitSet::new(words);
    for (s, v) in slot_defs.iter().enumerate() {
        if v.entry_live {
            entry_bits.set(s);
        }
    }
    if n > 0 {
        live_in[0].or_assign(&entry_bits);
    }

    // Build exact symmetric same-file interference adjacency bitsets.
    let mut adj: Vec<BitSet> = (0..m).map(|_| BitSet::new(words)).collect();
    let add_clique = |adj: &mut [BitSet], set: &BitSet| {
        set.for_each_one(|a| {
            adj[a].or_masked(set, &file_mask[slot_file[a]]);
            adj[a].clear(a);
        });
    };
    add_clique(&mut adj, &entry_bits);
    for i in 0..n {
        add_clique(&mut adj, &live_in[i]);
        add_clique(&mut adj, &live_out[i]);
        for &d in &defs[i] {
            let f = slot_file[d];
            adj[d].or_masked(&live_out[i], &file_mask[f]);
            live_out[i].for_each_one_masked(&file_mask[f], |o| adj[o].set(d));
            for &d2 in &defs[i] {
                if d != d2 && slot_file[d2] == f {
                    adj[d].set(d2);
                    adj[d2].set(d);
                }
            }
            adj[d].clear(d);
        }
    }

    let entry_site = if n > 0 { Some(0) } else { None };
    let slot_assign: Vec<Option<u16>> = slot_defs
        .iter()
        .map(|v| claim.assignments.get(&v.id.0).copied())
        .collect();
    let mut interference_pairs_checked = 0usize;
    for a in 0..m {
        interference_pairs_checked += adj[a].count_ones_above(a);
        let Some(sa) = slot_assign[a] else {
            continue;
        };
        let va = slot_defs[a];
        adj[a].for_each_one_above(a, |b| {
            let Some(sb) = slot_assign[b] else {
                return;
            };
            let vb = slot_defs[b];
            if ranges_overlap(sa, va.dwords, sb, vb.dwords) {
                let site = if va.entry_live && vb.entry_live {
                    entry_site
                } else {
                    (0..n).find(|&i| {
                        (live_in[i].contains(a) && live_in[i].contains(b))
                            || (live_out[i].contains(a) && live_out[i].contains(b))
                            || (defs[i].contains(&a) && live_out[i].contains(b))
                            || (defs[i].contains(&b) && live_out[i].contains(a))
                            || (defs[i].contains(&a) && defs[i].contains(&b))
                    })
                };
                let code = if va.entry_live && vb.entry_live && site == entry_site {
                    "ENTRY_LIVE_OVERLAP"
                } else {
                    "LIVE_OVERLAP"
                };
                push_violation(
                    violations,
                    code,
                    format!(
                        "simultaneously live/interfering values '{}' (id {}, {}[{sa}:+{}]) and '{}' (id {}, {}[{sb}:+{}]) overlap",
                        va.name,
                        va.id.0,
                        va.file.letter(),
                        va.dwords,
                        vb.name,
                        vb.id.0,
                        vb.file.letter(),
                        vb.dwords
                    ),
                    site,
                    vec![va.id.0, vb.id.0],
                    Some((va.file, sa, va.dwords)),
                );
            }
        });
    }

    // Independent backward CFG liveness fixpoint over explicit `Operand::Phys` registers so
    // virtual values cannot clobber a live explicit physical register across instructions.
    let mut phys_defs: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_whole_defs: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_uses: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut has_explicit_phys = false;
    for (i, ins) in virtual_prog.instrs.iter().enumerate() {
        if !cfg.reachable[i] {
            continue;
        }
        let rmw = effects::reads_dst(ins);
        for op in effects::writes(ins, virtual_prog.target) {
            if let Operand::Phys { file, start, count } = op {
                has_explicit_phys = true;
                let partial_exec = exec_narrowed[i] && matches!(file, RegFile::V | RegFile::A);
                let limit = file_limit(spec, *file);
                let end = start.saturating_add(*count).min(limit);
                for r in *start..end {
                    phys_defs[i].insert((*file, r));
                    if rmw || partial_exec {
                        phys_uses[i].insert((*file, r));
                    } else {
                        phys_whole_defs[i].insert((*file, r));
                    }
                }
            }
        }
        for op in &ins.srcs {
            if let Operand::Phys { file, start, count } = op {
                has_explicit_phys = true;
                let limit = file_limit(spec, *file);
                let end = start.saturating_add(*count).min(limit);
                for r in *start..end {
                    phys_uses[i].insert((*file, r));
                }
            }
        }
    }

    let mut phys_live_in: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_live_out: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    if has_explicit_phys {
        let mut phys_changed = true;
        while phys_changed {
            phys_changed = false;
            for i in (0..n).rev() {
                let mut out_set = BTreeSet::new();
                for &s in &cfg.succs[i] {
                    out_set.extend(&phys_live_in[s]);
                }
                let mut in_set = out_set.clone();
                for d in &phys_whole_defs[i] {
                    in_set.remove(d);
                }
                for &u in &phys_uses[i] {
                    in_set.insert(u);
                }
                if out_set != phys_live_out[i] || in_set != phys_live_in[i] {
                    phys_live_out[i] = out_set;
                    phys_live_in[i] = in_set;
                    phys_changed = true;
                }
            }
        }
    }

    // Explicit `Operand::Phys` conflict checks:
    // - Same-instruction operands in `ins.dsts U ins.srcs` against `live_in[i] U live_out[i] U defs[i]`.
    // - Cross-instruction liveness: `live_in[i]` vs `phys_live_in[i]`, `live_out[i]` vs
    //   `phys_live_out[i]`, and `defs[i]` vs `phys_live_out[i] U phys_defs[i]`.
    if has_explicit_phys {
        let mut phys_reported: BTreeSet<(usize, u32, RegFile, u16, u16)> = BTreeSet::new();
        let mut phys_reg_reported: BTreeSet<(usize, u32, RegFile, u16)> = BTreeSet::new();
        let mut active_i = BitSet::new(words);
        for (i, ins) in virtual_prog.instrs.iter().enumerate() {
            active_i.copy_from(&live_in[i]);
            active_i.or_assign(&live_out[i]);
            for &d in &defs[i] {
                active_i.set(d);
            }
            for op in ins.dsts.iter().chain(&ins.srcs) {
                let Operand::Phys { file, start, count } = op else {
                    continue;
                };
                let f = file_index(*file);
                active_i.for_each_one_masked(&file_mask[f], |s| {
                    let def = slot_defs[s];
                    if def.dwords == 0 {
                        return;
                    }
                    let Some(v_start) = slot_assign[s] else {
                        return;
                    };
                    let vid = def.id.0;
                    if ranges_overlap(*start, *count, v_start, def.dwords)
                        && phys_reported.insert((i, vid, *file, *start, *count))
                    {
                        let limit = file_limit(spec, *file);
                        let p_end = start.saturating_add(*count).min(limit);
                        for r in *start..p_end {
                            if ranges_overlap(r, 1, v_start, def.dwords) {
                                phys_reg_reported.insert((i, vid, *file, r));
                            }
                        }
                        push_violation(
                            violations,
                            "EXPLICIT_PHYS_CONFLICT",
                            format!(
                                "instruction {i} explicit physical operand {}[{start}:+{count}] conflicts with live virtual value '{}' (id {vid}, {}[{v_start}:+{}])",
                                file.letter(),
                                def.name,
                                def.file.letter(),
                                def.dwords
                            ),
                            Some(i),
                            vec![vid],
                            Some((*file, *start, *count)),
                        );
                    }
                });
            }

            let mut check_against_phys = |s: usize, phys_set: &BTreeSet<(RegFile, u16)>| {
                let def = slot_defs[s];
                if def.dwords == 0 {
                    return;
                }
                let Some(v_start) = slot_assign[s] else {
                    return;
                };
                let vid = def.id.0;
                let v_last = v_start.saturating_add(def.dwords - 1);
                for &(p_file, reg) in phys_set.range((def.file, v_start)..=(def.file, v_last)) {
                    if phys_reg_reported.insert((i, vid, p_file, reg)) {
                        push_violation(
                            violations,
                            "EXPLICIT_PHYS_CONFLICT",
                            format!(
                                "instruction {i} virtual value '{}' (id {vid}, {}[{v_start}:+{}]) conflicts with live explicit physical register {}{reg}",
                                def.name,
                                def.file.letter(),
                                def.dwords,
                                p_file.letter()
                            ),
                            Some(i),
                            vec![vid],
                            Some((p_file, reg, 1)),
                        );
                    }
                }
            };

            live_in[i].for_each_one(|s| check_against_phys(s, &phys_live_in[i]));
            live_out[i].for_each_one(|s| check_against_phys(s, &phys_live_out[i]));
            for &s in &defs[i] {
                check_against_phys(s, &phys_live_out[i]);
                check_against_phys(s, &phys_defs[i]);
            }
        }
    }

    let mut peak = [0u32; 3];
    for i in 0..n {
        for set in [&live_in[i], &live_out[i]] {
            let mut sum = [0u32; 3];
            set.for_each_one(|s| sum[slot_file[s]] += u32::from(slot_defs[s].dwords));
            for f in 0..3 {
                peak[f] = peak[f].max(sum[f]);
            }
        }
    }

    (peak, interference_pairs_checked)
}

// Compare concrete slices too. Two operands may refer to different pieces of
// the same virtual tuple. The accumulator C is allowed to be the result D.
fn check_matrix_inputs(
    ins: &mica_ir::Instr,
    pc: usize,
    index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    violations: &mut Vec<RegAllocViolation>,
) {
    use super::operand_phys_range;
    let Some((dst_id, dst)) = ins
        .dsts
        .first()
        .and_then(|op| operand_phys_range(op, index, claim))
    else {
        return;
    };
    let lower = ins.mnemonic.trim().to_ascii_lowercase();
    let is_mfma = lower.starts_with("v_mfma_");
    for (si, op) in ins.srcs.iter().enumerate() {
        let Some((src_id, src)) = operand_phys_range(op, index, claim) else {
            continue;
        };
        if dst.file == src.file && ranges_overlap(dst.start, dst.count, src.start, src.count) {
            if is_mfma && si == 2 && dst.start == src.start && dst.count == src.count {
                continue;
            }
            push_violation(
                violations,
                "MATRIX_INPUT_OVERLAP",
                if is_mfma && si == 2 {
                    format!("instruction {pc} matrix destination partially overlaps accumulator C")
                } else {
                    format!("instruction {pc} matrix destination overlaps a non-accumulator input")
                },
                Some(pc),
                dst_id.into_iter().chain(src_id).collect(),
                Some((dst.file, dst.start, dst.count)),
            );
        }
    }
}
