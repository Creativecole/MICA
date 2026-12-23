//! Independent rewrite equivalence verifier over CFG, dependency DAG, and hazards.

use std::collections::{HashMap, VecDeque};

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand},
    lookup_op, parse_asm, AsmItem, OpClass, Target,
};
use serde::{Deserialize, Serialize};

use super::{
    alias::{self, AliasResult},
    dep,
};
use crate::{hazards::audit_asm_hazards_for_target, waitcnt::verify_asm_waits};

/// Structured report from independent binary rewrite equivalence verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivalenceReport {
    /// Whether all CFG, instruction, dependency, and audit checks passed.
    pub verified: bool,
    /// Verification scope identifier (`"cfg+dependency-dag+audit"`).
    pub scope: String,
    /// Number of basic blocks checked.
    pub blocks_checked: usize,
    /// Total non-sync instructions checked.
    pub ops_checked: usize,
    /// Sound dependency edges verified across original and candidate blocks.
    pub dep_edges_checked: usize,
    /// Non-sync instructions whose relative slot changed within their basic block.
    pub reordered_ops: usize,
    /// Wait instructions before rewriting.
    pub waits_before: usize,
    /// Wait instructions after rewriting.
    pub waits_after: usize,
    /// `s_nop` instructions before rewriting.
    pub nops_before: usize,
    /// `s_nop` instructions after rewriting.
    pub nops_after: usize,
}

#[derive(Clone, Debug)]
struct NormBlock {
    ops: Vec<ParsedInstruction>,
    norm_text: Vec<String>,
    succs: Vec<usize>,
    ds_write_pending: Vec<bool>,
    dma_pending: Vec<bool>,
    vmem_store_pending: Vec<bool>,
}

fn is_sync(ins: &ParsedInstruction) -> bool {
    matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "s_code_end")
}

fn is_terminator(ins: &ParsedInstruction) -> bool {
    matches!(
        lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class),
        Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
    )
}

fn strip_comment(text: &str) -> &str {
    text.split("//").next().unwrap_or(text).trim()
}

fn extract_clause_bundles(asm_text: &str) -> Result<Vec<(i64, Vec<String>)>, String> {
    let items = parse_asm(asm_text).map_err(|e| e.to_string())?;
    let instrs: Vec<ParsedInstruction> = items
        .into_iter()
        .filter_map(|it| match it {
            AsmItem::Instruction(ins) => Some(ins),
            _ => None,
        })
        .collect();
    let mut bundles = Vec::new();
    for (i, ins) in instrs.iter().enumerate() {
        if ins.mnemonic == "s_clause" {
            let count = match ins.operands.first() {
                Some(ParsedOperand::Int(n)) if *n >= 0 => *n,
                _ => return Err(format!("invalid s_clause operand in `{}`", ins.text)),
            };
            let take_n = (count as usize) + 1;
            let body: Vec<String> = instrs
                .iter()
                .skip(i + 1)
                .take(take_n)
                .map(|b| strip_comment(&b.text).to_owned())
                .collect();
            if body.len() != take_n {
                return Err(format!(
                    "truncated s_clause {count} bundle at end of kernel"
                ));
            }
            bundles.push((count, body));
        }
    }
    Ok(bundles)
}

fn has_raw_or_exp_wait(ins: &ParsedInstruction) -> bool {
    if ins.mnemonic != "s_waitcnt" {
        return false;
    }
    if !ins.operands.is_empty() || ins.mods.is_empty() {
        return true;
    }
    ins.mods.iter().any(|m| match m {
        ParsedMod::WaitCount { counter, .. } => counter == "expcnt",
        _ => true,
    })
}

fn wait_drains_vm0(ins: &ParsedInstruction) -> bool {
    ins.mnemonic == "s_waitcnt"
        && (ins.operands.first() == Some(&ParsedOperand::Int(0))
            || ins.mods.iter().any(
                |m| matches!(m, ParsedMod::WaitCount { counter, value: 0 } if counter == "vmcnt"),
            ))
}

fn wait_drains_lgkm0(ins: &ParsedInstruction) -> bool {
    ins.mnemonic == "s_waitcnt"
        && (ins.operands.first() == Some(&ParsedOperand::Int(0))
            || ins.mods.iter().any(
                |m| matches!(m, ParsedMod::WaitCount { counter, value: 0 } if counter == "lgkmcnt"),
            ))
}

fn extract_special_waits(asm_text: &str) -> Result<Vec<String>, String> {
    let items = parse_asm(asm_text).map_err(|e| e.to_string())?;
    let mut special_waits = Vec::new();
    for item in items {
        let AsmItem::Instruction(ins) = item else {
            continue;
        };
        if has_raw_or_exp_wait(&ins) {
            special_waits.push(strip_comment(&ins.text).to_owned());
        }
    }
    Ok(special_waits)
}

fn parse_normalized_cfg(
    asm_text: &str,
) -> Result<(Vec<NormBlock>, Vec<ParsedInstruction>, usize, usize), String> {
    let mut instrs: Vec<ParsedInstruction> = Vec::new();
    let mut labels: HashMap<String, usize> = HashMap::new();
    let mut waits_before_pos: HashMap<usize, Vec<(bool, bool)>> = HashMap::new();
    let mut waits_after_pos: HashMap<usize, Vec<(bool, bool)>> = HashMap::new();
    let mut waits = 0usize;
    let mut nops = 0usize;
    let mut ended = false;
    let mut at_label = false;

    for item in parse_asm(asm_text).map_err(|e| e.to_string())? {
        match item {
            AsmItem::Directive { .. } => continue,
            AsmItem::Label { name, .. } => {
                labels.insert(name, instrs.len());
                at_label = true;
            }
            AsmItem::Instruction(ins) => {
                if ins.mnemonic == "s_code_end" && ended {
                    continue;
                }
                if ins.mnemonic == "s_waitcnt" {
                    waits += 1;
                    let drain = (wait_drains_lgkm0(&ins), wait_drains_vm0(&ins));
                    let at_new_block =
                        instrs.is_empty() || at_label || instrs.last().is_some_and(is_terminator);
                    if at_new_block {
                        waits_before_pos
                            .entry(instrs.len())
                            .or_default()
                            .push(drain);
                    } else {
                        waits_after_pos
                            .entry(instrs.len() - 1)
                            .or_default()
                            .push(drain);
                    }
                    continue;
                }
                if ins.mnemonic == "s_nop" {
                    nops += 1;
                    continue;
                }
                at_label = false;
                ended = ins.mnemonic == "s_endpgm";
                instrs.push(ins);
            }
        }
    }
    if !ended {
        return Err("expected terminal s_endpgm".into());
    }

    // Collect block starts at entry, every label position, and right after every terminator.
    let mut starts: Vec<usize> = vec![0];
    for &pos in labels.values() {
        if pos < instrs.len() {
            starts.push(pos);
        }
    }
    for (i, ins) in instrs.iter().enumerate() {
        if is_terminator(ins) && i + 1 < instrs.len() {
            starts.push(i + 1);
        }
    }
    starts.sort_unstable();
    starts.dedup();

    let mut pos_to_block = HashMap::new();
    for (bid, &s) in starts.iter().enumerate() {
        pos_to_block.insert(s, bid);
    }

    let mut blocks = Vec::with_capacity(starts.len());
    for (bid, &s) in starts.iter().enumerate() {
        let e = starts.get(bid + 1).copied().unwrap_or(instrs.len());
        let ops = instrs[s..e].to_vec();
        let mut succs = Vec::new();
        let mut norm_text = Vec::with_capacity(ops.len());
        for (k, ins) in ops.iter().enumerate() {
            let is_branch = lookup_op(&ins.mnemonic, ins.has_lds_mod())
                .is_some_and(|op| op.class == OpClass::Branch);
            let text = if is_branch {
                let Some(ParsedOperand::Symbol(sym)) = ins.operands.first() else {
                    return Err(format!(
                        "unsupported non-symbolic or indirect branch `{}`",
                        ins.text
                    ));
                };
                let &dest_pos = labels
                    .get(sym)
                    .ok_or_else(|| format!("unresolved branch target `{sym}`"))?;
                let &dest_bid = pos_to_block
                    .get(&dest_pos)
                    .ok_or_else(|| format!("branch target `{sym}` not on block start"))?;
                if k + 1 == ops.len() {
                    succs.push(dest_bid);
                }
                format!("{} @B{dest_bid}", ins.mnemonic)
            } else {
                strip_comment(&ins.text).to_owned()
            };
            norm_text.push(text);
        }
        if let Some(last) = ops.last() {
            let class = lookup_op(&last.mnemonic, last.has_lds_mod()).map(|o| o.class);
            if class != Some(OpClass::Endpgm)
                && last.mnemonic != "s_branch"
                && bid + 1 < starts.len()
            {
                succs.push(bid + 1);
            }
        }
        let n_ops = ops.len();
        blocks.push(NormBlock {
            ops,
            norm_text,
            succs,
            ds_write_pending: vec![false; n_ops],
            dma_pending: vec![false; n_ops],
            vmem_store_pending: vec![false; n_ops],
        });
    }

    // Forward OR-join dataflow tracking whether a DS write, VMEM-to-LDS DMA, or global/scratch
    // store may be pending without an intervening draining `lgkmcnt(0)` / `vmcnt(0)`.
    let mut in_state = vec![(false, false, false); blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (bid, &s) in starts.iter().enumerate() {
            let (mut ds_w, mut dma, mut vm_s) = in_state[bid];
            let block = &mut blocks[bid];
            for (k, ins) in block.ops.iter().enumerate() {
                let gpos = s + k;
                if let Some(ws) = waits_before_pos.get(&gpos) {
                    for &(d_lgkm0, d_vm0) in ws {
                        if d_lgkm0 {
                            ds_w = false;
                        }
                        if d_vm0 {
                            dma = false;
                            vm_s = false;
                        }
                    }
                }
                block.ds_write_pending[k] = ds_w;
                block.dma_pending[k] = dma;
                block.vmem_store_pending[k] = vm_s;
                match lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class) {
                    Some(OpClass::DsWrite) => ds_w = true,
                    Some(OpClass::VmemLdsDma) => dma = true,
                    Some(OpClass::VmemStore | OpClass::ScratchStore) => vm_s = true,
                    _ => {}
                }
                if let Some(ws) = waits_after_pos.get(&gpos) {
                    for &(d_lgkm0, d_vm0) in ws {
                        if d_lgkm0 {
                            ds_w = false;
                        }
                        if d_vm0 {
                            dma = false;
                            vm_s = false;
                        }
                    }
                }
            }
            for &succ in &block.succs {
                let prev = in_state[succ];
                let next = (prev.0 || ds_w, prev.1 || dma, prev.2 || vm_s);
                if next != prev {
                    in_state[succ] = next;
                    changed = true;
                }
            }
        }
    }

    // Filter out any unexpected sync remnants.
    for b in &blocks {
        if b.ops.iter().any(is_sync) {
            return Err("unexpected sync instruction in normalized block".into());
        }
    }

    Ok((blocks, instrs, waits, nops))
}

/// Independently verifies that `candidate_asm` preserves the CFG, non-sync instruction
/// multiset, and sound register/memory dependency order of `original_asm`, and passes both
/// wait-count and pipeline hazard audits.
pub fn verify_asm_equivalence(
    original_asm: &str,
    candidate_asm: &str,
    target: Target,
) -> Result<EquivalenceReport, String> {
    let orig_waits = verify_asm_waits(original_asm, target);
    if !orig_waits.is_empty() {
        return Err(format!(
            "original wait diagnostic: {}",
            orig_waits[0].message
        ));
    }
    let cand_waits = verify_asm_waits(candidate_asm, target);
    if !cand_waits.is_empty() {
        return Err(format!(
            "candidate wait diagnostic: {}",
            cand_waits[0].message
        ));
    }
    let orig_haz = audit_asm_hazards_for_target(original_asm, target);
    if !orig_haz.is_empty() {
        return Err(format!(
            "original hazard diagnostic: {}",
            orig_haz[0].message
        ));
    }
    let cand_haz = audit_asm_hazards_for_target(candidate_asm, target);
    if !cand_haz.is_empty() {
        return Err(format!(
            "candidate hazard diagnostic: {}",
            cand_haz[0].message
        ));
    }

    let orig_clauses = extract_clause_bundles(original_asm)?;
    let cand_clauses = extract_clause_bundles(candidate_asm)?;
    if orig_clauses != cand_clauses {
        return Err("s_clause bundle contiguity or contents changed".into());
    }
    let orig_special_waits = extract_special_waits(original_asm)?;
    let cand_special_waits = extract_special_waits(candidate_asm)?;
    if orig_special_waits != cand_special_waits {
        return Err("raw s_waitcnt immediate or expcnt wait sequence changed".into());
    }

    let (oblocks, oinstrs, waits_before, nops_before) = parse_normalized_cfg(original_asm)?;
    let (cblocks, cinstrs, waits_after, nops_after) = parse_normalized_cfg(candidate_asm)?;
    if oblocks.len() != cblocks.len() {
        return Err(format!(
            "basic block count mismatch: original {} vs candidate {}",
            oblocks.len(),
            cblocks.len()
        ));
    }
    let has_gpr_idx = oinstrs.iter().chain(&cinstrs).any(|ins| {
        matches!(
            ins.mnemonic.as_str(),
            "s_set_gpr_idx_on" | "s_set_gpr_idx_mode"
        )
    });

    let kernarg_ok =
        alias::kernarg_base_unmodified(&oinstrs) && alias::kernarg_base_unmodified(&cinstrs);

    let mut ops_checked = 0usize;
    let mut dep_edges_checked = 0usize;
    let mut reordered_ops = 0usize;

    for (bid, (ob, cb)) in oblocks.iter().zip(&cblocks).enumerate() {
        if ob.succs != cb.succs {
            return Err(format!(
                "block {bid} CFG successors mismatch: {:?} vs {:?}",
                ob.succs, cb.succs
            ));
        }
        if ob.ops.len() != cb.ops.len() {
            return Err(format!(
                "block {bid} op count mismatch: {} vs {}",
                ob.ops.len(),
                cb.ops.len()
            ));
        }
        if ob.ops.last().is_some_and(is_terminator) && ob.norm_text.last() != cb.norm_text.last() {
            return Err(format!(
                "block {bid} terminator mismatch: {:?} vs {:?}",
                ob.norm_text.last(),
                cb.norm_text.last()
            ));
        }

        // FIFO match of duplicate instruction texts maps each original occurrence to candidate position.
        let mut buckets: HashMap<&str, VecDeque<usize>> = HashMap::new();
        for (cpos, text) in cb.norm_text.iter().enumerate() {
            buckets.entry(text.as_str()).or_default().push_back(cpos);
        }
        let mut orig_to_cand = Vec::with_capacity(ob.ops.len());
        for (opos, text) in ob.norm_text.iter().enumerate() {
            let Some(cpos) = buckets.get_mut(text.as_str()).and_then(VecDeque::pop_front) else {
                return Err(format!(
                    "block {bid} instruction mismatch at op {opos}: `{text}`"
                ));
            };
            if cpos != opos {
                if has_gpr_idx {
                    return Err(format!(
                        "block {bid} reordered op `{text}` while s_set_gpr_idx is active"
                    ));
                }
                reordered_ops += 1;
            }
            orig_to_cand.push(cpos);
        }
        ops_checked += ob.ops.len();

        // Reject candidates that drop or sink a draining wait across a previously protected
        // ds_read, global/scratch load, or barrier.
        for (opos, ins) in ob.ops.iter().enumerate() {
            let cls = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class);
            let cpos = orig_to_cand[opos];
            if cls == Some(OpClass::DsRead) {
                if !ob.ds_write_pending[opos] && cb.ds_write_pending[cpos] {
                    return Err(
                        "candidate executes ds_read while prior ds_write is not drained by lgkmcnt(0)"
                            .into(),
                    );
                }
                if !ob.dma_pending[opos] && cb.dma_pending[cpos] {
                    return Err(
                        "candidate executes ds_read while prior VMEM-to-LDS DMA is not drained by vmcnt(0)"
                            .into(),
                    );
                }
            }
            if matches!(
                cls,
                Some(OpClass::Barrier | OpClass::VmemLoad | OpClass::ScratchLoad)
            ) && !ob.vmem_store_pending[opos]
                && cb.vmem_store_pending[cpos]
            {
                return Err(
                    "candidate executes memory load or barrier while prior global/scratch store is not drained by vmcnt(0)"
                        .into(),
                );
            }
        }

        // Check every sound register, special-reg, fence, and memory alias edge.
        let refs: Vec<_> = ob.ops.iter().collect();
        let rws: Vec<_> = ob.ops.iter().map(dep::full_rw).collect();
        let mems = alias::analyze_block_memory(&refs, kernarg_ok);
        for i in 0..ob.ops.len() {
            for j in (i + 1)..ob.ops.len() {
                let mut required =
                    rws[i].is_fence || rws[j].is_fence || dep::regs_conflict(&rws[i], &rws[j]);
                if !required {
                    if let (Some(ma), Some(mb)) = (&mems[i], &mems[j]) {
                        if alias::may_alias(ma, mb) == AliasResult::MayAlias {
                            required = true;
                        }
                    }
                }
                if required {
                    dep_edges_checked += 1;
                    if orig_to_cand[i] >= orig_to_cand[j] {
                        return Err(format!(
                            "block {bid} violates dependency edge `{}` -> `{}`",
                            ob.norm_text[i], ob.norm_text[j]
                        ));
                    }
                }
            }
        }
    }

    Ok(EquivalenceReport {
        verified: true,
        scope: "cfg+dependency-dag+audit".to_owned(),
        blocks_checked: oblocks.len(),
        ops_checked,
        dep_edges_checked,
        reordered_ops,
        waits_before,
        waits_after,
        nops_before,
        nops_after,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_original_double_buffer_overlap_but_rejects_dropped_drain() {
        let double_buf = r#"
            buffer_load_dwordx4 v4, s[8:11], 0 offen lds
            s_waitcnt vmcnt(0)
            s_barrier
            .Lloop:
            buffer_load_dwordx4 v5, s[8:11], 0 offen lds
            ds_read_b32 v2, v0
            s_waitcnt vmcnt(0) lgkmcnt(0)
            s_barrier
            s_sub_u32 s12, s12, 1
            s_cmp_lg_u32 s12, 0
            s_cbranch_scc1 .Lloop
            s_endpgm
        "#;
        let rep = verify_asm_equivalence(double_buf, double_buf, Target::Gfx942)
            .expect("double-buffered overlap already in original should be accepted");
        assert!(rep.verified);

        let drained_dma = r#"
            buffer_load_dwordx4 v4, s[8:11], 0 offen lds
            s_waitcnt vmcnt(0)
            ds_read_b32 v2, v0
            s_waitcnt lgkmcnt(0)
            s_endpgm
        "#;
        let dropped_dma = r#"
            buffer_load_dwordx4 v4, s[8:11], 0 offen lds
            ds_read_b32 v2, v0
            s_waitcnt vmcnt(0) lgkmcnt(0)
            s_endpgm
        "#;
        let err = verify_asm_equivalence(drained_dma, dropped_dma, Target::Gfx942)
            .expect_err("dropping vmcnt(0) before ds_read must fail");
        assert!(err.contains("VMEM-to-LDS DMA"), "unexpected error: {err}");

        let drained_ds = r#"
            ds_write_b32 v0, v1
            s_waitcnt lgkmcnt(0)
            ds_read_b32 v2, v0
            s_waitcnt lgkmcnt(0)
            s_endpgm
        "#;
        let dropped_ds = r#"
            ds_write_b32 v0, v1
            ds_read_b32 v2, v0
            s_waitcnt lgkmcnt(0)
            s_endpgm
        "#;
        let err2 = verify_asm_equivalence(drained_ds, dropped_ds, Target::Gfx942)
            .expect_err("dropping lgkmcnt(0) before ds_read must fail");
        assert!(err2.contains("prior ds_write"), "unexpected error: {err2}");
    }

    #[test]
    fn rejects_dropped_store_drain_and_validates_cross_block_wait_sinking() {
        let drained_store = r#"
            buffer_store_dword v1, v0, s[4:7], 0 offen
            s_waitcnt vmcnt(0)
            buffer_load_dword v2, v0, s[4:7], 0 offen
            s_waitcnt vmcnt(0)
            s_endpgm
        "#;
        let dropped_store = r#"
            buffer_store_dword v1, v0, s[4:7], 0 offen
            buffer_load_dword v2, v0, s[4:7], 0 offen
            s_waitcnt vmcnt(0)
            s_endpgm
        "#;
        let err = verify_asm_equivalence(drained_store, dropped_store, Target::Gfx942)
            .expect_err("dropping vmcnt(0) between store and load must fail");
        assert!(
            err.contains("global/scratch store"),
            "unexpected error: {err}"
        );

        let before_branch = r#"
            buffer_load_dword v1, v0, s[4:7], 0 offen
            s_cmp_eq_u32 s8, 0
            s_waitcnt vmcnt(0)
            s_cbranch_scc1 .Lalt
            v_add_f32 v2, v1, v1
            s_endpgm
            .Lalt:
            v_add_f32 v2, v3, v3
            s_endpgm
        "#;
        let sunk_valid = r#"
            buffer_load_dword v1, v0, s[4:7], 0 offen
            s_cmp_eq_u32 s8, 0
            s_cbranch_scc1 .Lalt
            s_waitcnt vmcnt(0)
            v_add_f32 v2, v1, v1
            s_endpgm
            .Lalt:
            v_add_f32 v2, v3, v3
            s_endpgm
        "#;
        let sunk_invalid = r#"
            buffer_load_dword v1, v0, s[4:7], 0 offen
            s_cmp_eq_u32 s8, 0
            s_cbranch_scc1 .Lalt
            v_add_f32 v2, v1, v1
            s_endpgm
            .Lalt:
            s_waitcnt vmcnt(0)
            v_add_f32 v2, v3, v3
            s_endpgm
        "#;
        let rep = verify_asm_equivalence(before_branch, sunk_valid, Target::Gfx942)
            .expect("sinking wait into consuming arm should verify");
        assert!(rep.verified);
        assert!(
            verify_asm_equivalence(before_branch, sunk_invalid, Target::Gfx942).is_err(),
            "sinking wait only into non-consuming arm must fail"
        );
    }
}
