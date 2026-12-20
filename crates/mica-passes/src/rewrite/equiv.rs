//! Independent rewrite equivalence verifier over CFG, dependency DAG, and hazards.

use std::collections::{HashMap, VecDeque};

use mica_isa::{
    asm::{ParsedInstruction, ParsedOperand},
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

fn parse_normalized_cfg(
    asm_text: &str,
) -> Result<(Vec<NormBlock>, Vec<ParsedInstruction>, usize, usize), String> {
    let mut instrs: Vec<ParsedInstruction> = Vec::new();
    let mut labels: HashMap<String, usize> = HashMap::new();
    let mut waits = 0usize;
    let mut nops = 0usize;
    let mut ended = false;

    for item in parse_asm(asm_text).map_err(|e| e.to_string())? {
        match item {
            AsmItem::Directive { .. } => continue,
            AsmItem::Label { name, .. } => {
                labels.insert(name, instrs.len());
            }
            AsmItem::Instruction(ins) => {
                if ins.mnemonic == "s_code_end" && ended {
                    continue;
                }
                if ins.mnemonic == "s_waitcnt" {
                    waits += 1;
                    continue;
                }
                if ins.mnemonic == "s_nop" {
                    nops += 1;
                    continue;
                }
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
            let text = if let Some(ParsedOperand::Symbol(sym)) = ins.operands.first() {
                if lookup_op(&ins.mnemonic, ins.has_lds_mod())
                    .is_some_and(|op| op.class == OpClass::Branch)
                {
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
                    ins.text
                        .split("//")
                        .next()
                        .unwrap_or(&ins.text)
                        .trim()
                        .to_owned()
                }
            } else {
                ins.text
                    .split("//")
                    .next()
                    .unwrap_or(&ins.text)
                    .trim()
                    .to_owned()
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
        blocks.push(NormBlock {
            ops,
            norm_text,
            succs,
        });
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

    let (oblocks, oinstrs, waits_before, nops_before) = parse_normalized_cfg(original_asm)?;
    let (cblocks, cinstrs, waits_after, nops_after) = parse_normalized_cfg(candidate_asm)?;
    if oblocks.len() != cblocks.len() {
        return Err(format!(
            "basic block count mismatch: original {} vs candidate {}",
            oblocks.len(),
            cblocks.len()
        ));
    }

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
                reordered_ops += 1;
            }
            orig_to_cand.push(cpos);
        }
        ops_checked += ob.ops.len();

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
