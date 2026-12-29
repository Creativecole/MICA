//! Opt-in repair of wait and pipeline diagnostics.
//! The input can already be racy, so this is separate from equivalence-preserving optimization.
use super::{explicit_vm_lgkm_wait, is_flow_verified_clean, make_wait_instr};
use crate::{
    flow::flow,
    hazards::audit_flow_hazards,
    waitcnt::{analyze_asm_queues, physical_rw_sets, verify_flow_waits},
};
use mica_isa::{asm::RegFile, lookup_op, OpClass, ParsedInstruction, ParsedOperand, Target};
use std::collections::{BTreeMap, HashSet};

fn checked_flow(assembly: &str) -> Result<crate::flow::Flow, String> {
    let cfg = flow(assembly)?;
    if cfg.instrs.iter().any(|ins| {
        let m = &ins.mnemonic;
        m == "s_clause" || m.contains("pc_") || m.starts_with("s_call") || m.starts_with("s_rfe")
    }) {
        return Err("unsupported control flow or clause in wait repair".into());
    }
    Ok(cfg)
}

/// Map instruction indices to stronger waits. Never change control flow or move an operation.
pub fn plan(assembly: &str, target: Target) -> Result<BTreeMap<usize, String>, String> {
    let mut cfg = checked_flow(assembly)?;
    if let Some(d) = audit_flow_hazards(&cfg, target).first() {
        return Err(format!(
            "cannot repair pipeline hazard with counter changes: {}",
            d.message
        ));
    }
    let diagnostics = verify_flow_waits(&cfg, target);
    if diagnostics.is_empty() {
        return Ok(BTreeMap::new());
    }
    let states = analyze_asm_queues(&cfg, target)?;
    let mut originals = BTreeMap::new();
    for diag in diagnostics {
        let idx = diag.instr_index.ok_or("inconclusive wait analysis")?;
        let ins = &cfg.instrs[idx];
        let class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
        let (writes, reads) = physical_rw_sets(ins, class);
        let is_flat = ins.mnemonic.starts_with("flat_");
        for vm in [true, false] {
            let queue = |i: usize| if vm { &states[i].vm } else { &states[i].lgkm };
            let writers: HashSet<_> = queue(idx)
                .iter()
                .filter(|p| {
                    if class == Some(OpClass::Barrier) {
                        matches!(
                            (vm, p.class),
                            (true, OpClass::VmemLdsDma) | (false, OpClass::DsWrite)
                        ) || (!vm && p.is_flat && p.class == OpClass::VmemStore)
                    } else {
                        let ordered = crate::waitcnt::same_ordered_load_queue(
                            class, is_flat, p.class, p.is_flat, vm,
                        );
                        p.writes
                            .iter()
                            .any(|r| reads.contains(r) || (!ordered && writes.contains(r)))
                    }
                })
                .map(|p| p.producer_idx)
                .collect();
            if writers.is_empty() {
                continue;
            }
            // Follow each incoming path only while an offending producer is pending.
            // Never spend a slot before that producer or weaken a multi-state NOP.
            let mut work = cfg.preds[idx].clone();
            let mut seen = HashSet::new();
            while let Some(i) = work.pop() {
                if !seen.insert(i) || !queue(i).iter().any(|p| writers.contains(&p.producer_idx)) {
                    continue;
                }
                let slot = &cfg.instrs[i];
                let counts = explicit_vm_lgkm_wait(slot)
                    .or_else(|| (slot.text.trim() == "s_nop 0").then_some((None, None)));
                if let Some((mut v, mut l)) = counts {
                    if vm {
                        v = Some(0)
                    } else {
                        l = Some(0)
                    }
                    let new = make_wait_instr(v, l).ok_or("invalid repair wait")?;
                    originals.entry(i).or_insert_with(|| slot.clone());
                    cfg.instrs[i] = new;
                } else {
                    work.extend(&cfg.preds[i]);
                }
            }
        }
    }
    if !is_flow_verified_clean(&cfg, target) || !verify_flow_waits(&cfg, target).is_empty() {
        return Err("insufficient wait slots for an in-place repair".into());
    }
    // A single pending write can reach several barriers. Prefer the earliest
    // sufficient drain and discard later edits made redundant by that change.
    let mut patches = BTreeMap::new();
    for (i, old) in originals.into_iter().rev() {
        let new = std::mem::replace(&mut cfg.instrs[i], old);
        if !crate::waitcnt::verify_flow_waits_clean(&cfg, target) {
            patches.insert(i, new.text.clone());
            cfg.instrs[i] = new;
        }
    }
    Ok(patches)
}

/// One dword saved or spent at an original instruction index.
pub enum Repack {
    /// Replace an unmodified integer add with its compact encoding.
    Compact(String),
    /// Insert a single delay or drain before the original instruction.
    Before(&'static str),
}

// Both forms wrap modulo 2^32 without updating VCC. The scalar operand
// must occupy src0 in VOP2. Never commute indexed or modified operands.
fn compact_add(ins: &ParsedInstruction) -> Option<String> {
    use ParsedOperand::Reg;
    if ins.mnemonic != "v_add_u32_e64"
        || !ins.mods.is_empty()
        || ins.op_abs | ins.op_neg | ins.op_sext != 0
    {
        return None;
    }
    match ins.operands.as_slice() {
        [Reg {
            file: RegFile::V,
            start: dst,
            count: 1,
        }, Reg {
            file: RegFile::V,
            start: v,
            count: 1,
        }, Reg {
            file: RegFile::S,
            start: s,
            count: 1,
        }] if *s < 102 && *dst < 256 && *v < 256 => Some(format!("v_add_u32 v{dst}, s{s}, v{v}")),
        _ => None,
    }
}

/// Fund missing M0 issue delays or DS drains from shorter adds in the same
/// straight-line region. The caller must re-decode, run the counter plan and
/// audit the final image. No part of a failed plan is usable.
pub fn repack(assembly: &str, target: Target) -> Result<BTreeMap<usize, Repack>, String> {
    let cfg = checked_flow(assembly)?;
    if cfg
        .instrs
        .iter()
        .any(|i| i.mnemonic.contains("gpr_idx") || i.mnemonic.starts_with("s_setreg"))
    {
        return Err("cannot repack indexed registers".into());
    }
    let class = |i: &ParsedInstruction| lookup_op(&i.mnemonic, i.has_lds_mod()).map(|s| s.class);
    let mut inserts = BTreeMap::new();
    for d in audit_flow_hazards(&cfg, target) {
        let i = d.instr_index.ok_or("inconclusive hazard analysis")?;
        if i == 0
            || class(&cfg.instrs[i]) != Some(OpClass::VmemLdsDma)
            || !matches!(cfg.instrs[i-1].operands.first(), Some(ParsedOperand::Named(r)) if r == "m0")
            || !matches!(
                cfg.instrs[i - 1].mnemonic.as_str(),
                "s_mov_b32" | "s_add_u32"
            )
        {
            return Err(format!("unsupported pipeline repair: {}", d.message));
        }
        inserts.insert(i, "s_nop 0");
    }
    if inserts.is_empty() {
        // A DS read may first be diagnosed at a later use. Drain at the
        // barrier that immediately follows the DS burst, before LDS reuse.
        for (i, pair) in cfg.instrs.windows(2).enumerate() {
            if cfg.reachable[i]
                && pair[1].mnemonic == "s_barrier"
                && matches!(class(&pair[0]), Some(OpClass::DsWrite | OpClass::DsRead))
            {
                inserts.insert(i + 1, "s_waitcnt lgkmcnt(0)");
            }
        }
    }
    let mut edits = BTreeMap::new();
    let mut slots = Vec::new();
    for (i, ins) in cfg.instrs.iter().enumerate() {
        if i == 0
            || cfg.preds[i] != [i - 1]
            || cfg.succs[i - 1] != [i]
            || class(&cfg.instrs[i - 1]) == Some(OpClass::Branch)
        {
            slots.clear();
        }
        if let Some(&text) = inserts.get(&i) {
            let (j, add) = slots
                .pop()
                .ok_or("insufficient local space for pipeline repair")?;
            edits.insert(j, Repack::Compact(add));
            edits.insert(i, Repack::Before(text));
        } else if let Some(add) = compact_add(ins) {
            slots.push((i, add));
        }
    }
    if edits.is_empty() {
        return Err("no eligible local pipeline repair".into());
    }
    Ok(edits)
}
