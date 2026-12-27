//! Opt-in repair of wait diagnostics at existing instruction boundaries.
//! The input can already be racy, so this is separate from equivalence-preserving optimization.
use super::{explicit_vm_lgkm_wait, is_flow_verified_clean, make_wait_instr};
use crate::{
    flow::flow,
    hazards::audit_flow_hazards,
    waitcnt::{analyze_asm_queues, physical_rw_sets, verify_flow_waits},
};
use mica_isa::{lookup_op, OpClass, Target};
use std::collections::{BTreeMap, HashSet};

/// Map instruction indices to stronger waits. Never change control flow or move an operation.
pub fn plan(assembly: &str, target: Target) -> Result<BTreeMap<usize, String>, String> {
    let mut cfg = flow(assembly)?;
    if cfg.instrs.iter().any(|ins| {
        let m = &ins.mnemonic;
        m == "s_clause" || m.contains("pc_") || m.starts_with("s_call") || m.starts_with("s_rfe")
    }) {
        return Err("unsupported control flow or clause in wait repair".into());
    }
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
        let (_, reads) = physical_rw_sets(ins, class);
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
                        p.writes.iter().any(|r| reads.contains(r))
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
