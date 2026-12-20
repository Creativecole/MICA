//! CFG-aware, hazard-verified `s_waitcnt` binary rewrite pass.
//!
//! Performs fixed-point optimization over explicit `vmcnt`/`lgkmcnt` waits:
//! 1. Eliminates clauses whose target queue is provably within the threshold.
//! 2. Sinks waits within basic blocks past independent ALU/MFMA and cross-queue ops.
//! 3. Merges adjacent explicit wait instructions.
//!
//! Every deletion, sink, and merge is gated by independent `verify_asm_waits`
//! and `audit_asm_hazards_for_target` checks. Raw wait immediates and `expcnt`
//! remain strict fences.

use std::collections::HashSet;
use std::fmt::Write as _;

use mica_ir::{Instr, InstrMod};
use mica_isa::{
    asm::{ParsedInstruction, ParsedMod},
    lookup_op, parse_asm, AsmItem, OpClass, Target, WaitQueue,
};
use serde::{Deserialize, Serialize};

use crate::{
    flow,
    hazards::audit_asm_hazards_for_target,
    waitcnt::{analyze_asm_queues, fold_waits, physical_rw_sets, verify_asm_waits, PhysReg},
};

/// Summary metrics for an `optimize_asm_waits` rewrite.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaitOptStats {
    /// Instruction count before optimization (excluding trailing `s_code_end`).
    pub before_instrs: usize,
    /// Instruction count after optimization (excluding trailing `s_code_end`).
    pub after_instrs: usize,
    /// Number of `s_waitcnt` instructions before optimization.
    pub before_waits: usize,
    /// Number of `s_waitcnt` instructions after optimization.
    pub after_waits: usize,
    /// Whole `s_waitcnt` instructions eliminated by empty-queue analysis.
    pub waits_eliminated: usize,
    /// Redundant `s_waitcnt` instructions eliminated by adjacent merging.
    pub waits_merged: usize,
    /// Total instruction slots that waits were sunk past.
    pub instructions_sunk: usize,
}

/// Result of optimizing explicit waits in canonical AMDGCN assembly.
#[derive(Clone, Debug)]
pub struct WaitRewrite {
    /// Rewritten assembly body (labels and instructions through `s_endpgm`).
    pub assembly: String,
    /// Measured static rewrite statistics.
    pub stats: WaitOptStats,
}

#[derive(Clone, Debug)]
enum Item {
    Label(String),
    Instr(ParsedInstruction),
}

fn render_items(items: &[Item]) -> String {
    let mut out = String::new();
    for item in items {
        match item {
            Item::Label(name) => writeln!(out, "{name}:").unwrap(),
            Item::Instr(ins) => writeln!(out, "{}", ins.text).unwrap(),
        }
    }
    out
}

fn format_wait(vm: Option<u8>, lgkm: Option<u8>) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(v) = vm {
        parts.push(format!("vmcnt({v})"));
    }
    if let Some(l) = lgkm {
        parts.push(format!("lgkmcnt({l})"));
    }
    (!parts.is_empty()).then(|| format!("s_waitcnt {}", parts.join(" ")))
}

/// Returns `Some((vm, lgkm))` only for explicit `vmcnt`/`lgkmcnt` waits.
/// Raw immediates and `expcnt` return `None` so callers treat them as fences.
fn explicit_vm_lgkm_wait(ins: &ParsedInstruction) -> Option<(Option<u8>, Option<u8>)> {
    if ins.mnemonic != "s_waitcnt" || !ins.operands.is_empty() || ins.mods.is_empty() {
        return None;
    }
    let mut vm = None;
    let mut lgkm = None;
    for m in &ins.mods {
        let ParsedMod::WaitCount { counter, value } = m else {
            return None;
        };
        match counter.as_str() {
            "vmcnt" => vm = Some(vm.map_or(*value, |old: u8| old.min(*value))),
            "lgkmcnt" => lgkm = Some(lgkm.map_or(*value, |old: u8| old.min(*value))),
            _ => return None,
        }
    }
    Some((vm, lgkm))
}

fn parse_wait_instr(text: &str) -> Result<ParsedInstruction, String> {
    let parsed = parse_asm(text).map_err(|e| e.to_string())?;
    for item in parsed {
        if let AsmItem::Instruction(ins) = item {
            return Ok(ins);
        }
    }
    Err(format!("failed to parse rewritten wait `{text}`"))
}

fn instr_count(items: &[Item]) -> (usize, usize) {
    let mut instrs = 0;
    let mut waits = 0;
    for item in items {
        if let Item::Instr(ins) = item {
            instrs += 1;
            if ins.mnemonic == "s_waitcnt" {
                waits += 1;
            }
        }
    }
    (instrs, waits)
}

fn is_block_boundary(item: &Item) -> bool {
    match item {
        Item::Label(_) => true,
        Item::Instr(ins) => {
            if matches!(ins.mnemonic.as_str(), "s_code_end" | "s_endpgm") {
                return true;
            }
            lookup_op(&ins.mnemonic, ins.has_lds_mod()).is_some_and(|s| {
                matches!(
                    s.class,
                    OpClass::Branch | OpClass::Barrier | OpClass::Endpgm
                )
            })
        }
    }
}

fn is_verified_clean(items: &[Item], target: Target) -> bool {
    let asm = render_items(items);
    verify_asm_waits(&asm, target).is_empty()
        && audit_asm_hazards_for_target(&asm, target).is_empty()
}

fn is_hazards_clean(items: &[Item], target: Target) -> bool {
    let asm = render_items(items);
    audit_asm_hazards_for_target(&asm, target).is_empty()
}

/// Optimize explicit `vmcnt`/`lgkmcnt` waits in a single-entry AMDGCN assembly body.
///
/// Refuses unsupported control flow (`*pc_*`, `s_call*`, `s_rfe*`, missing
/// terminal `s_endpgm`) or inputs that already contain wait/hazard diagnostics.
pub fn optimize_asm_waits(asm_text: &str, target: Target) -> Result<WaitRewrite, String> {
    let mut items = Vec::new();
    let mut ended = false;
    for item in parse_asm(asm_text).map_err(|e| e.to_string())? {
        match item {
            AsmItem::Directive { .. } => continue,
            AsmItem::Label { name, .. } => items.push(Item::Label(name)),
            AsmItem::Instruction(ins) => {
                if ins.mnemonic == "s_code_end" && ended {
                    continue;
                }
                if ended
                    || ins.mnemonic.contains("pc_")
                    || ins.mnemonic.starts_with("s_call")
                    || ins.mnemonic.starts_with("s_rfe")
                {
                    return Err(format!("unsupported control flow at {}", ins.text));
                }
                ended = ins.mnemonic == "s_endpgm";
                items.push(Item::Instr(ins));
            }
        }
    }
    if !ended {
        return Err("expected terminal s_endpgm".into());
    }

    let baseline_asm = render_items(&items);
    let wait_diags = verify_asm_waits(&baseline_asm, target);
    if !wait_diags.is_empty() {
        return Err(format!(
            "baseline wait diagnostic: {}",
            wait_diags[0].message
        ));
    }
    let hazard_diags = audit_asm_hazards_for_target(&baseline_asm, target);
    if !hazard_diags.is_empty() {
        return Err(format!(
            "baseline hazard diagnostic: {}",
            hazard_diags[0].message
        ));
    }

    let (before_instrs, before_waits) = instr_count(&items);
    let mut stats = WaitOptStats {
        before_instrs,
        before_waits,
        ..WaitOptStats::default()
    };

    for _round in 0..4 {
        let mut changed = false;
        changed |= eliminate_redundant_waits(&mut items, target, &mut stats)?;
        changed |= sink_waits_in_blocks(&mut items, target, &mut stats)?;
        changed |= merge_adjacent_waits(&mut items, target, &mut stats)?;
        if !changed {
            break;
        }
    }

    let (after_instrs, after_waits) = instr_count(&items);
    stats.after_instrs = after_instrs;
    stats.after_waits = after_waits;
    let assembly = render_items(&items);
    if !verify_asm_waits(&assembly, target).is_empty()
        || !audit_asm_hazards_for_target(&assembly, target).is_empty()
    {
        return Err("post-pass wait or hazard diagnostics".into());
    }

    Ok(WaitRewrite { assembly, stats })
}

fn eliminate_redundant_waits(
    items: &mut Vec<Item>,
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let asm = render_items(items);
    let f = flow::flow(&asm)?;
    let in_q = analyze_asm_queues(&f, target)?;

    let mut updates = Vec::new();
    let mut instr_idx = 0usize;
    for (pos, item) in items.iter().enumerate() {
        let Item::Instr(ins) = item else { continue };
        let cur = instr_idx;
        instr_idx += 1;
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
            if is_hazards_clean(items, target)
                && verify_asm_waits(&render_items(items), target).is_empty()
            {
                stats.waits_eliminated += 1;
                changed = true;
            } else {
                items.insert(pos, removed);
            }
        }
    }
    Ok(changed)
}

fn sink_waits_in_blocks(
    items: &mut [Item],
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let asm = render_items(items);
    let f = flow::flow(&asm)?;
    let in_q = analyze_asm_queues(&f, target)?;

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

    let mut changed = false;
    for block in blocks {
        // Dynamic GPR indexing changes physical register identity at runtime.
        let has_gpr_idx = items[block.clone()].iter().any(|it| {
            matches!(
                it,
                Item::Instr(ins)
                    if matches!(ins.mnemonic.as_str(), "s_set_gpr_idx_on" | "s_set_gpr_idx_mode")
            )
        });
        if has_gpr_idx {
            continue;
        }

        // Iterate backwards so sinking an earlier wait respects the final position of later waits.
        for pos in block.clone().rev() {
            let Item::Instr(wait_ins) = &items[pos] else {
                continue;
            };
            let Some((vm, lgkm)) = explicit_vm_lgkm_wait(wait_ins) else {
                continue;
            };
            let Some(instr_idx) = item_to_instr[pos] else {
                continue;
            };
            let st = &in_q[instr_idx];

            let mut awaited_regs = HashSet::<PhysReg>::new();
            let mut waits_lds_dma = false;
            let mut waits_ds = false;
            let mut waits_smem = false;
            let mut waits_vm_store = false;
            let mut awaited_special = false;

            // At a CFG join, younger is the minimum over paths. A partial wait
            // may order a memory access on just one path, so check all aliases.
            if let Some(v) = vm {
                if st.vm_saturated {
                    awaited_special = true;
                }
                for op in &st.vm {
                    waits_lds_dma |= op.class == OpClass::VmemLdsDma;
                    waits_vm_store |=
                        matches!(op.class, OpClass::VmemStore | OpClass::ScratchStore);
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
                    waits_smem |= op.class == OpClass::Smem;
                    waits_ds |= matches!(op.class, OpClass::DsRead | OpClass::DsWrite);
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
                if next.mnemonic == "s_waitcnt" {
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
                // Register independence does not exclude an aliasing memory write.
                if waits_smem
                    && matches!(next_spec.class, OpClass::VmemStore | OpClass::ScratchStore)
                {
                    break;
                }
                if (waits_lds_dma || waits_ds)
                    && matches!(
                        next_spec.class,
                        OpClass::DsRead | OpClass::DsWrite | OpClass::VmemLdsDma | OpClass::Barrier
                    )
                {
                    break;
                }
                if waits_vm_store
                    && matches!(
                        next_spec.class,
                        OpClass::VmemLoad
                            | OpClass::VmemStore
                            | OpClass::VmemLdsDma
                            | OpClass::ScratchLoad
                            | OpClass::ScratchStore
                            | OpClass::Smem
                    )
                {
                    break;
                }
                let (next_w, next_r) = physical_rw_sets(next, Some(next_spec.class));
                if next_w
                    .iter()
                    .chain(&next_r)
                    .any(|r| awaited_regs.contains(r))
                {
                    break;
                }
                target_pos = scan;
            }

            if target_pos <= pos {
                continue;
            }
            // Backtrack from the farthest legal slot until wait & hazard checks both pass.
            let mut cand = target_pos;
            while cand > pos {
                items[pos..=cand].rotate_left(1);
                if is_verified_clean(items, target) {
                    stats.instructions_sunk += cand - pos;
                    changed = true;
                    break;
                }
                items[pos..=cand].rotate_right(1);
                cand -= 1;
            }
        }
    }
    Ok(changed)
}

fn merge_adjacent_waits(
    items: &mut Vec<Item>,
    target: Target,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let mut changed = false;
    let mut pos = 0usize;
    while pos + 1 < items.len() {
        let Item::Instr(first) = &items[pos] else {
            pos += 1;
            continue;
        };
        if explicit_vm_lgkm_wait(first).is_none() {
            pos += 1;
            continue;
        }
        let mut end = pos + 1;
        while end < items.len() {
            match &items[end] {
                Item::Instr(ins) if explicit_vm_lgkm_wait(ins).is_some() => end += 1,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinks_waitcnt_past_independent_alu_and_cross_queue_ops() {
        let asm = "\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v3, v2, v2\n\
            ds_read_b32 v4, v0\n\
            v_add_f32 v5, v1, v3\n\
            s_waitcnt lgkmcnt(0)\n\
            v_add_f32 v6, v4, v5\n\
            s_endpgm\n";
        let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
        assert!(res.stats.instructions_sunk >= 2, "{:?}", res.stats);
        let lines: Vec<_> = res.assembly.lines().collect();
        let vm_pos = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
        let use_pos = lines
            .iter()
            .position(|l| l.contains("v_add_f32 v5, v1, v3"))
            .unwrap();
        let ds_pos = lines
            .iter()
            .position(|l| l.contains("ds_read_b32 v4, v0"))
            .unwrap();
        assert!(ds_pos < vm_pos && vm_pos < use_pos, "{}", res.assembly);
        assert!(verify_asm_waits(&res.assembly, Target::Gfx942).is_empty());
        assert!(audit_asm_hazards_for_target(&res.assembly, Target::Gfx942).is_empty());
    }

    #[test]
    fn stops_sinking_at_raw_waw_lds_dma_and_store_fences() {
        let asm = "\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            v_mov_b32 v1, v2\n\
            s_endpgm\n";
        let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
        assert_eq!(res.stats.instructions_sunk, 0, "{}", res.assembly);

        let dma_asm = "\
            buffer_load_dword v0, s[4:7], 0 offen lds\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v2, v2, v2\n\
            ds_read_b32 v3, v1\n\
            s_waitcnt lgkmcnt(0)\n\
            v_add_f32 v4, v3, v2\n\
            s_endpgm\n";
        let res_dma = optimize_asm_waits(dma_asm, Target::Gfx942).unwrap();
        let lines: Vec<_> = res_dma.assembly.lines().collect();
        let vm_pos = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
        let alu_pos = lines
            .iter()
            .position(|l| l.contains("v_add_f32 v2, v2, v2"))
            .unwrap();
        let ds_pos = lines
            .iter()
            .position(|l| l.contains("ds_read_b32 v3, v1"))
            .unwrap();
        assert!(alu_pos < vm_pos && vm_pos < ds_pos, "{}", res_dma.assembly);

        let store_asm = "\
            buffer_store_dword v1, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v3, v2, v2\n\
            buffer_load_dword v4, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v5, v4, v3\n\
            s_endpgm\n";
        let res_store = optimize_asm_waits(store_asm, Target::Gfx942).unwrap();
        let lines: Vec<_> = res_store.assembly.lines().collect();
        let first_vm = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
        let load_pos = lines
            .iter()
            .position(|l| l.contains("buffer_load_dword v4"))
            .unwrap();
        assert!(first_vm < load_pos, "{}", res_store.assembly);
    }

    #[test]
    fn backtracks_sinking_to_preserve_pipeline_hazards() {
        let asm = "\
            s_load_dword s1, s[0:1], 0x0\n\
            s_mov_b32 m0, s4\n\
            s_waitcnt lgkmcnt(0)\n\
            buffer_load_dword v0, s[8:11], 0 offen lds\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v2, v1, v1\n\
            s_endpgm\n";
        let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
        assert!(
            audit_asm_hazards_for_target(&res.assembly, Target::Gfx942).is_empty(),
            "{}",
            res.assembly
        );
        let lines: Vec<_> = res.assembly.lines().collect();
        let m0_pos = lines
            .iter()
            .position(|l| l.contains("s_mov_b32 m0"))
            .unwrap();
        let dma_pos = lines
            .iter()
            .position(|l| l.contains("buffer_load_dword"))
            .unwrap();
        assert!(
            dma_pos > m0_pos + 1,
            "must keep spacer between m0 write and DMA:\n{}",
            res.assembly
        );
    }

    #[test]
    fn eliminates_redundant_wait_when_queue_empty_and_merges_adjacent() {
        let asm = "\
            s_waitcnt vmcnt(0)\n\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            buffer_load_dword v2, v0, s[8:11], 0 offen\n\
            s_waitcnt vmcnt(1)\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v3, v1, v2\n\
            s_endpgm\n";
        let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
        assert_eq!(res.stats.waits_eliminated, 1, "{:?}", res.stats);
        assert_eq!(res.stats.waits_merged, 1, "{:?}", res.stats);
        assert_eq!(res.stats.after_waits, 1, "{}", res.assembly);
    }

    #[test]
    fn preserves_raw_immediate_and_expcnt_fences() {
        let asm = "\
            s_waitcnt 0xcf7f\n\
            s_waitcnt expcnt(0)\n\
            s_waitcnt vmcnt(0)\n\
            s_endpgm\n";
        let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
        assert!(
            res.assembly.contains("s_waitcnt 0xcf7f"),
            "{}",
            res.assembly
        );
        assert!(
            res.assembly.contains("s_waitcnt expcnt(0)"),
            "{}",
            res.assembly
        );
        assert!(!res.assembly.contains("vmcnt(0)"), "{}", res.assembly);
        assert_eq!(res.stats.waits_eliminated, 1);
    }
}
