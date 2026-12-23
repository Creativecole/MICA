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

pub mod alias;
mod binary;
mod dep;
pub mod equiv;
pub mod latency;
pub mod lds;
pub mod metrics;
pub mod pressure;
mod schedule;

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
    hazards::{audit_asm_hazards_for_target, audit_flow_hazards_clean, HazardModel},
    waitcnt::{analyze_asm_queues, fold_waits, verify_asm_waits, verify_flow_waits_clean, PhysReg},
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
    /// Waits moved along single-predecessor branch edges.
    pub branch_waits_moved: usize,
    /// Independent ALU slots crossed by loads.
    pub load_slots_hoisted: usize,
    /// Total instructions whose relative slot changed during DAG scheduling.
    pub scheduled_ops_moved: usize,
    /// Independent instructions moved into `s_nop` hazard windows to remove or shrink them.
    pub hazard_slots_filled: usize,
    /// Explicit `vmcnt`/`lgkmcnt` waits relaxed to a larger safe threshold.
    pub waits_relaxed: usize,
    /// Cross-queue or scheduling memory-alias queries performed.
    pub alias_queries: usize,
    /// Alias queries proven disjoint (`NoAlias`).
    pub no_alias_proven: usize,
    /// NOPs removed after checking hazards.
    pub nops_removed: usize,
    /// Oversized `s_nop k` instructions shrunk to a smaller wait-state count.
    pub nops_shrunk: usize,
    /// Total NOP wait states eliminated (removals + shrinks).
    pub nop_wait_states_saved: usize,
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

fn make_wait_instr(vm: Option<u8>, lgkm: Option<u8>) -> Option<ParsedInstruction> {
    let mut mods = Vec::with_capacity(2);
    let mut parts = Vec::with_capacity(2);
    if let Some(v) = vm {
        mods.push(ParsedMod::WaitCount {
            counter: "vmcnt".to_owned(),
            value: v,
        });
        parts.push(format!("vmcnt({v})"));
    }
    if let Some(l) = lgkm {
        mods.push(ParsedMod::WaitCount {
            counter: "lgkmcnt".to_owned(),
            value: l,
        });
        parts.push(format!("lgkmcnt({l})"));
    }
    if mods.is_empty() {
        return None;
    }
    Some(ParsedInstruction {
        line: 0,
        byte_offset: None,
        mnemonic: "s_waitcnt".to_owned(),
        operands: Vec::new(),
        mods,
        op_abs: 0,
        op_neg: 0,
        op_sext: 0,
        text: format!("s_waitcnt {}", parts.join(" ")),
    })
}

fn make_nop_instr(imm: u8) -> ParsedInstruction {
    ParsedInstruction {
        line: 0,
        byte_offset: None,
        mnemonic: "s_nop".to_owned(),
        operands: vec![mica_isa::ParsedOperand::Int(i64::from(imm))],
        mods: Vec::new(),
        op_abs: 0,
        op_neg: 0,
        op_sext: 0,
        text: format!("s_nop {imm}"),
    }
}

fn parse_wait_instr(text: &str) -> Result<ParsedInstruction, String> {
    if let Some(rest) = text.trim().strip_prefix("s_nop ") {
        if let Ok(imm) = rest.trim().parse::<u8>() {
            return Ok(make_nop_instr(imm));
        }
    }
    if let Some(rest) = text.trim().strip_prefix("s_waitcnt ") {
        let mut vm = None;
        let mut lgkm = None;
        let mut ok = true;
        for tok in rest.split_whitespace() {
            if let Some(v) = tok
                .strip_prefix("vmcnt(")
                .and_then(|s| s.strip_suffix(')'))
                .and_then(|s| s.parse::<u8>().ok())
            {
                vm = Some(v);
            } else if let Some(l) = tok
                .strip_prefix("lgkmcnt(")
                .and_then(|s| s.strip_suffix(')'))
                .and_then(|s| s.parse::<u8>().ok())
            {
                lgkm = Some(l);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            if let Some(ins) = make_wait_instr(vm, lgkm) {
                return Ok(ins);
            }
        }
    }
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

fn items_to_flow(items: &[Item]) -> Result<flow::Flow, String> {
    let asm_items: Vec<AsmItem> = items
        .iter()
        .map(|it| match it {
            Item::Label(name) => AsmItem::Label {
                name: name.clone(),
                line: 0,
            },
            Item::Instr(ins) => AsmItem::Instruction(ins.clone()),
        })
        .collect();
    flow::flow_from_items(&asm_items)
}

/// Returns item indices covered by `s_clause N` atomic bundles (`s_clause` + next `N + 1` ops).
fn clause_protected(items: &[Item]) -> HashSet<usize> {
    let mut protected = HashSet::new();
    let mut pos = 0usize;
    while pos < items.len() {
        if let Item::Instr(ins) = &items[pos] {
            if ins.mnemonic == "s_clause" {
                let count = match ins.operands.first() {
                    Some(mica_isa::ParsedOperand::Int(n)) if *n >= 0 => (*n as usize) + 1,
                    _ => 0,
                };
                protected.insert(pos);
                let mut left = count;
                let mut scan = pos + 1;
                while scan < items.len() && left > 0 {
                    if matches!(items[scan], Item::Instr(_)) {
                        protected.insert(scan);
                        left -= 1;
                    }
                    scan += 1;
                }
            }
        }
        pos += 1;
    }
    protected
}

fn is_flow_verified_clean(f: &flow::Flow, target: Target) -> bool {
    audit_flow_hazards_clean(f, target) && verify_flow_waits_clean(f, target)
}

fn is_verified_clean(items: &[Item], target: Target) -> bool {
    let Ok(f) = items_to_flow(items) else {
        return false;
    };
    is_flow_verified_clean(&f, target)
}

/// Optimize explicit `vmcnt`/`lgkmcnt` waits in a single-entry AMDGCN assembly body.
///
/// Refuses unsupported control flow (`*pc_*`, `s_call*`, `s_rfe*`, missing
/// terminal `s_endpgm`) or inputs that already contain wait/hazard diagnostics.
pub fn optimize_asm_waits(asm_text: &str, target: Target) -> Result<WaitRewrite, String> {
    rewrite(asm_text, target, false)
}

/// Schedule and optimize a decoded listing with symbolic branch targets.
pub fn optimize_binary_asm(asm_text: &str, target: Target) -> Result<WaitRewrite, String> {
    rewrite(asm_text, target, true)
}

fn rewrite(asm_text: &str, target: Target, schedule: bool) -> Result<WaitRewrite, String> {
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

    let all_instrs: Vec<ParsedInstruction> = items
        .iter()
        .filter_map(|it| match it {
            Item::Instr(ins) => Some(ins.clone()),
            Item::Label(_) => None,
        })
        .collect();
    let kernarg_ok = alias::kernarg_base_unmodified(&all_instrs);

    if schedule {
        schedule::schedule_blocks(&mut items, target, kernarg_ok, &mut stats)?;
    }

    for _round in 0..4 {
        let mut changed = false;
        if schedule {
            changed |= binary::relax_waits_in_blocks(&mut items, target, &mut stats)?;
        }
        changed |= eliminate_redundant_waits(&mut items, target, &mut stats)?;
        changed |= sink_waits_in_blocks(&mut items, target, kernarg_ok, &mut stats)?;
        changed |= merge_adjacent_waits(&mut items, target, &mut stats)?;
        if schedule {
            changed |= binary::move_across_branches(&mut items, target, &mut stats)?;
        }
        if !changed {
            break;
        }
    }

    if schedule {
        binary::eliminate_and_shrink_nops(&mut items, target, &mut stats)?;
        schedule::fill_nop_slots(&mut items, target, kernarg_ok, &mut stats)?;
        binary::eliminate_and_shrink_nops(&mut items, target, &mut stats)?;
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
    let f = items_to_flow(items)?;
    let in_q = analyze_asm_queues(&f, target)?;
    let protected = clause_protected(items);

    let mut updates = Vec::new();
    let mut instr_idx = 0usize;
    for (pos, item) in items.iter().enumerate() {
        let Item::Instr(ins) = item else { continue };
        let cur = instr_idx;
        instr_idx += 1;
        if protected.contains(&pos) {
            continue;
        }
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
            if is_verified_clean(items, target) {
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
    kernarg_ok: bool,
    stats: &mut WaitOptStats,
) -> Result<bool, String> {
    let f = items_to_flow(items)?;
    let in_q = analyze_asm_queues(&f, target)?;
    let protected = clause_protected(items);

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

    let whole_gpr_idx = items.iter().any(|it| {
        matches!(
            it,
            Item::Instr(ins)
                if matches!(ins.mnemonic.as_str(), "s_set_gpr_idx_on" | "s_set_gpr_idx_mode")
        )
    });
    if whole_gpr_idx {
        return Ok(false);
    }

    let mut changed = false;
    for block in blocks {
        // Precompute intra-block value-versioned memory accesses for alias queries.
        let block_refs: Vec<&ParsedInstruction> = items[block.clone()]
            .iter()
            .filter_map(|it| match it {
                Item::Instr(ins) => Some(ins),
                Item::Label(_) => None,
            })
            .collect();
        let mut block_mems = alias::analyze_block_memory(&block_refs, kernarg_ok);
        let mut prod_to_local = std::collections::HashMap::<usize, usize>::new();
        for (local_i, pos) in block.clone().enumerate() {
            if let Some(gi) = item_to_instr[pos] {
                prod_to_local.insert(gi, local_i);
            }
        }

        // Iterate backwards so sinking an earlier wait respects the final position of later waits.
        for pos in block.clone().rev() {
            let Item::Instr(wait_ins) = &items[pos] else {
                continue;
            };
            if protected.contains(&pos) {
                continue;
            }
            let Some((vm, lgkm)) = explicit_vm_lgkm_wait(wait_ins) else {
                continue;
            };
            let Some(instr_idx) = item_to_instr[pos] else {
                continue;
            };
            let st = &in_q[instr_idx];

            let mut awaited_regs = HashSet::<PhysReg>::new();
            let mut awaited_mem = Vec::<alias::MemoryAccess>::new();
            let mut awaited_special = false;

            let push_mem = |out: &mut Vec<alias::MemoryAccess>, op: &crate::waitcnt::InFlightOp| {
                if let Some(&li) = prod_to_local.get(&op.producer_idx) {
                    if let Some(m) = block_mems.get(li).and_then(|m| m.clone()) {
                        out.push(m);
                        return;
                    }
                }
                if let Some((space, kind)) =
                    alias::classify_space(&f.instrs[op.producer_idx], kernarg_ok)
                {
                    out.push(alias::MemoryAccess {
                        space,
                        kind,
                        base: None,
                        ranges: Vec::new(),
                        xor_mask: 0,
                    });
                } else if op.class != OpClass::VmemLoad && op.class != OpClass::ScratchLoad {
                    out.push(alias::MemoryAccess {
                        space: alias::AddressSpace::Unknown,
                        kind: alias::MemKind::Store,
                        base: None,
                        ranges: Vec::new(),
                        xor_mask: 0,
                    });
                }
            };

            // At a CFG join, younger is the minimum over paths. A partial wait
            // may order a memory access on just one path, so check all aliases.
            if let Some(v) = vm {
                if st.vm_saturated {
                    awaited_special = true;
                }
                for op in &st.vm {
                    if matches!(
                        op.class,
                        OpClass::VmemLdsDma | OpClass::VmemStore | OpClass::ScratchStore
                    ) {
                        push_mem(&mut awaited_mem, op);
                    }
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
                    if matches!(op.class, OpClass::Smem | OpClass::DsRead | OpClass::DsWrite) {
                        push_mem(&mut awaited_mem, op);
                    }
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
                if protected.contains(&scan) || next.mnemonic == "s_waitcnt" {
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
                if next_spec.class == OpClass::Barrier
                    && awaited_mem.iter().any(|m| {
                        m.kind == alias::MemKind::LdsDma || m.space == alias::AddressSpace::Lds
                    })
                {
                    break;
                }
                let next_local = scan - block.start;
                if let Some(next_mem) = block_mems.get(next_local).and_then(|m| m.as_ref()) {
                    let mut blocked = false;
                    for am in &awaited_mem {
                        stats.alias_queries += 1;
                        if alias::may_alias(am, next_mem) == alias::AliasResult::MayAlias {
                            blocked = true;
                            break;
                        }
                        stats.no_alias_proven += 1;
                    }
                    if blocked {
                        break;
                    }
                }
                let next_rw = dep::full_rw(next);
                if next_rw.is_fence
                    || next_rw
                        .writes
                        .iter()
                        .chain(&next_rw.reads)
                        .any(|r| awaited_regs.contains(r))
                {
                    break;
                }
                target_pos = scan;
            }

            if target_pos <= pos {
                continue;
            }
            // Binary-search the farthest legal slot passing both wait and hazard checks.
            let mut best = pos;
            let mut lo = pos + 1;
            let mut hi = target_pos;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                items[pos..=mid].rotate_left(1);
                let ok = is_verified_clean(items, target);
                items[pos..=mid].rotate_right(1);
                if ok {
                    best = mid;
                    lo = mid + 1;
                } else {
                    if mid == 0 {
                        break;
                    }
                    hi = mid - 1;
                }
            }
            if best > pos {
                items[pos..=best].rotate_left(1);
                let local_pos = pos - block.start;
                let local_best = best - block.start;
                if local_best < block_mems.len() {
                    block_mems[local_pos..=local_best].rotate_left(1);
                }
                for li in prod_to_local.values_mut() {
                    if *li == local_pos {
                        *li = local_best;
                    } else if *li > local_pos && *li <= local_best {
                        *li -= 1;
                    }
                }
                stats.instructions_sunk += best - pos;
                changed = true;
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
    let protected = clause_protected(items);
    let mut changed = false;
    let mut pos = 0usize;
    while pos + 1 < items.len() {
        let Item::Instr(first) = &items[pos] else {
            pos += 1;
            continue;
        };
        if protected.contains(&pos) {
            pos += 1;
            continue;
        }
        if explicit_vm_lgkm_wait(first).is_none() {
            pos += 1;
            continue;
        }
        let mut end = pos + 1;
        while end < items.len() {
            match &items[end] {
                Item::Instr(ins)
                    if !protected.contains(&end) && explicit_vm_lgkm_wait(ins).is_some() =>
                {
                    end += 1
                }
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

    #[test]
    fn alias_analysis_proves_kernarg_scratch_and_disjoint_offsets() {
        // Kernarg s_load is read-only and does not alias global buffer_store.
        let asm = "\
            s_load_dword s4, s[0:1], 0x0\n\
            s_waitcnt lgkmcnt(0)\n\
            buffer_store_dword v1, v0, s[8:11], 0 offen\n\
            v_add_u32 v2, s4, v0\n\
            s_endpgm\n";
        let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
        let lines: Vec<_> = res.assembly.lines().collect();
        let st_pos = lines
            .iter()
            .position(|l| l.contains("buffer_store_dword"))
            .unwrap();
        let wait_pos = lines.iter().position(|l| l.contains("lgkmcnt(0)")).unwrap();
        assert!(
            st_pos < wait_pos,
            "kernarg wait should sink past global store:\n{}",
            res.assembly
        );
        assert!(res.stats.no_alias_proven >= 1);

        // Disjoint LDS offsets on same base register prove NoAlias; overlapping offsets MayAlias.
        let parsed = parse_asm(
            "ds_read_b32 v1, v0 offset:0\n\
             ds_write_b32 v0, v2 offset:64\n\
             ds_read_b32 v3, v0 offset:64\n",
        )
        .unwrap();
        let instrs: Vec<_> = parsed
            .iter()
            .filter_map(|it| match it {
                AsmItem::Instruction(ins) => Some(ins),
                _ => None,
            })
            .collect();
        let mems = alias::analyze_block_memory(&instrs, true);
        assert_eq!(
            alias::may_alias(mems[0].as_ref().unwrap(), mems[1].as_ref().unwrap()),
            alias::AliasResult::NoAlias
        );
        assert_eq!(
            alias::may_alias(mems[1].as_ref().unwrap(), mems[2].as_ref().unwrap()),
            alias::AliasResult::MayAlias
        );
    }

    #[test]
    fn dag_scheduler_hoists_loads_shrinks_nops_and_preserves_scc() {
        let asm = "\
            v_add_f32 v3, v2, v2\n\
            v_mul_f32 v4, v2, v2\n\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            v_mov_b32 v5, v1\n\
            s_nop 5\n\
            v_mov_b32_dpp v6, v5 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf\n\
            s_endpgm\n";
        let res = optimize_binary_asm(asm, Target::Gfx942).unwrap();
        assert!(res.stats.load_slots_hoisted >= 2, "{:?}", res.stats);
        assert!(res.stats.nops_shrunk >= 1, "{:?}", res.stats);
        assert!(res.stats.nop_wait_states_saved >= 4, "{:?}", res.stats);
        let eq = equiv::verify_asm_equivalence(asm, &res.assembly, Target::Gfx942).unwrap();
        assert!(eq.verified && eq.reordered_ops >= 2, "{eq:?}");
        assert!(res.assembly.contains("s_nop 1"), "{}", res.assembly);

        // Implicit SCC hazard between s_add_u32 and s_addc_u32 must never be inverted.
        let scc_asm = "\
            s_add_u32 s8, s4, s5\n\
            s_addc_u32 s9, s6, 0\n\
            s_endpgm\n";
        let scc_swapped = "\
            s_addc_u32 s9, s6, 0\n\
            s_add_u32 s8, s4, s5\n\
            s_endpgm\n";
        assert!(equiv::verify_asm_equivalence(scc_asm, scc_swapped, Target::Gfx942).is_err());
    }

    #[test]
    fn conditional_branch_wait_moves_into_needed_arm() {
        let asm = "\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            s_cbranch_scc1 .Lwait\n\
            v_add_f32 v3, v2, v2\n\
            v_add_f32 v4, v1, v3\n\
            s_branch .Ldone\n\
.Lwait:\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v4, v1, v2\n\
.Ldone:\n\
            s_endpgm\n";
        let mut items = Vec::new();
        for item in parse_asm(asm).unwrap() {
            match item {
                AsmItem::Label { name, .. } => items.push(Item::Label(name)),
                AsmItem::Instruction(ins) => items.push(Item::Instr(ins)),
                AsmItem::Directive { .. } => {}
            }
        }
        let mut stats = WaitOptStats::default();
        assert!(binary::move_across_branches(&mut items, Target::Gfx942, &mut stats).unwrap());
        assert_eq!(stats.branch_waits_moved, 1, "{stats:?}");
        let out = render_items(&items);
        let lines: Vec<_> = out.lines().collect();
        let br = lines
            .iter()
            .position(|l| l.contains("s_cbranch_scc1"))
            .unwrap();
        let wait = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
        let use_pos = lines
            .iter()
            .position(|l| l.contains("v_add_f32 v4, v1, v3"))
            .unwrap();
        assert!(br < wait && wait < use_pos, "{out}");
        equiv::verify_asm_equivalence(asm, &out, Target::Gfx942).unwrap();
        // End-to-end optimizer also reduces waits cleanly and preserves equivalence.
        let res = optimize_binary_asm(asm, Target::Gfx942).unwrap();
        assert_eq!(res.stats.after_waits, 1);
        equiv::verify_asm_equivalence(asm, &res.assembly, Target::Gfx942).unwrap();
    }

    #[test]
    fn register_pressure_and_metrics_track_peak_and_occupancy() {
        let asm = "\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            v_add_f32 v2, v0, v0\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v3, v1, v2\n\
            s_endpgm\n";
        let m = metrics::analyze_asm_metrics(asm, Target::Gfx942).unwrap();
        assert_eq!(m.vmem_loads, 1);
        assert_eq!(m.waits, 1);
        assert_eq!(m.load_to_wait_alu_slots, 1);
        assert!(m.pressure.peak_live_vgprs >= 2, "{:?}", m.pressure);
        assert_eq!(m.pressure.estimated_waves_per_simd, 8);
    }

    #[test]
    fn equivalence_verifier_rejects_inverted_raw_and_alias_edges() {
        let orig = "\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v2, v1, v0\n\
            s_endpgm\n";
        let bad_raw = "\
            v_add_f32 v2, v1, v0\n\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            s_endpgm\n";
        assert!(equiv::verify_asm_equivalence(orig, bad_raw, Target::Gfx942).is_err());

        let alias_orig = "\
            ds_write_b32 v0, v1 offset:0\n\
            s_waitcnt lgkmcnt(0)\n\
            ds_read_b32 v2, v0 offset:0\n\
            s_waitcnt lgkmcnt(0)\n\
            s_endpgm\n";
        let alias_bad = "\
            ds_read_b32 v2, v0 offset:0\n\
            s_waitcnt lgkmcnt(0)\n\
            ds_write_b32 v0, v1 offset:0\n\
            s_waitcnt lgkmcnt(0)\n\
            s_endpgm\n";
        assert!(equiv::verify_asm_equivalence(alias_orig, alias_bad, Target::Gfx942).is_err());
    }

    #[test]
    fn s_clause_bundle_is_preserved_while_surrounding_code_optimizes() {
        let asm = "\
            s_nop 0\n\
            s_clause 1\n\
            buffer_load_dword v1, v0, s[4:7], 0 offen\n\
            buffer_load_dword v2, v0, s[8:11], 0 offen\n\
            v_add_f32 v3, v7, v7\n\
            v_mul_f32 v4, v8, v8\n\
            buffer_load_dword v5, v0, s[4:7], 0 offen\n\
            s_waitcnt vmcnt(0)\n\
            v_add_f32 v6, v1, v2\n\
            v_add_f32 v9, v6, v5\n\
            s_endpgm\n";
        let res = optimize_binary_asm(asm, Target::Gfx942).unwrap();
        let lines: Vec<_> = res.assembly.lines().collect();
        let idx = lines.iter().position(|l| *l == "s_clause 1").unwrap();
        assert_eq!(lines[idx + 1], "buffer_load_dword v1, v0, s[4:7], 0 offen");
        assert_eq!(lines[idx + 2], "buffer_load_dword v2, v0, s[8:11], 0 offen");
        assert!(res.stats.nops_removed >= 1, "{:?}", res.stats);
        equiv::verify_asm_equivalence(asm, &res.assembly, Target::Gfx942).unwrap();
    }
}
