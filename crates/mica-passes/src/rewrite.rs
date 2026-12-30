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
mod crossblock;
mod dep;
pub mod equiv;
mod equiv_alias;
mod equiv_cross;
mod equiv_indep;
mod equiv_leaf;
pub mod latency;
pub mod lds;
pub mod leaf;
pub mod metrics;
pub mod perf;
pub mod pressure;
pub mod repair;
mod schedule;

#[cfg(test)]
mod equiv_tests;
#[cfg(test)]
mod tests;
mod waits;

use std::collections::HashSet;
use std::fmt::Write as _;

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod},
    lookup_op, parse_asm, AsmItem, OpClass, Target,
};
use serde::{Deserialize, Serialize};

use crate::{
    flow,
    hazards::{audit_flow_hazards, audit_flow_hazards_clean},
    waitcnt::{verify_flow_waits, verify_flow_waits_clean},
};
use waits::{eliminate_redundant_waits, merge_adjacent_waits, sink_waits_in_blocks};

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
    /// Pure/linear instructions moved across basic-block boundaries.
    pub cross_block_ops_moved: usize,
    /// Pure loop-invariant instructions hoisted from loop headers into preheaders.
    pub licm_ops_hoisted: usize,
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

impl std::ops::AddAssign<&Self> for WaitOptStats {
    fn add_assign(&mut self, rhs: &Self) {
        // Exhaustive so adding a counter also requires defining how ELF slices combine.
        *self = Self {
            before_instrs: self.before_instrs + rhs.before_instrs,
            after_instrs: self.after_instrs + rhs.after_instrs,
            before_waits: self.before_waits + rhs.before_waits,
            after_waits: self.after_waits + rhs.after_waits,
            waits_eliminated: self.waits_eliminated + rhs.waits_eliminated,
            waits_merged: self.waits_merged + rhs.waits_merged,
            instructions_sunk: self.instructions_sunk + rhs.instructions_sunk,
            branch_waits_moved: self.branch_waits_moved + rhs.branch_waits_moved,
            load_slots_hoisted: self.load_slots_hoisted + rhs.load_slots_hoisted,
            scheduled_ops_moved: self.scheduled_ops_moved + rhs.scheduled_ops_moved,
            cross_block_ops_moved: self.cross_block_ops_moved + rhs.cross_block_ops_moved,
            licm_ops_hoisted: self.licm_ops_hoisted + rhs.licm_ops_hoisted,
            hazard_slots_filled: self.hazard_slots_filled + rhs.hazard_slots_filled,
            waits_relaxed: self.waits_relaxed + rhs.waits_relaxed,
            alias_queries: self.alias_queries + rhs.alias_queries,
            no_alias_proven: self.no_alias_proven + rhs.no_alias_proven,
            nops_removed: self.nops_removed + rhs.nops_removed,
            nops_shrunk: self.nops_shrunk + rhs.nops_shrunk,
            nop_wait_states_saved: self.nop_wait_states_saved + rhs.nop_wait_states_saved,
        };
    }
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
    Instr(flow::Instruction),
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

fn make_wait_instr(vm: Option<u8>, lgkm: Option<u8>) -> Option<flow::Instruction> {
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
    Some(flow::Instruction::new(ParsedInstruction {
        line: 0,
        byte_offset: None,
        mnemonic: "s_waitcnt".to_owned(),
        operands: Vec::new(),
        mods,
        op_abs: 0,
        op_neg: 0,
        op_sext: 0,
        text: format!("s_waitcnt {}", parts.join(" ")),
    }))
}

fn make_nop_instr(imm: u8) -> flow::Instruction {
    flow::Instruction::new(ParsedInstruction {
        line: 0,
        byte_offset: None,
        mnemonic: "s_nop".to_owned(),
        operands: vec![mica_isa::ParsedOperand::Int(i64::from(imm))],
        mods: Vec::new(),
        op_abs: 0,
        op_neg: 0,
        op_sext: 0,
        text: format!("s_nop {imm}"),
    })
}

fn parse_wait_instr(text: &str) -> Result<flow::Instruction, String> {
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
            return Ok(ins.into());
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
    let mut instrs = Vec::with_capacity(items.len());
    let mut labels = std::collections::HashMap::new();
    for item in items {
        match item {
            Item::Label(name) => {
                if labels.insert(name.clone(), instrs.len()).is_some() {
                    return Err(format!("duplicate label {name}"));
                }
            }
            Item::Instr(ins) => instrs.push(flow::Instruction::clone(ins)),
        }
    }
    flow::flow_from_instructions(instrs, labels)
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
    if leaf::applies(asm_text, target) {
        return leaf::optimize(asm_text, target);
    }
    let mut items = Vec::new();
    let mut ended = false;
    let mut closed_tail = false;
    let mut saw_endpgm = false;
    for item in parse_asm(asm_text).map_err(|e| e.to_string())? {
        match item {
            AsmItem::Directive { .. } => continue,
            AsmItem::Label { name, .. } => {
                ended = false;
                closed_tail = false;
                items.push(Item::Label(name));
            }
            AsmItem::Instruction(ins) => {
                if ins.mnemonic == "s_code_end" && closed_tail {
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
                closed_tail = ended || ins.mnemonic == "s_branch";
                if ended {
                    saw_endpgm = true;
                }
                items.push(Item::Instr(ins.into()));
            }
        }
    }
    if !saw_endpgm || !closed_tail {
        return Err("expected terminal s_endpgm".into());
    }

    let baseline_flow = items_to_flow(&items)?;
    if !is_flow_verified_clean(&baseline_flow, target) {
        if let Some(diag) = verify_flow_waits(&baseline_flow, target).first() {
            return Err(format!("baseline wait diagnostic: {}", diag.message));
        }
        if let Some(diag) = audit_flow_hazards(&baseline_flow, target).first() {
            return Err(format!("baseline hazard diagnostic: {}", diag.message));
        }
        return Err("baseline wait or hazard analysis inconclusive".into());
    }

    let (before_instrs, before_waits) = instr_count(&items);
    let mut stats = WaitOptStats {
        before_instrs,
        before_waits,
        ..WaitOptStats::default()
    };

    let kernarg_ok = alias::kernarg_base_unmodified(&baseline_flow.instrs);

    if schedule {
        // Clear dead waits and NOPs first so they do not fragment basic-block DAG windows.
        eliminate_redundant_waits(&mut items, &baseline_flow, target, &mut stats)?;
        binary::eliminate_and_shrink_nops(&mut items, target, &mut stats)?;
        crossblock::hoist_loop_invariant_ops(&mut items, target, &mut stats)?;
        crossblock::sink_pure_ops_into_single_pred_arm(&mut items, target, &mut stats)?;
        schedule::schedule_blocks(&mut items, target, kernarg_ok, &mut stats)?;
        crossblock::schedule_linear_superblocks(&mut items, target, kernarg_ok, &mut stats)?;
    }

    for round in 0..4 {
        let mut changed = false;
        if schedule {
            changed |= binary::relax_waits_in_blocks(&mut items, target, &mut stats)?;
        }
        let current;
        let wait_flow = if !schedule && round == 0 {
            &baseline_flow
        } else {
            current = items_to_flow(&items)?;
            &current
        };
        changed |= eliminate_redundant_waits(&mut items, wait_flow, target, &mut stats)?;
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
        let cleaned = binary::eliminate_and_shrink_nops(&mut items, target, &mut stats)?;
        let filled = schedule::fill_nop_slots(&mut items, target, kernarg_ok, &mut stats)?;
        if cleaned || filled {
            binary::eliminate_and_shrink_nops(&mut items, target, &mut stats)?;
        }

        // If wait/NOP cleanup freed instruction slack, split pinned combined waits once so the
        // independent queue can sink past its neighbor, then re-merge any adjacent waits.
        let (cur_instrs, _) = instr_count(&items);
        let slack = before_instrs.saturating_sub(cur_instrs);
        if slack > 0 && waits::split_combined_waits_with_slack(&mut items, target, slack)? {
            sink_waits_in_blocks(&mut items, target, kernarg_ok, &mut stats)?;
            merge_adjacent_waits(&mut items, target, &mut stats)?;
        }

        // Re-schedule after wait sinking and NOP removal widened fence-free regions.
        crossblock::hoist_loop_invariant_ops(&mut items, target, &mut stats)?;
        crossblock::sink_pure_ops_into_single_pred_arm(&mut items, target, &mut stats)?;
        schedule::schedule_blocks(&mut items, target, kernarg_ok, &mut stats)?;
        crossblock::schedule_linear_superblocks(&mut items, target, kernarg_ok, &mut stats)?;
        binary::eliminate_and_shrink_nops(&mut items, target, &mut stats)?;
    }

    let (after_instrs, after_waits) = instr_count(&items);
    stats.after_instrs = after_instrs;
    stats.after_waits = after_waits;
    let post_flow = items_to_flow(&items)?;
    if !is_flow_verified_clean(&post_flow, target) {
        return Err("post-pass wait or hazard diagnostics".into());
    }

    // Cycle-model regression gate: if speculative scheduling or cross-block motion worsens
    // simulated SIMD total cycles relative to baseline, prefer the waits-only rewrite whenever
    // waits-only achieves fewer simulated cycles.
    if schedule && (stats.scheduled_ops_moved > 0 || stats.cross_block_ops_moved > 0) {
        let base_pressure = pressure::analyze_register_pressure_flow(&baseline_flow, target);
        let gate_cfg = perf::PerfConfig {
            loop_iters: 2,
            ..perf::PerfConfig::default()
        };
        let cycles = |f: &flow::Flow| {
            let report =
                perf::simulate_flow_perf_with_pressure(f, target, &base_pressure, &gate_cfg);
            report.completed.then_some(report.total_cycles)
        };
        // Nested loops may need many steps even at two iterations per backedge.
        // If either run exceeds the simulator limit, avoid speculative motion.
        let Some(before) = cycles(&baseline_flow) else {
            return rewrite(asm_text, target, false);
        };
        let Some(after) = cycles(&post_flow) else {
            return rewrite(asm_text, target, false);
        };
        if after > before {
            if let Ok(waits_only) = rewrite(asm_text, target, false) {
                if let Ok(wo_flow) = flow::flow(&waits_only.assembly) {
                    if cycles(&wo_flow).is_some_and(|wo| wo < after) {
                        return Ok(waits_only);
                    }
                }
            }
        }
    }

    let assembly = render_items(&items);

    Ok(WaitRewrite { assembly, stats })
}
