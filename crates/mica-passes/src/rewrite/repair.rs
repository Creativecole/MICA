//! Opt-in repair of wait and pipeline diagnostics.
//! The input can already be racy, so this is separate from equivalence-preserving optimization.
use super::{dep, explicit_vm_lgkm_wait, is_flow_verified_clean, make_wait_instr};
use crate::{
    flow::flow,
    hazards::audit_flow_hazards,
    waitcnt::{analyze_asm_queues, physical_rw_sets, verify_flow_waits},
};
use mica_isa::{asm::RegFile, lookup_op, OpClass, ParsedInstruction, ParsedOperand, Target};
use std::collections::{BTreeMap, BTreeSet, HashSet};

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
            let mut work = cfg.preds[idx].to_vec();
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

/// One edit at an original instruction index.
pub enum Repack {
    /// Replace a plain integer instruction with its compact encoding.
    Compact(String),
    /// Replace a redundant scalar compare with an address computation.
    Replace(String),
    /// Remove the old address computation paired with a new drain.
    Remove,
    /// Insert a single delay or drain before the original instruction.
    Before(String),
}

fn compact_instruction(ins: &ParsedInstruction) -> Option<String> {
    use ParsedOperand::Reg;
    if !ins.mods.is_empty() || ins.op_abs | ins.op_neg | ins.op_sext != 0 {
        return None;
    }
    // MOVK writes a sign-extended immediate without updating SCC. Restrict
    // this conversion to positive literals that need a second SOP1 dword.
    if let [Reg {
        file: RegFile::S,
        start,
        count: 1,
    }, ParsedOperand::Int(k)] = ins.operands.as_slice()
    {
        if ins.mnemonic == "s_mov_b32" && *start < 102 && (65..=32767).contains(k) {
            return Some(format!("s_movk_i32 s{start}, {k}"));
        }
    }
    // VOP2 requires the scalar in src0. SUBREV keeps v - s in that
    // operand order. Neither form touches VCC.
    let op = match ins.mnemonic.as_str() {
        "v_add_u32_e64" => "v_add_u32",
        "v_sub_u32_e64" => "v_subrev_u32",
        _ => return None,
    };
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
        }] if *s < 102 && *dst < 256 && *v < 256 => Some(format!("{op} v{dst}, s{s}, v{v}")),
        _ => None,
    }
}

struct Region {
    cfg: crate::flow::Flow,
    dma: BTreeSet<usize>,
    matrix: BTreeMap<usize, u32>,
}

fn repair_region(assembly: &str, target: Target) -> Result<Region, String> {
    let cfg = checked_flow(assembly)?;
    if cfg
        .instrs
        .iter()
        .any(|i| i.mnemonic.contains("gpr_idx") || i.mnemonic.starts_with("s_setreg"))
    {
        return Err("cannot repack indexed registers".into());
    }
    let class = |i: &ParsedInstruction| lookup_op(&i.mnemonic, i.has_lds_mod()).map(|s| s.class);
    let mut inserts = BTreeSet::new();
    let mut matrix = BTreeMap::new();
    for (i, need, rule, producer) in crate::hazards::pipeline_hazards(&cfg, target) {
        if rule == "MFMA_RAW_TO_VALU" && (1..=16).contains(&need) {
            matrix.insert(i, need);
            continue;
        }
        if rule != "SALU_WRITE_M0_TO_LDS_DMA"
            || need != 1
            || i == 0
            || class(&cfg.instrs[i]) != Some(OpClass::VmemLdsDma)
            || !matches!(cfg.instrs[i-1].operands.first(), Some(ParsedOperand::Named(r)) if r == "m0")
            || !matches!(
                cfg.instrs[i - 1].mnemonic.as_str(),
                "s_mov_b32" | "s_add_u32" | "s_addk_i32" | "s_sub_u32"
            )
        {
            return Err(format!(
                "unsupported pipeline repair: {rule} after {producer}"
            ));
        }
        inserts.insert(i);
    }
    Ok(Region {
        cfg,
        dma: inserts,
        matrix,
    })
}

fn literal_add(ins: &ParsedInstruction) -> Option<(&ParsedOperand, i64, u16)> {
    let [dst, ParsedOperand::Int(off), ParsedOperand::Reg {
        file: RegFile::S,
        start,
        count: 1,
    }] = ins.operands.as_slice()
    else {
        return None;
    };
    (ins.mnemonic == "s_add_u32"
        && ins.mods.is_empty()
        && ins.op_abs | ins.op_neg | ins.op_sext == 0
        && *start < 102
        && (0..=i64::from(i32::MAX)).contains(off))
    .then_some((dst, *off, *start))
}

fn m0_address(ins: &ParsedInstruction) -> Option<(u16, i64)> {
    let (dst, off, base) = literal_add(ins)?;
    matches!(dst, ParsedOperand::Named(r) if r == "m0").then_some((base, off))
}

// Fold at most three consecutive scalar definitions back to a common
// base. Each step substitutes the old source, including for in-place adds.
fn defined_delta(cfg: &crate::flow::Flow, mut i: usize, mut a: u16, mut b: u16) -> Option<i64> {
    let mut delta = 0;
    for _ in 0..3 {
        let (
            ParsedOperand::Reg {
                file: RegFile::S,
                start,
                count: 1,
            },
            off,
            base,
        ) = literal_add(&cfg.instrs[i])?
        else {
            return None;
        };
        if *start == a {
            a = base;
            delta -= off;
        } else if *start == b {
            b = base;
            delta += off;
        } else {
            return None;
        }
        if a == b {
            return Some(delta);
        }
        if i == 0 || cfg.preds[i] != [i - 1] {
            return None;
        }
        i -= 1;
    }
    None
}

// Every path from entry must establish the same b - a. Stop at the first
// possible clobber, including overlapping register tuples on backedges.
fn base_delta(cfg: &crate::flow::Flow, at: usize, a: u16, b: u16) -> Option<i64> {
    if a == b {
        return Some(0);
    }
    if at == 0 || !cfg.reachable[at] {
        return None;
    }
    let mut seen = vec![false; cfg.instrs.len()];
    let mut work = cfg.preds[at].to_vec();
    let mut delta = None;
    while let Some(i) = work.pop() {
        if seen[i] || !cfg.reachable[i] {
            continue;
        }
        seen[i] = true;
        let ins = &cfg.instrs[i];
        if ins.mnemonic.contains("movrel") {
            return None;
        }
        // Only these two instructions have a known read-only source
        // position here. Treat any other mention as a potential write.
        let operands = match ins.mnemonic.as_str() {
            "s_mov_b32" | "s_add_u32" => ins.operands.get(..1)?,
            _ => &ins.operands,
        };
        if operands.iter().any(|op| {
            matches!(op,
            ParsedOperand::Reg { file: RegFile::S, start, count }
                if a.wrapping_sub(*start) < *count || b.wrapping_sub(*start) < *count)
        }) {
            let value = defined_delta(cfg, i, a, b)?;
            if delta.replace(value).is_some_and(|prior| prior != value) {
                return None;
            }
        } else if i == 0 {
            return None;
        } else {
            work.extend(&cfg.preds[i]);
        }
    }
    delta
}

// ADDK wraps like ADD but sets signed overflow instead of carry. Between
// two address updates allow only a direct-to-LDS load and an optional
// matrix op. The next scalar add must kill SCC before any use.
fn compact_m0_step(
    cfg: &crate::flow::Flow,
    range: std::ops::Range<usize>,
    i: usize,
) -> Option<(String, bool)> {
    let code = &cfg.instrs[range.clone()];
    let j = i - range.start;
    let (next, new) = m0_address(&code[j])?;
    if new <= 64 || j < 2 {
        return None;
    }
    let matrix = |ins: &ParsedInstruction| {
        ins.mnemonic == "v_mfma_f32_16x16x16_bf16"
            && ins.operands.iter().all(|op| {
                matches!(
                    op,
                    ParsedOperand::Reg {
                        file: RegFile::V | RegFile::A,
                        ..
                    } | ParsedOperand::Int(_)
                )
            })
    };
    let dma = |ins: &ParsedInstruction| {
        (ins.mnemonic == "buffer_load_dword" && ins.has_lds_mod()
            || ins.mnemonic == "global_load_lds_dword")
            && dep::full_rw(ins).spec_reads & dep::SPEC_SCC == 0
    };
    let prev = (j - 2).checked_sub(usize::from(matrix(&code[j - 2])))?;
    let (base, old) = m0_address(&code[prev])?;
    let second = j + 1 + usize::from(matrix(code.get(j + 1)?));
    let kill = code.get(second + 1)?;
    if !dma(&code[j - 1])
        || !dma(&code[second])
        || kill.mnemonic != "s_add_u32"
        || dep::full_rw(kill).spec_reads & dep::SPEC_SCC != 0
    {
        return None;
    }
    let step = base_delta(cfg, range.start + prev, base, next)? + new - old;
    let imm = i16::try_from(step).ok()?;
    Some((format!("s_addk_i32 m0, {imm}"), base != next))
}

// In-place integer increments need no base proof. Only discard the
// unsigned carry if a subsequent add overwrites it before any reader.
fn compact_m0_increment(code: &[crate::flow::Instruction]) -> Option<String> {
    let (ins, rest) = code.split_first()?;
    let [ParsedOperand::Named(dst), ParsedOperand::Int(k), ParsedOperand::Named(src)] =
        ins.operands.as_slice()
    else {
        return None;
    };
    if dst != "m0"
        || src != "m0"
        || ins.mnemonic != "s_add_u32"
        || !ins.mods.is_empty()
        || ins.op_abs | ins.op_neg | ins.op_sext != 0
        || !(65..=32767).contains(k)
    {
        return None;
    }
    for next in rest.iter().take(4) {
        if dep::full_rw(next).spec_reads & dep::SPEC_SCC != 0 {
            return None;
        }
        match next.mnemonic.as_str() {
            "s_add_i32" | "s_add_u32" => return Some(format!("s_addk_i32 m0, {k}")),
            "buffer_load_dword" | "v_mfma_f32_32x32x8_bf16" => {}
            _ => return None,
        }
    }
    None
}

// Without saturation both encodings subtract modulo 2^32 and leave VCC
// untouched. VOP2 requires the scalar first and a vector second source.
fn compact_sub(ins: &ParsedInstruction) -> Option<String> {
    use ParsedOperand::Reg;
    let [Reg {
        file: RegFile::V,
        start: dst,
        count: 1,
    }, Reg {
        file: RegFile::S,
        start: s,
        count: 1,
    }, Reg {
        file: RegFile::V,
        start: v,
        count: 1,
    }] = ins.operands.as_slice()
    else {
        return None;
    };
    (ins.mnemonic == "v_sub_i32"
        && ins.mods.is_empty()
        && ins.op_abs | ins.op_neg | ins.op_sext == 0
        && *dst < 256
        && *v < 256
        && *s < 102)
        .then(|| format!("v_sub_u32 v{dst}, s{s}, v{v}"))
}

// A second scalar comparison at a diamond join is redundant only if both
// entries carry the same SCC and the compared operands have not changed.
fn repeated_compare(cfg: &crate::flow::Flow, slot: usize) -> bool {
    let cmp = &cfg.instrs[slot];
    if !matches!(
        cmp.operands.as_slice(),
        [
            ParsedOperand::Reg {
                file: RegFile::S,
                count: 1,
                ..
            },
            ParsedOperand::Int(_)
        ]
    ) {
        return false;
    }
    let [branch, fall] = cfg.preds[slot] else {
        return false;
    };
    if branch == 0
        || fall + 1 != slot
        || branch >= fall
        || cfg.preds[branch] != [branch - 1]
        || cfg.instrs[branch - 1].text != cmp.text
        || cfg.instrs[branch].mnemonic != "s_cbranch_scc0"
    {
        return false;
    }
    let rw = dep::full_rw(cmp);
    (branch + 1..slot).all(|i| {
        let ins = &cfg.instrs[i];
        cfg.preds[i] == [i - 1]
            && matches!(
                ins.mnemonic.as_str(),
                "v_lshrrev_b32" | "v_add_u32" | "ds_read_u8" | "ds_read_b128"
            )
            && !dep::regs_conflict(&rw, &dep::full_rw(ins))
    })
}

// The other arms must kill the speculative result on all original lanes
// before any use. Stop on partial writes, indirect indexing or a branch.
fn overwritten_on_fallthrough(cfg: &crate::flow::Flow, start: usize, dst: u16) -> bool {
    for ins in cfg.instrs[start..].iter().take(64) {
        let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
            return false;
        };
        if matches!(spec.class, OpClass::Branch | OpClass::Endpgm)
            || ins.mnemonic.contains("movrel")
            || dep::full_rw(ins).spec_writes & dep::SPEC_EXEC != 0
        {
            return false;
        }
        let touches = |op: &ParsedOperand| match op {
            ParsedOperand::Reg {
                file: RegFile::V,
                start,
                count,
            } => dst.wrapping_sub(*start) < *count,
            _ => false,
        };
        if ins.operands.iter().any(touches) {
            return matches!(ins.mnemonic.as_str(), "v_add_u32_e64" | "v_lshrrev_b32")
                && ins.mods.is_empty()
                && ins.op_abs | ins.op_neg | ins.op_sext == 0
                && ins.operands.first().is_some_and(touches)
                && !ins.operands[1..].iter().any(touches);
        }
    }
    false
}

// Walk back through the store loop, including backedges. Every incoming
// path must cross the new definition with its source and EXEC unchanged.
fn address_available(cfg: &crate::flow::Flow, slot: usize, at: usize) -> bool {
    let mut seen = HashSet::new();
    let mut work = cfg.preds[at].to_vec();
    while let Some(i) = work.pop() {
        if i == slot || !seen.insert(i) {
            continue;
        }
        let ins = &cfg.instrs[i];
        if i == 0 || seen.len() > 64 {
            return false;
        }
        if ins.text != cfg.instrs[at].text
            && (!matches!(
                ins.mnemonic.as_str(),
                "s_cbranch_scc0"
                    | "s_branch"
                    | "s_cmp_eq_u32"
                    | "s_cmp_lt_i32"
                    | "s_addk_i32"
                    | "s_barrier"
                    | "ds_write_b128"
            ) || dep::full_rw(ins).spec_writes & dep::SPEC_EXEC != 0)
        {
            return false;
        }
        work.extend(&cfg.preds[i]);
    }
    cfg.reachable[at]
}

// Reuse a redundant comparison for a repeated LDS byte address. Moving
// each store up by one word leaves room for its drain at the same barrier.
fn drain_store_loop(
    cfg: &crate::flow::Flow,
    slot: usize,
    edits: &mut BTreeMap<usize, Repack>,
) -> Option<()> {
    let arm = |i: usize| {
        let branch = cfg.instrs.get(i)?;
        let [taken, fall] = cfg.succs[i] else {
            return None;
        };
        (branch.mnemonic == "s_cbranch_scc0" && fall == i + 1).then_some(taken)
    };
    let gate = arm(slot + 1)?;
    let first = arm(gate + 1)?;
    let shift = &cfg.instrs[first];
    let [ParsedOperand::Reg {
        file: RegFile::V,
        start: dst,
        count: 1,
    }, ParsedOperand::Int(4), ParsedOperand::Reg {
        file: RegFile::V,
        start: 0,
        count: 1,
    }] = shift.operands.as_slice()
    else {
        return None;
    };
    if shift.mnemonic != "v_lshlrev_b32"
        || *dst == 0
        || !shift.mods.is_empty()
        || shift.op_abs | shift.op_neg | shift.op_sext != 0
        || cfg.instrs[gate].mnemonic != "s_cmp_eq_u32"
        || !repeated_compare(cfg, slot)
        || !overwritten_on_fallthrough(cfg, slot + 2, *dst)
        || !overwritten_on_fallthrough(cfg, gate + 2, *dst)
    {
        return None;
    }
    let mut stores = Vec::new();
    for i in first..(first + 64).min(cfg.instrs.len().saturating_sub(2)) {
        let write = &cfg.instrs[i + 1];
        if cfg.instrs[i].text == shift.text
            && write.mnemonic == "ds_write_b128"
            && write.operands.first() == shift.operands.first()
            && cfg.instrs[i + 2].mnemonic == "s_barrier"
            && cfg.preds[i + 1] == [i]
            && cfg.preds[i + 2] == [i + 1]
            && edits.range(i..=i + 2).next().is_none()
            && address_available(cfg, slot, i)
        {
            stores.push(i);
        }
    }
    if stores.first() != Some(&first) || stores.len() < 2 || edits.contains_key(&slot) {
        return None;
    }
    edits.insert(slot, Repack::Replace(shift.text.clone()));
    for i in stores {
        edits.insert(i, Repack::Remove);
        edits.insert(i + 2, Repack::Before("s_waitcnt lgkmcnt(0)".into()));
    }
    Some(())
}

/// Fund M0 delays or DS drains with shorter instructions. Any remaining
/// M0 and MFMA hazards must be scheduled and audited after re-decoding the image.
pub fn repack(assembly: &str, target: Target) -> Result<BTreeMap<usize, Repack>, String> {
    let Region {
        cfg,
        dma: mut inserts,
        matrix,
    } = repair_region(assembly, target)?;
    let class = |i: &ParsedInstruction| lookup_op(&i.mnemonic, i.has_lds_mod()).map(|s| s.class);
    let dma = !inserts.is_empty();
    if !dma && !matrix.is_empty() {
        return Ok(BTreeMap::new());
    }
    if !dma {
        // A DS read may first be diagnosed at a later use. Drain at the
        // barrier that immediately follows the DS burst, before LDS reuse.
        for (i, pair) in cfg.instrs.windows(2).enumerate() {
            if cfg.reachable[i]
                && pair[1].mnemonic == "s_barrier"
                && matches!(class(&pair[0]), Some(OpClass::DsWrite | OpClass::DsRead))
            {
                inserts.insert(i + 1);
            }
        }
    }
    let delay = if dma {
        "s_nop 0"
    } else {
        "s_waitcnt lgkmcnt(0)"
    };
    let mut edits = BTreeMap::new();
    let mut can_schedule = None;
    // Branch offsets and destinations must stay byte-identical, even
    // for a branch whose target happens to be the next instruction.
    let mut start = 0;
    for end in 1..=cfg.instrs.len() {
        if cfg.succs[end - 1] == [end]
            && cfg.preds[end] == [end - 1]
            && class(&cfg.instrs[end - 1]) != Some(OpClass::Branch)
        {
            continue;
        }
        let range = start..end;
        start = end;
        let need = inserts.range(range.clone());
        let count = need.clone().count();
        if count == 0 {
            // A masked tail can use its own subtraction to pay for the
            // first early matrix read. Re-audit all subsequent consumers.
            if let Some((&read, &states)) = matrix.range(range.clone()).next() {
                if let Some((j, op)) =
                    (range.start..read).find_map(|j| Some((j, compact_sub(&cfg.instrs[j])?)))
                {
                    edits.insert(j, Repack::Compact(op));
                    edits.insert(read, Repack::Before(format!("s_nop {}", states - 1)));
                }
            }
            continue;
        }
        let mut adds = BTreeMap::new();
        let mut extra = Vec::new();
        for j in range.clone() {
            let ins = &cfg.instrs[j];
            if let Some(op) = compact_instruction(ins) {
                if ins.mnemonic == "v_add_u32_e64" {
                    adds.insert(j, op);
                } else if dma {
                    extra.push((j, op));
                }
            }
        }
        if dma && !matrix.is_empty() {
            // A taken edge may skip the entire masking sequence. Insert
            // the delay before the branch, preserving its byte offset.
            let branch = end - 1;
            let states = cfg.succs[branch].iter().filter_map(|i| matrix.get(i)).max();
            let pad = states.filter(|_| cfg.instrs[branch].mnemonic.starts_with("s_cbranch_"));
            let budget = count + usize::from(pad.is_some());
            let missing = budget.saturating_sub(adds.len() + extra.len());
            extra.extend(
                range
                    .clone()
                    .filter_map(|j| Some((j, compact_m0_increment(&cfg.instrs[j..end])?)))
                    .take(missing),
            );
            if let Some(states) = pad {
                if adds.len() + extra.len() >= budget {
                    if let Some((j, op)) = extra.pop().or_else(|| adds.pop_first()) {
                        edits.insert(j, Repack::Compact(op));
                        edits.insert(branch, Repack::Before(format!("s_nop {}", states - 1)));
                    }
                }
            }
        }
        // Keep the existing full-coverage plan when possible. Otherwise
        // shorten only the repeated M0 steps and schedule the remaining gaps.
        if dma && adds.len() + extra.len() < count {
            let steps: Vec<_> = range
                .clone()
                .filter_map(|j| Some((j, compact_m0_step(&cfg, range.clone(), j)?)))
                .take(count)
                .collect();
            // Changing bases adds an M0 dependency. Partial coverage can
            // strand gaps in a different DMA burst behind a wait or barrier.
            if steps.len() < count && steps.iter().any(|(_, (_, changes_base))| *changes_base) {
                continue;
            }
            // Prefer independent work to extra NOPs when the original
            // order can be repaired without changing any encoding.
            if !steps.is_empty()
                && *can_schedule
                    .get_or_insert_with(|| schedule_order(&cfg, &inserts, &matrix, target).is_ok())
            {
                continue;
            }
            for (&i, (j, (op, _))) in need.zip(steps) {
                edits.insert(j, Repack::Compact(op));
                edits.insert(i, Repack::Before(delay.into()));
            }
            continue;
        }
        for &i in need {
            // Keep previously repairable images byte-stable by preferring
            // the closest preceding add before trying new M0 alternatives.
            let prior = adds.range(..i).next_back().map(|(&j, _)| j);
            let (j, op) = prior
                .and_then(|j| adds.remove_entry(&j))
                .or_else(|| {
                    if dma {
                        adds.pop_first().or_else(|| extra.pop())
                    } else {
                        None
                    }
                })
                .ok_or("insufficient local space for pipeline repair")?;
            edits.insert(j, Repack::Compact(op));
            edits.insert(i, Repack::Before(delay.into()));
        }
    }
    if inserts.is_empty() {
        return Err("no eligible local pipeline repair".into());
    }
    if dma {
        for (i, ins) in cfg.instrs.iter().enumerate() {
            if ins.mnemonic == "s_cmp_lt_u32" && drain_store_loop(&cfg, i, &mut edits).is_some() {
                break;
            }
        }
    }
    Ok(edits)
}

/// Fill M0 gaps and delay packed MFMA consumers inside straight-line regions.
/// Keep memory and synchronization order fixed.
/// The result indexes the input, including occurrences of repeated opcodes.
pub fn schedule_delays(assembly: &str, target: Target) -> Result<Option<Vec<usize>>, String> {
    let Region {
        cfg,
        dma: inserts,
        matrix,
    } = repair_region(assembly, target)?;
    if inserts.is_empty() && matrix.is_empty() {
        return Ok(None);
    }
    schedule_order(&cfg, &inserts, &matrix, target).map(Some)
}

fn schedule_order(
    cfg: &crate::flow::Flow,
    inserts: &BTreeSet<usize>,
    matrix: &BTreeMap<usize, u32>,
    target: Target,
) -> Result<Vec<usize>, String> {
    let n = cfg.instrs.len();
    let rws: Vec<_> = cfg.instrs.iter().map(|ins| dep::full_rw(ins)).collect();
    let movable = |i: usize| {
        let ins = &cfg.instrs[i];
        let rw = &rws[i];
        rw.spec_writes == 0
            && !rw.writes.is_empty()
            && (matches!(
                ins.mnemonic.as_str(),
                "s_mov_b32"
                    | "s_mul_i32"
                    | "v_add_u32"
                    | "v_add_u32_e64"
                    | "v_mov_b32"
                    | "v_accvgpr_write"
                    | "v_lshlrev_b32"
                    | "v_lshrrev_b32"
            ) || lookup_op(&ins.mnemonic, false).is_some_and(|s| s.class == OpClass::Mfma))
    };
    let mut order: Vec<_> = (0..n).collect();
    let mut used = vec![false; n];
    let fence = |i: usize| rws[i].is_fence || rws[i].spec_writes & dep::SPEC_EXEC != 0;
    let mut start = 0;
    while start < n {
        if fence(start) {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < n && !fence(end) && cfg.succs[end - 1] == [end] && cfg.preds[end] == [end - 1] {
            end += 1;
        }
        let mut cursor = start;
        for &dma in inserts.range(start..end) {
            let pos = cursor
                + order[cursor..end]
                    .iter()
                    .position(|&idx| idx == dma)
                    .ok_or("missing DMA instruction")?;
            cursor = pos;
            if pos == start || order[pos - 1] != dma - 1 {
                return Err("M0 delay crosses a block boundary".into());
            }
            // Try both directions, nearest first. A moved instruction
            // cannot also provide the gap for another M0 write.
            let source = (1..=128)
                .flat_map(|d| [pos.checked_sub(d + 1), pos.checked_add(d)])
                .flatten()
                .filter(|j| (start..end).contains(j))
                .find(|&j| {
                    let src = order[j];
                    if used[src] || !movable(src) {
                        return false;
                    }
                    let crossed = if j < pos {
                        &order[j + 1..pos]
                    } else {
                        &order[pos..j]
                    };
                    !crossed
                        .iter()
                        .any(|&q| dep::regs_conflict(&rws[src], &rws[q]))
                })
                .ok_or_else(|| {
                    format!("insufficient local space for pipeline repair at instruction {dma}")
                })?;
            used[order[source]] = true;
            if source < pos {
                order[source..pos].rotate_left(1);
            } else {
                order[pos..=source].rotate_right(1);
            }
        }
        start = end;
    }
    if !matrix.is_empty() {
        sink_matrix_reads(cfg, target, matrix, &rws, &mut order)?;
    }
    Ok(order)
}

fn sink_matrix_reads(
    cfg: &crate::flow::Flow,
    target: Target,
    matrix: &BTreeMap<usize, u32>,
    rws: &[dep::FullRw],
    order: &mut [usize],
) -> Result<(), String> {
    let mut model = crate::hazards::HazardModel::new(cfg);
    model.permute_range(0, order);
    let fence = |i: usize| rws[i].is_fence || rws[i].spec_writes & dep::SPEC_EXEC != 0;
    let linear = |i: usize| cfg.succs[i - 1] == [i] && cfg.preds[i] == [i - 1];
    let mut start = 0;
    while start < order.len() {
        let src = order[start];
        if !matrix.contains_key(&src) || model.consumer_clean(start, target) {
            start += 1;
            continue;
        }
        // Keep adjacent reads together. Sinking just the first past the
        // second would move the second one state closer to its producer.
        let mut end = start;
        while end < order.len() && (end == start || linear(end)) {
            let read = order[end];
            if !matrix.contains_key(&read)
                || cfg.instrs[read].mnemonic != "v_pk_fma_f32"
                || fence(read)
                || rws[read].spec_writes != 0
            {
                break;
            }
            end += 1;
        }
        let limit = end + 128;
        while end > start && end < order.len() && end < limit && linear(end) {
            let next = order[end];
            if fence(next)
                || matrix.contains_key(&next)
                || order[start..end]
                    .iter()
                    .any(|&i| dep::regs_conflict(&rws[i], &rws[next]))
            {
                break;
            }
            model.rotate_right(start, end);
            order[start..=end].rotate_right(1);
            start += 1;
            end += 1;
            if (start..end).all(|i| model.consumer_clean(i, target)) {
                break;
            }
        }
        if start == end || !(start..end).all(|i| model.consumer_clean(i, target)) {
            return Err(format!(
                "insufficient independent work after MFMA at instruction {src}"
            ));
        }
        start = end;
    }
    Ok(())
}

/// Build an unbounded reference in the original order with explicit delays
/// and exactly the same stronger counters as the encoded repair. The unsafe
/// input itself is never used as the equivalence baseline.
pub fn padded_reference(
    assembly: &str,
    target: Target,
    changes: &BTreeMap<usize, String>,
) -> Result<String, String> {
    use std::fmt::Write;
    let Region {
        dma: delayed,
        matrix,
        ..
    } = repair_region(assembly, target)?;
    let mut out = String::new();
    let mut i = 0;
    for item in mica_isa::parse_asm(assembly).map_err(|e| e.to_string())? {
        match item {
            mica_isa::AsmItem::Label { name, .. } => writeln!(out, "{name}:").unwrap(),
            mica_isa::AsmItem::Instruction(ins) => {
                if let Some(need) = matrix.get(&i) {
                    writeln!(out, "s_nop {}", need - 1).unwrap();
                }
                if delayed.contains(&i) {
                    out.push_str("s_nop 0\n");
                }
                if changes.contains_key(&i)
                    && explicit_vm_lgkm_wait(&ins).is_none()
                    && ins.text.trim() != "s_nop 0"
                {
                    return Err("wait patch does not match the reference slot".into());
                }
                writeln!(out, "{}", changes.get(&i).unwrap_or(&ins.text)).unwrap();
                i += 1;
            }
            _ => {}
        }
    }
    Ok(out)
}
