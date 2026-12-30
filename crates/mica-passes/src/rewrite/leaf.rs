//! Fixed-address rewrites for gfx950 packed leaves with a VCC return PC.
//! A return address is data. Do not run the variable-length scheduler here.
use super::{dep, equiv_leaf, explicit_vm_lgkm_wait, WaitOptStats, WaitRewrite};
use crate::{
    flow::{self, Flow, Instruction},
    hazards, waitcnt,
};
use mica_isa::{parse_asm, AsmItem, ParsedOperand, Target};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::ops::Range;

const DRAIN: &str = "s_waitcnt vmcnt(0) lgkmcnt(0)";
const LDS: &str = "s_waitcnt lgkmcnt(0)";
const UNSUPPORTED: &str = "unsupported control flow in packed leaf";

/// Select the restricted path. The parser still validates every caller.
pub fn applies(asm: &str, target: Target) -> bool {
    if target != Target::Gfx950 {
        return false;
    }
    let has_return = |text: &str| {
        parse_asm(text).is_ok_and(|items| {
            items.iter().any(|item| match item {
                AsmItem::Instruction(ins) => flow::vcc_pc(ins, "s_setpc_b64"),
                _ => false,
            })
        })
    };
    // Only metadata has multi-line parser state. For decoded listings,
    // avoid parsing thousands of unrelated instructions twice.
    if asm.contains(".amdgpu_metadata") {
        return has_return(asm);
    }
    asm.lines().any(|line| {
        line.split_ascii_whitespace()
            .take(2)
            .any(|word| word.eq_ignore_ascii_case("s_setpc_b64"))
            && has_return(line)
    })
}

pub(super) struct Listing {
    pub cfg: Flow,
    pub labels: BTreeMap<usize, Vec<String>>,
}

impl Listing {
    pub fn parse(asm: &str) -> Result<Self, String> {
        let mut labels = BTreeMap::<usize, Vec<String>>::new();
        let mut pos = 0;
        let items = parse_asm(asm).map_err(|e| e.to_string())?;
        let cfg = flow::flow_from_items(items.into_iter().inspect(|item| match item {
            AsmItem::Instruction(_) => pos += 1,
            AsmItem::Label { name, .. } => labels.entry(pos).or_default().push(name.clone()),
            _ => {}
        }))?;
        let mut ret = None;
        let mut calls = Vec::new();
        let mut end = false;
        for (i, ins) in cfg.instrs.iter().enumerate() {
            let m = ins.mnemonic.as_str();
            if flow::vcc_pc(ins, "s_setpc_b64") && ret.is_none() {
                ret = Some(i);
            } else if flow::vcc_pc(ins, "s_getpc_b64") {
                calls.push(i + 3);
            } else if m.contains("pc_")
                || m.starts_with("s_call")
                || m.starts_with("s_rfe")
                || m.contains("gpr_idx")
                || m.contains("movrel")
                || m.starts_with("s_setreg")
                || matches!(
                    m,
                    "s_clause"
                        | "s_code_end"
                        | "s_cbranch_i_fork"
                        | "s_cbranch_g_fork"
                        | "s_cbranch_join"
                )
            {
                return Err(UNSUPPORTED.into());
            }
            end |= m == "s_endpgm";
        }
        let ret = ret.ok_or(UNSUPPORTED)?;
        if !end
            || calls.is_empty()
            || cfg.succs[ret] != calls
            || labels.contains_key(&pos)
            || !matches!(
                cfg.instrs.last().map(|x| x.mnemonic.as_str()),
                Some("s_branch" | "s_endpgm" | "s_setpc_b64")
            )
        {
            return Err(UNSUPPORTED.into());
        }
        let mut first = ret;
        for next in calls {
            let [start] = cfg.succs[next - 1] else {
                return Err(UNSUPPORTED.into());
            };
            if start >= ret {
                return Err(UNSUPPORTED.into());
            }
            first = first.min(start);
        }
        if !cfg.instrs[first..ret]
            .iter()
            .all(|i| i.mnemonic == "v_pk_mul_f32")
        {
            return Err(UNSUPPORTED.into());
        }
        Ok(Self { cfg, labels })
    }

    fn render(&self, edits: &Edits) -> String {
        let mut out = String::new();
        for (pos, &i) in edits.order.iter().enumerate() {
            if let Some(names) = self.labels.get(&pos) {
                for name in names {
                    writeln!(out, "{name}:").unwrap();
                }
            }
            if edits.drop.contains(&i) {
                continue;
            }
            if let Some(delay) = edits.before.get(&i) {
                writeln!(out, "{delay}").unwrap();
            }
            let text = edits.replace.get(&i).unwrap_or(&self.cfg.instrs[i].text);
            writeln!(out, "{text}").unwrap();
        }
        out
    }
}

pub(super) fn audit(asm: &str, cfg: &Flow, target: Target) -> Result<(), String> {
    if let Some(d) = hazards::audit_flow_hazards(cfg, target).first() {
        return Err(format!("packed leaf hazard: {}", d.message));
    }
    if let Some(d) = waitcnt::verify_asm_waits(asm, target).first() {
        return Err(format!("packed leaf wait: {}", d.message));
    }
    Ok(())
}

struct Edits {
    order: Vec<usize>,
    replace: BTreeMap<usize, String>,
    before: BTreeMap<usize, &'static str>,
    drop: BTreeSet<usize>,
}
impl Edits {
    fn new(n: usize) -> Self {
        Self {
            order: (0..n).collect(),
            replace: BTreeMap::new(),
            before: BTreeMap::new(),
            drop: BTreeSet::new(),
        }
    }
}

pub(super) fn optimize(asm: &str, target: Target) -> Result<WaitRewrite, String> {
    let listing = Listing::parse(asm)?;
    let cfg = &listing.cfg;
    audit(asm, cfg, target)?;
    let n = cfg.instrs.len();
    let mut edits = Edits::new(n);
    let mut waits = 0;
    for (i, ins) in cfg.instrs.iter().enumerate().rev() {
        waits += usize::from(ins.mnemonic == "s_waitcnt");
        if explicit_vm_lgkm_wait(ins).is_some()
            && cfg.succs[i] == [i + 1]
            && cfg.instrs[i + 1].text == DRAIN
            && !edits.replace.contains_key(&(i + 1))
        {
            edits.replace.insert(i, "s_nop 0".into());
        }
    }
    let removed = edits.replace.len();
    Ok(WaitRewrite {
        assembly: listing.render(&edits),
        stats: WaitOptStats {
            before_instrs: n,
            after_instrs: n,
            before_waits: waits,
            after_waits: waits - removed,
            waits_merged: removed,
            ..Default::default()
        },
    })
}

// ADDK reports signed overflow. A later scalar operation must overwrite
// SCC before anything can read the original unsigned carry.
fn compact(code: &[Instruction]) -> Option<String> {
    let (op, rest) = code.split_first()?;
    let [ParsedOperand::Named(d), ParsedOperand::Named(a), ParsedOperand::Int(k)] =
        op.operands.as_slice()
    else {
        return None;
    };
    if op.mnemonic != "s_add_u32"
        || d != "m0"
        || a != "m0"
        || !(65..=32767).contains(k)
        || !op.mods.is_empty()
        || op.op_abs | op.op_neg | op.op_sext != 0
    {
        return None;
    }
    for ins in rest {
        if dep::full_rw(ins).spec_reads & dep::SPEC_SCC != 0 {
            return None;
        }
        if ins.mnemonic.starts_with("s_") {
            return (matches!(
                ins.mnemonic.as_str(),
                "s_add_u32" | "s_cmp_eq_u32" | "s_cmp_lt_i32"
            ) && dep::full_rw(ins).spec_writes & dep::SPEC_SCC != 0)
                .then(|| format!("s_addk_i32 m0, {k}"));
        }
    }
    None
}

fn swap(
    edits: &mut Edits,
    code: &[Instruction],
    range: &Range<usize>,
    i: usize,
) -> Result<(), String> {
    if !range.contains(&i)
        || !range.contains(&(i + 1))
        || edits.order[i] != i
        || edits.order[i + 1] != i + 1
        || dep::regs_conflict(&dep::full_rw(&code[i]), &dep::full_rw(&code[i + 1]))
    {
        return Err(format!("unsafe local swap at {i}"));
    }
    edits.order.swap(i, i + 1);
    Ok(())
}

// A tail NOP separates a VCC compare from its branch. Replace its delay
// with the last N independent LDS reads, in issue order, after the compare.
// The reclaimed word drains the earlier LDS inputs to the comparison.
fn fill_tail(
    edits: &mut Edits,
    code: &[Instruction],
    range: Range<usize>,
    at: usize,
) -> Result<(), String> {
    let fail = "no independent LDS work for branch delay";
    let end = range.end;
    if end - range.start < 8 || code[end - 1].mnemonic != "s_cbranch_vccz" {
        return Err(fail.into());
    }
    let nop = end - 2;
    let n = match code[nop].text.as_str() {
        "s_nop 2" => 3,
        "s_nop 4" => 5,
        _ => return Err(fail.into()),
    };
    let reads: Vec<_> = (range.start..at)
        .rev()
        .filter(|&i| {
            matches!(
                code[i].mnemonic.as_str(),
                "ds_read_b64_tr_b16" | "ds_read_b64"
            )
        })
        .take(n)
        .collect();
    if reads.len() != n {
        return Err(fail.into());
    }
    let first = reads[n - 1];
    let cmp = at + usize::from(code[at].mnemonic == "v_min_f32");
    if first == range.start
        || at >= nop
        || nop - first > 24
        || cmp + 1 + (5 - n) != nop
        || !code[cmp].text.starts_with("v_cmp_neq_f32 vcc,")
        || !code[cmp + 1..nop]
            .iter()
            .all(|x| x.mnemonic == "v_mfma_f32_16x16x32_bf16")
    {
        return Err(fail.into());
    }
    for i in first..nop {
        if edits.order[i] != i
            || (!reads.contains(&i)
                && !matches!(
                    code[i].mnemonic.as_str(),
                    "v_and_b32"
                        | "v_mfma_scale_f32_16x16x128_f8f6f4"
                        | "v_mfma_f32_16x16x32_bf16"
                        | "v_cmp_neq_f32"
                        | "v_min_f32"
                ))
        {
            return Err(fail.into());
        }
    }
    // The scale MFMA also needs a gap after its scalar-scale operand.
    let slot = if n == 3 { reads[1] - 1 } else { at };
    if slot < first || slot > at || reads.contains(&slot) {
        return Err(fail.into());
    }
    edits.order[first..nop].sort_by_key(|j| reads.contains(j));
    edits.drop.insert(nop);
    edits.before.insert(slot, LDS);
    Ok(())
}

fn schedule(
    code: &[Instruction],
    range: Range<usize>,
    gaps: &BTreeSet<usize>,
    waits: &BTreeSet<usize>,
    edits: &mut Edits,
) -> Result<(), String> {
    let mut slots = Vec::new();
    for &i in gaps.range(range.clone()) {
        let ins = &code[i];
        let prev = i
            .checked_sub(1)
            .filter(|j| range.contains(j))
            .ok_or("delay crosses a block")?;
        match ins.mnemonic.as_str() {
            "v_mov_b32_dpp"
                if code
                    .get(i + 1)
                    .is_some_and(|j| j.mnemonic == "v_mov_b32_dpp") =>
            {
                swap(edits, code, &range, i)?
            }
            "v_mfma_scale_f32_16x16x128_f8f6f4"
                if code.get(i + 1).is_some_and(|j| {
                    matches!(
                        j.mnemonic.as_str(),
                        "ds_read_b32" | "ds_read_b64_tr_b16" | "buffer_load_dword"
                    )
                }) =>
            {
                swap(edits, code, &range, i)?
            }
            "global_load_lds_dwordx4" => {
                if code[prev].text.starts_with("s_mov_b32 m0, ")
                    && prev > range.start
                    && (matches!(
                        code[prev - 1].mnemonic.as_str(),
                        "v_mad_u64_u32"
                            | "v_add_u32"
                            | "v_mfma_scale_f32_16x16x128_f8f6f4"
                            | "v_mfma_f32_16x16x32_bf16"
                    ) || code[prev - 1].text == "s_nop 1")
                {
                    swap(edits, code, &range, prev - 1)?;
                } else {
                    slots.push((i, "s_nop 0"));
                }
            }
            _ => return Err("unsupported packed leaf hazard".into()),
        }
    }
    if let Some(&i) = waits.range(range.clone()).next() {
        slots.push((i, LDS));
    }
    if slots.is_empty() {
        return Ok(());
    }
    let mut space = range
        .clone()
        .filter_map(|i| compact(&code[i..range.end]).map(|s| (i, s)));
    for (i, delay) in slots {
        if let Some((j, short)) = space.next() {
            edits.replace.insert(j, short);
            edits.before.insert(i, delay);
        } else if delay == LDS {
            fill_tail(edits, code, range.clone(), i)?;
        } else {
            return Err(format!("insufficient packed leaf space at {i}"));
        }
    }
    Ok(())
}

/// Repair an audited listing without changing the address of any label,
/// branch or saved PC. The caller re-encodes and checks the resulting bytes.
pub fn repair(asm: &str, target: Target, allow_repack: bool) -> Result<String, String> {
    if target != Target::Gfx950 {
        return Err(UNSUPPORTED.into());
    }
    let listing = Listing::parse(asm)?;
    let cfg = &listing.cfg;
    let code = &cfg.instrs;
    let hazards = hazards::pipeline_hazards(cfg, target).collect::<Vec<_>>();
    if hazards.is_empty() && waitcnt::verify_asm_waits(asm, target).is_empty() {
        return Ok(asm.to_owned());
    }
    if !allow_repack {
        return Err("packed leaf repair requires repacking".into());
    }
    let mut gaps = BTreeSet::new();
    for (i, states, rule, _) in hazards {
        if states != 1
            || !matches!(
                rule,
                "VALU_WRITE_VGPR_TO_DPP" | "VALU_WRITE_VGPR_TO_MFMA" | "SALU_WRITE_M0_TO_LDS_DMA"
            )
        {
            return Err(format!("unsupported packed leaf delay {rule}"));
        }
        gaps.insert(i);
    }
    let mut edits = Edits::new(code.len());
    for (i, op) in code.iter().enumerate() {
        if explicit_vm_lgkm_wait(op).is_some()
            && code
                .get(i + 1)
                .is_some_and(|next| next.mnemonic == "s_barrier")
        {
            edits.replace.insert(i, DRAIN.into());
        }
    }
    let mut waits = BTreeSet::new();
    for diag in waitcnt::verify_asm_waits(&listing.render(&edits), target) {
        let i = diag.instr_index.ok_or("inconclusive packed leaf waits")?;
        match code[i].mnemonic.as_str() {
            "v_min_f32" | "v_cmp_neq_f32" => {
                waits.insert(i);
            }
            // The caller drain may also cover reads in the shared suffix.
            // The final audit still checks every remaining use in the leaf.
            "v_pk_mul_f32" => {}
            _ => return Err(format!("uncovered packed leaf wait at {i}")),
        }
    }
    for block in cfg.block_cfg().blocks {
        let mut start = block.start;
        for i in block.start..block.end {
            let pinned = matches!(code[i].mnemonic.as_str(), "s_getpc_b64" | "s_setpc_b64");
            if pinned || listing.labels.contains_key(&i) {
                schedule(code, start..i, &gaps, &waits, &mut edits)?;
                start = i + usize::from(pinned);
            }
        }
        schedule(code, start..block.end, &gaps, &waits, &mut edits)?;
    }
    equiv_leaf::check_order(cfg, &edits.order, target)?;
    let out = listing.render(&edits);
    audit(&out, &flow::flow(&out)?, target)?;
    Ok(out)
}
