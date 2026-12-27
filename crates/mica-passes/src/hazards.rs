//! CDNA 3 / CDNA 4 manually inserted wait-state hazard model (AMD ISA Section 4.5).
//!
//! Covers:
//! 1. `SALU write M0 -> VMEM-to-LDS DMA / DS`: requires 1 wait state (`s_nop 0`).
//! 2. `s_setreg_* -> VALU / MFMA / s_getreg_* / s_setreg_*`: requires 2 wait states (`s_nop 1`).
//! 3. `VALU write VGPR -> *_dpp / MFMA` (2 states) or `readlane / readfirstlane` (1 state).
//! 4. `VALU write AGPR -> any AGPR consumer`: requires 2 wait states (`s_nop 1`).
//! 5. `VALU write SGPR/VCC -> VMEM/Scratch` (5 states) or `readlane/writelane` lane-select (4 states).
//! 6. `VALU write VCC/EXEC -> VALU read VCCZ/EXECZ` / `EXEC -> DPP` (5 states) / `EXEC -> permlane/readfirstlane` (4 states).
//! 7. `MFMA write VGPR/AGPR -> dependent VALU/DS/VMEM or MFMA`: requires target MFMA pass wait states.
//!
//! Insertion never reorders instructions; it inserts minimal `s_nop N` padding only where needed.

mod incremental;
mod mask;
pub use incremental::DynamicHazards;
pub(crate) use incremental::HazardModel;
use mask::RegMask;

use mica_ir::{Diag, DiagKind, Instr, Operand, Program, RegFile, Severity, Snapshot};
use mica_isa::{
    asm::{ParsedInstruction, ParsedOperand, RegFile as AsmRegFile},
    lookup_op,
    op::is_dpp_mnemonic,
    OpClass, OpSpec, Target,
};

const MAX_HAZARD_WINDOW: u32 = 24;
pub(super) const NO_MFMA_GAP: u8 = 16;

#[derive(Clone, Debug)]
pub(super) struct ProducerEvent {
    pub(super) kind: ProducerKind,
    pub(super) written: RegMask,
    pub(super) states_elapsed: u32,
    pub(super) producer_text: String,
    pub(super) producer_line: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProducerKind {
    SaluM0,
    SetReg,
    ValuVgpr,
    ValuAgpr,
    ValuSgpr,
    ValuVcc,
    ValuExec,
    Mfma(OpSpec, u8),
}

#[derive(Default)]
struct Site {
    events: Vec<ProducerEvent>,
    step: u32,
    mfma_passes: u32,
    padding: u32,
}

#[inline]
pub(super) fn step_backward_node(
    elapsed: u32,
    gap: u8,
    step: u32,
    mfma_passes: u32,
    padding: u32,
) -> (u32, u32, u8) {
    if mfma_passes > 0 {
        let stall = mfma_passes.saturating_sub(1).saturating_sub(u32::from(gap));
        let p_elapsed = elapsed.saturating_add(stall);
        let next_elapsed = p_elapsed.saturating_add(1).saturating_add(padding);
        let next_gap = padding.min(u32::from(NO_MFMA_GAP)) as u8;
        (p_elapsed, next_elapsed, next_gap)
    } else {
        let adv = step.saturating_add(padding);
        let next_elapsed = elapsed.saturating_add(adv);
        let next_gap = u32::from(gap)
            .saturating_add(adv)
            .min(u32::from(NO_MFMA_GAP)) as u8;
        (elapsed, next_elapsed, next_gap)
    }
}

// Each consumer index is used once per walk. A generation tag avoids clearing
// the whole CFG for each bounded producer search.
#[derive(Clone, Default)]
struct Visit {
    generation: Option<usize>,
    best: [u32; 17],
    elapsed: u32,
}

// Follow actual incoming edges with exact (elapsed, gap_to_next_mfma) Pareto tracking.
// Only the shortest separation from each producer matters, including loop backedges.
fn history(
    seen: &mut [Visit],
    sites: &[Site],
    preds: &[Vec<usize>],
    reachable: &[bool],
    i: usize,
) -> Vec<ProducerEvent> {
    let mut result = Vec::new();
    let mut work = vec![(i, 0u32, NO_MFMA_GAP)];
    let mut touched = Vec::new();
    while let Some((at, elapsed, gap)) = work.pop() {
        for &p in &preds[at] {
            if !reachable[p] {
                continue;
            }
            let entry = &mut seen[p];
            if entry.generation != Some(i) {
                *entry = Visit {
                    generation: Some(i),
                    best: [u32::MAX; 17],
                    elapsed: u32::MAX,
                };
                touched.push(p);
            }
            if entry.best[usize::from(gap)] <= elapsed {
                continue;
            }
            for cell in &mut entry.best[..=usize::from(gap)] {
                *cell = (*cell).min(elapsed);
            }
            let (p_elapsed, next_elapsed, next_gap) = step_backward_node(
                elapsed,
                gap,
                sites[p].step,
                sites[p].mfma_passes,
                sites[p].padding,
            );
            entry.elapsed = entry.elapsed.min(p_elapsed);
            if next_elapsed <= MAX_HAZARD_WINDOW {
                work.push((p, next_elapsed, next_gap));
            }
        }
    }
    touched.sort_unstable();
    for p in touched {
        let p_elapsed = seen[p].elapsed;
        for event in &sites[p].events {
            let mut event = event.clone();
            event.states_elapsed = p_elapsed;
            result.push(event);
        }
    }
    result
}

fn ir_needs(snap: &Snapshot, insert: bool) -> Vec<(usize, u32, &'static str, String)> {
    let prog = &snap.program;
    let mut sites: Vec<_> = prog
        .instrs
        .iter()
        .map(|ins| {
            if ins.is_label() {
                return Site::default();
            }
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let mut events = Vec::new();
            record_producer(
                &mut events,
                ins.source_line.map(|v| v as usize),
                &ins.mnemonic,
                spec,
                &ir_reg_sets(ins, spec).1,
                ins.render(&prog.values).trim(),
            );
            let (step, mfma_passes) = instruction_wait_states(ins, spec);
            Site {
                events,
                step,
                mfma_passes,
                padding: 0,
            }
        })
        .collect();
    let mut seen = vec![Visit::default(); sites.len()];
    let mut needs = Vec::new();
    for (i, ins) in prog.instrs.iter().enumerate() {
        if ins.is_label() || !snap.reachable[i] {
            continue;
        }
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let (reads, writes, ab, c) = ir_reg_sets(ins, spec);
        let lane_sel = ir_lane_select_mask(ins);
        if let Some((need, rule, prod)) = check_consumer_need(
            &history(&mut seen, &sites, &snap.preds, &snap.reachable, i),
            &ins.mnemonic,
            spec,
            prog.target,
            &reads,
            &writes,
            &lane_sel,
            &ab,
            &c,
        ) {
            if insert {
                sites[i].padding = need;
            }
            needs.push((i, need, rule, prod));
        }
    }
    needs
}

/// Check the physical register dependencies on every reachable path.
pub fn audit_hazards(snap: &Snapshot) -> Vec<Diag> {
    ir_needs(snap, false)
        .into_iter()
        .map(|(i, need, rule, prod)| {
            let ins = &snap.program.instrs[i];
            Diag {
                severity: Severity::Error,
                kind: DiagKind::Hazard,
                instr_index: Some(i),
                byte_offset: None,
                line: ins.source_line.map(|l| l as usize),
                instr_text: ins.render(&snap.program.values).trim().to_owned(),
                message: format!(
                    "{rule}: needs {need} more wait state(s) (`s_nop {}`) after `{prod}`",
                    need - 1
                ),
            }
        })
        .collect()
}

/// Pad consumers after their labels so incoming branches also execute the wait.
pub fn insert_hazards(snap: &Snapshot) -> (Program, usize) {
    let mut prog = snap.program.clone();
    let mut needs = ir_needs(snap, true).into_iter().peekable();
    let mut out_instrs = Vec::new();
    let mut inserted = 0;
    for (i, mut ins) in prog.instrs.drain(..).enumerate() {
        if let Some((_, need, rule, _)) = needs.next_if(|row| row.0 == i) {
            // Preserve any label on a non-empty instruction by placing it on the first nop
            // so incoming branches also execute the wait-state padding.
            let mut carry_label = ins.label.take();
            // `s_nop k` provides `k + 1` wait states (max single s_nop is 15 => 16 states).
            let mut rem = need;
            while rem > 0 {
                let take = rem.min(16);
                let mut nop = Instr::op(
                    "s_nop",
                    vec![],
                    vec![Operand::Int((take - 1) as i64)],
                    vec![],
                );
                nop.label = carry_label.take();
                nop.source_line = ins.source_line;
                nop.comment = Some(format!("hazard: {rule} ({take} wait state(s))"));
                out_instrs.push(nop);

                inserted += 1;
                rem -= take;
            }
        }

        out_instrs.push(ins);
    }
    prog.instrs = out_instrs;
    (prog, inserted)
}

/// Check physical assembly along resolved control-flow edges.
pub fn audit_asm_hazards(asm_text: &str) -> Vec<Diag> {
    audit_asm_hazards_for_target(asm_text, Target::Gfx942)
}

/// Check physical dependencies with the target's matrix wait rules.
pub fn audit_asm_hazards_for_target(asm_text: &str, target: Target) -> Vec<Diag> {
    let flow = match crate::flow::flow(asm_text) {
        Ok(f) => f,
        Err(msg) => {
            return vec![Diag {
                severity: Severity::Error,
                kind: DiagKind::DataflowError,
                instr_index: None,
                byte_offset: None,
                line: None,
                instr_text: String::new(),
                message: msg,
            }];
        }
    };
    audit_flow_hazards(&flow, target)
}

#[derive(Clone, Copy)]
struct ConsumerInfo {
    reads: RegMask,
    writes: RegMask,
    lane_sel: RegMask,
    ab: RegMask,
    c: RegMask,
    spec: Option<&'static OpSpec>,
}

/// Fast zero-string-allocation boolean hazard check for binary rewrite loops.
pub(crate) fn audit_flow_hazards_clean(flow: &crate::flow::Flow, target: Target) -> bool {
    let n = flow.instrs.len();
    let mut events_at: Vec<Vec<(ProducerKind, RegMask)>> = Vec::with_capacity(n);
    let mut steps: Vec<u32> = Vec::with_capacity(n);
    let mut mfma_passes: Vec<u32> = Vec::with_capacity(n);
    let mut consumers: Vec<ConsumerInfo> = Vec::with_capacity(n);

    for ins in &flow.instrs {
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let (reads, writes, ab, c) = asm_reg_sets(ins, spec);
        let lane_sel = asm_lane_select_mask(ins);
        let mut ev = Vec::new();
        record_producer_compact(&mut ev, &ins.mnemonic, spec, writes);
        events_at.push(ev);
        let (step, mpasses) = asm_wait_states(ins, spec);
        steps.push(step);
        mfma_passes.push(mpasses);
        consumers.push(ConsumerInfo {
            reads,
            writes,
            lane_sel,
            ab,
            c,
            spec,
        });
    }

    let mut work: Vec<(usize, u32, u8)> = Vec::with_capacity(32);
    let mut best_slot = vec![0usize; n];
    let mut best_gen = vec![0u32; n];
    let mut gen = 0u32;
    let mut touched: Vec<(usize, u32)> = Vec::with_capacity(32);
    let mut node_tables: Vec<[u32; 17]> = Vec::with_capacity(32);

    for i in 0..n {
        if !flow.reachable[i] {
            continue;
        }
        let ConsumerInfo {
            reads,
            writes,
            lane_sel,
            ab,
            c,
            spec,
        } = &consumers[i];
        let mnemonic = flow.instrs[i].mnemonic.as_str();
        gen = gen.wrapping_add(1);
        if gen == 0 {
            best_gen.fill(0);
            gen = 1;
        }
        work.clear();
        touched.clear();
        node_tables.clear();
        work.push((i, 0u32, NO_MFMA_GAP));
        while let Some((at, elapsed, gap)) = work.pop() {
            for &p in &flow.preds[at] {
                if !flow.reachable[p] {
                    continue;
                }
                let slot = if best_gen[p] == gen {
                    best_slot[p]
                } else {
                    let s = touched.len();
                    best_gen[p] = gen;
                    best_slot[p] = s;
                    touched.push((p, u32::MAX));
                    node_tables.push([u32::MAX; 17]);
                    s
                };
                if node_tables[slot][usize::from(gap)] <= elapsed {
                    continue;
                }
                for cell in &mut node_tables[slot][..=usize::from(gap)] {
                    *cell = (*cell).min(elapsed);
                }
                let (p_elapsed, next_elapsed, next_gap) =
                    step_backward_node(elapsed, gap, steps[p], mfma_passes[p], 0);
                touched[slot].1 = touched[slot].1.min(p_elapsed);
                if next_elapsed <= MAX_HAZARD_WINDOW {
                    work.push((p, next_elapsed, next_gap));
                }
            }
        }
        for &(p, p_elapsed) in &touched {
            for &(kind, written) in &events_at[p] {
                if producer_deficits(
                    kind, &written, p_elapsed, mnemonic, *spec, target, reads, writes, lane_sel,
                    ab, c,
                )
                .is_some()
                {
                    return false;
                }
            }
        }
    }
    true
}

/// Check physical dependencies directly on an already-constructed CFG flow.
pub(crate) fn audit_flow_hazards(flow: &crate::flow::Flow, target: Target) -> Vec<Diag> {
    let sites: Vec<_> = flow
        .instrs
        .iter()
        .map(|ins| {
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let mut events = Vec::new();
            record_producer(
                &mut events,
                Some(ins.line),
                &ins.mnemonic,
                spec,
                &asm_reg_sets(ins, spec).1,
                &ins.text,
            );
            let (step, mfma_passes) = asm_wait_states(ins, spec);
            Site {
                events,
                step,
                mfma_passes,
                padding: 0,
            }
        })
        .collect();
    let mut diags = Vec::new();
    let mut seen = vec![Visit::default(); sites.len()];
    for (instr_idx, ins) in flow.instrs.iter().enumerate() {
        if !flow.reachable[instr_idx] {
            continue;
        }
        let history = history(&mut seen, &sites, &flow.preds, &flow.reachable, instr_idx);
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let (reads, writes, is_mfma_ab, is_mfma_c) = asm_reg_sets(ins, spec);
        let lane_sel = asm_lane_select_mask(ins);
        if let Some((need, rule, prod_text)) = check_consumer_need(
            &history,
            &ins.mnemonic,
            spec,
            target,
            &reads,
            &writes,
            &lane_sel,
            &is_mfma_ab,
            &is_mfma_c,
        ) {
            diags.push(Diag {
                severity: Severity::Error,
                kind: DiagKind::Hazard,
                instr_index: Some(instr_idx),
                byte_offset: ins.byte_offset,
                line: Some(ins.line),
                instr_text: ins.text.clone(),
                message: format!(
                    "{rule}: needs {need} more wait state(s) (`s_nop {}`) after `{prod_text}`",
                    need - 1
                ),
            });
        }
    }
    diags
}

fn has_ascii_ci(hay: &str, needle: &[u8]) -> bool {
    hay.as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn mfma_accum_kind(mnem: &str) -> u8 {
    let m = mnem.trim();
    if m.get(..9)
        .is_some_and(|p| p.eq_ignore_ascii_case("v_smfmac_"))
    {
        return 4;
    }
    if has_ascii_ci(m, b"_f64_") {
        return 2;
    }
    if has_ascii_ci(m, b"_i32_") {
        return 3;
    }
    1
}

#[allow(clippy::too_many_arguments)]
pub(super) fn producer_deficits(
    kind: ProducerKind,
    written: &RegMask,
    states_elapsed: u32,
    mnemonic: &str,
    spec: Option<&OpSpec>,
    target: Target,
    reads: &RegMask,
    writes: &RegMask,
    lane_sel: &RegMask,
    mfma_ab: &RegMask,
    mfma_c: &RegMask,
) -> Option<(u32, &'static str)> {
    let check = |need: u32, rule: &'static str| -> Option<(u32, &'static str)> {
        (need > states_elapsed).then(|| (need - states_elapsed, rule))
    };
    let norm = mica_isa::op::normalize_mnemonic(mnemonic);
    match kind {
        ProducerKind::SaluM0 => {
            if spec.is_some_and(|s| s.reads_m0) {
                return check(1, "SALU_WRITE_M0_TO_LDS_DMA");
            }
        }
        ProducerKind::SetReg => {
            if spec.is_some_and(|s| matches!(s.class, OpClass::Valu | OpClass::Mfma))
                || norm.starts_with("s_getreg_")
                || is_setreg_mnemonic(mnemonic)
            {
                return check(2, "SETREG_TO_USE");
            }
        }
        ProducerKind::ValuVgpr => {
            let mut worst: Option<(u32, &'static str)> = None;
            let mut upd = |cand: Option<(u32, &'static str)>| {
                if let Some(c) = cand {
                    if worst.is_none_or(|w| c.0 > w.0) {
                        worst = Some(c);
                    }
                }
            };
            if matches!(norm, "v_readfirstlane_b32" | "v_readlane_b32")
                && reads.intersects_v(written)
            {
                upd(check(1, "VALU_WRITE_VGPR_TO_READLANE"));
            }
            if is_dpp_mnemonic(mnemonic) && reads.intersects_v(written) {
                upd(check(2, "VALU_WRITE_VGPR_TO_DPP"));
            }
            if spec.is_some_and(|s| s.is_mfma()) && reads.intersects_v(written) {
                upd(check(2, "VALU_WRITE_VGPR_TO_MFMA"));
            }
            return worst;
        }
        ProducerKind::ValuAgpr => {
            if reads.intersects_a(written) {
                let rule = if spec.is_some_and(|s| s.is_mfma()) {
                    "VALU_WRITE_AGPR_TO_MFMA"
                } else {
                    "VALU_WRITE_AGPR_TO_USE"
                };
                return check(2, rule);
            }
        }
        ProducerKind::ValuSgpr => {
            if spec.is_some_and(|s| {
                matches!(
                    s.class,
                    OpClass::VmemLoad
                        | OpClass::VmemStore
                        | OpClass::VmemLdsDma
                        | OpClass::ScratchLoad
                        | OpClass::ScratchStore
                )
            }) && reads.intersects_s(written)
            {
                return check(5, "VALU_WRITE_SGPR_TO_VMEM");
            }
            if matches!(norm, "v_readlane_b32" | "v_writelane_b32")
                && lane_sel.intersects_s(written)
            {
                return check(4, "VALU_WRITE_SGPR_TO_READLANE");
            }
        }
        ProducerKind::ValuVcc => {
            let mut worst: Option<(u32, &'static str)> = None;
            let mut upd = |cand: Option<(u32, &'static str)>| {
                if let Some(c) = cand {
                    if worst.is_none_or(|w| c.0 > w.0) {
                        worst = Some(c);
                    }
                }
            };
            if spec.is_some_and(|s| s.class == OpClass::Valu)
                && (reads.has_special(RegMask::VCCZ) || mnemonic.starts_with("v_div_fmas_"))
            {
                upd(check(5, "VALU_WRITE_VCC_TO_VCCZ"));
            }
            if spec.is_some_and(|s| {
                matches!(
                    s.class,
                    OpClass::VmemLoad
                        | OpClass::VmemStore
                        | OpClass::VmemLdsDma
                        | OpClass::ScratchLoad
                        | OpClass::ScratchStore
                )
            }) && reads.has_special(RegMask::VCC)
            {
                upd(check(5, "VALU_WRITE_VCC_TO_VMEM"));
            }
            if matches!(norm, "v_readlane_b32" | "v_writelane_b32")
                && lane_sel.has_special(RegMask::VCC)
            {
                upd(check(4, "VALU_WRITE_VCC_TO_READLANE"));
            }
            return worst;
        }
        ProducerKind::ValuExec => {
            let mut worst: Option<(u32, &'static str)> = None;
            let mut upd = |cand: Option<(u32, &'static str)>| {
                if let Some(c) = cand {
                    if worst.is_none_or(|w| c.0 > w.0) {
                        worst = Some(c);
                    }
                }
            };
            if spec.is_some_and(|s| s.class == OpClass::Valu) && reads.has_special(RegMask::EXECZ) {
                upd(check(5, "VALU_WRITE_EXEC_TO_EXECZ"));
            }
            if is_dpp_mnemonic(mnemonic) {
                upd(check(5, "VALU_WRITE_EXEC_TO_DPP"));
            }
            if norm.starts_with("v_permlane") || norm == "v_readfirstlane_b32" {
                upd(check(4, "VALU_WRITE_EXEC_TO_LANE"));
            }
            return worst;
        }
        ProducerKind::Mfma(matrix, prod_accum) => {
            let (valu, ab, c) = matrix.matrix_waits(target);
            if let Some(cspec) = spec.filter(|s| s.is_mfma()) {
                let mut worst: Option<(u32, &'static str)> = None;
                let mut upd = |cand: Option<(u32, &'static str)>| {
                    if let Some(cand) = cand {
                        if worst.is_none_or(|w| cand.0 > w.0) {
                            worst = Some(cand);
                        }
                    }
                };
                if mfma_ab.intersects(written) {
                    upd(check(ab, "MFMA_RAW_TO_MFMA_AB"));
                }
                let cons_accum = mfma_accum_kind(mnemonic);
                let same_c_chain = cspec.mfma_passes == matrix.mfma_passes
                    && cons_accum == prod_accum
                    && mfma_c == written;
                if !same_c_chain && mfma_c.intersects(written) {
                    upd(check(c, "MFMA_RAW_TO_MFMA_C"));
                }
                if writes.intersects(written)
                    && (matrix.mfma_passes > cspec.mfma_passes
                        || writes != written
                        || prod_accum != cons_accum)
                {
                    upd(check(c, "MFMA_WAW_TO_MFMA"));
                }
                return worst;
            } else {
                if reads.intersects(written) {
                    return check(valu, "MFMA_RAW_TO_VALU");
                }
                if writes.intersects(written) {
                    return check(valu, "MFMA_WAW_TO_VALU");
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_consumer_need(
    history: &[ProducerEvent],
    mnemonic: &str,
    spec: Option<&OpSpec>,
    target: Target,
    reads: &RegMask,
    writes: &RegMask,
    lane_sel: &RegMask,
    mfma_ab: &RegMask,
    mfma_c: &RegMask,
) -> Option<(u32, &'static str, String)> {
    let mut worst: Option<(u32, &'static str, String)> = None;
    for prod in history {
        if let Some((deficit, rule)) = producer_deficits(
            prod.kind,
            &prod.written,
            prod.states_elapsed,
            mnemonic,
            spec,
            target,
            reads,
            writes,
            lane_sel,
            mfma_ab,
            mfma_c,
        ) {
            if worst.as_ref().is_none_or(|(w, _, _)| deficit > *w) {
                let loc = match prod.producer_line {
                    Some(ln) => format!("{} (line {ln})", prod.producer_text),
                    None => prod.producer_text.clone(),
                };
                worst = Some((deficit, rule, loc));
            }
        }
    }
    worst
}

fn instruction_wait_states(ins: &Instr, spec: Option<&OpSpec>) -> (u32, u32) {
    if ins.mnemonic == "s_clause" {
        return (0, 0);
    }
    if ins.mnemonic == "s_nop" {
        let imm = ins
            .srcs
            .first()
            .and_then(|o| match o {
                Operand::Int(v) => Some((*v).clamp(0, 15) as u32),
                _ => None,
            })
            .unwrap_or(0);
        return (imm + 1, 0);
    }
    if let Some(s) = spec {
        if s.is_mfma() {
            return (1, u32::from(s.mfma_passes.max(1)));
        }
    }
    (1, 0)
}

pub(super) fn asm_wait_states(ins: &ParsedInstruction, spec: Option<&OpSpec>) -> (u32, u32) {
    if ins.mnemonic == "s_clause" {
        return (0, 0);
    }
    if ins.mnemonic == "s_nop" {
        let imm = ins
            .operands
            .first()
            .and_then(|o| match o {
                ParsedOperand::Int(v) => Some((*v).clamp(0, 15) as u32),
                _ => None,
            })
            .unwrap_or(0);
        return (imm + 1, 0);
    }
    if let Some(s) = spec {
        if s.is_mfma() {
            return (1, u32::from(s.mfma_passes.max(1)));
        }
    }
    (1, 0)
}

fn is_setreg_mnemonic(mnem: &str) -> bool {
    mnem.trim()
        .get(..9)
        .is_some_and(|p| p.eq_ignore_ascii_case("s_setreg_"))
}

fn ir_lane_select_mask(ins: &Instr) -> RegMask {
    let mut m = RegMask::default();
    if matches!(
        mica_isa::op::normalize_mnemonic(&ins.mnemonic),
        "v_readlane_b32" | "v_writelane_b32"
    ) {
        if let Some(op) = ins.srcs.get(1) {
            add_ir_op(op, &mut m);
        }
    }
    m
}

pub(super) fn asm_lane_select_mask(ins: &ParsedInstruction) -> RegMask {
    let mut m = RegMask::default();
    if matches!(
        mica_isa::op::normalize_mnemonic(&ins.mnemonic),
        "v_readlane_b32" | "v_writelane_b32"
    ) {
        if let Some(op) = ins.operands.get(2) {
            add_asm_op(op, &mut m);
        }
    }
    m
}

pub(super) fn record_producer_compact(
    out: &mut Vec<(ProducerKind, RegMask)>,
    mnemonic: &str,
    spec: Option<&OpSpec>,
    writes: RegMask,
) {
    let Some(s) = spec else { return };
    if is_setreg_mnemonic(mnemonic) {
        out.push((ProducerKind::SetReg, writes));
    }
    match s.class {
        OpClass::Salu if writes.has_special(RegMask::M0) => {
            out.push((ProducerKind::SaluM0, writes))
        }
        OpClass::Mfma => out.push((ProducerKind::Mfma(*s, mfma_accum_kind(mnemonic)), writes)),
        OpClass::Valu => {
            if writes.has_special(RegMask::VCC) {
                out.push((ProducerKind::ValuVcc, writes));
            }
            if writes.has_special(RegMask::EXEC) {
                out.push((ProducerKind::ValuExec, writes));
            }
            if writes.has_any_v() {
                out.push((ProducerKind::ValuVgpr, writes));
            }
            if writes.has_any_a() {
                out.push((ProducerKind::ValuAgpr, writes));
            }
            if writes.has_any_s() {
                out.push((ProducerKind::ValuSgpr, writes));
            }
        }
        _ => {}
    }
}

pub(super) fn record_producer(
    history: &mut Vec<ProducerEvent>,
    line: Option<usize>,
    mnemonic: &str,
    spec: Option<&OpSpec>,
    writes: &RegMask,
    text: &str,
) {
    let Some(s) = spec else { return };
    let mut push = |kind| {
        history.push(ProducerEvent {
            kind,
            written: *writes,
            states_elapsed: 0,
            producer_text: text.to_owned(),
            producer_line: line,
        })
    };
    if is_setreg_mnemonic(mnemonic) {
        push(ProducerKind::SetReg);
    }
    match s.class {
        OpClass::Salu if writes.has_special(RegMask::M0) => push(ProducerKind::SaluM0),
        OpClass::Mfma => push(ProducerKind::Mfma(*s, mfma_accum_kind(mnemonic))),
        OpClass::Valu => {
            if writes.has_special(RegMask::VCC) {
                push(ProducerKind::ValuVcc)
            }
            if writes.has_special(RegMask::EXEC) {
                push(ProducerKind::ValuExec)
            }
            if writes.has_any_v() {
                push(ProducerKind::ValuVgpr)
            }
            if writes.has_any_a() {
                push(ProducerKind::ValuAgpr)
            }
            if writes.has_any_s() {
                push(ProducerKind::ValuSgpr)
            }
        }
        _ => {}
    }
}

fn ir_reg_sets(ins: &Instr, spec: Option<&OpSpec>) -> (RegMask, RegMask, RegMask, RegMask) {
    let mut reads = RegMask::default();
    let mut writes = RegMask::default();
    let mut mfma_ab = RegMask::default();
    let mut mfma_c = RegMask::default();
    let mnem = ins.mnemonic.as_str();
    let is_rmw = crate::operands::ir_reads_dst(ins);

    for op in crate::operands::ir_writes(ins) {
        add_ir_op(op, &mut writes);
        if is_rmw {
            add_ir_op(op, &mut reads);
        }
    }
    if mica_isa::facts::writes_implicit_exec(mnem) {
        writes.insert_special(RegMask::EXEC);
    }
    if (mnem.starts_with("v_cmp_") && ins.dsts.is_empty())
        || ((mica_isa::facts::is_vop_carry_out(mnem) || mica_isa::facts::is_vop_carry_in_out(mnem))
            && ins.dsts.len() == 1)
    {
        writes.insert_special(RegMask::VCC);
    }
    if spec.is_some_and(|s| s.is_mfma()) {
        let is_smfmac = mnem.starts_with("v_smfmac_");
        if is_smfmac {
            for op in crate::operands::ir_writes(ins) {
                add_ir_op(op, &mut mfma_c);
            }
        }
        for (i, op) in ins.srcs.iter().enumerate() {
            add_ir_op(op, &mut reads);
            if !is_smfmac && i == 2 {
                add_ir_op(op, &mut mfma_c);
            } else {
                add_ir_op(op, &mut mfma_ab);
            }
        }
    } else {
        for op in &ins.srcs {
            add_ir_op(op, &mut reads);
        }
    }
    (reads, writes, mfma_ab, mfma_c)
}

fn add_named_special(name: &str, out: &mut RegMask) {
    if name.eq_ignore_ascii_case("m0") {
        out.insert_special(RegMask::M0);
    } else if name.eq_ignore_ascii_case("vcc")
        || name.eq_ignore_ascii_case("vcc_lo")
        || name.eq_ignore_ascii_case("vcc_hi")
    {
        out.insert_special(RegMask::VCC);
    } else if name.eq_ignore_ascii_case("exec")
        || name.eq_ignore_ascii_case("exec_lo")
        || name.eq_ignore_ascii_case("exec_hi")
    {
        out.insert_special(RegMask::EXEC);
    } else if name.eq_ignore_ascii_case("vccz") || name.eq_ignore_ascii_case("src_vccz") {
        out.insert_special(RegMask::VCCZ);
    } else if name.eq_ignore_ascii_case("execz") || name.eq_ignore_ascii_case("src_execz") {
        out.insert_special(RegMask::EXECZ);
    }
}

fn add_ir_op(op: &Operand, out: &mut RegMask) {
    match op {
        Operand::Phys { file, start, count } => {
            for k in 0..*count {
                out.insert_phys(*file, start + k);
            }
        }
        Operand::Named(n) => add_named_special(n, out),
        _ => {}
    }
}

pub(crate) fn asm_reg_sets(
    ins: &ParsedInstruction,
    spec: Option<&OpSpec>,
) -> (RegMask, RegMask, RegMask, RegMask) {
    let mut reads = RegMask::default();
    let mut writes = RegMask::default();
    let mut mfma_ab = RegMask::default();
    let mut mfma_c = RegMask::default();
    let mnem = ins.mnemonic.as_str();

    let class = spec.map(|s| s.class);
    let is_smfmac = mnem.starts_with("v_smfmac_");
    crate::operands::asm_accesses(ins, class, |i, op, read, write| {
        if read {
            add_asm_op(op, &mut reads);
            if class == Some(OpClass::Mfma) {
                let is_c = if is_smfmac { i == 0 } else { i == 0 || i == 3 };
                add_asm_op(op, if is_c { &mut mfma_c } else { &mut mfma_ab });
            }
        }
        if write {
            add_asm_op(op, &mut writes);
        }
    });
    if mica_isa::facts::writes_implicit_exec(mnem) {
        writes.insert_special(RegMask::EXEC);
    }
    if mica_isa::facts::writes_implicit_vcc(mnem, ins.operands.len()) {
        writes.insert_special(RegMask::VCC);
    }

    (reads, writes, mfma_ab, mfma_c)
}

fn add_asm_op(op: &ParsedOperand, out: &mut RegMask) {
    match op {
        ParsedOperand::Reg { file, start, count } => {
            let rf = match file {
                AsmRegFile::V => RegFile::V,
                AsmRegFile::S => RegFile::S,
                AsmRegFile::A => RegFile::A,
            };
            for k in 0..*count {
                out.insert_phys(rf, start + k);
            }
        }
        ParsedOperand::Named(n) => add_named_special(n, out),
        _ => {}
    }
}
