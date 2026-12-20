//! CDNA 3 / CDNA 4 manually inserted wait-state hazard model (AMD ISA Section 4.5).
//!
//! Covers:
//! 1. `SALU write M0 -> VMEM-to-LDS DMA`: requires 1 wait state (`s_nop 0`).
//! 2. `VALU write VGPR -> *_dpp read same VGPR`: requires 2 wait states (`s_nop 1`).
//! 3. `VALU write VGPR -> MFMA read VGPR`: requires 2 wait states (`s_nop 1`).
//! 4. `MFMA write VGPR/AGPR -> dependent VALU/DS/VMEM or MFMA`: requires target MFMA pass wait states.
//! 5. VALU write to a VGPR consumed by readlane or readfirstlane (1 wait state).
//! 6. `VALU write VCC -> s_cbranch_vccz/nz` (1 wait state) and `VALU write EXEC -> s_cbranch_execz/nz` (4 wait states).
//!
//! Insertion never reorders instructions; it inserts minimal `s_nop N` padding only where needed.

use std::collections::HashSet;

use mica_ir::{Diag, DiagKind, Instr, Operand, Program, RegFile, Severity, Snapshot};
use mica_isa::{
    asm::{ParsedInstruction, ParsedOperand, RegFile as AsmRegFile},
    lookup_op,
    op::is_dpp_mnemonic,
    OpClass, OpSpec, Target,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RegKey {
    Phys(RegFile, u16),
    M0,
    Vcc,
    Exec,
}

#[derive(Clone, Debug)]
struct ProducerEvent {
    kind: ProducerKind,
    written: HashSet<RegKey>,
    states_elapsed: u32,
    producer_text: String,
    producer_line: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProducerKind {
    SaluM0,
    ValuVgpr,
    ValuVcc,
    ValuExec,
    Mfma(OpSpec),
}

#[derive(Default)]
struct Site {
    events: Vec<ProducerEvent>,
    step: u32,
    barrier: bool,
    padding: u32,
}

// Follow actual incoming edges. Only the shortest separation from each
// producer matters, including dependencies carried over a loop backedge.
fn history(
    sites: &[Site],
    preds: &[Vec<usize>],
    reachable: &[bool],
    i: usize,
) -> Vec<ProducerEvent> {
    let mut result = Vec::new();
    let mut work = vec![(i, 0u32)];
    let mut best = std::collections::HashMap::new();
    while let Some((at, elapsed)) = work.pop() {
        for &p in &preds[at] {
            if !reachable[p] || sites[p].barrier || best.get(&p).is_some_and(|&v| v <= elapsed) {
                continue;
            }
            best.insert(p, elapsed);
            let next = elapsed + sites[p].step + sites[p].padding;
            if next <= 16 {
                work.push((p, next));
            }
        }
    }
    let mut rows: Vec<_> = best.into_iter().collect();
    rows.sort_unstable();
    for (p, elapsed) in rows {
        for event in &sites[p].events {
            let mut event = event.clone();
            event.states_elapsed = elapsed;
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
                spec,
                &ir_reg_sets(ins, spec).1,
                ins.render(&prog.values).trim(),
            );
            Site {
                events,
                step: instruction_wait_states(ins, spec),
                barrier: spec.is_some_and(|s| s.class == OpClass::Barrier),
                padding: 0,
            }
        })
        .collect();
    let mut needs = Vec::new();
    for (i, ins) in prog.instrs.iter().enumerate() {
        if ins.is_label() || !snap.reachable[i] {
            continue;
        }
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let (reads, _, ab, c) = ir_reg_sets(ins, spec);
        if let Some((need, rule, prod)) = check_consumer_need(
            &history(&sites, &snap.preds, &snap.reachable, i),
            &ins.mnemonic,
            spec,
            prog.target,
            &reads,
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
    for (i, ins) in prog.instrs.drain(..).enumerate() {
        if let Some((_, need, rule, _)) = needs.next_if(|row| row.0 == i) {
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
    let Ok(flow) = crate::flow::flow(asm_text) else {
        return Vec::new();
    };
    audit_flow_hazards(&flow, target)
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
                spec,
                &asm_reg_sets(ins, spec).1,
                &ins.text,
            );
            Site {
                events,
                step: asm_wait_states(ins, spec),
                barrier: spec.is_some_and(|s| s.class == OpClass::Barrier),
                padding: 0,
            }
        })
        .collect();
    let mut diags = Vec::new();
    for (instr_idx, ins) in flow.instrs.iter().enumerate() {
        if !flow.reachable[instr_idx] {
            continue;
        }
        let history = history(&sites, &flow.preds, &flow.reachable, instr_idx);
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let (reads, _, is_mfma_ab, is_mfma_c) = asm_reg_sets(ins, spec);
        if let Some((need, rule, prod_text)) = check_consumer_need(
            &history,
            &ins.mnemonic,
            spec,
            target,
            &reads,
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

/// Incremental wait-state hazard model for fast local `s_nop` deletion/shrinking checks.
pub(crate) struct HazardModel<'a> {
    flow: &'a crate::flow::Flow,
    sites: Vec<Site>,
    consumers: Vec<(HashSet<RegKey>, HashSet<RegKey>, HashSet<RegKey>)>,
    specs: Vec<Option<&'static OpSpec>>,
}

impl<'a> HazardModel<'a> {
    pub(crate) fn new(flow: &'a crate::flow::Flow) -> Self {
        let mut sites = Vec::with_capacity(flow.instrs.len());
        let mut consumers = Vec::with_capacity(flow.instrs.len());
        let mut specs = Vec::with_capacity(flow.instrs.len());
        for ins in &flow.instrs {
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let (reads, writes, ab, c) = asm_reg_sets(ins, spec);
            let mut events = Vec::new();
            record_producer(&mut events, Some(ins.line), spec, &writes, &ins.text);
            sites.push(Site {
                events,
                step: asm_wait_states(ins, spec),
                barrier: spec.is_some_and(|s| s.class == OpClass::Barrier),
                padding: 0,
            });
            consumers.push((reads, ab, c));
            specs.push(spec);
        }
        Self {
            flow,
            sites,
            consumers,
            specs,
        }
    }

    pub(crate) fn set_step(&mut self, idx: usize, step: u32) {
        self.sites[idx].step = step;
    }

    /// Returns true if all reachable consumers within 16 wait states after `idx` remain clean.
    pub(crate) fn check_local_window(&self, idx: usize, target: Target) -> bool {
        if !self.flow.reachable[idx] {
            return true;
        }
        let mut work = vec![(idx, 0u32)];
        let mut best = std::collections::HashMap::<usize, u32>::new();
        while let Some((at, elapsed)) = work.pop() {
            if self.sites[at].barrier {
                continue;
            }
            let next_elapsed = elapsed + self.sites[at].step + self.sites[at].padding;
            if next_elapsed > 16 {
                continue;
            }
            for &succ in &self.flow.succs[at] {
                if !self.flow.reachable[succ] || best.get(&succ).is_some_and(|&v| v <= next_elapsed)
                {
                    continue;
                }
                best.insert(succ, next_elapsed);
                work.push((succ, next_elapsed));
            }
        }
        for consumer in best.into_keys() {
            if self.sites[consumer].barrier {
                continue;
            }
            let hist = history(
                &self.sites,
                &self.flow.preds,
                &self.flow.reachable,
                consumer,
            );
            let (reads, ab, c) = &self.consumers[consumer];
            if check_consumer_need(
                &hist,
                &self.flow.instrs[consumer].mnemonic,
                self.specs[consumer],
                target,
                reads,
                ab,
                c,
            )
            .is_some()
            {
                return false;
            }
        }
        true
    }
}

/// Manual wait-state rules evaluated along one executed wave path.
#[derive(Default)]
pub struct DynamicHazards(Vec<ProducerEvent>);

impl DynamicHazards {
    /// Return the most restrictive dependency and missing wait states.
    pub fn issue(
        &mut self,
        target: Target,
        ins: &ParsedInstruction,
    ) -> Option<(&'static str, u32)> {
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        if spec.is_some_and(|s| s.class == OpClass::Barrier) {
            self.0.clear();
            return None;
        }
        let (reads, writes, ab, c) = asm_reg_sets(ins, spec);
        let hazard = check_consumer_need(&self.0, &ins.mnemonic, spec, target, &reads, &ab, &c);
        let step = asm_wait_states(ins, spec);
        self.0.retain_mut(|e| {
            e.states_elapsed += step;
            e.states_elapsed <= 16
        });
        record_producer(&mut self.0, Some(ins.line), spec, &writes, &ins.text);
        hazard.map(|(n, rule, _)| (rule, n))
    }
}

fn check_consumer_need(
    history: &[ProducerEvent],
    mnemonic: &str,
    spec: Option<&OpSpec>,
    target: Target,
    reads: &HashSet<RegKey>,
    mfma_ab: &HashSet<RegKey>,
    mfma_c: &HashSet<RegKey>,
) -> Option<(u32, &'static str, String)> {
    let mut worst: Option<(u32, &'static str, String)> = None;
    let mut consider = |need: u32, rule: &'static str, prod: &ProducerEvent| {
        if need > prod.states_elapsed {
            let deficit = need - prod.states_elapsed;
            if worst.as_ref().is_none_or(|(w, _, _)| deficit > *w) {
                let loc = match prod.producer_line {
                    Some(ln) => format!("{} (line {ln})", prod.producer_text),
                    None => prod.producer_text.clone(),
                };
                worst = Some((deficit, rule, loc));
            }
        }
    };

    for prod in history {
        match prod.kind {
            ProducerKind::SaluM0 => {
                if spec.is_some_and(|s| s.reads_m0) {
                    consider(1, "SALU_WRITE_M0_TO_LDS_DMA", prod);
                }
            }
            ProducerKind::ValuVgpr => {
                if matches!(
                    mica_isa::op::normalize_mnemonic(mnemonic),
                    "v_readfirstlane_b32" | "v_readlane_b32"
                ) && reads.iter().any(|r| prod.written.contains(r))
                {
                    consider(1, "VALU_WRITE_VGPR_TO_READLANE", prod);
                }
                if is_dpp_mnemonic(mnemonic) && reads.iter().any(|r| prod.written.contains(r)) {
                    consider(2, "VALU_WRITE_VGPR_TO_DPP", prod);
                }
                if spec.is_some_and(|s| s.is_mfma())
                    && reads.iter().any(|r| {
                        matches!(r, RegKey::Phys(RegFile::V, _)) && prod.written.contains(r)
                    })
                {
                    consider(2, "VALU_WRITE_VGPR_TO_MFMA", prod);
                }
            }
            ProducerKind::ValuVcc => {
                if matches!(mnemonic, "s_cbranch_vccz" | "s_cbranch_vccnz") {
                    consider(1, "VALU_WRITE_VCC_TO_BRANCH", prod);
                }
            }
            ProducerKind::ValuExec => {
                if matches!(mnemonic, "s_cbranch_execz" | "s_cbranch_execnz") {
                    consider(4, "VALU_WRITE_EXEC_TO_BRANCH", prod);
                }
            }
            ProducerKind::Mfma(matrix) => {
                let (valu, ab, c) = matrix.matrix_waits(target);
                if let Some(cspec) = spec.filter(|s| s.is_mfma()) {
                    if mfma_ab.iter().any(|r| prod.written.contains(r)) {
                        consider(ab, "MFMA_RAW_TO_MFMA_AB", prod);
                    }
                    // Forwarding requires the entire accumulator range to match.
                    if (cspec.mfma_passes != matrix.mfma_passes || mfma_c != &prod.written)
                        && mfma_c.iter().any(|r| prod.written.contains(r))
                    {
                        consider(c, "MFMA_RAW_TO_MFMA_C", prod);
                    }
                } else if reads.iter().any(|r| prod.written.contains(r)) {
                    consider(valu, "MFMA_RAW_TO_VALU", prod);
                }
            }
        }
    }
    worst
}

fn instruction_wait_states(ins: &Instr, spec: Option<&OpSpec>) -> u32 {
    if ins.mnemonic == "s_nop" {
        let imm = ins
            .srcs
            .first()
            .and_then(|o| match o {
                Operand::Int(v) => Some((*v).clamp(0, 15) as u32),
                _ => None,
            })
            .unwrap_or(0);
        return imm + 1;
    }
    if let Some(s) = spec {
        if s.is_mfma() {
            return u32::from(s.mfma_passes.max(1));
        }
    }
    1
}

fn asm_wait_states(ins: &ParsedInstruction, spec: Option<&OpSpec>) -> u32 {
    if ins.mnemonic == "s_nop" {
        let imm = ins
            .operands
            .first()
            .and_then(|o| match o {
                ParsedOperand::Int(v) => Some((*v).clamp(0, 15) as u32),
                _ => None,
            })
            .unwrap_or(0);
        return imm + 1;
    }
    if let Some(s) = spec {
        if s.is_mfma() {
            return u32::from(s.mfma_passes.max(1));
        }
    }
    1
}

fn record_producer(
    history: &mut Vec<ProducerEvent>,
    line: Option<usize>,
    spec: Option<&OpSpec>,
    writes: &HashSet<RegKey>,
    text: &str,
) {
    let Some(s) = spec else { return };
    let mut push = |kind| {
        history.push(ProducerEvent {
            kind,
            written: writes.clone(),
            states_elapsed: 0,
            producer_text: text.to_owned(),
            producer_line: line,
        })
    };
    match s.class {
        OpClass::Salu if writes.contains(&RegKey::M0) => push(ProducerKind::SaluM0),
        OpClass::Mfma => push(ProducerKind::Mfma(*s)),
        OpClass::Valu => {
            if writes.contains(&RegKey::Vcc) {
                push(ProducerKind::ValuVcc)
            }
            if writes.contains(&RegKey::Exec) {
                push(ProducerKind::ValuExec)
            }
            if writes
                .iter()
                .any(|k| matches!(k, RegKey::Phys(RegFile::V, _)))
            {
                push(ProducerKind::ValuVgpr)
            }
        }
        _ => {}
    }
}

fn ir_reg_sets(
    ins: &Instr,
    spec: Option<&OpSpec>,
) -> (
    HashSet<RegKey>,
    HashSet<RegKey>,
    HashSet<RegKey>,
    HashSet<RegKey>,
) {
    let mut reads = HashSet::new();
    let mut writes = HashSet::new();
    let mut mfma_ab = HashSet::new();
    let mut mfma_c = HashSet::new();

    for op in &ins.dsts {
        add_ir_op(op, &mut writes);
    }
    if spec.is_some_and(|s| s.is_mfma()) {
        for (i, op) in ins.srcs.iter().enumerate() {
            add_ir_op(op, &mut reads);
            if i != 2 {
                add_ir_op(op, &mut mfma_ab);
            } else {
                add_ir_op(op, &mut mfma_c);
            }
        }
    } else {
        for op in &ins.srcs {
            add_ir_op(op, &mut reads);
        }
    }
    (reads, writes, mfma_ab, mfma_c)
}

fn add_ir_op(op: &Operand, out: &mut HashSet<RegKey>) {
    match op {
        Operand::Phys { file, start, count } => {
            for k in 0..*count {
                out.insert(RegKey::Phys(*file, start + k));
            }
        }
        Operand::Named(n) => match n.as_str() {
            "m0" => {
                out.insert(RegKey::M0);
            }
            "vcc" | "vcc_lo" | "vcc_hi" => {
                out.insert(RegKey::Vcc);
            }
            "exec" | "exec_lo" | "exec_hi" => {
                out.insert(RegKey::Exec);
            }
            _ => {}
        },
        _ => {}
    }
}

fn asm_reg_sets(
    ins: &ParsedInstruction,
    spec: Option<&OpSpec>,
) -> (
    HashSet<RegKey>,
    HashSet<RegKey>,
    HashSet<RegKey>,
    HashSet<RegKey>,
) {
    let mut reads = HashSet::new();
    let mut writes = HashSet::new();
    let mut mfma_ab = HashSet::new();
    let mut mfma_c = HashSet::new();

    match spec.map(|s| s.class) {
        Some(
            OpClass::VmemStore | OpClass::DsWrite | OpClass::ScratchStore | OpClass::VmemLdsDma,
        ) => {
            for op in &ins.operands {
                add_asm_op(op, &mut reads);
            }
        }
        Some(OpClass::Mfma) => {
            if let Some(op0) = ins.operands.first() {
                add_asm_op(op0, &mut writes);
            }
            for (i, op) in ins.operands.iter().skip(1).enumerate() {
                add_asm_op(op, &mut reads);
                if i != 2 {
                    add_asm_op(op, &mut mfma_ab);
                } else {
                    add_asm_op(op, &mut mfma_c);
                }
            }
        }
        Some(
            OpClass::Branch | OpClass::Wait | OpClass::Barrier | OpClass::Nop | OpClass::Endpgm,
        ) => {}
        _ => {
            if let Some(op0) = ins.operands.first() {
                add_asm_op(op0, &mut writes);
            }
            for op in ins.operands.iter().skip(1) {
                add_asm_op(op, &mut reads);
            }
        }
    }

    (reads, writes, mfma_ab, mfma_c)
}

fn add_asm_op(op: &ParsedOperand, out: &mut HashSet<RegKey>) {
    match op {
        ParsedOperand::Reg { file, start, count } => {
            let rf = match file {
                AsmRegFile::V => RegFile::V,
                AsmRegFile::S => RegFile::S,
                AsmRegFile::A => RegFile::A,
            };
            for k in 0..*count {
                out.insert(RegKey::Phys(rf, start + k));
            }
        }
        ParsedOperand::Named(n) => match n.as_str() {
            "m0" => {
                out.insert(RegKey::M0);
            }
            "vcc" | "vcc_lo" | "vcc_hi" => {
                out.insert(RegKey::Vcc);
            }
            "exec" | "exec_lo" | "exec_hi" => {
                out.insert(RegKey::Exec);
            }
            _ => {}
        },
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_missing_nop_after_m0_write_before_lds_dma() {
        let bad = r#"
            s_mov_b32 m0, s12
            buffer_load_dwordx4 v4, s[8:11], 0 offen lds
            s_endpgm
        "#;
        let diags = audit_asm_hazards(bad);
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].kind, DiagKind::Hazard);
        assert!(diags[0].message.contains("SALU_WRITE_M0_TO_LDS_DMA"));

        let good = r#"
            s_mov_b32 m0, s12
            s_nop 0
            buffer_load_dwordx4 v4, s[8:11], 0 offen lds
            s_endpgm
        "#;
        assert!(audit_asm_hazards(good).is_empty());
    }

    #[test]
    fn catches_dpp_two_wait_state_hazard() {
        let bad = r#"
            v_add_u32 v10, v1, v2
            v_mov_b32_dpp v11, v10 row_newbcast:0
            s_endpgm
        "#;
        let diags = audit_asm_hazards(bad);
        assert_eq!(diags.len(), 1);
        assert!(diags[0].message.contains("VALU_WRITE_VGPR_TO_DPP"));
        let mut dynamic = DynamicHazards::default();
        let path = crate::flow::flow(bad).unwrap();
        assert_eq!(dynamic.issue(Target::Gfx942, &path.instrs[0]), None);
        assert_eq!(
            dynamic.issue(Target::Gfx942, &path.instrs[1]),
            Some(("VALU_WRITE_VGPR_TO_DPP", 2))
        );
        assert!(crate::flow::flow("s_setpc_b64 vcc").is_err());
    }

    #[test]
    fn catches_valu_to_mfma_two_wait_state_hazard() {
        for (gap, expected_need) in [("", Some(2)), ("s_nop 0\n", Some(1)), ("s_nop 1\n", None)] {
            let asm = format!(
                "v_mov_b32 v1, v0\n{gap}v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0\ns_endpgm"
            );
            let diags = audit_asm_hazards_for_target(&asm, Target::Gfx942);
            let path = crate::flow::flow(&asm).unwrap();
            let mut dynamic = DynamicHazards::default();
            let mut dyn_hit = None;
            for ins in &path.instrs {
                if let Some(hit) = dynamic.issue(Target::Gfx942, ins) {
                    dyn_hit = Some(hit);
                }
            }
            match expected_need {
                Some(need) => {
                    assert_eq!(diags.len(), 1, "{asm}");
                    assert!(diags[0].message.contains("VALU_WRITE_VGPR_TO_MFMA"));
                    assert_eq!(dyn_hit, Some(("VALU_WRITE_VGPR_TO_MFMA", need)));
                }
                None => {
                    assert!(diags.is_empty(), "{diags:?}");
                    assert_eq!(dyn_hit, None);
                }
            }
        }
    }

    #[test]
    fn enforces_cdna3_and_cdna4_mfma_raw_wait_states() {
        for (target, valu4, ab4, c4, valu8) in [
            (Target::Gfx942, 7u32, 7u32, 5u32, 11u32),
            (Target::Gfx950, 8u32, 8u32, 6u32, 12u32),
        ] {
            let cases = [
                (
                    "v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0",
                    "v_accvgpr_read v2, a0",
                    valu4,
                    "MFMA_RAW_TO_VALU",
                ),
                (
                    "v_mfma_f32_16x16x16_bf16 v[4:7], v[0:1], v[0:1], 0",
                    "v_mfma_f32_16x16x16_bf16 a[0:3], v[4:5], v[0:1], 0",
                    ab4,
                    "MFMA_RAW_TO_MFMA_AB",
                ),
                (
                    "v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0",
                    "v_mfma_f32_32x32x8_bf16 a[0:15], v[0:1], v[0:1], a[0:15]",
                    c4,
                    "MFMA_RAW_TO_MFMA_C",
                ),
                (
                    "v_mfma_f32_32x32x8_bf16 a[0:15], v[0:1], v[0:1], 0",
                    "v_accvgpr_read v2, a0",
                    valu8,
                    "MFMA_RAW_TO_VALU",
                ),
            ];
            for (prod, cons, req, rule) in cases {
                let tight = format!("{prod}\ns_nop {}\n{cons}\ns_endpgm", req - 2);
                let diags = audit_asm_hazards_for_target(&tight, target);
                assert_eq!(diags.len(), 1, "{target:?} {rule}: {diags:?}");
                assert!(
                    diags[0].message.contains(rule) && diags[0].message.contains("needs 1 more"),
                    "{target:?} {rule}: {}",
                    diags[0].message
                );
                let clean = format!("{prod}\ns_nop {}\n{cons}\ns_endpgm", req - 1);
                assert!(
                    audit_asm_hazards_for_target(&clean, target).is_empty(),
                    "{target:?} {rule} should be clean with {req} states"
                );
            }
        }
    }
}
