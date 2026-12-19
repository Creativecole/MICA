//! CFG dataflow for `s_waitcnt` lowering and physical assembly verification.
//!
//! Architectural separation: [`lower_waits`] lowers high-level [`WaitTarget`] directives in
//! virtual IR using CFG queue tracking, whereas [`verify_asm_waits`] parses rendered AMDGCN
//! assembly text using its own physical register state.

use std::collections::HashSet;

use mica_ir::{Diag, DiagKind, Instr, InstrMod, Program, Severity, Snapshot, ValId, WaitTarget};
use mica_isa::{
    asm::{ParsedInstruction, ParsedOperand, RegFile as AsmRegFile},
    lookup_op, OpClass, Target, WaitQueue,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum PendingTag {
    Value(ValId),
    LdsRegion(String),
    Anonymous,
}

// Age is a lower bound across paths. Two mutually exclusive loads can both
// have age zero. Counting the union as a FIFO would permit an early read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Pending {
    tag: PendingTag,
    younger: usize,
    unordered: bool,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct QueueState {
    vm: Vec<Pending>,
    lgkm: Vec<Pending>,
}

impl QueueState {
    fn join_with(&mut self, other: &Self) {
        for (dst, src) in [(&mut self.vm, &other.vm), (&mut self.lgkm, &other.lgkm)] {
            for op in src {
                if let Some(old) = dst.iter_mut().find(|v| v.tag == op.tag) {
                    old.younger = old.younger.min(op.younger);
                    old.unordered |= op.unordered;
                } else {
                    dst.push(op.clone());
                }
            }
        }
    }
    fn drain_vm(&mut self, keep: usize) {
        self.vm.retain(|x| x.younger < keep);
    }
    fn drain_lgkm(&mut self, keep: usize) {
        self.lgkm.retain(|x| x.younger < keep);
    }
}

/// Lowers every [`WaitTarget`] directive in `snap` into a conservative `s_waitcnt` instruction.
pub fn lower_waits(snap: &Snapshot) -> Result<Program, Diag> {
    let prog = &snap.program;
    let n = prog.instrs.len();
    let max_vm = usize::from(prog.target.spec().max_vmcnt);
    let max_lgkm = usize::from(prog.target.spec().max_lgkmcnt);

    let mut out_state: Vec<QueueState> = vec![QueueState::default(); n];
    let mut resolved_waits: Vec<Option<(Option<u8>, Option<u8>)>> = vec![None; n];

    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters <= n.saturating_add(64) {
        changed = false;
        iters += 1;
        for i in 0..n {
            if !snap.reachable[i] {
                continue;
            }
            let mut st = QueueState::default();
            for &p in &snap.preds[i] {
                if snap.reachable[p] {
                    st.join_with(&out_state[p]);
                }
            }

            let ins = &prog.instrs[i];
            if let Some(target) = &ins.wait_directive {
                let (vm_need, lgkm_need) = resolve_wait_target(target, &st);
                resolved_waits[i] = Some((vm_need, lgkm_need));
                if let Some(v) = vm_need {
                    st.drain_vm(usize::from(v));
                }
                if let Some(l) = lgkm_need {
                    st.drain_lgkm(usize::from(l));
                }
            } else if !ins.is_label() {
                apply_instr_to_queues(ins, &mut st, max_vm, max_lgkm);
            }

            if st != out_state[i] {
                out_state[i] = st;
                changed = true;
            }
        }
    }

    if changed {
        return Err(flow_error("wait lowering did not converge".into()));
    }
    let mut new_prog = prog.clone();
    new_prog.instrs = Vec::with_capacity(n);
    for (i, ins) in prog.instrs.iter().enumerate() {
        if let Some(target) = &ins.wait_directive {
            let (vm_need, lgkm_need) = resolved_waits[i].unwrap_or((None, None));
            let mut mods = Vec::new();
            if let Some(v) = vm_need {
                mods.push(InstrMod::WaitCnt {
                    counter: "vmcnt".to_owned(),
                    value: v,
                });
            }
            if let Some(l) = lgkm_need {
                mods.push(InstrMod::WaitCnt {
                    counter: "lgkmcnt".to_owned(),
                    value: l,
                });
            }
            if !mods.is_empty() {
                let mut wait_ins = Instr::op("s_waitcnt", vec![], vec![], mods);
                wait_ins.source_line = ins.source_line;
                wait_ins.comment = Some(format!("wait {:?}", wait_summary(target, &prog.values)));
                new_prog.instrs.push(wait_ins);
            }
        } else {
            new_prog.instrs.push(ins.clone());
        }
    }
    Ok(new_prog)
}

fn resolve_wait_target(target: &WaitTarget, st: &QueueState) -> (Option<u8>, Option<u8>) {
    match target {
        WaitTarget::Queue { counter, count } => match counter.as_str() {
            "vmcnt" => (Some(*count), None),
            "lgkmcnt" => (None, Some(*count)),
            _ => (Some(0), Some(0)),
        },
        WaitTarget::LdsRegion(region) => {
            let vm = min_younger_for(
                &st.vm,
                |t| matches!(t, PendingTag::LdsRegion(r) if r == region),
            );
            let lgkm = min_younger_for(
                &st.lgkm,
                |t| matches!(t, PendingTag::LdsRegion(r) if r == region),
            );
            (vm, lgkm)
        }
        WaitTarget::Values(vals) => {
            let set: HashSet<ValId> = vals.iter().copied().collect();
            let vm = min_younger_for(
                &st.vm,
                |t| matches!(t, PendingTag::Value(v) if set.contains(v)),
            );
            let lgkm = min_younger_for(
                &st.lgkm,
                |t| matches!(t, PendingTag::Value(v) if set.contains(v)),
            );
            (vm, lgkm)
        }
    }
}

fn min_younger_for(q: &[Pending], pred: impl Fn(&PendingTag) -> bool) -> Option<u8> {
    q.iter()
        .filter(|x| pred(&x.tag))
        .map(|x| x.younger as u8)
        .min()
}

fn apply_instr_to_queues(ins: &Instr, st: &mut QueueState, max_vm: usize, max_lgkm: usize) {
    if ins.mnemonic == "s_waitcnt" {
        for m in &ins.mods {
            if let InstrMod::WaitCnt { counter, value } = m {
                match counter.as_str() {
                    "vmcnt" => st.drain_vm(usize::from(*value)),
                    "lgkmcnt" => st.drain_lgkm(usize::from(*value)),
                    _ => {}
                }
            }
        }
        return;
    }
    let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    let tag = if let Some(lds) = &ins.lds_access {
        if lds.is_write {
            PendingTag::LdsRegion(lds.region.clone())
        } else if let Some(vid) = ins.dsts.first().and_then(|o| o.virt_id()) {
            PendingTag::Value(vid)
        } else {
            PendingTag::Anonymous
        }
    } else if let Some(vid) = ins.dsts.first().and_then(|o| o.virt_id()) {
        PendingTag::Value(vid)
    } else {
        PendingTag::Anonymous
    };

    let (q, limit) = match spec.queue {
        WaitQueue::Vmcnt => (&mut st.vm, max_vm),
        WaitQueue::Lgkmcnt => (&mut st.lgkm, max_lgkm),
        _ => return,
    };
    let unordered = spec.class == OpClass::Smem;
    for x in q.iter_mut() {
        if !unordered && !x.unordered {
            x.younger += 1;
        }
    }
    q.retain(|x| x.younger < limit && x.tag != tag);
    q.push(Pending {
        tag,
        younger: 0,
        unordered,
    });
}

fn wait_summary(target: &WaitTarget, values: &[mica_ir::ValueDef]) -> String {
    match target {
        WaitTarget::Values(vs) => vs
            .iter()
            .map(|id| {
                values
                    .get(id.0 as usize)
                    .map_or_else(|| format!("%{}", id.0), |v| v.name.clone())
            })
            .collect::<Vec<_>>()
            .join(", "),
        WaitTarget::Queue { counter, count } => format!("{counter}({count})"),
        WaitTarget::LdsRegion(r) => format!("lds:{r}"),
    }
}

// ============================================================================
// Independent Assembly Wait Verifier (shares NO state or tables with lowering)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PhysReg {
    file: AsmRegFile,
    idx: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct InFlightOp {
    younger: usize,
    unordered: bool,
    /// Physical registers written by this pending load (empty for stores / LDS DMAs).
    writes: Vec<PhysReg>,
    /// True if this op is a VMEM-to-LDS DMA (`buffer_load_* ... lds`).
    is_lds_dma: bool,
    /// Producer instruction line/offset for crisp error reporting.
    producer_line: usize,
    producer_offset: Option<u64>,
    producer_text: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AsmQueueState {
    vm: Vec<InFlightOp>,
    lgkm: Vec<InFlightOp>,
}

/// Independently verifies `s_waitcnt` coverage across every reachable CFG path of raw AMDGCN
/// assembly text (`vmcnt` and `lgkmcnt` RAW, WAW, and unwaited LDS-DMA-before-barrier bugs).
pub fn verify_asm_waits(asm_text: &str, target: Target) -> Vec<Diag> {
    let crate::flow::Flow {
        instrs,
        preds,
        reachable,
    } = match crate::flow::flow(asm_text) {
        Ok(f) => f,
        Err(msg) => return vec![flow_error(msg)],
    };
    let n = instrs.len();
    let max_vm = usize::from(target.spec().max_vmcnt);
    let max_lgkm = usize::from(target.spec().max_lgkmcnt);

    // Forward fixpoint computing conservative in-flight queues at each instruction entry.
    let mut in_q: Vec<AsmQueueState> = vec![AsmQueueState::default(); n];
    let mut out_q: Vec<AsmQueueState> = vec![AsmQueueState::default(); n];

    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters <= n.saturating_add(64) {
        changed = false;
        iters += 1;
        for i in 0..n {
            if !reachable[i] {
                continue;
            }
            let mut st = AsmQueueState::default();
            for &p in &preds[i] {
                if reachable[p] {
                    merge_asm_queue(&mut st.vm, &out_q[p].vm);
                    merge_asm_queue(&mut st.lgkm, &out_q[p].lgkm);
                }
            }
            in_q[i] = st.clone();

            step_asm_queue(&instrs[i], &mut st, max_vm, max_lgkm);
            if st != out_q[i] {
                out_q[i] = st;
                changed = true;
            }
        }
    }

    if changed {
        return vec![flow_error("assembly wait analysis did not converge".into())];
    }
    // Check every reachable instruction against its converged incoming in-flight queues.
    let mut diags = Vec::new();
    for i in 0..n {
        if !reachable[i] {
            continue;
        }
        let ins = &instrs[i];
        let st = &in_q[i];
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());

        // Check 1: s_barrier with unwaited VMEM-to-LDS DMA still in flight.
        if matches!(spec.map(|s| s.class), Some(OpClass::Barrier)) {
            for pending in &st.vm {
                if pending.is_lds_dma {
                    let younger = pending.younger;
                    diags.push(Diag {
                        severity: Severity::Error,
                        kind: DiagKind::WaitCount,
                        instr_index: Some(i),
                        byte_offset: ins.byte_offset,
                        line: Some(ins.line),
                        instr_text: ins.text.clone(),
                        message: format!(
                            "s_barrier executes while LDS DMA `{}` (line {}) is still in flight \
                             ({younger} younger VMEM op(s)); insert `s_waitcnt vmcnt({younger})` before barrier",
                            pending.producer_text, pending.producer_line
                        ),
                    });
                    break;
                }
            }
            continue;
        }

        let (writes, reads) = physical_rw_sets(ins, spec.map(|s| s.class));

        // Check 2: RAW hazard (reading a register whose async load has not been waited for).
        for (queue_name, queue) in [("vmcnt", &st.vm), ("lgkmcnt", &st.lgkm)] {
            'reg_loop: for r in &reads {
                for pending in queue.iter().rev() {
                    if pending.writes.contains(r) {
                        let younger = pending.younger;
                        diags.push(Diag {
                            severity: Severity::Error,
                            kind: DiagKind::WaitCount,
                            instr_index: Some(i),
                            byte_offset: ins.byte_offset,
                            line: Some(ins.line),
                            instr_text: ins.text.clone(),
                            message: format!(
                                "reads {}{} before `{}` (line {}) is covered by `{queue_name}` \
                                 ({younger} younger op(s) in flight; need `s_waitcnt {queue_name}({younger})`)",
                                r.file.letter(),
                                r.idx,
                                pending.producer_text,
                                pending.producer_line
                            ),
                        });
                        break 'reg_loop;
                    }
                }
            }
        }

        // Check 3: WAW hazard (VALU/SALU overwriting a register with an unwaited load still pending).
        if !matches!(
            spec.map(|s| s.class),
            Some(OpClass::VmemLoad | OpClass::DsRead | OpClass::Smem)
        ) {
            for (queue_name, queue) in [("vmcnt", &st.vm), ("lgkmcnt", &st.lgkm)] {
                'waw_loop: for w in &writes {
                    for pending in queue.iter().rev() {
                        if pending.writes.contains(w) {
                            let younger = pending.younger;
                            diags.push(Diag {
                                severity: Severity::Error,
                                kind: DiagKind::WaitCount,
                                instr_index: Some(i),
                                byte_offset: ins.byte_offset,
                                line: Some(ins.line),
                                instr_text: ins.text.clone(),
                                message: format!(
                                    "overwrites {}{} while earlier load `{}` (line {}) is still unwaited \
                                     (WAW late-return hazard; need `s_waitcnt {queue_name}({younger})` or drop dead load)",
                                    w.file.letter(),
                                    w.idx,
                                    pending.producer_text,
                                    pending.producer_line
                                ),
                            });
                            break 'waw_loop;
                        }
                    }
                }
            }
        }
    }

    diags
}

fn flow_error(message: String) -> Diag {
    Diag {
        severity: Severity::Error,
        kind: DiagKind::DataflowError,
        instr_index: None,
        byte_offset: None,
        line: None,
        instr_text: String::new(),
        message,
    }
}
fn merge_asm_queue(dst: &mut Vec<InFlightOp>, src: &[InFlightOp]) {
    for item in src {
        if let Some(old) = dst
            .iter_mut()
            .find(|x| x.producer_line == item.producer_line)
        {
            old.younger = old.younger.min(item.younger);
        } else {
            dst.push(item.clone());
        }
    }
}

fn step_asm_queue(ins: &ParsedInstruction, st: &mut AsmQueueState, max_vm: usize, max_lgkm: usize) {
    if ins.mnemonic == "s_waitcnt" {
        let (vm, lgkm, _) = ins.wait_counts();
        if let Some(v) = vm.filter(|&v| usize::from(v) < max_vm) {
            st.vm.retain(|x| x.younger < usize::from(v));
        }
        if let Some(l) = lgkm.filter(|&l| usize::from(l) < max_lgkm) {
            st.lgkm.retain(|x| x.younger < usize::from(l));
        }
        return;
    }

    let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    let (writes, _) = physical_rw_sets(ins, Some(spec.class));
    let op = InFlightOp {
        younger: 0,
        unordered: spec.class == OpClass::Smem,
        writes,
        is_lds_dma: spec.class == OpClass::VmemLdsDma,
        producer_line: ins.line,
        producer_offset: ins.byte_offset,
        producer_text: ins.text.clone(),
    };

    let (pending, cap) = match spec.queue {
        WaitQueue::Vmcnt => (&mut st.vm, max_vm),
        WaitQueue::Lgkmcnt => (&mut st.lgkm, max_lgkm),
        _ => return,
    };
    // SMEM completions cannot establish ordering for other LGKM events.
    pending.retain_mut(|old| {
        if !(old.unordered || op.unordered) {
            old.younger += 1;
        }
        old.younger < cap && old.producer_line != op.producer_line
    });
    pending.push(op);
}

fn physical_rw_sets(
    ins: &ParsedInstruction,
    class: Option<OpClass>,
) -> (Vec<PhysReg>, Vec<PhysReg>) {
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    let mnem = ins.mnemonic.as_str();

    // Scalar comparisons, register-side-effect ops, and non-writing SOPP/SOPK ops read all operands.
    if mnem.starts_with("s_cmp_")
        || mnem.starts_with("s_cmpk_")
        || mnem.starts_with("s_bitcmp")
        || mnem.starts_with("s_setreg_")
        || mnem.starts_with("s_sendmsg")
        || matches!(
            mnem,
            "s_setprio" | "s_clause" | "s_sleep" | "s_trap" | "s_sethalt" | "s_setkill"
        )
    {
        for op in &ins.operands {
            expand_phys(op, &mut reads);
        }
        return (writes, reads);
    }

    match class {
        Some(
            OpClass::VmemStore | OpClass::DsWrite | OpClass::ScratchStore | OpClass::VmemLdsDma,
        ) => {
            for op in &ins.operands {
                expand_phys(op, &mut reads);
            }
        }
        Some(
            OpClass::Branch | OpClass::Wait | OpClass::Barrier | OpClass::Nop | OpClass::Endpgm,
        ) => {}
        Some(OpClass::Mfma) => {
            // MFMA writes dst (op 0) and reads A (op 1), B (op 2), C (op 3).
            if let Some(op0) = ins.operands.first() {
                expand_phys(op0, &mut writes);
            }
            for op in ins.operands.iter().skip(1) {
                expand_phys(op, &mut reads);
            }
        }
        _ => {
            let is_rmw = mnem.starts_with("s_addk_")
                || mnem.starts_with("s_mulk_")
                || mnem.starts_with("v_fmac_")
                || mnem.starts_with("v_mac_")
                || mnem.starts_with("v_dot");
            if let Some(op0) = ins.operands.first() {
                expand_phys(op0, &mut writes);
                if is_rmw {
                    expand_phys(op0, &mut reads);
                }
            }
            for op in ins.operands.iter().skip(1) {
                expand_phys(op, &mut reads);
            }
        }
    }
    (writes, reads)
}

fn expand_phys(op: &ParsedOperand, out: &mut Vec<PhysReg>) {
    if let ParsedOperand::Reg { file, start, count } = op {
        for k in 0..*count {
            out.push(PhysReg {
                file: *file,
                idx: start + k,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_verifier_catches_off_by_one_lgkmcnt() {
        // 8 ds_read_b64 followed by lgkmcnt(8): waits for NOTHING before MFMA reads v[36:43].
        let buggy = r#"
            ds_read_b64 v[36:37], v219 offset:0
            ds_read_b64 v[38:39], v219 offset:64
            ds_read_b64 v[40:41], v219 offset:128
            ds_read_b64 v[42:43], v219 offset:192
            ds_read_b64 v[44:45], v219 offset:256
            ds_read_b64 v[46:47], v219 offset:320
            ds_read_b64 v[48:49], v219 offset:384
            ds_read_b64 v[50:51], v219 offset:448
            s_waitcnt lgkmcnt(8)
            v_mfma_f32_16x16x16_bf16 a[0:3], v[36:37], v[20:21], a[0:3]
            s_endpgm
        "#;
        let diags = verify_asm_waits(buggy, Target::Gfx942);
        assert!(!diags.is_empty(), "must flag uncovered lgkmcnt(8)");
        assert_eq!(diags[0].kind, DiagKind::WaitCount);

        let fixed = buggy.replace("lgkmcnt(8)", "lgkmcnt(4)");
        let diags_ok = verify_asm_waits(&fixed, Target::Gfx942);
        assert!(
            diags_ok.is_empty(),
            "lgkmcnt(4) covers first 4 reads: {diags_ok:?}"
        );
    }

    #[test]
    fn independent_verifier_catches_unwaited_waw_and_lds_dma_before_barrier() {
        let buggy_waw = r#"
            buffer_load_dword v44, v11, s[32:35], 0 offen
            v_lshrrev_b32 v44, 4, v0
            s_endpgm
        "#;
        let diags = verify_asm_waits(buggy_waw, Target::Gfx942);
        assert!(diags.iter().any(|d| d.message.contains("WAW")));

        let buggy_dma = r#"
            buffer_load_dwordx4 v4, s[8:11], 0 offen lds
            buffer_load_dwordx4 v5, s[8:11], 0 offen lds
            s_waitcnt vmcnt(1)
            s_barrier
            s_endpgm
        "#;
        let dma_diags = verify_asm_waits(buggy_dma, Target::Gfx942);
        assert!(dma_diags.iter().any(|d| d.message.contains("LDS DMA")));
    }
}
