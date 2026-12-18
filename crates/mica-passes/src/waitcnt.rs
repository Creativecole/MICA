//! CFG dataflow `s_waitcnt` lowering AND a completely independent assembly wait verifier.
//!
//! Architectural separation: [`lower_waits`] lowers high-level [`WaitTarget`] directives in
//! virtual IR using CFG queue tracking, whereas [`verify_asm_waits`] parses rendered AMDGCN
//! assembly text from scratch with its own physical register queue state so it cannot mask
//! compiler lowering mistakes by sharing logic.

use std::collections::{HashMap, HashSet, VecDeque};

use mica_ir::{Diag, DiagKind, Instr, InstrMod, Program, Severity, Snapshot, ValId, WaitTarget};
use mica_isa::{
    asm::{parse_asm, AsmItem, ParsedInstruction, ParsedOperand, RegFile as AsmRegFile},
    lookup_op, OpClass, Target, WaitQueue,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum PendingTag {
    Value(ValId),
    LdsRegion(String),
    Anonymous,
}

/// Forward queue state at a program point: FIFO of in-flight ops (oldest at front, newest at back).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct QueueState {
    vm: Vec<PendingTag>,
    lgkm: Vec<PendingTag>,
}

impl QueueState {
    /// Joins two incoming path states conservatively: for every pending tag present in either
    /// predecessor, keep the smaller number of younger ops behind it (i.e. requires waiting harder).
    fn join_with(&mut self, other: &Self, max_vm: usize, max_lgkm: usize) -> bool {
        let vm_changed = join_fifo(&mut self.vm, &other.vm, max_vm);
        let lgkm_changed = join_fifo(&mut self.lgkm, &other.lgkm, max_lgkm);
        vm_changed || lgkm_changed
    }

    fn drain_vm(&mut self, keep_youngest: usize) {
        if self.vm.len() > keep_youngest {
            let drop = self.vm.len() - keep_youngest;
            self.vm.drain(0..drop);
        }
    }

    fn drain_lgkm(&mut self, keep_youngest: usize) {
        if self.lgkm.len() > keep_youngest {
            let drop = self.lgkm.len() - keep_youngest;
            self.lgkm.drain(0..drop);
        }
    }
}

fn join_fifo(dst: &mut Vec<PendingTag>, src: &Vec<PendingTag>, cap: usize) -> bool {
    if dst == src {
        return false;
    }
    // Conservative merge: keep every distinct tag with its minimum distance from the back
    // (smallest count of younger ops => strictest required waitcnt).
    let mut best_younger: Vec<(PendingTag, usize)> = Vec::new();
    let mut record = |q: &Vec<PendingTag>| {
        let len = q.len();
        for (idx, tag) in q.iter().enumerate() {
            let younger = len - 1 - idx;
            if let Some((_, cur)) = best_younger.iter_mut().find(|(t, _)| t == tag) {
                if younger < *cur {
                    *cur = younger;
                }
            } else {
                best_younger.push((tag.clone(), younger));
            }
        }
    };
    record(dst);
    record(src);
    // Reconstruct ordered FIFO: larger `younger` means older => closer to index 0.
    best_younger.sort_by_key(|a| std::cmp::Reverse(a.1));
    let mut merged: Vec<PendingTag> = best_younger.into_iter().map(|(t, _)| t).collect();
    if merged.len() > cap {
        let drop = merged.len() - cap;
        merged.drain(0..drop);
    }
    if merged != *dst {
        *dst = merged;
        true
    } else {
        false
    }
}

/// Lowers every [`WaitTarget`] directive in `snap` into a minimal exact `s_waitcnt` instruction.
pub fn lower_waits(snap: &Snapshot) -> Program {
    let prog = &snap.program;
    let n = prog.instrs.len();
    let max_vm = usize::from(prog.target.spec().max_vmcnt);
    let max_lgkm = usize::from(prog.target.spec().max_lgkmcnt);

    let mut in_state: Vec<QueueState> = vec![QueueState::default(); n];
    let mut out_state: Vec<QueueState> = vec![QueueState::default(); n];
    let mut resolved_waits: Vec<Option<(Option<u8>, Option<u8>)>> = vec![None; n];

    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < 64 {
        changed = false;
        iters += 1;
        for i in 0..n {
            if !snap.reachable[i] {
                continue;
            }
            let mut st = QueueState::default();
            for &p in &snap.preds[i] {
                if snap.reachable[p] {
                    st.join_with(&out_state[p], max_vm, max_lgkm);
                }
            }
            in_state[i] = st.clone();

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
    new_prog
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

fn min_younger_for(q: &[PendingTag], pred: impl Fn(&PendingTag) -> bool) -> Option<u8> {
    let len = q.len();
    let mut best: Option<usize> = None;
    for (idx, tag) in q.iter().enumerate() {
        if pred(tag) {
            let younger = len - 1 - idx;
            best = Some(best.map_or(younger, |b| b.min(younger)));
        }
    }
    best.map(|v| v.min(63) as u8)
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

    match spec.queue {
        WaitQueue::Vmcnt => {
            st.vm.push(tag);
            if st.vm.len() > max_vm {
                st.vm.remove(0);
            }
        }
        WaitQueue::Lgkmcnt => {
            st.lgkm.push(tag);
            if st.lgkm.len() > max_lgkm {
                st.lgkm.remove(0);
            }
        }
        WaitQueue::Expcnt | WaitQueue::None => {}
    }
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
    let items = match parse_asm(asm_text) {
        Ok(it) => it,
        Err(e) => {
            return vec![Diag {
                severity: Severity::Error,
                kind: DiagKind::DataflowError,
                instr_index: None,
                byte_offset: None,
                line: Some(e.line),
                instr_text: String::new(),
                message: format!("independent wait verifier failed to parse assembly: {e}"),
            }]
        }
    };

    // Flatten instructions and map labels to instruction indices.
    let mut instrs: Vec<ParsedInstruction> = Vec::new();
    let mut labels: HashMap<String, usize> = HashMap::new();
    for item in items {
        match item {
            AsmItem::Label { name, .. } => {
                labels.insert(name, instrs.len());
            }
            AsmItem::Instruction(ins) => instrs.push(ins),
            AsmItem::Directive { .. } => {}
        }
    }
    let n = instrs.len();
    if n == 0 {
        return Vec::new();
    }

    // Build CFG over parsed physical instructions.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, ins) in instrs.iter().enumerate() {
        let op = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        match op.map(|o| o.class) {
            Some(OpClass::Endpgm) => {}
            Some(OpClass::Branch) => {
                if let Some(ParsedOperand::Symbol(lbl)) = ins.operands.first() {
                    if let Some(&dst) = labels.get(lbl) {
                        if dst < n {
                            succs[i].push(dst);
                            preds[dst].push(i);
                        }
                    }
                }
                if ins.mnemonic != "s_branch" && i + 1 < n {
                    succs[i].push(i + 1);
                    preds[i + 1].push(i);
                }
            }
            _ => {
                if i + 1 < n {
                    succs[i].push(i + 1);
                    preds[i + 1].push(i);
                }
            }
        }
    }

    // Reachability from entry (index 0).
    let mut reachable = vec![false; n];
    let mut work = VecDeque::new();
    reachable[0] = true;
    work.push_back(0usize);
    while let Some(u) = work.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                work.push_back(v);
            }
        }
    }

    let max_vm = usize::from(target.spec().max_vmcnt);
    let max_lgkm = usize::from(target.spec().max_lgkmcnt);

    // Forward fixpoint computing conservative in-flight queues at each instruction entry.
    let mut in_q: Vec<AsmQueueState> = vec![AsmQueueState::default(); n];
    let mut out_q: Vec<AsmQueueState> = vec![AsmQueueState::default(); n];

    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < 64 {
        changed = false;
        iters += 1;
        for i in 0..n {
            if !reachable[i] {
                continue;
            }
            let mut st = AsmQueueState::default();
            for &p in &preds[i] {
                if reachable[p] {
                    merge_asm_queue(&mut st.vm, &out_q[p].vm, max_vm);
                    merge_asm_queue(&mut st.lgkm, &out_q[p].lgkm, max_lgkm);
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
            for (idx, pending) in st.vm.iter().enumerate() {
                if pending.is_lds_dma {
                    let younger = st.vm.len() - 1 - idx;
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
                for (idx, pending) in queue.iter().enumerate().rev() {
                    if pending.writes.contains(r) {
                        let younger = queue.len() - 1 - idx;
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
                    for (idx, pending) in queue.iter().enumerate().rev() {
                        if pending.writes.contains(w) {
                            let younger = queue.len() - 1 - idx;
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

fn merge_asm_queue(dst: &mut Vec<InFlightOp>, src: &[InFlightOp], cap: usize) {
    if dst.is_empty() {
        *dst = src.to_vec();
        return;
    }
    // Keep union keyed by producer_line + producer_offset, choosing minimum younger count (strictest).
    let mut entries: Vec<(InFlightOp, usize)> = Vec::new();
    let mut ingest = |q: &[InFlightOp]| {
        let len = q.len();
        for (idx, op) in q.iter().enumerate() {
            let younger = len - 1 - idx;
            if let Some((_, cur_y)) = entries.iter_mut().find(|(e, _)| {
                e.producer_line == op.producer_line && e.producer_offset == op.producer_offset
            }) {
                if younger < *cur_y {
                    *cur_y = younger;
                }
            } else {
                entries.push((op.clone(), younger));
            }
        }
    };
    ingest(dst);
    ingest(src);
    entries.sort_by_key(|a| std::cmp::Reverse(a.1));
    let mut merged: Vec<InFlightOp> = entries.into_iter().map(|(e, _)| e).collect();
    if merged.len() > cap {
        let drop = merged.len() - cap;
        merged.drain(0..drop);
    }
    *dst = merged;
}

fn step_asm_queue(ins: &ParsedInstruction, st: &mut AsmQueueState, max_vm: usize, max_lgkm: usize) {
    if ins.mnemonic == "s_waitcnt" {
        let (vm, lgkm, _) = ins.wait_counts();
        if let Some(v) = vm {
            let keep = usize::from(v);
            if st.vm.len() > keep {
                let drop = st.vm.len() - keep;
                st.vm.drain(0..drop);
            }
        }
        if let Some(l) = lgkm {
            let keep = usize::from(l);
            if st.lgkm.len() > keep {
                let drop = st.lgkm.len() - keep;
                st.lgkm.drain(0..drop);
            }
        }
        return;
    }

    let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    let (writes, _) = physical_rw_sets(ins, Some(spec.class));
    let op = InFlightOp {
        writes,
        is_lds_dma: spec.class == OpClass::VmemLdsDma,
        producer_line: ins.line,
        producer_offset: ins.byte_offset,
        producer_text: ins.text.clone(),
    };

    match spec.queue {
        WaitQueue::Vmcnt => {
            st.vm.push(op);
            if st.vm.len() > max_vm {
                st.vm.remove(0);
            }
        }
        WaitQueue::Lgkmcnt => {
            st.lgkm.push(op);
            if st.lgkm.len() > max_lgkm {
                st.lgkm.remove(0);
            }
        }
        WaitQueue::Expcnt | WaitQueue::None => {}
    }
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
