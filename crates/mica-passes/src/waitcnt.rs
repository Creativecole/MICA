//! CFG dataflow for `s_waitcnt` lowering and physical assembly verification.
//!
//! Architectural separation: [`lower_waits`] lowers high-level [`WaitTarget`] directives in
//! virtual IR using CFG queue tracking, whereas [`verify_asm_waits`] parses rendered AMDGCN
//! assembly text using its own physical register state.

mod fast;
pub(crate) use fast::{
    precompute_fast_wait_meta, verify_flow_waits_clean, verify_flow_waits_clean_with_cfg,
    PhysRegMask,
};

use std::collections::HashSet;

use mica_ir::{
    Diag, DiagKind, Instr, InstrMod, Operand, Program, Severity, Snapshot, ValId, WaitTarget,
};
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
    is_flat: bool,
    returns_vm: bool,
}

/// True when an LGKM-queued instruction completes out-of-order with LDS (`ds_*`) operations.
#[inline]
pub(crate) fn is_unordered_lgkm_op(class: OpClass) -> bool {
    matches!(class, OpClass::Smem | OpClass::Clock | OpClass::Salu)
}

/// True when a VMEM/scratch instruction writes back into VGPRs (loads and returning atomics).
#[inline]
pub(crate) fn is_returning_vmem_op(mnemonic: &str, class: OpClass, has_glc: bool) -> bool {
    match class {
        OpClass::VmemLoad | OpClass::ScratchLoad => true,
        OpClass::VmemStore | OpClass::ScratchStore => {
            has_glc && mnemonic.to_ascii_lowercase().contains("_atomic_")
        }
        _ => false,
    }
}

/// Shared CDNA3/4 wait-queue ordering predicate for `lower_waits`, `verify_flow_waits`,
/// `waitcnt/fast`, and `regalloc/analysis`.
#[inline]
pub(crate) fn can_order_queue_pair(
    old_unordered: bool,
    old_is_flat: bool,
    old_returns_vm: bool,
    new_unordered: bool,
    new_is_flat: bool,
    new_is_non_returning_store: bool,
) -> bool {
    !old_unordered
        && !new_unordered
        && !old_is_flat
        && !new_is_flat
        && !(new_is_non_returning_store && old_returns_vm)
}

/// Strictly decodes a raw 16-bit `s_waitcnt <simm16>` immediate operand into `(vmcnt, lgkmcnt)`.
#[inline]
pub(crate) fn decode_ir_waitcnt_simm(imm: i64) -> Option<(u8, u8)> {
    let bits = u16::try_from(imm).ok()?;
    let vmcnt = ((bits & 0x000F) as u8) | ((((bits >> 14) & 0x0003) as u8) << 4);
    let lgkmcnt = ((bits >> 8) & 0x000F) as u8;
    Some((vmcnt, lgkmcnt))
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct QueueState {
    vm: Vec<Pending>,
    lgkm: Vec<Pending>,
    vm_saturated: bool,
    lgkm_saturated: bool,
}

impl QueueState {
    fn join_with(&mut self, other: &Self) {
        self.vm_saturated |= other.vm_saturated;
        self.lgkm_saturated |= other.lgkm_saturated;
        for (dst, src) in [(&mut self.vm, &other.vm), (&mut self.lgkm, &other.lgkm)] {
            for op in src {
                if let Some(old) = dst.iter_mut().find(|v| v.tag == op.tag) {
                    old.younger = old.younger.min(op.younger);
                    old.unordered |= op.unordered;
                    old.is_flat |= op.is_flat;
                    old.returns_vm |= op.returns_vm;
                } else {
                    dst.push(op.clone());
                }
            }
        }
    }
    fn drain_vm(&mut self, keep: usize, limit: usize) {
        if keep == 0 {
            self.vm.clear();
            self.vm_saturated = false;
        } else {
            if keep < limit {
                self.vm.retain(|x| x.younger < keep);
            }
        }
    }
    fn drain_lgkm(&mut self, keep: usize, limit: usize) {
        if keep == 0 {
            self.lgkm.clear();
            self.lgkm_saturated = false;
        } else {
            if keep < limit {
                self.lgkm.retain(|x| x.younger < keep);
            }
        }
    }
}

type ResolvedWait = (Option<u8>, Option<u8>, Option<u8>);

/// Lowers every [`WaitTarget`] directive in `snap` into a conservative `s_waitcnt` instruction.
pub fn lower_waits(snap: &Snapshot) -> Result<Program, Diag> {
    let prog = &snap.program;
    let n = prog.instrs.len();
    let max_vm = usize::from(prog.target.spec().max_vmcnt);
    let max_lgkm = usize::from(prog.target.spec().max_lgkmcnt);

    let mut out_state: Vec<QueueState> = vec![QueueState::default(); n];
    let mut resolved_waits: Vec<Option<ResolvedWait>> = vec![None; n];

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
                let (vm_need, lgkm_need, exp_need) =
                    resolve_wait_target(target, &st, max_vm, max_lgkm)?;
                resolved_waits[i] = Some((vm_need, lgkm_need, exp_need));
                if let Some(v) = vm_need {
                    st.drain_vm(usize::from(v), max_vm);
                }
                if let Some(l) = lgkm_need {
                    st.drain_lgkm(usize::from(l), max_lgkm);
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
            let (vm_need, lgkm_need, exp_need) = resolved_waits[i].unwrap_or((None, None, None));
            let mut mods = Vec::new();
            if let Some(v) = vm_need {
                mods.push(InstrMod::WaitCnt {
                    counter: "vmcnt".to_owned(),
                    value: v,
                });
            }
            if let Some(e) = exp_need {
                mods.push(InstrMod::WaitCnt {
                    counter: "expcnt".to_owned(),
                    value: e,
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
                wait_ins.label = ins.label.clone();
                wait_ins.source_line = ins.source_line;
                wait_ins.comment = Some(format!("wait {:?}", wait_summary(target, &prog.values)));
                if wait_ins.label.is_none() {
                    if let Some(prev) = new_prog.instrs.last() {
                        if let Some(mut merged) = fold_waits(&[prev.clone(), wait_ins.clone()]) {
                            merged.source_line = prev.source_line;
                            merged.comment = match (&prev.comment, &wait_ins.comment) {
                                (Some(a), Some(b)) => Some(format!("{a}; {b}")),
                                (Some(a), None) => Some(a.clone()),
                                (None, Some(b)) => Some(b.clone()),
                                (None, None) => None,
                            };
                            *new_prog.instrs.last_mut().expect("non-empty") = merged;
                            continue;
                        }
                    }
                }
                new_prog.instrs.push(wait_ins);
            } else if let Some(lbl) = &ins.label {
                let mut lbl_ins = Instr::label(lbl.clone());
                lbl_ins.source_line = ins.source_line;
                new_prog.instrs.push(lbl_ins);
            }
        } else {
            new_prog.instrs.push(ins.clone());
        }
    }
    Ok(new_prog)
}

type WaitCounts = (Option<u8>, Option<u8>, Option<u8>);

fn resolve_wait_target(
    target: &WaitTarget,
    st: &QueueState,
    max_vm: usize,
    max_lgkm: usize,
) -> Result<WaitCounts, Diag> {
    match target {
        WaitTarget::Queue { counter, count } => {
            match counter.trim().to_ascii_lowercase().as_str() {
                "vmcnt" => {
                    if usize::from(*count) > max_vm {
                        return Err(flow_error(format!(
                            "vmcnt({count}) exceeds target maximum {max_vm}"
                        )));
                    }
                    Ok((Some(*count), None, None))
                }
                "lgkmcnt" => {
                    if usize::from(*count) > max_lgkm {
                        return Err(flow_error(format!(
                            "lgkmcnt({count}) exceeds target maximum {max_lgkm}"
                        )));
                    }
                    Ok((None, Some(*count), None))
                }
                "expcnt" => {
                    if *count > 7 {
                        return Err(flow_error(format!(
                            "expcnt({count}) exceeds hardware maximum 7"
                        )));
                    }
                    Ok((None, None, Some(*count)))
                }
                _ => Ok((Some(0), Some(0), None)),
            }
        }
        WaitTarget::LdsRegion(region) => {
            let vm = min_younger_for(
                &st.vm,
                max_vm,
                |t| matches!(t, PendingTag::LdsRegion(r) if r == region),
            );
            let lgkm = min_younger_for(
                &st.lgkm,
                max_lgkm,
                |t| matches!(t, PendingTag::LdsRegion(r) if r == region),
            );
            Ok((vm, lgkm, None))
        }
        WaitTarget::Values(vals) => {
            let set: HashSet<ValId> = vals.iter().copied().collect();
            let vm = min_younger_for(
                &st.vm,
                max_vm,
                |t| matches!(t, PendingTag::Value(v) if set.contains(v)),
            );
            let lgkm = min_younger_for(
                &st.lgkm,
                max_lgkm,
                |t| matches!(t, PendingTag::Value(v) if set.contains(v)),
            );
            Ok((vm, lgkm, None))
        }
    }
}

fn min_younger_for(q: &[Pending], limit: usize, pred: impl Fn(&PendingTag) -> bool) -> Option<u8> {
    let mut found = None;
    for x in q {
        if pred(&x.tag) {
            let y = if x.younger >= limit {
                0
            } else {
                x.younger as u8
            };
            found = Some(found.map_or(y, |old: u8| old.min(y)));
        }
    }
    found
}

fn apply_instr_to_queues(ins: &Instr, st: &mut QueueState, max_vm: usize, max_lgkm: usize) {
    if ins.mnemonic.trim().eq_ignore_ascii_case("s_waitcnt") {
        let mut saw_mod = false;
        for m in &ins.mods {
            if let InstrMod::WaitCnt { counter, value } = m {
                saw_mod = true;
                match counter.trim().to_ascii_lowercase().as_str() {
                    "vmcnt" => st.drain_vm(usize::from(*value), max_vm),
                    "lgkmcnt" => st.drain_lgkm(usize::from(*value), max_lgkm),
                    _ => {}
                }
            }
        }
        if !saw_mod {
            if let Some(Operand::Int(imm)) = ins.srcs.first() {
                if let Some((vm, lgkm)) = decode_ir_waitcnt_simm(*imm) {
                    st.drain_vm(usize::from(vm), max_vm);
                    st.drain_lgkm(usize::from(lgkm), max_lgkm);
                }
            }
        }
        return;
    }
    let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    if matches!(spec.queue, WaitQueue::None) {
        return;
    }
    let result = crate::operands::ir_writes(ins)
        .next()
        .and_then(Operand::virt_id);
    let tag = if let Some(lds) = &ins.lds_access {
        if lds.is_write {
            PendingTag::LdsRegion(lds.region.clone())
        } else if let Some(vid) = result {
            PendingTag::Value(vid)
        } else {
            PendingTag::Anonymous
        }
    } else if let Some(vid) = result {
        PendingTag::Value(vid)
    } else {
        PendingTag::Anonymous
    };

    let lower = ins.mnemonic.trim().to_ascii_lowercase();
    let is_flat = lower.starts_with("flat_");
    let has_glc = crate::operands::has_glc(ins);
    let returns_vm = is_returning_vmem_op(&lower, spec.class, has_glc);
    let is_non_returning_store =
        matches!(spec.class, OpClass::VmemStore | OpClass::ScratchStore) && !returns_vm;
    let unordered = is_unordered_lgkm_op(spec.class);
    let push_pending = |q: &mut Vec<Pending>, saturated: &mut bool, limit: usize| {
        for x in q.iter_mut() {
            if can_order_queue_pair(
                x.unordered,
                x.is_flat,
                x.returns_vm,
                unordered,
                is_flat,
                is_non_returning_store,
            ) {
                x.younger += 1;
            }
            if x.younger >= limit {
                x.younger = limit;
                *saturated = true;
            }
        }
        q.retain(|x| x.tag != tag);
        q.push(Pending {
            tag: tag.clone(),
            younger: 0,
            unordered,
            is_flat,
            returns_vm,
        });
    };
    match spec.queue {
        WaitQueue::Vmcnt => {
            push_pending(&mut st.vm, &mut st.vm_saturated, max_vm);
            if is_flat {
                push_pending(&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm);
            }
        }
        WaitQueue::Lgkmcnt => push_pending(&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm),
        _ => {}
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
pub(crate) struct PhysReg {
    pub(crate) file: AsmRegFile,
    pub(crate) idx: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InFlightOp {
    pub(crate) younger: usize,
    pub(crate) class: OpClass,
    pub(crate) is_flat: bool,
    pub(crate) returns_vm: bool,
    /// Physical registers written by this pending load (empty for stores / LDS DMAs).
    pub(crate) writes: Vec<PhysReg>,
    /// Index of producer instruction inside `Flow::instrs`.
    pub(crate) producer_idx: usize,
    /// Producer instruction line/offset for crisp error reporting.
    pub(crate) producer_line: usize,
    pub(crate) producer_offset: Option<u64>,
    pub(crate) producer_text: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AsmQueueState {
    pub(crate) vm: Vec<InFlightOp>,
    pub(crate) lgkm: Vec<InFlightOp>,
    pub(crate) vm_saturated: bool,
    pub(crate) lgkm_saturated: bool,
}

struct WaitMeta {
    is_wait: bool,
    wait_vm: Option<u8>,
    wait_lgkm: Option<u8>,
    spec: Option<&'static mica_isa::OpSpec>,
    writes: Vec<PhysReg>,
}

fn precompute_wait_meta(flow: &crate::flow::Flow) -> Vec<WaitMeta> {
    flow.instrs
        .iter()
        .map(|ins| {
            if ins.mnemonic.trim().eq_ignore_ascii_case("s_waitcnt") {
                let (vm, lgkm, _) = ins.wait_counts();
                return WaitMeta {
                    is_wait: true,
                    wait_vm: vm,
                    wait_lgkm: lgkm,
                    spec: None,
                    writes: Vec::new(),
                };
            }
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let mut writes = Vec::new();
            if let Some(op) =
                spec.filter(|op| matches!(op.queue, WaitQueue::Vmcnt | WaitQueue::Lgkmcnt))
            {
                physical_accesses(ins, Some(op.class), |reg, _, write| {
                    if write {
                        writes.push(reg);
                    }
                });
            }
            WaitMeta {
                is_wait: false,
                wait_vm: None,
                wait_lgkm: None,
                spec,
                writes,
            }
        })
        .collect()
}

/// Computes conservative in-flight queue states at each instruction entry.
pub(crate) fn analyze_asm_queues(
    flow: &crate::flow::Flow,
    target: Target,
) -> Result<Vec<AsmQueueState>, String> {
    let meta = precompute_wait_meta(flow);
    analyze_asm_queues_with_meta(flow, &meta, target, true)
}

/// Materialize entry queues only at waits. Rewrite passes query only these indices.
pub(crate) fn analyze_asm_queues_fast(
    flow: &crate::flow::Flow,
    target: Target,
) -> Result<Vec<AsmQueueState>, String> {
    let meta = precompute_wait_meta(flow);
    analyze_asm_queues_with_meta(flow, &meta, target, false)
}

fn analyze_asm_queues_with_meta(
    flow: &crate::flow::Flow,
    meta: &[WaitMeta],
    target: Target,
    keep_text: bool,
) -> Result<Vec<AsmQueueState>, String> {
    let n = flow.instrs.len();
    let max_vm = usize::from(target.spec().max_vmcnt);
    let max_lgkm = usize::from(target.spec().max_lgkmcnt);
    let bcfg = flow.block_cfg();
    let nb = bcfg.blocks.len();

    // Forward RPO fixpoint over compressed basic blocks.
    let mut in_q = vec![AsmQueueState::default(); n];
    let mut block_out: Vec<AsmQueueState> = vec![AsmQueueState::default(); nb];
    let mut dirty = vec![true; nb];
    let mut changed = true;
    let mut passes = 0usize;
    let max_passes = nb.saturating_add(64).max(256);
    while changed {
        changed = false;
        passes += 1;
        if passes > max_passes {
            return Err("assembly wait analysis did not converge".into());
        }
        for &bid in &bcfg.rpo {
            if !std::mem::take(&mut dirty[bid]) {
                continue;
            }
            let block = &bcfg.blocks[bid];
            let mut st = AsmQueueState::default();
            for &pb in &block.preds {
                merge_asm_queue(&mut st.vm, &block_out[pb].vm);
                merge_asm_queue(&mut st.lgkm, &block_out[pb].lgkm);
                st.vm_saturated |= block_out[pb].vm_saturated;
                st.lgkm_saturated |= block_out[pb].lgkm_saturated;
            }
            for i in block.start..block.end {
                // Every changed predecessor schedules another visit, even if
                // a drain makes this block's exit state independent of entry.
                if keep_text || meta[i].is_wait {
                    in_q[i].clone_from(&st);
                }
                step_asm_queue_meta(
                    &flow.instrs[i],
                    &meta[i],
                    i,
                    &mut st,
                    max_vm,
                    max_lgkm,
                    keep_text,
                );
            }
            if st != block_out[bid] {
                block_out[bid] = st;
                for &succ in &block.succs {
                    dirty[succ] = true;
                }
                changed = true;
            }
        }
    }

    Ok(in_q)
}

/// Independently verifies `s_waitcnt` coverage across every reachable CFG path of raw AMDGCN
/// assembly text (`vmcnt` and `lgkmcnt` RAW, WAW, and unwaited LDS-DMA-before-barrier bugs).
pub fn verify_asm_waits(asm_text: &str, target: Target) -> Vec<Diag> {
    let flow = match crate::flow::wait_flow(asm_text) {
        Ok(f) => f,
        Err(msg) => return vec![flow_error(msg)],
    };
    verify_flow_waits(&flow, target)
}

pub(super) fn same_ordered_load_queue(
    cur: Option<OpClass>,
    cur_is_flat: bool,
    pending: OpClass,
    pending_is_flat: bool,
    is_vm: bool,
) -> bool {
    if cur_is_flat || pending_is_flat {
        return false;
    }
    matches!(
        (is_vm, cur, pending),
        (true, Some(OpClass::VmemLoad), OpClass::VmemLoad)
            | (true, Some(OpClass::ScratchLoad), OpClass::ScratchLoad)
            | (false, Some(OpClass::DsRead), OpClass::DsRead)
    )
}

pub(crate) fn verify_flow_waits(flow: &crate::flow::Flow, target: Target) -> Vec<Diag> {
    let in_q = match analyze_asm_queues(flow, target) {
        Ok(q) => q,
        Err(msg) => return vec![flow_error(msg)],
    };
    let crate::flow::Flow {
        instrs, reachable, ..
    } = flow;
    let n = instrs.len();
    // Check every reachable instruction against its converged incoming in-flight queues.
    let mut diags = Vec::new();
    for i in 0..n {
        if !reachable[i] {
            continue;
        }
        let ins = &instrs[i];
        let st = &in_q[i];
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());

        // Check 1: s_barrier with unwaited VMEM-to-LDS DMA, DS write, or FLAT store/atomic still in flight.
        if matches!(spec.map(|s| s.class), Some(OpClass::Barrier)) {
            // Queue order is not issue order after a CFG join. The smallest age
            // covers every outstanding writer, including those on alternate paths.
            for (queue, check_lgkm_flat, class, name, kind, counter, limit) in [
                (
                    &st.vm,
                    false,
                    OpClass::VmemLdsDma,
                    "LDS DMA",
                    "VMEM",
                    "vmcnt",
                    target.spec().max_vmcnt,
                ),
                (
                    &st.lgkm,
                    true,
                    OpClass::DsWrite,
                    "DS write",
                    "LGKM",
                    "lgkmcnt",
                    target.spec().max_lgkmcnt,
                ),
            ] {
                if let Some(pending) = queue
                    .iter()
                    .filter(|p| {
                        p.class == class
                            || (check_lgkm_flat && p.is_flat && p.class == OpClass::VmemStore)
                    })
                    .min_by_key(|p| p.younger)
                {
                    let younger = pending.younger;
                    let wait_n = if younger >= usize::from(limit) {
                        0
                    } else {
                        younger
                    };
                    diags.push(Diag {
                        severity: Severity::Error,
                        kind: DiagKind::WaitCount,
                        instr_index: Some(i),
                        byte_offset: ins.byte_offset,
                        line: Some(ins.line),
                        instr_text: ins.text.clone(),
                        message: format!(
                            "s_barrier executes while {name} `{}` (line {}) is still in flight \
                             ({younger} younger {kind} op(s)); insert `s_waitcnt {counter}({wait_n})` before barrier",
                            pending.producer_text, pending.producer_line
                        ),
                    });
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
                        let is_sat = if queue_name == "vmcnt" {
                            st.vm_saturated && younger >= usize::from(target.spec().max_vmcnt)
                        } else {
                            st.lgkm_saturated && younger >= usize::from(target.spec().max_lgkmcnt)
                        };
                        let need = if is_sat { 0 } else { younger };
                        diags.push(Diag {
                            severity: Severity::Error,
                            kind: DiagKind::WaitCount,
                            instr_index: Some(i),
                            byte_offset: ins.byte_offset,
                            line: Some(ins.line),
                            instr_text: ins.text.clone(),
                            message: format!(
                                "reads {}{} before `{}` (line {}) is covered by `{queue_name}` \
                                 ({younger} younger op(s) in flight; need `s_waitcnt {queue_name}({need})`)",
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

        // Check 3: WAW hazard (overwriting a register with an unwaited load still pending on another queue or ALU).
        let cls = spec.map(|s| s.class);
        let cur_is_flat = ins.mnemonic.starts_with("flat_");
        for (is_vm, queue_name, queue) in [(true, "vmcnt", &st.vm), (false, "lgkmcnt", &st.lgkm)] {
            'waw_loop: for w in &writes {
                for pending in queue.iter().rev() {
                    if pending.writes.contains(w)
                        && !same_ordered_load_queue(
                            cls,
                            cur_is_flat,
                            pending.class,
                            pending.is_flat,
                            is_vm,
                        )
                    {
                        let younger = pending.younger;
                        let is_sat = if is_vm {
                            st.vm_saturated && younger >= usize::from(target.spec().max_vmcnt)
                        } else {
                            st.lgkm_saturated && younger >= usize::from(target.spec().max_lgkmcnt)
                        };
                        let need = if is_sat { 0 } else { younger };
                        diags.push(Diag {
                            severity: Severity::Error,
                            kind: DiagKind::WaitCount,
                            instr_index: Some(i),
                            byte_offset: ins.byte_offset,
                            line: Some(ins.line),
                            instr_text: ins.text.clone(),
                            message: format!(
                                "overwrites {}{} while earlier load `{}` (line {}) is still unwaited \
                                 (WAW late-return hazard; need `s_waitcnt {queue_name}({need})` or drop dead load)",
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
        if let Some(old) = dst.iter_mut().find(|x| x.producer_idx == item.producer_idx) {
            old.younger = old.younger.min(item.younger);
        } else {
            dst.push(item.clone());
        }
    }
}

fn step_asm_queue_meta(
    ins: &ParsedInstruction,
    m: &WaitMeta,
    producer_idx: usize,
    st: &mut AsmQueueState,
    max_vm: usize,
    max_lgkm: usize,
    keep_text: bool,
) {
    // Capped age is still a lower bound on younger ordered issues. Only the
    // maximum encoded wait is a no-op. Saturation still blocks wait deletion.
    if m.is_wait {
        if let Some(v) = m.wait_vm.filter(|&v| usize::from(v) < max_vm) {
            if v == 0 {
                st.vm.clear();
                st.vm_saturated = false;
            } else {
                st.vm.retain(|x| x.younger < usize::from(v));
            }
        }
        if let Some(l) = m.wait_lgkm.filter(|&l| usize::from(l) < max_lgkm) {
            if l == 0 {
                st.lgkm.clear();
                st.lgkm_saturated = false;
            } else {
                st.lgkm.retain(|x| x.younger < usize::from(l));
            }
        }
        return;
    }

    let Some(spec) = m.spec else {
        return;
    };
    let is_flat = ins.mnemonic.starts_with("flat_");
    let op_unordered = is_unordered_lgkm_op(spec.class);
    let op_returns_vm =
        matches!(spec.class, OpClass::VmemLoad | OpClass::ScratchLoad) || !m.writes.is_empty();
    let op_is_non_returning_store =
        matches!(spec.class, OpClass::VmemStore | OpClass::ScratchStore) && !op_returns_vm;
    let make_op = || InFlightOp {
        younger: 0,
        class: spec.class,
        is_flat,
        returns_vm: op_returns_vm,
        writes: m.writes.clone(),
        producer_idx,
        producer_line: ins.line,
        producer_offset: ins.byte_offset,
        producer_text: if keep_text {
            ins.text.clone()
        } else {
            String::new()
        },
    };
    let push_op =
        |pending: &mut Vec<InFlightOp>, saturated: &mut bool, cap: usize, op: InFlightOp| {
            pending.retain_mut(|old| {
                let old_unordered = is_unordered_lgkm_op(old.class);
                if can_order_queue_pair(
                    old_unordered,
                    old.is_flat,
                    old.returns_vm,
                    op_unordered,
                    is_flat,
                    op_is_non_returning_store,
                ) {
                    old.younger += 1;
                }
                if old.younger >= cap {
                    old.younger = cap;
                    *saturated = true;
                }
                // A loop can issue the same producer again before its previous issue retires.
                // Deduplication loses queue depth until a full drain; mark saturated conservatively.
                if old.producer_idx == op.producer_idx {
                    *saturated = true;
                    return false;
                }
                true
            });
            pending.push(op);
        };
    match spec.queue {
        WaitQueue::Vmcnt => {
            push_op(&mut st.vm, &mut st.vm_saturated, max_vm, make_op());
            if is_flat {
                push_op(&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm, make_op());
            }
        }
        WaitQueue::Lgkmcnt => push_op(&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm, make_op()),
        _ => {}
    }
}

pub(crate) fn physical_rw_sets(
    ins: &ParsedInstruction,
    class: Option<OpClass>,
) -> (Vec<PhysReg>, Vec<PhysReg>) {
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    physical_accesses(ins, class, |reg, read, write| {
        if read {
            reads.push(reg);
        }
        if write {
            writes.push(reg);
        }
    });
    (writes, reads)
}

fn physical_accesses(
    ins: &ParsedInstruction,
    class: Option<OpClass>,
    mut visit: impl FnMut(PhysReg, bool, bool),
) {
    crate::operands::asm_accesses(ins, class, |_, op, read, write| {
        if let ParsedOperand::Reg { file, start, count } = op {
            for k in 0..*count {
                visit(
                    PhysReg {
                        file: *file,
                        idx: start + k,
                    },
                    read,
                    write,
                );
            }
        }
    });
}

/// Fold an uninterrupted run of explicit wait clauses. A raw immediate
/// (including zero) has different defaults and must remain a boundary.
pub fn fold_waits(run: &[Instr]) -> Option<Instr> {
    let mut limits = std::collections::BTreeMap::<String, u8>::new();
    for ins in run {
        if ins.mnemonic != "s_waitcnt"
            || ins.label.is_some()
            || ins.mods.is_empty()
            || !ins.srcs.is_empty()
            || !ins.dsts.is_empty()
        {
            return None;
        }
        for m in &ins.mods {
            let InstrMod::WaitCnt { counter, value } = m else {
                return None;
            };
            limits
                .entry(counter.trim().to_ascii_lowercase())
                .and_modify(|v| *v = (*v).min(*value))
                .or_insert(*value);
        }
    }
    (!run.is_empty()).then(|| {
        Instr::op(
            "s_waitcnt",
            vec![],
            vec![],
            limits
                .into_iter()
                .map(|(counter, value)| InstrMod::WaitCnt { counter, value })
                .collect(),
        )
    })
}
