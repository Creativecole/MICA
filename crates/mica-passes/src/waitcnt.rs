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
            let sat = self.vm_saturated;
            self.vm
                .retain(|x| x.younger < keep || (sat && x.younger >= limit));
        }
    }
    fn drain_lgkm(&mut self, keep: usize, limit: usize) {
        if keep == 0 {
            self.lgkm.clear();
            self.lgkm_saturated = false;
        } else {
            let sat = self.lgkm_saturated;
            self.lgkm
                .retain(|x| x.younger < keep || (sat && x.younger >= limit));
        }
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
                let (vm_need, lgkm_need) = resolve_wait_target(target, &st, max_vm, max_lgkm);
                resolved_waits[i] = Some((vm_need, lgkm_need));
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

fn resolve_wait_target(
    target: &WaitTarget,
    st: &QueueState,
    max_vm: usize,
    max_lgkm: usize,
) -> (Option<u8>, Option<u8>) {
    match target {
        WaitTarget::Queue { counter, count } => match counter.as_str() {
            "vmcnt" => (Some(*count), None),
            "lgkmcnt" => (None, Some(*count)),
            _ => (Some(0), Some(0)),
        },
        WaitTarget::LdsRegion(region) => {
            let vm = min_younger_for(
                &st.vm,
                st.vm_saturated,
                max_vm,
                |t| matches!(t, PendingTag::LdsRegion(r) if r == region),
            );
            let lgkm = min_younger_for(
                &st.lgkm,
                st.lgkm_saturated,
                max_lgkm,
                |t| matches!(t, PendingTag::LdsRegion(r) if r == region),
            );
            (vm, lgkm)
        }
        WaitTarget::Values(vals) => {
            let set: HashSet<ValId> = vals.iter().copied().collect();
            let vm = min_younger_for(
                &st.vm,
                st.vm_saturated,
                max_vm,
                |t| matches!(t, PendingTag::Value(v) if set.contains(v)),
            );
            let lgkm = min_younger_for(
                &st.lgkm,
                st.lgkm_saturated,
                max_lgkm,
                |t| matches!(t, PendingTag::Value(v) if set.contains(v)),
            );
            (vm, lgkm)
        }
    }
}

fn min_younger_for(
    q: &[Pending],
    saturated: bool,
    limit: usize,
    pred: impl Fn(&PendingTag) -> bool,
) -> Option<u8> {
    let mut found = None;
    for x in q {
        if pred(&x.tag) {
            let y = if x.younger >= limit {
                let _ = saturated;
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
    if ins.mnemonic == "s_waitcnt" {
        for m in &ins.mods {
            if let InstrMod::WaitCnt { counter, value } = m {
                match counter.as_str() {
                    "vmcnt" => st.drain_vm(usize::from(*value), max_vm),
                    "lgkmcnt" => st.drain_lgkm(usize::from(*value), max_lgkm),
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

    let (q, saturated, limit) = match spec.queue {
        WaitQueue::Vmcnt => (&mut st.vm, &mut st.vm_saturated, max_vm),
        WaitQueue::Lgkmcnt => (&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm),
        _ => return,
    };
    let unordered = matches!(spec.class, OpClass::Smem | OpClass::Clock);
    for x in q.iter_mut() {
        if !unordered && !x.unordered {
            x.younger += 1;
        }
        if x.younger >= limit {
            x.younger = limit;
            *saturated = true;
        }
    }
    q.retain(|x| x.tag != tag);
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
pub(crate) struct PhysReg {
    pub(crate) file: AsmRegFile,
    pub(crate) idx: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InFlightOp {
    pub(crate) younger: usize,
    pub(crate) class: OpClass,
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

/// Fixed-size `Copy` physical register bitset for zero-allocation wait verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PhysRegMask {
    v: [u64; 4],
    a: [u64; 4],
    s: [u64; 2],
}

impl PhysRegMask {
    #[inline]
    fn insert(&mut self, reg: PhysReg) {
        let idx = reg.idx as usize;
        let word = idx / 64;
        let bit = 1u64 << (idx % 64);
        match reg.file {
            AsmRegFile::V if word < 4 => self.v[word] |= bit,
            AsmRegFile::A if word < 4 => self.a[word] |= bit,
            AsmRegFile::S if word < 2 => self.s[word] |= bit,
            _ => {}
        }
    }

    #[inline]
    fn from_slice(regs: &[PhysReg]) -> Self {
        let mut m = Self::default();
        for &r in regs {
            m.insert(r);
        }
        m
    }

    #[inline]
    fn intersects(&self, other: &Self) -> bool {
        (self.v[0] & other.v[0]
            | self.v[1] & other.v[1]
            | self.v[2] & other.v[2]
            | self.v[3] & other.v[3]
            | self.a[0] & other.a[0]
            | self.a[1] & other.a[1]
            | self.a[2] & other.a[2]
            | self.a[3] & other.a[3]
            | self.s[0] & other.s[0]
            | self.s[1] & other.s[1])
            != 0
    }
}

pub(crate) struct FastWaitMeta {
    pub(crate) is_wait: bool,
    pub(crate) wait_vm: Option<u8>,
    pub(crate) wait_lgkm: Option<u8>,
    pub(crate) spec: Option<&'static mica_isa::OpSpec>,
    pub(crate) writes: PhysRegMask,
    pub(crate) reads: PhysRegMask,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FastInFlightOp {
    younger: u16,
    class: OpClass,
    producer_idx: u32,
    writes: PhysRegMask,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FastQueueState {
    vm: Vec<FastInFlightOp>,
    lgkm: Vec<FastInFlightOp>,
    vm_saturated: bool,
    lgkm_saturated: bool,
}

pub(crate) fn precompute_fast_wait_meta(flow: &crate::flow::Flow) -> Vec<FastWaitMeta> {
    flow.instrs
        .iter()
        .map(|ins| {
            if ins.mnemonic == "s_waitcnt" {
                let (vm, lgkm, _) = ins.wait_counts();
                return FastWaitMeta {
                    is_wait: true,
                    wait_vm: vm,
                    wait_lgkm: lgkm,
                    spec: None,
                    writes: PhysRegMask::default(),
                    reads: PhysRegMask::default(),
                };
            }
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let (writes, reads) = physical_rw_sets(ins, spec.map(|s| s.class));
            FastWaitMeta {
                is_wait: false,
                wait_vm: None,
                wait_lgkm: None,
                spec,
                writes: PhysRegMask::from_slice(&writes),
                reads: PhysRegMask::from_slice(&reads),
            }
        })
        .collect()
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
            if ins.mnemonic == "s_waitcnt" {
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
            let (writes, _) = physical_rw_sets(ins, spec.map(|s| s.class));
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

fn analyze_asm_queues_with_meta(
    flow: &crate::flow::Flow,
    meta: &[WaitMeta],
    target: Target,
    keep_text: bool,
) -> Result<Vec<AsmQueueState>, String> {
    let n = flow.instrs.len();
    let max_vm = usize::from(target.spec().max_vmcnt);
    let max_lgkm = usize::from(target.spec().max_lgkmcnt);

    // Forward worklist fixpoint computing conservative in-flight queues at each instruction entry.
    let mut in_q: Vec<AsmQueueState> = vec![AsmQueueState::default(); n];
    let mut out_q: Vec<AsmQueueState> = vec![AsmQueueState::default(); n];
    let mut in_work = vec![false; n];
    let mut work = std::collections::VecDeque::new();
    for i in 0..n {
        if flow.reachable[i] {
            in_work[i] = true;
            work.push_back(i);
        }
    }

    let mut steps = 0usize;
    let max_steps = n.saturating_mul(n.saturating_add(64)).max(256);
    while let Some(i) = work.pop_front() {
        in_work[i] = false;
        steps += 1;
        if steps > max_steps {
            return Err("assembly wait analysis did not converge".into());
        }
        let mut st = AsmQueueState::default();
        for &p in &flow.preds[i] {
            if flow.reachable[p] {
                merge_asm_queue(&mut st.vm, &out_q[p].vm);
                merge_asm_queue(&mut st.lgkm, &out_q[p].lgkm);
                st.vm_saturated |= out_q[p].vm_saturated;
                st.lgkm_saturated |= out_q[p].lgkm_saturated;
            }
        }
        in_q[i] = st.clone();

        step_asm_queue_meta(
            &flow.instrs[i],
            &meta[i],
            i,
            &mut st,
            max_vm,
            max_lgkm,
            keep_text,
        );
        if st != out_q[i] {
            out_q[i] = st;
            for &s in &flow.succs[i] {
                if flow.reachable[s] && !in_work[s] {
                    in_work[s] = true;
                    work.push_back(s);
                }
            }
        }
    }
    Ok(in_q)
}

/// Independently verifies `s_waitcnt` coverage across every reachable CFG path of raw AMDGCN
/// assembly text (`vmcnt` and `lgkmcnt` RAW, WAW, and unwaited LDS-DMA-before-barrier bugs).
pub fn verify_asm_waits(asm_text: &str, target: Target) -> Vec<Diag> {
    let flow = match crate::flow::flow(asm_text) {
        Ok(f) => f,
        Err(msg) => return vec![flow_error(msg)],
    };
    verify_flow_waits(&flow, target)
}

#[inline]
fn merge_fast_queue(dst: &mut Vec<FastInFlightOp>, src: &[FastInFlightOp]) {
    for &item in src {
        if let Some(old) = dst.iter_mut().find(|x| x.producer_idx == item.producer_idx) {
            old.younger = old.younger.min(item.younger);
        } else {
            dst.push(item);
        }
    }
}

#[inline]
fn step_fast_queue(
    m: &FastWaitMeta,
    producer_idx: u32,
    st: &mut FastQueueState,
    max_vm: u16,
    max_lgkm: u16,
) {
    if m.is_wait {
        if let Some(v) = m.wait_vm.filter(|&v| u16::from(v) < max_vm) {
            if v == 0 {
                st.vm.clear();
                st.vm_saturated = false;
            } else {
                let sat = st.vm_saturated;
                let vu = u16::from(v);
                st.vm
                    .retain(|x| x.younger < vu || (sat && x.younger >= max_vm));
            }
        }
        if let Some(l) = m.wait_lgkm.filter(|&l| u16::from(l) < max_lgkm) {
            if l == 0 {
                st.lgkm.clear();
                st.lgkm_saturated = false;
            } else {
                let sat = st.lgkm_saturated;
                let lu = u16::from(l);
                st.lgkm
                    .retain(|x| x.younger < lu || (sat && x.younger >= max_lgkm));
            }
        }
        return;
    }
    let Some(spec) = m.spec else {
        return;
    };
    let (pending, saturated, cap) = match spec.queue {
        WaitQueue::Vmcnt => (&mut st.vm, &mut st.vm_saturated, max_vm),
        WaitQueue::Lgkmcnt => (&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm),
        _ => return,
    };
    let op_unordered = matches!(spec.class, OpClass::Smem | OpClass::Clock);
    pending.retain_mut(|old| {
        let old_unordered = matches!(old.class, OpClass::Smem | OpClass::Clock);
        if !old_unordered && !op_unordered {
            old.younger += 1;
        }
        if old.younger >= cap {
            old.younger = cap;
            *saturated = true;
        }
        if old.producer_idx == producer_idx {
            *saturated = true;
            return false;
        }
        true
    });
    pending.push(FastInFlightOp {
        younger: 0,
        class: spec.class,
        producer_idx,
        writes: m.writes,
    });
}

pub(crate) fn verify_flow_waits_clean_with_meta(
    flow: &crate::flow::Flow,
    meta: &[FastWaitMeta],
    target: Target,
) -> bool {
    let n = flow.instrs.len();
    let max_vm = u16::from(target.spec().max_vmcnt);
    let max_lgkm = u16::from(target.spec().max_lgkmcnt);

    let mut in_q: Vec<FastQueueState> = vec![FastQueueState::default(); n];
    let mut out_q: Vec<FastQueueState> = vec![FastQueueState::default(); n];
    let mut in_work = vec![false; n];
    let mut work = std::collections::VecDeque::new();
    for i in 0..n {
        if flow.reachable[i] {
            in_work[i] = true;
            work.push_back(i);
        }
    }

    let mut steps = 0usize;
    let max_steps = n.saturating_mul(n.saturating_add(64)).max(256);
    let mut st = FastQueueState::default();
    while let Some(i) = work.pop_front() {
        in_work[i] = false;
        steps += 1;
        if steps > max_steps {
            return false;
        }
        st.vm.clear();
        st.lgkm.clear();
        st.vm_saturated = false;
        st.lgkm_saturated = false;
        for &p in &flow.preds[i] {
            if flow.reachable[p] {
                merge_fast_queue(&mut st.vm, &out_q[p].vm);
                merge_fast_queue(&mut st.lgkm, &out_q[p].lgkm);
                st.vm_saturated |= out_q[p].vm_saturated;
                st.lgkm_saturated |= out_q[p].lgkm_saturated;
            }
        }
        in_q[i].vm.clone_from(&st.vm);
        in_q[i].lgkm.clone_from(&st.lgkm);
        in_q[i].vm_saturated = st.vm_saturated;
        in_q[i].lgkm_saturated = st.lgkm_saturated;

        step_fast_queue(&meta[i], i as u32, &mut st, max_vm, max_lgkm);
        if st != out_q[i] {
            out_q[i].vm.clone_from(&st.vm);
            out_q[i].lgkm.clone_from(&st.lgkm);
            out_q[i].vm_saturated = st.vm_saturated;
            out_q[i].lgkm_saturated = st.lgkm_saturated;
            for &s in &flow.succs[i] {
                if flow.reachable[s] && !in_work[s] {
                    in_work[s] = true;
                    work.push_back(s);
                }
            }
        }
    }

    for i in 0..n {
        if !flow.reachable[i] {
            continue;
        }
        let m = &meta[i];
        let q = &in_q[i];
        let cls = m.spec.map(|s| s.class);
        if matches!(cls, Some(OpClass::Barrier)) {
            if q.vm.iter().any(|p| p.class == OpClass::VmemLdsDma)
                || q.lgkm.iter().any(|p| p.class == OpClass::DsWrite)
            {
                return false;
            }
            continue;
        }
        if q.vm.iter().any(|p| m.reads.intersects(&p.writes))
            || q.lgkm.iter().any(|p| m.reads.intersects(&p.writes))
        {
            return false;
        }
        for (is_vm, queue) in [(true, &q.vm), (false, &q.lgkm)] {
            for pending in queue.iter().rev() {
                if m.writes.intersects(&pending.writes)
                    && !same_ordered_load_queue(cls, pending.class, is_vm)
                {
                    return false;
                }
            }
        }
    }
    true
}

pub(crate) fn verify_flow_waits_clean(flow: &crate::flow::Flow, target: Target) -> bool {
    let meta = precompute_fast_wait_meta(flow);
    verify_flow_waits_clean_with_meta(flow, &meta, target)
}

fn same_ordered_load_queue(cur: Option<OpClass>, pending: OpClass, is_vm: bool) -> bool {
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

        // Check 1: s_barrier with unwaited VMEM-to-LDS DMA or DS write still in flight.
        if matches!(spec.map(|s| s.class), Some(OpClass::Barrier)) {
            for pending in &st.vm {
                if pending.class == OpClass::VmemLdsDma {
                    let younger = pending.younger;
                    let wait_n =
                        if st.vm_saturated && younger >= usize::from(target.spec().max_vmcnt) {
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
                            "s_barrier executes while LDS DMA `{}` (line {}) is still in flight \
                             ({younger} younger VMEM op(s)); insert `s_waitcnt vmcnt({wait_n})` before barrier",
                            pending.producer_text, pending.producer_line
                        ),
                    });
                    break;
                }
            }
            for pending in &st.lgkm {
                if pending.class == OpClass::DsWrite {
                    let younger = pending.younger;
                    let wait_n =
                        if st.lgkm_saturated && younger >= usize::from(target.spec().max_lgkmcnt) {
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
                            "s_barrier executes while DS write `{}` (line {}) is still in flight \
                             ({younger} younger LGKM op(s)); insert `s_waitcnt lgkmcnt({wait_n})` before barrier",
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
        for (is_vm, queue_name, queue) in [(true, "vmcnt", &st.vm), (false, "lgkmcnt", &st.lgkm)] {
            'waw_loop: for w in &writes {
                for pending in queue.iter().rev() {
                    if pending.writes.contains(w)
                        && !same_ordered_load_queue(cls, pending.class, is_vm)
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
    if m.is_wait {
        if let Some(v) = m.wait_vm.filter(|&v| usize::from(v) < max_vm) {
            if v == 0 {
                st.vm.clear();
                st.vm_saturated = false;
            } else {
                let sat = st.vm_saturated;
                st.vm
                    .retain(|x| x.younger < usize::from(v) || (sat && x.younger >= max_vm));
            }
        }
        if let Some(l) = m.wait_lgkm.filter(|&l| usize::from(l) < max_lgkm) {
            if l == 0 {
                st.lgkm.clear();
                st.lgkm_saturated = false;
            } else {
                let sat = st.lgkm_saturated;
                st.lgkm
                    .retain(|x| x.younger < usize::from(l) || (sat && x.younger >= max_lgkm));
            }
        }
        return;
    }

    let Some(spec) = m.spec else {
        return;
    };
    let (pending, saturated, cap) = match spec.queue {
        WaitQueue::Vmcnt => (&mut st.vm, &mut st.vm_saturated, max_vm),
        WaitQueue::Lgkmcnt => (&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm),
        _ => return,
    };
    let op = InFlightOp {
        younger: 0,
        class: spec.class,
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
    // SMEM and Clock completions cannot establish ordering for other LGKM events.
    let op_unordered = matches!(op.class, OpClass::Smem | OpClass::Clock);
    pending.retain_mut(|old| {
        let old_unordered = matches!(old.class, OpClass::Smem | OpClass::Clock);
        if !old_unordered && !op_unordered {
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
}

pub(crate) fn physical_rw_sets(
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
            let returning_atomic = mnem.contains("_rtn")
                || ((mnem.contains("_atomic_")
                    || mnem.starts_with("ds_add")
                    || mnem.starts_with("ds_sub")
                    || mnem.starts_with("ds_min")
                    || mnem.starts_with("ds_max"))
                    && ins
                        .mods
                        .iter()
                        .any(|m| matches!(m, mica_isa::asm::ParsedMod::Flag(f) if f == "glc")));
            if returning_atomic {
                if let Some(op0) = ins.operands.first() {
                    expand_phys(op0, &mut writes);
                }
            }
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
            let base = mnem
                .strip_suffix("_e64")
                .or_else(|| mnem.strip_suffix("_e32"))
                .unwrap_or(mnem);
            let is_swap = matches!(
                base,
                "v_swap_b32" | "v_permlane16_swap_b32" | "v_permlane32_swap_b32"
            );
            let is_rmw = mnem.starts_with("s_addk_")
                || mnem.starts_with("s_mulk_")
                || mnem.starts_with("s_cmov_")
                || mnem.starts_with("v_fmac_")
                || mnem.starts_with("v_mac_")
                || mnem.starts_with("v_pk_fmac_")
                || mnem.starts_with("v_dot")
                || mnem.starts_with("v_cvt_pk_fp8_")
                || mnem.starts_with("v_cvt_pk_bf8_")
                || base == "v_writelane_b32"
                || mnem.contains("_d16");
            let has_sdst = (mnem == "v_add_co_u32_e64" && ins.operands.len() == 4)
                || (mnem == "v_addc_co_u32_e64" && ins.operands.len() == 5)
                || (mnem == "v_sub_co_u32_e64" && ins.operands.len() == 4)
                || (mnem == "v_subb_co_u32_e64" && ins.operands.len() == 5);
            if is_swap {
                for op in ins.operands.iter().take(2) {
                    expand_phys(op, &mut writes);
                    expand_phys(op, &mut reads);
                }
                for op in ins.operands.iter().skip(2) {
                    expand_phys(op, &mut reads);
                }
            } else {
                if let Some(op0) = ins.operands.first() {
                    expand_phys(op0, &mut writes);
                    if is_rmw {
                        expand_phys(op0, &mut reads);
                    }
                }
                if has_sdst {
                    if let Some(op1) = ins.operands.get(1) {
                        expand_phys(op1, &mut writes);
                    }
                    for op in ins.operands.iter().skip(2) {
                        expand_phys(op, &mut reads);
                    }
                } else {
                    for op in ins.operands.iter().skip(1) {
                        expand_phys(op, &mut reads);
                    }
                }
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
                .entry(counter.clone())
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
