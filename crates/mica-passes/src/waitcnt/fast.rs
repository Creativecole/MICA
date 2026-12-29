//! Zero-allocation bitset wait verifier over compressed basic blocks for binary rewrite loops.

use mica_isa::{asm::RegFile as AsmRegFile, lookup_op, OpClass, Target, WaitQueue};

use super::{
    can_order_queue_pair, is_unordered_lgkm_op, physical_accesses, same_ordered_load_queue, PhysReg,
};

/// Fixed-size `Copy` physical register bitset for zero-allocation wait verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PhysRegMask {
    v: [u64; 4],
    a: [u64; 4],
    s: [u64; 2],
}

impl PhysRegMask {
    #[inline]
    pub(crate) fn insert(&mut self, reg: PhysReg) {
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
    pub(crate) fn insert_ir(&mut self, file: mica_ir::RegFile, idx: u16) {
        let i = idx as usize;
        let word = i / 64;
        let bit = 1u64 << (i % 64);
        match file {
            mica_ir::RegFile::V if word < 4 => self.v[word] |= bit,
            mica_ir::RegFile::A if word < 4 => self.a[word] |= bit,
            mica_ir::RegFile::S if word < 2 => self.s[word] |= bit,
            _ => {}
        }
    }

    #[inline]
    pub(crate) fn contains_ir(&self, file: mica_ir::RegFile, idx: u16) -> bool {
        let i = idx as usize;
        let word = i / 64;
        let bit = 1u64 << (i % 64);
        match file {
            mica_ir::RegFile::V if word < 4 => (self.v[word] & bit) != 0,
            mica_ir::RegFile::A if word < 4 => (self.a[word] & bit) != 0,
            mica_ir::RegFile::S if word < 2 => (self.s[word] & bit) != 0,
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn union_assign(&mut self, other: &Self) {
        for i in 0..4 {
            self.v[i] |= other.v[i];
            self.a[i] |= other.a[i];
        }
        self.s[0] |= other.s[0];
        self.s[1] |= other.s[1];
    }

    #[inline]
    pub(crate) fn union_file_assign(&mut self, file: mica_ir::RegFile, other: &Self) {
        match file {
            mica_ir::RegFile::V => {
                for i in 0..4 {
                    self.v[i] |= other.v[i];
                }
            }
            mica_ir::RegFile::A => {
                for i in 0..4 {
                    self.a[i] |= other.a[i];
                }
            }
            mica_ir::RegFile::S => {
                self.s[0] |= other.s[0];
                self.s[1] |= other.s[1];
            }
        }
    }

    #[inline]
    pub(crate) fn sub_assign(&mut self, other: &Self) {
        for i in 0..4 {
            self.v[i] &= !other.v[i];
            self.a[i] &= !other.a[i];
        }
        self.s[0] &= !other.s[0];
        self.s[1] &= !other.s[1];
    }

    #[inline]
    pub(crate) fn file_words(&self, file: mica_ir::RegFile) -> &[u64] {
        match file {
            mica_ir::RegFile::V => &self.v,
            mica_ir::RegFile::A => &self.a,
            mica_ir::RegFile::S => &self.s,
        }
    }

    #[inline]
    pub(crate) fn has_any_file(&self, file: mica_ir::RegFile) -> bool {
        self.file_words(file).iter().any(|&w| w != 0)
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        (self.v[0]
            | self.v[1]
            | self.v[2]
            | self.v[3]
            | self.a[0]
            | self.a[1]
            | self.a[2]
            | self.a[3]
            | self.s[0]
            | self.s[1])
            == 0
    }

    #[inline]
    pub(crate) fn from_slice(regs: &[PhysReg]) -> Self {
        let mut m = Self::default();
        for &r in regs {
            m.insert(r);
        }
        m
    }

    #[inline]
    pub(crate) fn intersects(&self, other: &Self) -> bool {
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

#[derive(Clone)]
pub(crate) struct FastWaitMeta {
    pub(crate) is_wait: bool,
    pub(crate) is_flat: bool,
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
    is_flat: bool,
    returns_vm: bool,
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
            if ins.mnemonic.trim().eq_ignore_ascii_case("s_waitcnt") {
                let (vm, lgkm, _) = ins.wait_counts();
                return FastWaitMeta {
                    is_wait: true,
                    is_flat: false,
                    wait_vm: vm,
                    wait_lgkm: lgkm,
                    spec: None,
                    writes: PhysRegMask::default(),
                    reads: PhysRegMask::default(),
                };
            }
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let mut reads = PhysRegMask::default();
            let mut writes = PhysRegMask::default();
            physical_accesses(ins, spec.map(|s| s.class), |reg, read, write| {
                if read {
                    reads.insert(reg);
                }
                if write {
                    writes.insert(reg);
                }
            });
            FastWaitMeta {
                is_wait: false,
                is_flat: ins.mnemonic.starts_with("flat_"),
                wait_vm: None,
                wait_lgkm: None,
                spec,
                writes,
                reads,
            }
        })
        .collect()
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
    // Capped age is still a lower bound on younger ordered issues. Only the
    // maximum encoded wait is a no-op. Saturation still blocks wait deletion.
    if m.is_wait {
        if let Some(v) = m.wait_vm.filter(|&v| u16::from(v) < max_vm) {
            if v == 0 {
                st.vm.clear();
                st.vm_saturated = false;
            } else {
                st.vm.retain(|x| x.younger < u16::from(v));
            }
        }
        if let Some(l) = m.wait_lgkm.filter(|&l| u16::from(l) < max_lgkm) {
            if l == 0 {
                st.lgkm.clear();
                st.lgkm_saturated = false;
            } else {
                st.lgkm.retain(|x| x.younger < u16::from(l));
            }
        }
        return;
    }
    let Some(spec) = m.spec else {
        return;
    };
    let op_unordered = is_unordered_lgkm_op(spec.class);
    let op_returns_vm =
        matches!(spec.class, OpClass::VmemLoad | OpClass::ScratchLoad) || !m.writes.is_empty();
    let op_is_non_returning_store =
        matches!(spec.class, OpClass::VmemStore | OpClass::ScratchStore) && !op_returns_vm;
    let push_fast = |pending: &mut Vec<FastInFlightOp>, saturated: &mut bool, cap: u16| {
        pending.retain_mut(|old| {
            let old_unordered = is_unordered_lgkm_op(old.class);
            if can_order_queue_pair(
                old_unordered,
                old.is_flat,
                old.returns_vm,
                op_unordered,
                m.is_flat,
                op_is_non_returning_store,
            ) {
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
            is_flat: m.is_flat,
            returns_vm: op_returns_vm,
            producer_idx,
            writes: m.writes,
        });
    };
    match spec.queue {
        WaitQueue::Vmcnt => {
            push_fast(&mut st.vm, &mut st.vm_saturated, max_vm);
            if m.is_flat {
                push_fast(&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm);
            }
        }
        WaitQueue::Lgkmcnt => push_fast(&mut st.lgkm, &mut st.lgkm_saturated, max_lgkm),
        _ => {}
    }
}

#[inline]
fn fast_state_clean_at(m: &FastWaitMeta, q: &FastQueueState) -> bool {
    let cls = m.spec.map(|s| s.class);
    if matches!(cls, Some(OpClass::Barrier)) {
        return !q.vm.iter().any(|p| p.class == OpClass::VmemLdsDma)
            && !q.lgkm.iter().any(|p| {
                p.class == OpClass::DsWrite || (p.is_flat && p.class == OpClass::VmemStore)
            });
    }
    if q.vm.iter().any(|p| m.reads.intersects(&p.writes))
        || q.lgkm.iter().any(|p| m.reads.intersects(&p.writes))
    {
        return false;
    }
    for (is_vm, queue) in [(true, &q.vm), (false, &q.lgkm)] {
        for pending in queue.iter().rev() {
            if m.writes.intersects(&pending.writes)
                && !same_ordered_load_queue(cls, m.is_flat, pending.class, pending.is_flat, is_vm)
            {
                return false;
            }
        }
    }
    true
}

/// Fast block-level RPO wait verifier with monotone fail-fast on RAW/WAW/barrier violations.
pub(crate) fn verify_flow_waits_clean_with_cfg(
    bcfg: &crate::flow::BlockCfg,
    meta: &[FastWaitMeta],
    target: Target,
) -> bool {
    let nb = bcfg.blocks.len();
    let max_vm = u16::from(target.spec().max_vmcnt);
    let max_lgkm = u16::from(target.spec().max_lgkmcnt);

    let mut block_out: Vec<FastQueueState> = vec![FastQueueState::default(); nb];
    let mut st = FastQueueState::default();
    let mut dirty = vec![true; nb];
    let mut changed = true;
    let mut passes = 0usize;
    let max_passes = nb.saturating_add(64).max(256);

    while changed {
        changed = false;
        passes += 1;
        if passes > max_passes {
            return false;
        }
        for &bid in &bcfg.rpo {
            if !std::mem::take(&mut dirty[bid]) {
                continue;
            }
            let block = &bcfg.blocks[bid];
            st.vm.clear();
            st.lgkm.clear();
            st.vm_saturated = false;
            st.lgkm_saturated = false;
            for &pb in &block.preds {
                merge_fast_queue(&mut st.vm, &block_out[pb].vm);
                merge_fast_queue(&mut st.lgkm, &block_out[pb].lgkm);
                st.vm_saturated |= block_out[pb].vm_saturated;
                st.lgkm_saturated |= block_out[pb].lgkm_saturated;
            }
            for (offset, m) in meta[block.start..block.end].iter().enumerate() {
                let i = block.start + offset;
                if !fast_state_clean_at(m, &st) {
                    return false;
                }
                step_fast_queue(m, i as u32, &mut st, max_vm, max_lgkm);
            }
            if st != block_out[bid] {
                block_out[bid].vm.clone_from(&st.vm);
                block_out[bid].lgkm.clone_from(&st.lgkm);
                block_out[bid].vm_saturated = st.vm_saturated;
                block_out[bid].lgkm_saturated = st.lgkm_saturated;
                for &succ in &block.succs {
                    dirty[succ] = true;
                }
                changed = true;
            }
        }
    }
    true
}

pub(crate) fn verify_flow_waits_clean(flow: &crate::flow::Flow, target: Target) -> bool {
    let bcfg = flow.block_cfg();
    let meta = precompute_fast_wait_meta(flow);
    verify_flow_waits_clean_with_cfg(&bcfg, &meta, target)
}
