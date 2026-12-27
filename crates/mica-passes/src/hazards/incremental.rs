//! Incremental zero-allocation wait-state hazard model and dynamic path checker.

use mica_isa::{asm::ParsedInstruction, lookup_op, OpClass, OpSpec, Target};

use super::{
    asm_lane_select_mask, asm_reg_sets, asm_wait_states, check_consumer_need, producer_deficits,
    record_producer, record_producer_compact, ProducerEvent, ProducerKind, RegMask,
    MAX_HAZARD_WINDOW,
};

/// Zero-allocation incremental wait-state hazard model for local rewrite checks.
pub(crate) struct HazardModel<'a> {
    flow: &'a crate::flow::Flow,
    events: Vec<Vec<(ProducerKind, RegMask)>>,
    steps: Vec<u32>,
    mfma_steps: Vec<u32>,
    barriers: Vec<bool>,
    consumers: Vec<(RegMask, RegMask, RegMask, RegMask, RegMask)>,
    specs: Vec<Option<&'static OpSpec>>,
    mnemonics: Vec<&'a str>,
    fwd_dist: Vec<u32>,
    fwd_gen: Vec<u32>,
    fwd_epoch: u32,
    bwd_norm: Vec<u32>,
    bwd_mfma: Vec<u32>,
    bwd_gen: Vec<u32>,
    bwd_epoch: u32,
    fwd_work: Vec<(usize, u32)>,
    bwd_work: Vec<(usize, u32, u32)>,
    affected: Vec<usize>,
    touched: Vec<usize>,
}

impl<'a> HazardModel<'a> {
    pub(crate) fn new(flow: &'a crate::flow::Flow) -> Self {
        let n = flow.instrs.len();
        let mut events = Vec::with_capacity(n);
        let mut steps = Vec::with_capacity(n);
        let mut mfma_steps = Vec::with_capacity(n);
        let mut barriers = Vec::with_capacity(n);
        let mut consumers = Vec::with_capacity(n);
        let mut specs = Vec::with_capacity(n);
        let mut mnemonics = Vec::with_capacity(n);
        for ins in &flow.instrs {
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let (reads, writes, ab, c) = asm_reg_sets(ins, spec);
            let lane_sel = asm_lane_select_mask(ins);
            let mut ev = Vec::new();
            record_producer_compact(&mut ev, &ins.mnemonic, spec, writes);
            events.push(ev);
            let (step, mstep) = asm_wait_states(ins, spec);
            steps.push(step);
            mfma_steps.push(mstep);
            barriers.push(spec.is_some_and(|s| s.class == OpClass::Barrier));
            consumers.push((reads, writes, lane_sel, ab, c));
            specs.push(spec);
            mnemonics.push(ins.mnemonic.as_str());
        }
        Self {
            flow,
            events,
            steps,
            mfma_steps,
            barriers,
            consumers,
            specs,
            mnemonics,
            fwd_dist: vec![u32::MAX; n],
            fwd_gen: vec![0u32; n],
            fwd_epoch: 0,
            bwd_norm: vec![u32::MAX; n],
            bwd_mfma: vec![u32::MAX; n],
            bwd_gen: vec![0u32; n],
            bwd_epoch: 0,
            fwd_work: Vec::with_capacity(64),
            bwd_work: Vec::with_capacity(64),
            affected: Vec::with_capacity(64),
            touched: Vec::with_capacity(64),
        }
    }

    #[inline]
    pub(crate) fn set_step(&mut self, idx: usize, step: u32) {
        self.steps[idx] = step;
        self.mfma_steps[idx] = step;
    }

    #[inline]
    pub(crate) fn rotate_left(&mut self, lo: usize, hi: usize) {
        self.events[lo..=hi].rotate_left(1);
        self.steps[lo..=hi].rotate_left(1);
        self.mfma_steps[lo..=hi].rotate_left(1);
        self.barriers[lo..=hi].rotate_left(1);
        self.consumers[lo..=hi].rotate_left(1);
        self.specs[lo..=hi].rotate_left(1);
        self.mnemonics[lo..=hi].rotate_left(1);
    }

    #[inline]
    pub(crate) fn rotate_right(&mut self, lo: usize, hi: usize) {
        self.events[lo..=hi].rotate_right(1);
        self.steps[lo..=hi].rotate_right(1);
        self.mfma_steps[lo..=hi].rotate_right(1);
        self.barriers[lo..=hi].rotate_right(1);
        self.consumers[lo..=hi].rotate_right(1);
        self.specs[lo..=hi].rotate_right(1);
        self.mnemonics[lo..=hi].rotate_right(1);
    }

    pub(crate) fn permute_range(&mut self, start: usize, order: &[usize]) {
        let len = order.len();
        let end = start + len;
        let saved_ev = self.events[start..end].to_vec();
        let saved_st = self.steps[start..end].to_vec();
        let saved_ms = self.mfma_steps[start..end].to_vec();
        let saved_ba = self.barriers[start..end].to_vec();
        let saved_co = self.consumers[start..end].to_vec();
        let saved_sp = self.specs[start..end].to_vec();
        let saved_mn = self.mnemonics[start..end].to_vec();
        for (new_i, &old_i) in order.iter().enumerate() {
            let dst = start + new_i;
            self.events[dst] = saved_ev[old_i].clone();
            self.steps[dst] = saved_st[old_i];
            self.mfma_steps[dst] = saved_ms[old_i];
            self.barriers[dst] = saved_ba[old_i];
            self.consumers[dst] = saved_co[old_i];
            self.specs[dst] = saved_sp[old_i];
            self.mnemonics[dst] = saved_mn[old_i];
        }
    }

    pub(crate) fn check_local_window(&mut self, idx: usize, target: Target) -> bool {
        self.check_local_window_range(idx, idx + 1, target)
    }

    /// Returns true if every consumer in `start..end` and within 24 wait states after `start..end`
    /// satisfies all CDNA manual wait-state rules.
    pub(crate) fn check_local_window_range(
        &mut self,
        start: usize,
        end: usize,
        target: Target,
    ) -> bool {
        if start >= end {
            return true;
        }
        self.fwd_epoch = self.fwd_epoch.wrapping_add(1);
        if self.fwd_epoch == 0 {
            self.fwd_gen.fill(0);
            self.fwd_epoch = 1;
        }
        let fgen = self.fwd_epoch;
        self.fwd_work.clear();
        self.affected.clear();
        for idx in start..end {
            if !self.flow.reachable[idx] {
                continue;
            }
            self.fwd_work.push((idx, 0u32));
            if self.fwd_gen[idx] != fgen {
                self.fwd_gen[idx] = fgen;
                self.fwd_dist[idx] = 0;
                if end > start + 1 {
                    self.affected.push(idx);
                }
            }
        }
        while let Some((at, elapsed)) = self.fwd_work.pop() {
            if self.barriers[at] {
                continue;
            }
            // Distances count intervening states only. Charging a multi-pass MFMA
            // for its own issue can hide consumers beyond the end of a reordered region.
            let next_elapsed = if (start..end).contains(&at) {
                0
            } else {
                elapsed + self.steps[at]
            };
            if next_elapsed > MAX_HAZARD_WINDOW {
                continue;
            }
            for &succ in &self.flow.succs[at] {
                if !self.flow.reachable[succ] {
                    continue;
                }
                if self.fwd_gen[succ] == fgen {
                    if self.fwd_dist[succ] <= next_elapsed {
                        continue;
                    }
                    self.fwd_dist[succ] = next_elapsed;
                } else {
                    self.fwd_gen[succ] = fgen;
                    self.fwd_dist[succ] = next_elapsed;
                    self.affected.push(succ);
                }
                self.fwd_work.push((succ, next_elapsed));
            }
        }

        for ai in 0..self.affected.len() {
            let consumer = self.affected[ai];
            if self.barriers[consumer] {
                continue;
            }
            self.bwd_epoch = self.bwd_epoch.wrapping_add(1);
            if self.bwd_epoch == 0 {
                self.bwd_gen.fill(0);
                self.bwd_epoch = 1;
            }
            let bgen = self.bwd_epoch;
            self.bwd_work.clear();
            self.touched.clear();
            self.bwd_work.push((consumer, 0u32, 0u32));
            while let Some((at, el_norm, el_mfma)) = self.bwd_work.pop() {
                for &p in &self.flow.preds[at] {
                    if !self.flow.reachable[p] || self.barriers[p] {
                        continue;
                    }
                    let (nn, nm) = if self.bwd_gen[p] == bgen {
                        if self.bwd_norm[p] <= el_norm && self.bwd_mfma[p] <= el_mfma {
                            continue;
                        }
                        self.bwd_norm[p] = self.bwd_norm[p].min(el_norm);
                        self.bwd_mfma[p] = self.bwd_mfma[p].min(el_mfma);
                        (self.bwd_norm[p], self.bwd_mfma[p])
                    } else {
                        self.bwd_gen[p] = bgen;
                        self.bwd_norm[p] = el_norm;
                        self.bwd_mfma[p] = el_mfma;
                        self.touched.push(p);
                        (el_norm, el_mfma)
                    };
                    let next_norm = nn + self.steps[p];
                    let next_mfma = nm + self.mfma_steps[p];
                    if next_norm <= MAX_HAZARD_WINDOW || next_mfma <= MAX_HAZARD_WINDOW {
                        self.bwd_work.push((p, next_norm, next_mfma));
                    }
                }
            }
            let (reads, writes, lane_sel, ab, c) = &self.consumers[consumer];
            let mnemonic = self.mnemonics[consumer];
            let spec = self.specs[consumer];
            for &p in &self.touched {
                let el_norm = self.bwd_norm[p];
                let el_mfma = self.bwd_mfma[p];
                for &(kind, written) in &self.events[p] {
                    let elapsed = if matches!(kind, ProducerKind::Mfma(_)) {
                        el_mfma
                    } else {
                        el_norm
                    };
                    if producer_deficits(
                        kind, &written, elapsed, mnemonic, spec, target, reads, writes, lane_sel,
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
        let lane_sel = asm_lane_select_mask(ins);
        let hazard = check_consumer_need(
            &self.0,
            &ins.mnemonic,
            spec,
            target,
            &reads,
            &writes,
            &lane_sel,
            &ab,
            &c,
        );
        let (step, mfma_step) = asm_wait_states(ins, spec);
        self.0.retain_mut(|e| {
            e.states_elapsed += if matches!(e.kind, ProducerKind::Mfma(_)) {
                mfma_step
            } else {
                step
            };
            e.states_elapsed <= MAX_HAZARD_WINDOW
        });
        record_producer(
            &mut self.0,
            Some(ins.line),
            &ins.mnemonic,
            spec,
            &writes,
            &ins.text,
        );
        hazard.map(|(n, rule, _)| (rule, n))
    }
}
