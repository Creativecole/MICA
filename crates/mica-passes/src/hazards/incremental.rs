//! Incremental zero-allocation wait-state hazard model and dynamic path checker.

use mica_isa::{asm::ParsedInstruction, lookup_op, OpSpec, Target};

use super::{
    asm_hwreg_info, asm_lane_select_mask, asm_reg_sets, asm_wait_states, asm_wide_store_mask,
    check_consumer_need, producer_deficits, record_producer, step_backward_node, visit_producers,
    ProducerEvent, ProducerKind, RegMask, MAX_HAZARD_WINDOW, NO_MFMA_GAP,
};

/// Zero-allocation incremental wait-state hazard model for local rewrite checks.
pub(crate) struct HazardModel<'a> {
    flow: &'a crate::flow::Flow,
    // Permutations move ranges, not producer records or a second copy of the write mask.
    events: Vec<std::ops::Range<usize>>,
    producers: Vec<ProducerKind>,
    steps: Vec<u32>,
    mfma_passes: Vec<u32>,
    consumers: Vec<(RegMask, RegMask, RegMask, RegMask, RegMask, Option<u8>)>,
    specs: Vec<Option<&'static OpSpec>>,
    mnemonics: Vec<&'a str>,
    fwd_dist: Vec<u32>,
    fwd_gen: Vec<u32>,
    fwd_epoch: u32,
    bwd_slot: Vec<usize>,
    bwd_gen: Vec<u32>,
    bwd_epoch: u32,
    fwd_work: Vec<(usize, u32)>,
    bwd_work: Vec<(usize, u32, u8)>,
    affected: Vec<usize>,
    touched: Vec<(usize, u32)>,
    node_tables: Vec<[u32; 17]>,
}

impl<'a> HazardModel<'a> {
    pub(crate) fn new(flow: &'a crate::flow::Flow) -> Self {
        let n = flow.instrs.len();
        let mut events = Vec::with_capacity(n);
        let mut producers = Vec::with_capacity(n);
        let mut steps = Vec::with_capacity(n);
        let mut mfma_passes = Vec::with_capacity(n);
        let mut consumers = Vec::with_capacity(n);
        let mut specs = Vec::with_capacity(n);
        let mut mnemonics = Vec::with_capacity(n);
        for ins in &flow.instrs {
            let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
            let (reads, writes, mut ab, c) = asm_reg_sets(ins, spec);
            let lane_sel = asm_lane_select_mask(ins);
            let hwreg = asm_hwreg_info(ins);
            let wide_data = asm_wide_store_mask(ins);
            let start = producers.len();
            visit_producers(&ins.mnemonic, spec, &writes, &wide_data, hwreg, |kind| {
                producers.push(kind)
            });
            if wide_data.has_any_v() || wide_data.has_any_a() {
                ab = wide_data;
            }
            events.push(start..producers.len());
            let (step, mpasses) = asm_wait_states(ins, spec);
            steps.push(step);
            mfma_passes.push(mpasses);
            consumers.push((reads, writes, lane_sel, ab, c, hwreg.0));
            specs.push(spec);
            mnemonics.push(ins.mnemonic.as_str());
        }
        Self {
            flow,
            events,
            producers,
            steps,
            mfma_passes,
            consumers,
            specs,
            mnemonics,
            fwd_dist: vec![u32::MAX; n],
            fwd_gen: vec![0u32; n],
            fwd_epoch: 0,
            bwd_slot: vec![0usize; n],
            bwd_gen: vec![0u32; n],
            bwd_epoch: 0,
            fwd_work: Vec::with_capacity(64),
            bwd_work: Vec::with_capacity(64),
            affected: Vec::with_capacity(64),
            touched: Vec::with_capacity(64),
            node_tables: Vec::with_capacity(64),
        }
    }

    #[inline]
    pub(crate) fn set_step(&mut self, idx: usize, step: u32) {
        self.steps[idx] = step;
        self.mfma_passes[idx] = 0;
    }

    #[inline]
    pub(crate) fn rotate_left(&mut self, lo: usize, hi: usize) {
        self.events[lo..=hi].rotate_left(1);
        self.steps[lo..=hi].rotate_left(1);
        self.mfma_passes[lo..=hi].rotate_left(1);
        self.consumers[lo..=hi].rotate_left(1);
        self.specs[lo..=hi].rotate_left(1);
        self.mnemonics[lo..=hi].rotate_left(1);
    }

    #[inline]
    pub(crate) fn rotate_right(&mut self, lo: usize, hi: usize) {
        self.events[lo..=hi].rotate_right(1);
        self.steps[lo..=hi].rotate_right(1);
        self.mfma_passes[lo..=hi].rotate_right(1);
        self.consumers[lo..=hi].rotate_right(1);
        self.specs[lo..=hi].rotate_right(1);
        self.mnemonics[lo..=hi].rotate_right(1);
    }

    pub(crate) fn permute_range(&mut self, start: usize, order: &[usize]) {
        let len = order.len();
        let end = start + len;
        let saved_ev = self.events[start..end].to_vec();
        let saved_st = self.steps[start..end].to_vec();
        let saved_mp = self.mfma_passes[start..end].to_vec();
        let saved_co = self.consumers[start..end].to_vec();
        let saved_sp = self.specs[start..end].to_vec();
        let saved_mn = self.mnemonics[start..end].to_vec();
        for (new_i, &old_i) in order.iter().enumerate() {
            let dst = start + new_i;
            self.events[dst] = saved_ev[old_i].clone();
            self.steps[dst] = saved_st[old_i];
            self.mfma_passes[dst] = saved_mp[old_i];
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

        (0..self.affected.len()).all(|i| self.consumer_clean(self.affected[i], target))
    }

    pub(crate) fn consumer_clean(&mut self, consumer: usize, target: Target) -> bool {
        // A NOP contributes delay along a path but never consumes a producer.
        // Deleted runs still have CFG nodes until the cleanup pass commits.
        if self.mnemonics[consumer] == "s_nop" {
            return true;
        }
        let (reads, writes, lane_sel, ab, c, cons_hwreg) = &self.consumers[consumer];
        let mnemonic = self.mnemonics[consumer];
        let spec = self.specs[consumer];
        let clean = |p: usize, age| {
            self.producers[self.events[p].clone()].iter().all(|kind| {
                let written = if matches!(*kind, ProducerKind::WideStoreData) {
                    &self.consumers[p].3
                } else {
                    &self.consumers[p].1
                };
                producer_deficits(
                    *kind,
                    written,
                    age,
                    mnemonic,
                    spec,
                    target,
                    reads,
                    writes,
                    lane_sel,
                    ab,
                    c,
                    *cons_hwreg,
                )
                .is_none()
            })
        };

        // A unique descending predecessor has exactly one path to the consumer.
        // Carry the MFMA gap into the full search at the first join or backedge.
        let (mut at, mut elapsed, mut gap) = (consumer, 0, NO_MFMA_GAP);
        while let [p] = &self.flow.preds[at] {
            let p = *p;
            if p >= at {
                break;
            }
            if !self.flow.reachable[p] {
                return true;
            }
            let (age, next, next_gap) =
                step_backward_node(elapsed, gap, self.steps[p], self.mfma_passes[p], 0);
            if !clean(p, age) {
                return false;
            }
            if next > MAX_HAZARD_WINDOW {
                return true;
            }
            (at, elapsed, gap) = (p, next, next_gap);
        }
        if self.flow.preds[at].is_empty() {
            return true;
        }
        self.bwd_epoch = self.bwd_epoch.wrapping_add(1);
        if self.bwd_epoch == 0 {
            self.bwd_gen.fill(0);
            self.bwd_epoch = 1;
        }
        let bgen = self.bwd_epoch;
        self.bwd_work.clear();
        self.touched.clear();
        self.node_tables.clear();
        self.bwd_work.push((at, elapsed, gap));
        while let Some((at, elapsed, gap)) = self.bwd_work.pop() {
            for &p in &self.flow.preds[at] {
                if !self.flow.reachable[p] {
                    continue;
                }
                let slot = if self.bwd_gen[p] == bgen {
                    self.bwd_slot[p]
                } else {
                    let s = self.touched.len();
                    self.bwd_gen[p] = bgen;
                    self.bwd_slot[p] = s;
                    self.touched.push((p, u32::MAX));
                    self.node_tables.push([u32::MAX; 17]);
                    s
                };
                if self.node_tables[slot][usize::from(gap)] <= elapsed {
                    continue;
                }
                for cell in &mut self.node_tables[slot][..=usize::from(gap)] {
                    *cell = (*cell).min(elapsed);
                }
                let (p_elapsed, next_elapsed, next_gap) =
                    step_backward_node(elapsed, gap, self.steps[p], self.mfma_passes[p], 0);
                self.touched[slot].1 = self.touched[slot].1.min(p_elapsed);
                if next_elapsed <= MAX_HAZARD_WINDOW {
                    self.bwd_work.push((p, next_elapsed, next_gap));
                }
            }
        }
        self.touched.iter().all(|&(p, age)| clean(p, age))
    }
}

/// Manual wait-state rules evaluated along one executed wave path.
#[derive(Default)]
pub struct DynamicHazards {
    events: Vec<ProducerEvent>,
    cycle: u64,
    xdl_busy_until: u64,
}

impl DynamicHazards {
    /// Return the most restrictive dependency and missing wait states.
    pub fn issue(
        &mut self,
        target: Target,
        ins: &ParsedInstruction,
    ) -> Option<(&'static str, u32)> {
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let (reads, writes, ab, c) = asm_reg_sets(ins, spec);
        let lane_sel = asm_lane_select_mask(ins);
        let hwreg = asm_hwreg_info(ins);
        let wide_data = asm_wide_store_mask(ins);
        let hazard = check_consumer_need(
            &self.events,
            &ins.mnemonic,
            spec,
            target,
            &reads,
            &writes,
            &lane_sel,
            &ab,
            &c,
            hwreg.0,
        );
        let (step, mfma_passes) = asm_wait_states(ins, spec);
        let xdl_stall = if mfma_passes > 0 {
            self.xdl_busy_until.saturating_sub(self.cycle) as u32
        } else {
            0
        };
        let adv = xdl_stall.saturating_add(step);
        self.cycle = self.cycle.saturating_add(u64::from(adv));
        if mfma_passes > 0 {
            let issue_cycle = self.cycle - u64::from(step);
            self.xdl_busy_until = issue_cycle.saturating_add(u64::from(mfma_passes));
        }
        self.events.retain_mut(|e| {
            e.states_elapsed = e.states_elapsed.saturating_add(adv);
            e.states_elapsed <= MAX_HAZARD_WINDOW
        });
        record_producer(
            &mut self.events,
            Some(ins.line),
            &ins.mnemonic,
            spec,
            &writes,
            &wide_data,
            hwreg,
            &ins.text,
        );
        hazard.map(|(n, rule, _)| (rule, n))
    }
}
