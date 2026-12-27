//! Check register uses against outstanding writes on the VM and LGKM queues.

use super::effects;
use super::{
    operand_phys_range, push_violation, ranges_overlap, LocalCfg, PhysRange, RegAllocClaim,
    RegAllocViolation, ValueIndex,
};
use mica_ir::{Instr, InstrMod, Operand, Program, WaitTarget};
use mica_isa::{lookup_op, op::normalize_mnemonic, OpClass, TargetSpec, WaitQueue};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
struct AsyncLoadEntry {
    val_id: Option<u32>,
    younger: usize,
    unordered: bool,
    is_flat: bool,
    returns_vm: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AsyncQueueState {
    vm: BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
    lgkm: BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
}

fn merge_async_map(
    dst: &mut BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
    src: &BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
) {
    for (&key, item) in src {
        if let Some(old) = dst.get_mut(&key) {
            old.younger = old.younger.min(item.younger);
            old.unordered |= item.unordered;
            old.is_flat |= item.is_flat;
            old.returns_vm |= item.returns_vm;
        } else {
            dst.insert(key, item.clone());
        }
    }
}

fn drain_queue(map: &mut BTreeMap<(usize, PhysRange), AsyncLoadEntry>, keep: usize) {
    map.retain(|_, entry| entry.younger < keep);
}

fn decode_waitcnt_simm(imm: i64) -> Option<(u8, u8)> {
    let bits = u16::try_from(imm).ok()?;
    let vm_lo = (bits & 0x000F) as u8;
    let vm_hi = ((bits >> 14) & 0x0003) as u8;
    let vmcnt = vm_lo | (vm_hi << 4);
    let lgkmcnt = ((bits >> 8) & 0x000F) as u8;
    Some((vmcnt, lgkmcnt))
}

fn step_async_state(
    idx: usize,
    ins: &Instr,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    st: &mut AsyncQueueState,
    limits: &TargetSpec,
    target: mica_isa::Target,
) {
    let max_vm = usize::from(limits.max_vmcnt);
    let max_lgkm = usize::from(limits.max_lgkmcnt);
    if ins.is_label() {
        return;
    }

    if let Some(target) = &ins.wait_directive {
        match target {
            WaitTarget::Queue { counter, count } => {
                match counter.trim().to_ascii_lowercase().as_str() {
                    "vmcnt" if usize::from(*count) < max_vm => {
                        drain_queue(&mut st.vm, usize::from(*count))
                    }
                    "lgkmcnt" if usize::from(*count) < max_lgkm => {
                        drain_queue(&mut st.lgkm, usize::from(*count))
                    }
                    _ => {}
                }
            }
            WaitTarget::Values(vs) => {
                let ids: BTreeSet<u32> = vs.iter().map(|v| v.0).collect();
                for (map, cap) in [(&mut st.vm, max_vm), (&mut st.lgkm, max_lgkm)] {
                    let min_younger = map
                        .values()
                        .filter(|e| e.val_id.is_some_and(|v| ids.contains(&v)))
                        .map(|e| e.younger)
                        .min();
                    if let Some(keep) = min_younger {
                        let effective = if keep >= cap { 0 } else { keep };
                        drain_queue(map, effective);
                    }
                }
            }
            WaitTarget::LdsRegion(_) => {}
        }
        return;
    }

    if normalize_mnemonic(&ins.mnemonic.trim().to_ascii_lowercase()) == "s_waitcnt" {
        let mut saw_mod = false;
        for m in &ins.mods {
            if let InstrMod::WaitCnt { counter, value } = m {
                saw_mod = true;
                match counter.trim().to_ascii_lowercase().as_str() {
                    "vmcnt" if usize::from(*value) < max_vm => {
                        drain_queue(&mut st.vm, usize::from(*value));
                    }
                    "lgkmcnt" if usize::from(*value) < max_lgkm => {
                        drain_queue(&mut st.lgkm, usize::from(*value));
                    }
                    _ => {}
                }
            }
        }
        if !saw_mod {
            if let Some(Operand::Int(imm)) = ins.srcs.first() {
                if let Some((vm, lgkm)) = decode_waitcnt_simm(*imm) {
                    if usize::from(vm) < max_vm {
                        drain_queue(&mut st.vm, usize::from(vm));
                    }
                    if usize::from(lgkm) < max_lgkm {
                        drain_queue(&mut st.lgkm, usize::from(lgkm));
                    }
                }
            }
        }
        return;
    }

    let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    let lower_mnem = ins.mnemonic.trim().to_ascii_lowercase();
    let is_flat = lower_mnem.starts_with("flat_");
    let op_unordered = matches!(spec.class, OpClass::Smem | OpClass::Clock | OpClass::Salu);
    let is_result = effects::async_result(ins, spec.class);
    let is_non_returning_store =
        matches!(spec.class, OpClass::VmemStore | OpClass::ScratchStore) && !is_result;
    let returns_vm = matches!(spec.class, OpClass::VmemLoad | OpClass::ScratchLoad)
        || (spec.queue == WaitQueue::Vmcnt && is_result);
    let push_to = |queue_map: &mut BTreeMap<(usize, PhysRange), AsyncLoadEntry>, cap: usize| {
        // Never evict an unwaited in-flight entry merely because `cap` younger ops were issued;
        // saturate at `cap` so only an explicit `s_waitcnt` with `keep < cap` can drain it.
        // FLAT ops are unordered relative to both non-FLAT and other FLAT ops (different apertures),
        // and non-returning stores do not order behind returning loads/atomics on VM_CNT.
        for entry in queue_map.values_mut() {
            if !entry.unordered
                && !op_unordered
                && !entry.is_flat
                && !is_flat
                && !(is_non_returning_store && entry.returns_vm)
            {
                entry.younger = entry.younger.saturating_add(1).min(cap);
            }
        }
        if is_result {
            for dst in effects::writes(ins, target) {
                if let Some((val_id, range)) = operand_phys_range(dst, val_index, claim) {
                    queue_map.insert(
                        (idx, range),
                        AsyncLoadEntry {
                            val_id,
                            younger: 0,
                            unordered: op_unordered,
                            is_flat,
                            returns_vm,
                        },
                    );
                }
            }
        }
    };
    match spec.queue {
        WaitQueue::Vmcnt => {
            push_to(&mut st.vm, max_vm);
            if is_flat {
                push_to(&mut st.lgkm, max_lgkm);
            }
        }
        WaitQueue::Lgkmcnt => push_to(&mut st.lgkm, max_lgkm),
        _ => {}
    }
}

pub(super) fn check_async_load_protection(
    virtual_prog: &Program,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    cfg: &LocalCfg,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> usize {
    let n = virtual_prog.instrs.len();

    let async_loads_tracked = virtual_prog
        .instrs
        .iter()
        .enumerate()
        .filter(|(i, ins)| {
            cfg.reachable[*i]
                && !ins.is_label()
                && ins.wait_directive.is_none()
                && effects::writes(ins, virtual_prog.target).next().is_some()
                && lookup_op(&ins.mnemonic, ins.has_lds_mod())
                    .is_some_and(|s| effects::async_result(ins, s.class))
        })
        .count();

    let mut in_q = vec![AsyncQueueState::default(); n];
    let mut out_q = vec![AsyncQueueState::default(); n];

    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = n.saturating_mul(4).saturating_add(64);
    while changed && iters <= max_iters {
        changed = false;
        iters += 1;
        for i in 0..n {
            if !cfg.reachable[i] {
                continue;
            }
            let mut st = AsyncQueueState::default();
            for &p in &cfg.preds[i] {
                if cfg.reachable[p] {
                    merge_async_map(&mut st.vm, &out_q[p].vm);
                    merge_async_map(&mut st.lgkm, &out_q[p].lgkm);
                }
            }
            in_q[i] = st.clone();
            step_async_state(
                i,
                &virtual_prog.instrs[i],
                val_index,
                claim,
                &mut st,
                spec,
                virtual_prog.target,
            );
            if st != out_q[i] {
                out_q[i] = st;
                changed = true;
            }
        }
    }

    if changed {
        push_violation(
            violations,
            "ASYNC_DATAFLOW_NONCONVERGENCE",
            "forward in-flight async load analysis did not converge".to_owned(),
            None,
            vec![],
            None,
        );
        return async_loads_tracked;
    }

    for (i, ins) in virtual_prog.instrs.iter().enumerate() {
        if !cfg.reachable[i] || ins.is_label() || ins.wait_directive.is_some() {
            continue;
        }
        let op_spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let is_load = op_spec.is_some_and(|s| effects::async_result(ins, s.class));
        let op_queue = op_spec.map(|s| s.queue);
        let op_unordered = op_spec
            .is_some_and(|s| matches!(s.class, OpClass::Smem | OpClass::Clock | OpClass::Salu));
        let rmw = effects::reads_dst(ins);

        let writes: Vec<(Option<u32>, PhysRange)> = effects::writes(ins, virtual_prog.target)
            .filter_map(|op| operand_phys_range(op, val_index, claim))
            .collect();
        let mut reads: Vec<(Option<u32>, PhysRange)> = ins
            .srcs
            .iter()
            .filter_map(|op| operand_phys_range(op, val_index, claim))
            .collect();
        if rmw {
            reads.extend(writes.iter().copied());
        }

        let st = &in_q[i];
        let queues = [
            ("vmcnt", WaitQueue::Vmcnt, &st.vm),
            ("lgkmcnt", WaitQueue::Lgkmcnt, &st.lgkm),
        ];

        // Check RAW unwaited reads of any register overlapping an in-flight async load.
        let mut raw_reported = BTreeSet::new();
        for (q_name, _q_kind, q_map) in &queues {
            for &(r_vid, r_range) in &reads {
                for (&(prod_idx, p_range), entry) in *q_map {
                    if p_range.file == r_range.file
                        && ranges_overlap(
                            r_range.start,
                            r_range.count,
                            p_range.start,
                            p_range.count,
                        )
                        && raw_reported.insert((prod_idx, p_range))
                    {
                        let mut vals = Vec::new();
                        if let Some(v) = entry.val_id {
                            vals.push(v);
                        }
                        if let Some(v) = r_vid {
                            if !vals.contains(&v) {
                                vals.push(v);
                            }
                        }
                        push_violation(
                            violations,
                            "ASYNC_LOAD_UNWAITED_READ",
                            format!(
                                "instruction {i} (`{}`) reads {}[{}:+{}] while async load at instruction {prod_idx} targeting {}[{}:+{}] is still in flight on {q_name} (younger={})",
                                ins.mnemonic,
                                r_range.file.letter(),
                                r_range.start,
                                r_range.count,
                                p_range.file.letter(),
                                p_range.start,
                                p_range.count,
                                entry.younger
                            ),
                            Some(i),
                            vals,
                            Some((p_range.file, p_range.start, p_range.count)),
                        );
                    }
                }
            }
        }

        // Check WAW overwrites of any register overlapping an in-flight async load.
        let mut waw_reported = BTreeSet::new();
        for (q_name, q_kind, q_map) in &queues {
            for &(w_vid, w_range) in &writes {
                for (&(prod_idx, p_range), entry) in *q_map {
                    if p_range.file != w_range.file
                        || !ranges_overlap(
                            w_range.start,
                            w_range.count,
                            p_range.start,
                            p_range.count,
                        )
                    {
                        continue;
                    }
                    // CDNA 3/4 ISA §4.4 orders non-FLAT VM_CNT / DS returns, but FLAT ops may target
                    // different apertures (global vs LDS vs scratch) and can return out of order.
                    let cur_is_flat = ins
                        .mnemonic
                        .trim()
                        .to_ascii_lowercase()
                        .starts_with("flat_");
                    let same_ordered_load_same_val = is_load
                        && p_range == w_range
                        && op_queue == Some(*q_kind)
                        && !entry.unordered
                        && !op_unordered
                        && !entry.is_flat
                        && !cur_is_flat
                        && entry.val_id.is_some()
                        && w_vid == entry.val_id;
                    if !same_ordered_load_same_val && waw_reported.insert((prod_idx, p_range)) {
                        let mut vals = Vec::new();
                        if let Some(v) = entry.val_id {
                            vals.push(v);
                        }
                        if let Some(v) = w_vid {
                            if !vals.contains(&v) {
                                vals.push(v);
                            }
                        }
                        push_violation(
                            violations,
                            "ASYNC_LOAD_OVERWRITE",
                            format!(
                                "instruction {i} (`{}`) writes {}[{}:+{}] while async load at instruction {prod_idx} targeting {}[{}:+{}] is still in flight on {q_name} (younger={})",
                                ins.mnemonic,
                                w_range.file.letter(),
                                w_range.start,
                                w_range.count,
                                p_range.file.letter(),
                                p_range.start,
                                p_range.count,
                                entry.younger
                            ),
                            Some(i),
                            vals,
                            Some((p_range.file, p_range.start, p_range.count)),
                        );
                    }
                }
            }
        }
    }

    async_loads_tracked
}
