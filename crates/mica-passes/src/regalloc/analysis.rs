//! Pre-coloring dataflow analyses: value/operand validation, EXEC narrowing, and in-flight async loads.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mica_ir::{
    Diag, DiagKind, Instr, InstrMod, Operand, Program, RegFile, Severity, Snapshot, ValId,
    WaitTarget,
};
use mica_isa::{lookup_op, op::normalize_mnemonic, OpClass, TargetSpec, WaitQueue};

use super::{file_limit, hw_tuple_align, ranges_overlap};
use crate::waitcnt::{
    can_order_queue_pair, decode_ir_waitcnt_simm, is_returning_vmem_op, is_unordered_lgkm_op,
    PhysRegMask,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SaveKey {
    Virt(ValId),
    PhysS(u16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExecState {
    Full,
    NarrowedFrom(Option<SaveKey>),
    NarrowedUnknown,
}

fn operand_save_key(op: &Operand) -> Option<SaveKey> {
    match op {
        Operand::Virt(id) => Some(SaveKey::Virt(*id)),
        Operand::Phys {
            file: RegFile::S,
            start,
            count: 2,
        } => Some(SaveKey::PhysS(*start)),
        _ => None,
    }
}

pub(super) fn compute_exec_narrowed(
    prog: &Program,
    preds: &[Vec<usize>],
    reachable: &[bool],
) -> Vec<bool> {
    let n = prog.instrs.len();
    if n == 0 {
        return Vec::new();
    }
    // Unreached is bottom. Full and individual saved masks are incomparable.
    // Once two distinct paths meet, only an unconditional reset can recover Full.
    let mut inputs = vec![None; n];
    let mut outputs = vec![None; n];
    loop {
        let mut changed = false;
        for (i, ins) in prog.instrs.iter().enumerate() {
            if !reachable[i] {
                continue;
            }
            let mut input = (i == 0).then_some(ExecState::Full);
            for state in preds[i].iter().filter_map(|&p| outputs[p]) {
                input = Some(match input {
                    Some(prior) if prior != state => ExecState::NarrowedUnknown,
                    _ => state,
                });
            }
            let Some(state) = input else { continue };
            inputs[i] = input;
            let next = Some(step_exec_state(state, ins));
            if outputs[i] != next {
                outputs[i] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    inputs
        .into_iter()
        .map(|s| s != Some(ExecState::Full))
        .collect()
}

fn step_exec_state(state: ExecState, ins: &Instr) -> ExecState {
    let lower = ins.mnemonic.trim().to_ascii_lowercase();
    let norm = normalize_mnemonic(&lower);
    if mica_isa::facts::is_saveexec(norm) {
        if state == ExecState::Full {
            return ExecState::NarrowedFrom(ins.dsts.first().and_then(operand_save_key));
        }
        return ExecState::NarrowedUnknown;
    }
    if norm.starts_with("v_cmpx_") || mica_isa::facts::is_wrexec(norm) {
        return ExecState::NarrowedUnknown;
    }
    let writes_exec = crate::operands::ir_writes(ins).any(|op| {
        matches!(op, Operand::Named(n) if ["exec", "exec_lo", "exec_hi"].iter().any(|reg| n.eq_ignore_ascii_case(reg)))
    });
    if writes_exec {
        let dst_is_exec =
            matches!(ins.dsts.as_slice(), [Operand::Named(n)] if n.eq_ignore_ascii_case("exec"));
        if dst_is_exec && norm == "s_mov_b64" {
            if matches!(ins.srcs.first(), Some(Operand::Int(-1))) {
                return ExecState::Full;
            }
            if let ExecState::NarrowedFrom(Some(k)) = state {
                if ins.srcs.first().and_then(operand_save_key) == Some(k) {
                    return ExecState::Full;
                }
            }
        }
        if dst_is_exec && matches!(norm, "s_xor_b64" | "s_or_b64") {
            if let ExecState::NarrowedFrom(Some(k)) = state {
                let has_exec = ins
                    .srcs
                    .iter()
                    .any(|op| matches!(op, Operand::Named(n) if n.eq_ignore_ascii_case("exec")));
                let has_saved = ins.srcs.iter().any(|op| operand_save_key(op) == Some(k));
                if has_exec && has_saved {
                    return if norm == "s_or_b64" {
                        ExecState::Full
                    } else {
                        ExecState::NarrowedFrom(Some(k))
                    };
                }
            }
        }
        return ExecState::NarrowedUnknown;
    }
    if let ExecState::NarrowedFrom(Some(k)) = state {
        let clobbers = crate::operands::ir_writes(ins).any(|op| match (k, op) {
            (SaveKey::Virt(id), Operand::Virt(d) | Operand::VirtSlice { id: d, .. }) => *d == id,
            (
                SaveKey::PhysS(s),
                Operand::Phys {
                    file: RegFile::S,
                    start,
                    count,
                },
            ) => ranges_overlap(s, 2, *start, *count),
            _ => false,
        });
        if clobbers {
            return ExecState::NarrowedUnknown;
        }
    }
    state
}

fn dataflow_diag(instr_index: Option<usize>, instr_text: String, message: String) -> Diag {
    Diag {
        severity: Severity::Error,
        kind: DiagKind::DataflowError,
        instr_index,
        byte_offset: None,
        line: None,
        instr_text,
        message,
    }
}

pub(super) fn validate_program_values_and_operands(
    prog: &Program,
    spec: &TargetSpec,
) -> Result<(), Diag> {
    let num_vals = prog.values.len();
    for (idx, v) in prog.values.iter().enumerate() {
        if v.id.0 as usize != idx {
            return Err(dataflow_diag(
                None,
                v.name.clone(),
                format!(
                    "value table entry {idx} ('{}') has id {} instead of {idx}",
                    v.name, v.id.0
                ),
            ));
        }
        if !v.align.is_power_of_two() {
            return Err(dataflow_diag(
                None,
                v.name.clone(),
                "register alignment must be a positive power of two".to_owned(),
            ));
        }
        if v.dwords == 0 {
            return Err(dataflow_diag(
                None,
                v.name.clone(),
                format!("virtual value '{}' (id {}) has zero dwords", v.name, v.id.0),
            ));
        }
    }

    for (i, ins) in prog.instrs.iter().enumerate() {
        for op in ins.dsts.iter().chain(&ins.srcs) {
            match op {
                Operand::Virt(id) => {
                    if (id.0 as usize) >= num_vals {
                        return Err(dataflow_diag(
                            Some(i),
                            ins.mnemonic.clone(),
                            format!(
                                "instruction {i} references out-of-range virtual value id {}",
                                id.0
                            ),
                        ));
                    }
                }
                Operand::VirtSlice { id, offset, dwords } => {
                    let Some(base) = prog.values.get(id.0 as usize) else {
                        return Err(dataflow_diag(
                            Some(i),
                            ins.mnemonic.clone(),
                            format!(
                                "instruction {i} slices out-of-range virtual value id {}",
                                id.0
                            ),
                        ));
                    };
                    if *dwords == 0
                        || offset
                            .checked_add(*dwords)
                            .is_none_or(|end| end > base.dwords)
                    {
                        return Err(dataflow_diag(
                            Some(i),
                            ins.mnemonic.clone(),
                            format!(
                                "instruction {i} slice offset={offset}, dwords={dwords} exceeds '{}' width {}",
                                base.name, base.dwords
                            ),
                        ));
                    }
                    let slice_align = hw_tuple_align(base.file, *dwords);
                    if offset % slice_align != 0 {
                        return Err(dataflow_diag(
                            Some(i),
                            ins.mnemonic.clone(),
                            format!(
                                "instruction {i} slice offset={offset} (dwords={dwords}) on '{}' violates hardware alignment {slice_align}",
                                base.name
                            ),
                        ));
                    }
                }
                Operand::Phys { file, start, count } => {
                    let limit = file_limit(spec, *file);
                    if *count == 0 || start.checked_add(*count).is_none_or(|end| end > limit) {
                        return Err(Diag {
                            severity: Severity::Error,
                            kind: DiagKind::ResourceBudget,
                            instr_index: Some(i),
                            byte_offset: None,
                            line: ins.source_line.map(|l| l as usize),
                            instr_text: ins.mnemonic.clone(),
                            message: format!(
                                "explicit physical operand {}[{start}:+{count}] exceeds {} limit ({limit})",
                                file.letter(),
                                spec.name
                            ),
                        });
                    }
                    let phys_align = hw_tuple_align(*file, *count);
                    if start % phys_align != 0 {
                        return Err(Diag {
                            severity: Severity::Error,
                            kind: DiagKind::ResourceBudget,
                            instr_index: Some(i),
                            byte_offset: None,
                            line: ins.source_line.map(|l| l as usize),
                            instr_text: ins.mnemonic.clone(),
                            message: format!(
                                "explicit physical operand {}[{start}:+{count}] violates {} alignment {phys_align}",
                                file.letter(),
                                spec.name
                            ),
                        });
                    }
                }
                _ => {}
            }
        }
        if let Some(WaitTarget::Values(vs)) = &ins.wait_directive {
            for &id in vs {
                if (id.0 as usize) >= num_vals {
                    return Err(dataflow_diag(
                        Some(i),
                        ins.mnemonic.clone(),
                        format!(
                            "wait directive at instruction {i} references out-of-range virtual value id {}",
                            id.0
                        ),
                    ));
                }
            }
        }
    }

    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AsyncTarget {
    Virt(ValId),
    Phys(RegFile, u16, u16),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingLoad {
    younger: usize,
    unordered: bool,
    is_flat: bool,
    returns_vm: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AsyncState {
    vm: BTreeMap<(usize, AsyncTarget), PendingLoad>,
    lgkm: BTreeMap<(usize, AsyncTarget), PendingLoad>,
}

fn merge_async(
    dst: &mut BTreeMap<(usize, AsyncTarget), PendingLoad>,
    src: &BTreeMap<(usize, AsyncTarget), PendingLoad>,
) {
    for (&k, v) in src {
        if let Some(old) = dst.get_mut(&k) {
            old.younger = old.younger.min(v.younger);
            old.unordered |= v.unordered;
            old.is_flat |= v.is_flat;
            old.returns_vm |= v.returns_vm;
        } else {
            dst.insert(k, v.clone());
        }
    }
}

pub(super) fn compute_in_flight_async_loads(
    snap: &Snapshot,
    spec: &TargetSpec,
) -> Result<(Vec<Vec<ValId>>, Vec<PhysRegMask>), Diag> {
    let prog = &snap.program;
    let n = prog.instrs.len();
    let max_vm = usize::from(spec.max_vmcnt);
    let max_lgkm = usize::from(spec.max_lgkmcnt);

    let mut in_st = vec![AsyncState::default(); n];
    let mut out_st = vec![AsyncState::default(); n];

    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = n.saturating_mul(4).saturating_add(64);
    while changed && iters <= max_iters {
        changed = false;
        iters += 1;
        for i in 0..n {
            if !snap.reachable[i] {
                continue;
            }
            let mut st = AsyncState::default();
            for &p in &snap.preds[i] {
                if snap.reachable[p] {
                    merge_async(&mut st.vm, &out_st[p].vm);
                    merge_async(&mut st.lgkm, &out_st[p].lgkm);
                }
            }
            in_st[i] = st.clone();
            step_async_regalloc(i, &prog.instrs[i], &mut st, max_vm, max_lgkm);
            if st != out_st[i] {
                out_st[i] = st;
                changed = true;
            }
        }
    }

    if changed {
        return Err(dataflow_diag(
            None,
            prog.name.clone(),
            "in-flight async load analysis in regalloc did not converge".to_owned(),
        ));
    }

    let mut virt_result = vec![Vec::new(); n];
    let mut phys_result = vec![PhysRegMask::default(); n];
    for i in 0..n {
        let mut vals = BTreeSet::new();
        for &(_, target) in in_st[i].vm.keys().chain(in_st[i].lgkm.keys()) {
            match target {
                AsyncTarget::Virt(vid) => {
                    vals.insert(vid);
                }
                AsyncTarget::Phys(file, start, count) => {
                    for r in start..start.saturating_add(count) {
                        phys_result[i].insert_ir(file, r);
                    }
                }
            }
        }
        virt_result[i] = vals.into_iter().collect();
    }
    Ok((virt_result, phys_result))
}

fn step_async_regalloc(
    idx: usize,
    ins: &Instr,
    st: &mut AsyncState,
    max_vm: usize,
    max_lgkm: usize,
) {
    if ins.is_label() {
        return;
    }
    if let Some(target) = &ins.wait_directive {
        match target {
            WaitTarget::Queue { counter, count } => {
                match counter.trim().to_ascii_lowercase().as_str() {
                    "vmcnt" if usize::from(*count) < max_vm => {
                        st.vm.retain(|_, p| p.younger < usize::from(*count));
                    }
                    "lgkmcnt" if usize::from(*count) < max_lgkm => {
                        st.lgkm.retain(|_, p| p.younger < usize::from(*count));
                    }
                    _ => {}
                }
            }
            WaitTarget::Values(vs) => {
                let set: HashSet<ValId> = vs.iter().copied().collect();
                for (q, cap) in [(&mut st.vm, max_vm), (&mut st.lgkm, max_lgkm)] {
                    let keep = q
                        .iter()
                        .filter(|((_, target), _)| {
                            matches!(target, AsyncTarget::Virt(vid) if set.contains(vid))
                        })
                        .map(|(_, p)| p.younger)
                        .min();
                    if let Some(k) = keep {
                        let effective = if k >= cap { 0 } else { k };
                        q.retain(|_, p| p.younger < effective);
                    }
                }
            }
            WaitTarget::LdsRegion(_) => {}
        }
        return;
    }
    if normalize_mnemonic(&ins.mnemonic.to_ascii_lowercase()) == "s_waitcnt" {
        let mut saw_mod = false;
        for m in &ins.mods {
            if let InstrMod::WaitCnt { counter, value } = m {
                saw_mod = true;
                match counter.trim().to_ascii_lowercase().as_str() {
                    "vmcnt" if usize::from(*value) < max_vm => {
                        st.vm.retain(|_, p| p.younger < usize::from(*value));
                    }
                    "lgkmcnt" if usize::from(*value) < max_lgkm => {
                        st.lgkm.retain(|_, p| p.younger < usize::from(*value));
                    }
                    _ => {}
                }
            }
        }
        if !saw_mod {
            if let Some(Operand::Int(imm)) = ins.srcs.first() {
                if let Some((vm, lgkm)) = decode_ir_waitcnt_simm(*imm) {
                    if usize::from(vm) < max_vm {
                        st.vm.retain(|_, p| p.younger < usize::from(vm));
                    }
                    if usize::from(lgkm) < max_lgkm {
                        st.lgkm.retain(|_, p| p.younger < usize::from(lgkm));
                    }
                }
            }
        }
        return;
    }

    let Some(op_spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    let lower_mnem = ins.mnemonic.trim().to_ascii_lowercase();
    let is_flat = lower_mnem.starts_with("flat_");
    let unordered = is_unordered_lgkm_op(op_spec.class);
    let has_glc = crate::operands::has_glc(ins);
    let is_non_returning_store =
        matches!(op_spec.class, OpClass::VmemStore | OpClass::ScratchStore)
            && !is_returning_vmem_op(&lower_mnem, op_spec.class, has_glc);
    let returns_vm = is_returning_vmem_op(&lower_mnem, op_spec.class, has_glc);
    let is_load = matches!(
        op_spec.class,
        OpClass::VmemLoad | OpClass::DsRead | OpClass::Smem | OpClass::ScratchLoad | OpClass::Clock
    );
    let returns_data = mica_isa::facts::is_returning_mem_atomic(&lower_mnem, has_glc);
    let push_to = |q: &mut BTreeMap<(usize, AsyncTarget), PendingLoad>, cap: usize| {
        // Never evict an unwaited in-flight entry merely because `cap` younger ops were issued;
        // saturate at `cap` so only an explicit `s_waitcnt` with `keep < cap` can drain it.
        for p in q.values_mut() {
            if can_order_queue_pair(
                p.unordered,
                p.is_flat,
                p.returns_vm,
                unordered,
                is_flat,
                is_non_returning_store,
            ) {
                p.younger = p.younger.saturating_add(1).min(cap);
            }
        }
        if is_load || returns_data {
            for op in crate::operands::ir_writes(ins) {
                let target = match op {
                    Operand::Virt(vid) | Operand::VirtSlice { id: vid, .. } => {
                        Some(AsyncTarget::Virt(*vid))
                    }
                    Operand::Phys { file, start, count } => {
                        Some(AsyncTarget::Phys(*file, *start, *count))
                    }
                    _ => None,
                };
                if let Some(target) = target {
                    q.insert(
                        (idx, target),
                        PendingLoad {
                            younger: 0,
                            unordered,
                            is_flat,
                            returns_vm,
                        },
                    );
                }
            }
        }
    };
    match op_spec.queue {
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
