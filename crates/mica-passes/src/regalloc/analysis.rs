//! Pre-coloring dataflow analyses: value/operand validation, EXEC narrowing, and in-flight async loads.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mica_ir::{
    Diag, DiagKind, Instr, InstrMod, Operand, Program, RegFile, Severity, Snapshot, ValId,
    WaitTarget,
};
use mica_isa::{lookup_op, op::normalize_mnemonic, OpClass, TargetSpec, WaitQueue};

use super::{file_limit, ranges_overlap};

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
    let mut in_st: Vec<Option<ExecState>> = vec![None; n];
    let mut out_st: Vec<Option<ExecState>> = vec![None; n];
    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = n.saturating_mul(4).saturating_add(64);
    while changed && iters <= max_iters {
        changed = false;
        iters += 1;
        for i in 0..n {
            if !reachable[i] {
                continue;
            }
            let incoming = if i == 0 && preds[i].is_empty() {
                ExecState::Full
            } else {
                let mut acc: Option<ExecState> = (i == 0).then_some(ExecState::Full);
                for &p in &preds[i] {
                    if let Some(ps) = out_st[p] {
                        acc = Some(match acc {
                            None => ps,
                            Some(cur) if cur == ps => cur,
                            Some(_) => ExecState::NarrowedUnknown,
                        });
                    }
                }
                acc.unwrap_or(ExecState::Full)
            };
            let next = step_exec_state(incoming, &prog.instrs[i]);
            if in_st[i] != Some(incoming) || out_st[i] != Some(next) {
                in_st[i] = Some(incoming);
                out_st[i] = Some(next);
                changed = true;
            }
        }
    }
    in_st
        .into_iter()
        .map(|st| st.is_some_and(|s| s != ExecState::Full))
        .collect()
}

fn step_exec_state(state: ExecState, ins: &Instr) -> ExecState {
    let lower = ins.mnemonic.trim().to_ascii_lowercase();
    let norm = normalize_mnemonic(&lower);
    let is_saveexec = norm.starts_with("s_and_saveexec_")
        || norm.starts_with("s_andn2_saveexec_")
        || norm.starts_with("s_or_saveexec_")
        || norm.starts_with("s_xor_saveexec_");
    if is_saveexec {
        if state == ExecState::Full {
            return ExecState::NarrowedFrom(ins.dsts.first().and_then(operand_save_key));
        }
        return ExecState::NarrowedUnknown;
    }
    if norm.starts_with("v_cmpx_") {
        return ExecState::NarrowedUnknown;
    }
    let writes_exec = ins.dsts.iter().any(|op| {
        matches!(op, Operand::Named(n) if matches!(n.as_str(), "exec" | "exec_lo" | "exec_hi"))
    });
    if writes_exec {
        if norm == "s_mov_b64" {
            if matches!(ins.srcs.first(), Some(Operand::Int(-1))) {
                return ExecState::Full;
            }
            if let ExecState::NarrowedFrom(Some(k)) = state {
                if ins.srcs.first().and_then(operand_save_key) == Some(k) {
                    return ExecState::Full;
                }
            }
        }
        return ExecState::NarrowedUnknown;
    }
    if let ExecState::NarrowedFrom(Some(k)) = state {
        let clobbers = ins.dsts.iter().any(|op| match (k, op) {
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

pub(super) fn is_rmw_mnemonic(mnemonic: &str) -> bool {
    let lower = mnemonic.trim().to_ascii_lowercase();
    let norm = normalize_mnemonic(&lower);
    norm.starts_with("s_addk_")
        || norm.starts_with("s_mulk_")
        || norm.starts_with("s_bitset0_")
        || norm.starts_with("s_bitset1_")
        || norm.starts_with("s_cmov_")
        || norm.starts_with("v_fmac_")
        || norm.starts_with("v_mac_")
        || norm.starts_with("v_pk_fmac_")
        || norm.starts_with("v_dot")
        || norm.starts_with("v_cvt_pk_fp8_")
        || norm.starts_with("v_cvt_pk_bf8_")
        || norm == "v_writelane_b32"
        || norm == "v_swap_b32"
        || norm == "v_permlane16_swap_b32"
        || norm == "v_permlane32_swap_b32"
        || norm.contains("_d16")
}

pub(super) fn dataflow_diag(
    instr_index: Option<usize>,
    instr_text: String,
    message: String,
) -> Diag {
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingLoad {
    younger: usize,
    unordered: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AsyncState {
    vm: BTreeMap<(usize, ValId), PendingLoad>,
    lgkm: BTreeMap<(usize, ValId), PendingLoad>,
}

fn merge_async(
    dst: &mut BTreeMap<(usize, ValId), PendingLoad>,
    src: &BTreeMap<(usize, ValId), PendingLoad>,
) {
    for (&k, v) in src {
        if let Some(old) = dst.get_mut(&k) {
            old.younger = old.younger.min(v.younger);
            old.unordered |= v.unordered;
        } else {
            dst.insert(k, v.clone());
        }
    }
}

fn decode_waitcnt_simm(imm: i64) -> (u8, u8) {
    let bits = imm as u16;
    let vmcnt = ((bits & 0x000F) as u8) | ((((bits >> 14) & 0x0003) as u8) << 4);
    let lgkmcnt = ((bits >> 8) & 0x000F) as u8;
    (vmcnt, lgkmcnt)
}

pub(super) fn compute_in_flight_async_loads(
    snap: &Snapshot,
    spec: &TargetSpec,
) -> Result<Vec<Vec<ValId>>, Diag> {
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

    let mut result = vec![Vec::new(); n];
    for i in 0..n {
        let mut vals = BTreeSet::new();
        for &(_, vid) in in_st[i].vm.keys().chain(in_st[i].lgkm.keys()) {
            vals.insert(vid);
        }
        result[i] = vals.into_iter().collect();
    }
    Ok(result)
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
                for q in [&mut st.vm, &mut st.lgkm] {
                    let keep = q
                        .iter()
                        .filter(|((_, vid), _)| set.contains(vid))
                        .map(|(_, p)| p.younger)
                        .min();
                    if let Some(k) = keep {
                        q.retain(|_, p| p.younger < k);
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
                let (vm, lgkm) = decode_waitcnt_simm(*imm);
                if usize::from(vm) < max_vm {
                    st.vm.retain(|_, p| p.younger < usize::from(vm));
                }
                if usize::from(lgkm) < max_lgkm {
                    st.lgkm.retain(|_, p| p.younger < usize::from(lgkm));
                }
            } else {
                st.vm.clear();
                st.lgkm.clear();
            }
        }
        return;
    }

    let Some(op_spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    let (q, cap) = match op_spec.queue {
        WaitQueue::Vmcnt => (&mut st.vm, max_vm),
        WaitQueue::Lgkmcnt => (&mut st.lgkm, max_lgkm),
        _ => return,
    };
    // Never evict an unwaited in-flight entry merely because `cap` younger ops were issued;
    // saturate at `cap` so only an explicit `s_waitcnt` with `keep < cap` can drain it.
    let unordered = matches!(op_spec.class, OpClass::Smem | OpClass::Clock);
    for p in q.values_mut() {
        if !(p.unordered || unordered) {
            p.younger = p.younger.saturating_add(1).min(cap);
        }
    }

    let is_load = matches!(
        op_spec.class,
        OpClass::VmemLoad | OpClass::DsRead | OpClass::Smem | OpClass::ScratchLoad | OpClass::Clock
    );
    if is_load {
        for op in &ins.dsts {
            if let Some(vid) = op.virt_id() {
                q.insert(
                    (idx, vid),
                    PendingLoad {
                        younger: 0,
                        unordered,
                    },
                );
            }
        }
    }
}
