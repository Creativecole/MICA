//! Local latency hiding before queue lowering. No memory operation changes
//! order relative to another memory operation or a control-flow boundary.
use std::collections::HashSet;

use mica_ir::{Instr, InstrMod, Operand, Program, Snapshot, ValId, WaitTarget};
use mica_isa::{lookup_op, WaitQueue};

fn math(i: &Instr) -> bool {
    i.label.is_none()
        && i.wait_directive.is_none()
        && i.lds_access.is_none()
        && (i.mnemonic.starts_with("v_mfma_")
            || matches!(i.mnemonic.as_str(), "v_mul_f32" | "v_add_f32"))
        && i.dsts
            .iter()
            .chain(&i.srcs)
            .all(|x| matches!(x, Operand::Virt(_) | Operand::Int(_) | Operand::Float(_)))
}

fn touches(i: &Instr, id: ValId) -> bool {
    i.srcs
        .iter()
        .chain(&i.dsts)
        .any(|x| x.virt_id() == Some(id))
}

fn waitcnt_zero_queues(ins: &Instr) -> (bool, bool) {
    let mut vm_zero = false;
    let mut lgkm_zero = false;
    for m in &ins.mods {
        if let InstrMod::WaitCnt { counter, value } = m {
            match counter.trim().to_ascii_lowercase().as_str() {
                "vmcnt" if *value == 0 => vm_zero = true,
                "lgkmcnt" if *value == 0 => lgkm_zero = true,
                _ => {}
            }
        }
    }
    if ins.mods.is_empty() {
        if let Some(Operand::Int(imm)) = ins.srcs.first() {
            if let Some((vm, lgkm)) = crate::waitcnt::decode_ir_waitcnt_simm(*imm) {
                vm_zero = vm == 0;
                lgkm_zero = lgkm == 0;
            }
        }
    }
    (vm_zero, lgkm_zero)
}

fn independent(load: &Instr, op: &Instr) -> bool {
    load.label.is_none()
        && load.wait_directive.is_none()
        && math(op)
        && load.srcs.iter().chain(&load.dsts).all(|x| match x {
            Operand::Virt(v) => !touches(op, *v),
            Operand::Int(_) => true,
            _ => false,
        })
}

/// Forward CFG fixpoint computing which virtual values may have an unwaited async load
/// in flight on entry to each instruction (conservative over partial waits and loops).
fn compute_in_unwaited(snap: &Snapshot) -> Vec<HashSet<ValId>> {
    let prog = &snap.program;
    let n = prog.instrs.len();
    let mut in_vm: Vec<HashSet<ValId>> = vec![HashSet::new(); n];
    let mut in_lgkm: Vec<HashSet<ValId>> = vec![HashSet::new(); n];
    let mut out_vm: Vec<HashSet<ValId>> = vec![HashSet::new(); n];
    let mut out_lgkm: Vec<HashSet<ValId>> = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for (i, ins) in prog.instrs.iter().enumerate() {
            if !snap.reachable[i] {
                continue;
            }
            let mut vm = HashSet::new();
            let mut lgkm = HashSet::new();
            for &p in &snap.preds[i] {
                if snap.reachable[p] {
                    vm.extend(&out_vm[p]);
                    lgkm.extend(&out_lgkm[p]);
                }
            }
            in_vm[i] = vm.clone();
            in_lgkm[i] = lgkm.clone();
            if let Some(target) = &ins.wait_directive {
                match target {
                    WaitTarget::Values(vs) => {
                        for v in vs {
                            vm.remove(v);
                            lgkm.remove(v);
                        }
                    }
                    WaitTarget::Queue { counter, count: 0 } => {
                        match counter.trim().to_ascii_lowercase().as_str() {
                            "vmcnt" => vm.clear(),
                            "lgkmcnt" => lgkm.clear(),
                            _ => {}
                        }
                    }
                    _ => {}
                }
            } else if !ins.is_label() {
                if ins.mnemonic.trim().eq_ignore_ascii_case("s_waitcnt") {
                    let (vm_z, lgkm_z) = waitcnt_zero_queues(ins);
                    if vm_z {
                        vm.clear();
                    }
                    if lgkm_z {
                        lgkm.clear();
                    }
                } else if let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) {
                    let is_flat = ins
                        .mnemonic
                        .trim()
                        .get(..5)
                        .is_some_and(|p| p.eq_ignore_ascii_case("flat_"));
                    for w in crate::operands::ir_writes(ins) {
                        if let Some(vid) = w.virt_id() {
                            match spec.queue {
                                WaitQueue::Vmcnt => {
                                    vm.insert(vid);
                                    if is_flat {
                                        lgkm.insert(vid);
                                    }
                                }
                                WaitQueue::Lgkmcnt => {
                                    lgkm.insert(vid);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if vm != out_vm[i] || lgkm != out_lgkm[i] {
                out_vm[i] = vm;
                out_lgkm[i] = lgkm;
                changed = true;
            }
        }
    }
    in_vm
        .into_iter()
        .zip(in_lgkm)
        .map(|(mut a, b)| {
            a.extend(b);
            a
        })
        .collect()
}

/// Advance independent loads into a compute tail. Split value waits at the
/// first actual use or overwrite, retaining any remainder before the next fence.
pub fn schedule(snap: &Snapshot) -> Program {
    let in_unwaited = compute_in_unwaited(snap);
    let mut p = snap.program.clone();
    let rows = &mut p.instrs;
    let mut output = Vec::with_capacity(rows.len());
    let mut it = std::mem::take(rows).into_iter().enumerate().peekable();
    while let Some((row_idx, mut row)) = it.next() {
        let Some(WaitTarget::Values(ref mut pending)) = row.wait_directive else {
            output.push(row);
            continue;
        };
        if pending.len() < 2 || row.label.is_some() {
            output.push(row);
            continue;
        }
        let mut unwaited = in_unwaited[row_idx].clone();
        // Only hoist a math op past the remaining wait if it does not depend on any
        // unwaited async load that is NOT covered by `pending` (e.g., an older load
        // on the same queue implicitly drained by this wait, including across labels/loops).
        while let Some((_, op)) = it.peek() {
            if !math(op) {
                break;
            }
            let implicit_dep = op
                .srcs
                .iter()
                .chain(&op.dsts)
                .filter_map(Operand::virt_id)
                .any(|v| unwaited.contains(&v) && !pending.contains(&v));
            if implicit_dep {
                break;
            }
            let (_, op) = it.next().expect("peeked");
            let ready: Vec<_> = pending
                .iter()
                .copied()
                .filter(|v| touches(&op, *v))
                .collect();
            if !ready.is_empty() {
                pending.retain(|v| !ready.contains(v));
                for v in &ready {
                    unwaited.remove(v);
                }
                output.push(Instr::wait(WaitTarget::Values(ready), row.source_line));
            }
            output.push(op);
            if pending.is_empty() {
                break;
            }
        }
        if !pending.is_empty() {
            output.push(row);
        }
    }
    // Move at most one read per compute tail to bound live-range growth.
    for i in 1..output.len() {
        // M0 and its DMA must stay together. Move both over independent math.
        let setup = &output[i - 1];
        if i >= 2
            && output[i].mnemonic == "buffer_load_dword"
            && output[i].has_lds_mod()
            && setup.mnemonic == "s_mov_b32"
            && setup.label.is_none()
            && matches!(setup.dsts.as_slice(),[Operand::Named(n)] if n=="m0")
            && matches!(setup.srcs.as_slice(),[Operand::Virt(v)] if !touches(&output[i-2],*v))
            && independent(&output[i], &output[i - 2])
        {
            output[i - 2..=i].rotate_left(1);
            continue;
        }
        if matches!(
            output[i].mnemonic.as_str(),
            "buffer_load_dword" | "ds_read_b32" | "ds_read_b64"
        ) && !output[i].has_lds_mod()
            && independent(&output[i], &output[i - 1])
            && (i < 2
                || !matches!(
                    output[i - 2].mnemonic.as_str(),
                    "buffer_load_dword" | "ds_read_b32" | "ds_read_b64"
                ))
        {
            output.swap(i - 1, i);
        }
    }
    p.instrs = output;
    p
}
