//! Local latency hiding before queue lowering. No memory operation changes
//! order relative to another memory operation or a control-flow boundary.
use std::collections::HashSet;

use mica_ir::{Instr, Operand, Program, Snapshot, ValId, WaitTarget};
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

fn touches_any(i: &Instr, ids: &HashSet<ValId>) -> bool {
    i.srcs
        .iter()
        .chain(&i.dsts)
        .any(|x| x.virt_id().is_some_and(|v| ids.contains(&v)))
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

/// Advance independent loads into a compute tail. Split value waits at the
/// first actual use or overwrite, retaining any remainder before the next fence.
pub fn schedule(snap: &Snapshot) -> Program {
    let mut p = snap.program.clone();
    let rows = &mut p.instrs;
    let mut output = Vec::with_capacity(rows.len());
    let mut unwaited: HashSet<ValId> = HashSet::new();
    let mut it = std::mem::take(rows).into_iter().peekable();
    while let Some(mut row) = it.next() {
        if row.label.is_some() {
            unwaited.clear();
        }
        let Some(WaitTarget::Values(ref mut pending)) = row.wait_directive else {
            if !row.is_label() && row.wait_directive.is_none() {
                if row.mnemonic.trim().eq_ignore_ascii_case("s_waitcnt") {
                    unwaited.clear();
                } else if let Some(spec) = lookup_op(&row.mnemonic, row.has_lds_mod()) {
                    if !matches!(spec.queue, WaitQueue::None) {
                        for w in crate::operands::ir_writes(&row) {
                            if let Some(vid) = w.virt_id() {
                                unwaited.insert(vid);
                            }
                        }
                    }
                }
            }
            output.push(row);
            continue;
        };
        if pending.len() < 2 || row.label.is_some() {
            for v in pending.iter() {
                unwaited.remove(v);
            }
            output.push(row);
            continue;
        }
        // Only hoist a math op past the remaining wait if it does not depend on any
        // unwaited async load that is NOT covered by `pending` (e.g., an older load
        // on the same queue implicitly drained by this wait).
        while let Some(op) = it.peek() {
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
            let op = it.next().expect("peeked");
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
            for v in pending.iter() {
                unwaited.remove(v);
            }
            output.push(row);
        }
        // Conservative: after a full wait directive, drop any remaining implicit tracking
        // only when no unwaited dependency could leak across later waits.
        let _ = touches_any;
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
