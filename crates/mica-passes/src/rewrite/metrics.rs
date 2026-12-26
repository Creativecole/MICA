//! Static instruction mix, latency-hiding distance, and stall-cycle proxy metrics.

use std::collections::VecDeque;

use mica_isa::{asm::ParsedOperand, lookup_op, OpClass, Target};
use serde::{Deserialize, Serialize};

use crate::{
    flow,
    rewrite::{
        latency::op_profile,
        lds::{analyze_flow_lds_conflicts, StaticLdsConflictReport},
        pressure::{analyze_register_pressure, RegisterPressureReport},
    },
};

/// Static performance proxy metrics for a decoded AMDGCN kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticMetrics {
    /// Total decoded instructions excluding trailing `s_code_end`.
    pub instructions: usize,
    /// Total `s_waitcnt` instructions.
    pub waits: usize,
    /// `s_waitcnt` instructions containing an explicit `vmcnt` clause.
    pub vmcnt_waits: usize,
    /// `s_waitcnt` instructions containing an explicit `lgkmcnt` clause.
    pub lgkmcnt_waits: usize,
    /// Total `s_nop` instructions.
    pub nops: usize,
    /// Sum of wait states represented by all `s_nop` instructions.
    pub nop_wait_states: usize,
    /// Global/buffer/scratch loads and VMEM-to-LDS DMAs.
    pub vmem_loads: usize,
    /// LDS read instructions.
    pub ds_reads: usize,
    /// Scalar memory load instructions.
    pub smem_loads: usize,
    /// Memory store instructions (global, buffer, DS, scratch).
    pub stores: usize,
    /// Matrix FMA instructions.
    pub mfma_ops: usize,
    /// Vector ALU instructions.
    pub valu_ops: usize,
    /// Scalar ALU instructions.
    pub salu_ops: usize,
    /// Workgroup barrier instructions.
    pub barriers: usize,
    /// Sum of ALU/MFMA/SALU instructions separating each load from its covering `s_waitcnt`.
    pub load_to_wait_alu_slots: usize,
    /// Deterministic per-block stall-cycle proxy based on nominal issue/retire latencies.
    pub estimated_stall_cycles: usize,
    /// Register pressure and occupancy estimate.
    pub pressure: RegisterPressureReport,
    /// Static Wave64 LDS bank-conflict report.
    pub lds_conflicts: StaticLdsConflictReport,
}

fn is_latency_hiding_op(class: Option<OpClass>) -> bool {
    matches!(class, Some(OpClass::Valu | OpClass::Salu | OpClass::Mfma))
}

/// Computes static mix, load-to-wait distance, stall-cycle proxy, register pressure, and LDS conflicts.
pub fn analyze_asm_metrics(asm_text: &str, target: Target) -> Result<StaticMetrics, String> {
    let f = flow::flow(asm_text)?;
    let pressure = analyze_register_pressure(asm_text, target)?;
    let lds_conflicts = analyze_flow_lds_conflicts(&f, target);
    let mut m = StaticMetrics {
        pressure,
        lds_conflicts,
        ..StaticMetrics::default()
    };

    // Per-block FIFO latency model using target-specific CDNA 3/4 issue and retire latencies.
    let mut cycle = 0usize;
    let mut vm_q: VecDeque<(usize, usize)> = VecDeque::new(); // (ready_cycle, alu_slots_since_issue)
    let mut lgkm_q: VecDeque<(usize, usize)> = VecDeque::new();
    let mut label_targets = std::collections::HashSet::new();
    for (i, preds) in f.preds.iter().enumerate() {
        if preds.iter().any(|&p| p + 1 != i) {
            label_targets.insert(i);
        }
    }

    for (i, ins) in f.instrs.iter().enumerate() {
        if ins.mnemonic == "s_code_end" {
            continue;
        }
        if label_targets.contains(&i) {
            vm_q.clear();
            lgkm_q.clear();
            cycle = 0;
        }
        m.instructions += 1;
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let class = spec.map(|s| s.class);
        let prof = op_profile(target, class, &ins.mnemonic);
        let lat = prof.result_latency as usize;

        match class {
            Some(OpClass::VmemLoad | OpClass::ScratchLoad) => {
                m.vmem_loads += 1;
                vm_q.push_back((cycle + lat, 0));
            }
            Some(OpClass::VmemLdsDma) => {
                m.vmem_loads += 1;
                vm_q.push_back((cycle + lat, 0));
            }
            Some(OpClass::DsRead) => {
                m.ds_reads += 1;
                lgkm_q.push_back((cycle + lat, 0));
            }
            Some(OpClass::Smem) => {
                let mnem = ins.mnemonic.as_str();
                if mnem.starts_with("s_store_")
                    || mnem.starts_with("s_buffer_store_")
                    || mnem.starts_with("s_scratch_store_")
                    || mnem.starts_with("s_atomic_")
                    || mnem.starts_with("s_buffer_atomic_")
                {
                    m.stores += 1;
                } else if !mnem.starts_with("s_dcache_") && !mnem.starts_with("s_atc_probe") {
                    m.smem_loads += 1;
                }
                lgkm_q.push_back((cycle + lat, 0));
            }
            Some(OpClass::VmemStore | OpClass::ScratchStore) => {
                m.stores += 1;
                vm_q.push_back((cycle + lat, 0));
            }
            Some(OpClass::DsWrite) => {
                m.stores += 1;
                lgkm_q.push_back((cycle + lat, 0));
            }
            Some(OpClass::Mfma) => m.mfma_ops += 1,
            Some(OpClass::Valu) => m.valu_ops += 1,
            Some(OpClass::Salu) => m.salu_ops += 1,
            Some(OpClass::Barrier) => {
                m.barriers += 1;
                vm_q.clear();
                lgkm_q.clear();
            }
            Some(OpClass::Nop) => {
                m.nops += 1;
                let imm = match ins.operands.first() {
                    Some(ParsedOperand::Int(v)) => (*v).clamp(0, 15) as usize,
                    _ => 0,
                };
                let states = imm + 1;
                m.nop_wait_states += states;
                m.estimated_stall_cycles += states * 4;
            }
            Some(OpClass::Wait) => {
                m.waits += 1;
                if ins.mnemonic == "s_waitcnt" {
                    let (vm, lgkm, _) = ins.wait_counts();
                    if let Some(v) = vm {
                        m.vmcnt_waits += 1;
                        while vm_q.len() > usize::from(v) {
                            if let Some((ready, slots)) = vm_q.pop_front() {
                                m.load_to_wait_alu_slots += slots;
                                if ready > cycle {
                                    m.estimated_stall_cycles += ready - cycle;
                                    cycle = ready;
                                }
                            }
                        }
                    }
                    if let Some(l) = lgkm {
                        m.lgkmcnt_waits += 1;
                        while lgkm_q.len() > usize::from(l) {
                            if let Some((ready, slots)) = lgkm_q.pop_front() {
                                m.load_to_wait_alu_slots += slots;
                                if ready > cycle {
                                    m.estimated_stall_cycles += ready - cycle;
                                    cycle = ready;
                                }
                            }
                        }
                    }
                }
            }
            Some(OpClass::Branch | OpClass::Endpgm) => {
                vm_q.clear();
                lgkm_q.clear();
            }
            Some(OpClass::Clock) | None => {}
        }

        if is_latency_hiding_op(class) {
            for (_, slots) in &mut vm_q {
                *slots += 1;
            }
            for (_, slots) in &mut lgkm_q {
                *slots += 1;
            }
        }
        cycle += prof.issue_cycles as usize;
    }

    Ok(m)
}
