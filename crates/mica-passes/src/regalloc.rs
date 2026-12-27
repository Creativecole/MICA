//! CFG-aware interference-graph register allocation for `v` (VGPR), `s` (SGPR), and `a` (AGPR).
//!
//! Handles aligned register tuples (`align = 1, 2, 4`), hardware-pinned ABI entry registers,
//! and emits detailed peak register pressure diagnostics without ever spilling silently.

mod analysis;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};

use mica_ir::{
    Diag, DiagKind, Instr, Operand, Program, RegFile, Severity, Snapshot, ValId, ValueDef,
    WaitTarget,
};
use mica_isa::TargetSpec;
use serde::{Deserialize, Serialize};

use crate::waitcnt::PhysRegMask;
use analysis::{
    compute_exec_narrowed, compute_in_flight_async_loads, validate_program_values_and_operands,
};

#[derive(Clone, PartialEq, Eq)]
struct BitSet(Vec<u64>);

impl BitSet {
    fn new(words: usize) -> Self {
        Self(vec![0u64; words])
    }
    fn clear_all(&mut self) {
        self.0.fill(0);
    }
    fn copy_from(&mut self, other: &Self) {
        self.0.copy_from_slice(&other.0);
    }
    #[inline]
    fn set(&mut self, idx: usize) {
        self.0[idx >> 6] |= 1u64 << (idx & 63);
    }
    #[inline]
    fn clear(&mut self, idx: usize) {
        self.0[idx >> 6] &= !(1u64 << (idx & 63));
    }
    fn or_assign(&mut self, other: &Self) {
        for (a, &b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }
    fn or_masked(&mut self, other: &Self, mask: &Self) {
        for ((a, &b), &m) in self.0.iter_mut().zip(&other.0).zip(&mask.0) {
            *a |= b & m;
        }
    }
    fn count_ones(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
    fn for_each_one(&self, mut f: impl FnMut(usize)) {
        for (wi, &w0) in self.0.iter().enumerate() {
            let mut w = w0;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                f((wi << 6) | b);
                w &= w - 1;
            }
        }
    }
    fn for_each_one_masked(&self, mask: &Self, mut f: impl FnMut(usize)) {
        for (wi, (&w0, &m)) in self.0.iter().zip(&mask.0).enumerate() {
            let mut w = w0 & m;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                f((wi << 6) | b);
                w &= w - 1;
            }
        }
    }
}

const fn file_idx(file: RegFile) -> usize {
    match file {
        RegFile::V => 0,
        RegFile::S => 1,
        RegFile::A => 2,
    }
}

// CDNA 3/4 ISA §3.6.3 requires even alignment for all multi-dword VGPR/AGPR tuples,
// even SGPR pairs, and quad-aligned 3+/4+ SGPR tuples.
pub(super) fn hw_tuple_align(file: RegFile, dwords: u16) -> u16 {
    match (file, dwords) {
        (RegFile::S, 2) => 2,
        (RegFile::S, 3..) => 4,
        (RegFile::V | RegFile::A, 2..) => 2,
        _ => 1,
    }
}

fn tuple_align(v: &ValueDef) -> u16 {
    v.align.max(hw_tuple_align(v.file, v.dwords))
}

/// Per-register-file allocation and peak pressure report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilePressure {
    /// Register file (`V`, `S`, or `A`).
    pub file: RegFile,
    /// Highest physical register index + 1 allocated in this file.
    pub allocated_dwords: u32,
    /// Maximum number of simultaneously live virtual dwords at any single program point.
    pub peak_live_dwords: u32,
    /// Instruction index where peak liveness occurred.
    pub peak_instr_index: usize,
    /// Names of values live at the peak point (widest first, up to 16 entries).
    pub peak_values: Vec<String>,
}

/// Complete result of physical register allocation across all three CDNA register files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationReport {
    /// Assigned starting physical register index per virtual value id.
    pub assignments: BTreeMap<u32, u16>,
    /// Pressure report for VGPRs (`v`).
    pub vgpr: FilePressure,
    /// Pressure report for SGPRs (`s`).
    pub sgpr: FilePressure,
    /// Pressure report for AGPRs (`a`).
    pub agpr: FilePressure,
}

/// Allocates physical registers for every virtual value in `snap` and rewrites operands to physical form.
///
/// Refuses explicitly with a [`DiagKind::ResourceBudget`] diagnostic if any register file exceeds
/// the target architecture's hardware limit rather than inserting silent scratch spills.
pub fn allocate_registers(snap: &Snapshot) -> Result<(Program, AllocationReport), Diag> {
    let prog = &snap.program;
    let n = prog.instrs.len();
    let num_vals = prog.values.len();
    let spec = prog.target.spec();

    // 0. Validate value table and virtual/physical operand bounds before indexing.
    validate_program_values_and_operands(prog, &spec)?;

    // 0b. Forward CFG analysis: non-RMW V/A writes under possibly-narrowed EXEC preserve inactive lanes.
    let exec_narrowed = compute_exec_narrowed(prog, &snap.preds, &snap.reachable);

    // 1. Collect per-instruction def and use virtual value sets (RMW dsts and EXEC-masked V/A dsts are also read).
    let mut defs: Vec<Vec<ValId>> = vec![Vec::new(); n];
    let mut uses: Vec<Vec<ValId>> = vec![Vec::new(); n];
    let mut whole_defs: Vec<Vec<ValId>> = vec![Vec::new(); n];
    let mut rmw_flags: Vec<bool> = vec![false; n];
    for (i, ins) in prog.instrs.iter().enumerate() {
        if !snap.reachable[i] {
            continue;
        }
        let rmw = crate::operands::ir_reads_dst(ins);
        rmw_flags[i] = rmw;
        for op in crate::operands::ir_writes(ins) {
            if let Some(id) = op.virt_id() {
                let file = prog.values[id.0 as usize].file;
                let partial_exec = exec_narrowed[i] && matches!(file, RegFile::V | RegFile::A);
                defs[i].push(id);
                if rmw || partial_exec {
                    uses[i].push(id);
                } else if matches!(op, Operand::Virt(_)) {
                    whole_defs[i].push(id);
                }
            }
        }
        for op in &ins.srcs {
            if let Some(id) = op.virt_id() {
                uses[i].push(id);
            }
        }
        if let Some(WaitTarget::Values(vs)) = &ins.wait_directive {
            for &id in vs {
                uses[i].push(id);
            }
        }
    }

    // 2. Standard backward CFG liveness fixpoint over compact u64 bitsets.
    let words = num_vals.div_ceil(64);
    let val_file: Vec<usize> = prog.values.iter().map(|v| file_idx(v.file)).collect();
    let mut file_mask = [BitSet::new(words), BitSet::new(words), BitSet::new(words)];
    for (v, &fi) in val_file.iter().enumerate() {
        file_mask[fi].set(v);
    }

    let mut live_in: Vec<BitSet> = (0..n).map(|_| BitSet::new(words)).collect();
    let mut live_out: Vec<BitSet> = (0..n).map(|_| BitSet::new(words)).collect();
    let mut out_buf = BitSet::new(words);
    let mut in_buf = BitSet::new(words);

    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            out_buf.clear_all();
            for &s in &snap.succs[i] {
                out_buf.or_assign(&live_in[s]);
            }
            in_buf.copy_from(&out_buf);
            for d in &whole_defs[i] {
                in_buf.clear(d.0 as usize);
            }
            for u in &uses[i] {
                in_buf.set(u.0 as usize);
            }
            if out_buf != live_out[i] || in_buf != live_in[i] {
                live_out[i].copy_from(&out_buf);
                live_in[i].copy_from(&in_buf);
                changed = true;
            }
        }
    }

    // Entry-live values are live before instruction 0.
    if n > 0 {
        for v in &prog.values {
            if v.entry_live {
                live_in[0].set(v.id.0 as usize);
            }
        }
    }

    // 3. Build interference adjacency bitsets (two values interfere if both live together,
    //    or one is defined while the other is live_out, or both are defined by the same instruction,
    //    or one is an in-flight asynchronous load target while the other is live or written).
    let mut interferes: Vec<BitSet> = (0..num_vals).map(|_| BitSet::new(words)).collect();
    for i in 0..n {
        live_in[i].for_each_one(|a| {
            interferes[a].or_masked(&live_in[i], &file_mask[val_file[a]]);
            interferes[a].clear(a);
        });
        live_out[i].for_each_one(|a| {
            interferes[a].or_masked(&live_out[i], &file_mask[val_file[a]]);
            interferes[a].clear(a);
        });
        for &d_id in &defs[i] {
            let d = d_id.0 as usize;
            let f = val_file[d];
            // Keep non-accumulator inputs of a multi-pass matrix operation disjoint
            // from its destination even at their last use (A, B, scaleA, scaleB, sparse idx).
            // Accumulator C (src index 2 on non-sparse MFMA) may only alias D identically (`s == d`);
            // distinct ValIds interfere so D and C can never partially overlap.
            let lower_mnem = prog.instrs[i].mnemonic.trim().to_ascii_lowercase();
            let is_mfma = lower_mnem.starts_with("v_mfma_");
            let is_smfmac = lower_mnem.starts_with("v_smfmac_");
            if is_mfma || is_smfmac {
                for (si, op) in prog.instrs[i].srcs.iter().enumerate() {
                    let is_accum_c = is_mfma && si == 2;
                    if let Some(id) = op.virt_id() {
                        let s = id.0 as usize;
                        if s == d && !is_accum_c {
                            return Err(Diag {
                                severity: Severity::Error,
                                kind: DiagKind::DataflowError,
                                instr_index: Some(i),
                                byte_offset: None,
                                line: prog.instrs[i].source_line.map(|l| l as usize),
                                instr_text: prog.instrs[i].mnemonic.clone(),
                                message: "MATRIX_INPUT_OVERLAP: matrix destination cannot alias a non-accumulator input".to_owned(),
                            });
                        }
                        if s != d && val_file[s] == f {
                            interferes[d].set(s);
                            interferes[s].set(d);
                        }
                    }
                }
            }
            interferes[d].or_masked(&live_out[i], &file_mask[f]);
            live_out[i].for_each_one_masked(&file_mask[f], |o| interferes[o].set(d));
            for &d2_id in &defs[i] {
                let d2 = d2_id.0 as usize;
                if d != d2 && val_file[d2] == f {
                    interferes[d].set(d2);
                    interferes[d2].set(d);
                }
            }
            interferes[d].clear(d);
        }
    }

    // Forward in-flight asynchronous load tracking: keep unwaited load targets protected from
    // reuse by any concurrent live value or write until covered by `s_waitcnt`.
    let (in_flight, in_flight_phys) = compute_in_flight_async_loads(snap, &spec)?;
    let mut active_buf = BitSet::new(words);
    for (i, pending) in in_flight.iter().enumerate() {
        if pending.is_empty() {
            continue;
        }
        active_buf.copy_from(&live_in[i]);
        active_buf.or_assign(&live_out[i]);
        for &d in &defs[i] {
            active_buf.set(d.0 as usize);
        }
        for &v_id in pending {
            let v = v_id.0 as usize;
            let f = val_file[v];
            interferes[v].or_masked(&active_buf, &file_mask[f]);
            interferes[v].clear(v);
            active_buf.for_each_one_masked(&file_mask[f], |o| {
                if o != v {
                    interferes[o].set(v);
                }
            });
        }
    }

    // Independent backward CFG liveness fixpoint over explicit `Operand::Phys` registers so
    // virtual values never clobber a live explicit physical register across instructions.
    let mut phys_defs: Vec<PhysRegMask> = vec![PhysRegMask::default(); n];
    let mut phys_whole_defs: Vec<PhysRegMask> = vec![PhysRegMask::default(); n];
    let mut phys_uses: Vec<PhysRegMask> = vec![PhysRegMask::default(); n];
    let mut has_explicit_phys = false;
    for (i, ins) in prog.instrs.iter().enumerate() {
        if !snap.reachable[i] {
            continue;
        }
        let rmw = rmw_flags[i];
        for op in crate::operands::ir_writes(ins) {
            if let Operand::Phys { file, start, count } = op {
                has_explicit_phys = true;
                let partial_exec = exec_narrowed[i] && matches!(file, RegFile::V | RegFile::A);
                let end = start.saturating_add(*count);
                for r in *start..end {
                    phys_defs[i].insert_ir(*file, r);
                    if rmw || partial_exec {
                        phys_uses[i].insert_ir(*file, r);
                    } else {
                        phys_whole_defs[i].insert_ir(*file, r);
                    }
                }
            }
        }
        for op in &ins.srcs {
            if let Operand::Phys { file, start, count } = op {
                has_explicit_phys = true;
                let end = start.saturating_add(*count);
                for r in *start..end {
                    phys_uses[i].insert_ir(*file, r);
                }
            }
        }
    }

    let mut phys_live_in: Vec<PhysRegMask> = vec![PhysRegMask::default(); n];
    let mut phys_live_out: Vec<PhysRegMask> = vec![PhysRegMask::default(); n];
    if has_explicit_phys {
        let mut phys_changed = true;
        while phys_changed {
            phys_changed = false;
            for i in (0..n).rev() {
                let mut out_set = PhysRegMask::default();
                for &s in &snap.succs[i] {
                    out_set.union_assign(&phys_live_in[s]);
                }
                let mut in_set = out_set;
                in_set.sub_assign(&phys_whole_defs[i]);
                in_set.union_assign(&phys_uses[i]);
                if out_set != phys_live_out[i] || in_set != phys_live_in[i] {
                    phys_live_out[i] = out_set;
                    phys_live_in[i] = in_set;
                    phys_changed = true;
                }
            }
        }
    }

    // Also interfere with any explicit physical registers written/read or live across an
    // instruction while a value is live, defined, or has an async load in flight.
    let mut blocked_phys: Vec<PhysRegMask> = vec![PhysRegMask::default(); num_vals];
    if has_explicit_phys {
        for (i, ins) in prog.instrs.iter().enumerate() {
            for op in ins.dsts.iter().chain(&ins.srcs) {
                if let Operand::Phys { file, start, count } = op {
                    let end = start.saturating_add(*count);
                    let f = file_idx(*file);
                    let mut mask = PhysRegMask::default();
                    for r in *start..end {
                        mask.insert_ir(*file, r);
                    }
                    let mut block_v = |v: usize| {
                        blocked_phys[v].union_file_assign(*file, &mask);
                    };
                    live_in[i].for_each_one_masked(&file_mask[f], &mut block_v);
                    live_out[i].for_each_one_masked(&file_mask[f], &mut block_v);
                    for &d in &defs[i] {
                        if val_file[d.0 as usize] == f {
                            block_v(d.0 as usize);
                        }
                    }
                    for &v in &in_flight[i] {
                        if val_file[v.0 as usize] == f {
                            block_v(v.0 as usize);
                        }
                    }
                }
            }
            for file in [RegFile::V, RegFile::S, RegFile::A] {
                let f = file_idx(file);
                if phys_live_in[i].has_any_file(file) {
                    let p = &phys_live_in[i];
                    live_in[i].for_each_one_masked(&file_mask[f], |v| {
                        blocked_phys[v].union_file_assign(file, p);
                    });
                    for &v in &in_flight[i] {
                        if val_file[v.0 as usize] == f {
                            blocked_phys[v.0 as usize].union_file_assign(file, p);
                        }
                    }
                }
                if phys_live_out[i].has_any_file(file) {
                    let p = &phys_live_out[i];
                    live_out[i].for_each_one_masked(&file_mask[f], |v| {
                        blocked_phys[v].union_file_assign(file, p);
                    });
                    for &d in &defs[i] {
                        if val_file[d.0 as usize] == f {
                            blocked_phys[d.0 as usize].union_file_assign(file, p);
                        }
                    }
                    for &v in &in_flight[i] {
                        if val_file[v.0 as usize] == f {
                            blocked_phys[v.0 as usize].union_file_assign(file, p);
                        }
                    }
                }
                if phys_defs[i].has_any_file(file) {
                    let p = &phys_defs[i];
                    for &d in &defs[i] {
                        if val_file[d.0 as usize] == f {
                            blocked_phys[d.0 as usize].union_file_assign(file, p);
                        }
                    }
                }
                if in_flight_phys[i].has_any_file(file) {
                    let p = &in_flight_phys[i];
                    live_in[i].for_each_one_masked(&file_mask[f], |v| {
                        blocked_phys[v].union_file_assign(file, p);
                    });
                    live_out[i].for_each_one_masked(&file_mask[f], |v| {
                        blocked_phys[v].union_file_assign(file, p);
                    });
                    for &d in &defs[i] {
                        if val_file[d.0 as usize] == f {
                            blocked_phys[d.0 as usize].union_file_assign(file, p);
                        }
                    }
                    for &v in &in_flight[i] {
                        if val_file[v.0 as usize] == f {
                            blocked_phys[v.0 as usize].union_file_assign(file, p);
                        }
                    }
                }
            }
        }
    }

    // 4. Allocate per file: pinned values first, then widest/most-constrained values first-fit.
    let mut assigned_vec: Vec<Option<u16>> = vec![None; num_vals];
    let degs: Vec<usize> = interferes.iter().map(BitSet::count_ones).collect();

    for file in [RegFile::V, RegFile::S, RegFile::A] {
        let limit = file_limit(&spec, file);

        let mut file_vals: Vec<&ValueDef> = prog.values.iter().filter(|v| v.file == file).collect();

        // Assign pinned ABI values first and verify alignment, bounds, explicit phys, and overlaps.
        for v in file_vals.iter().filter(|v| v.pinned.is_some()) {
            let start = v.pinned.expect("pinned");
            let align = tuple_align(v);
            if start % align != 0 {
                return Err(Diag {
                    severity: Severity::Error,
                    kind: DiagKind::ResourceBudget,
                    instr_index: None,
                    byte_offset: None,
                    line: None,
                    instr_text: v.name.clone(),
                    message: format!(
                        "pinned register {}{start} for '{}' violates alignment {align}",
                        file.letter(),
                        v.name
                    ),
                });
            }
            let end = start.checked_add(v.dwords).ok_or_else(|| Diag {
                severity: Severity::Error,
                kind: DiagKind::ResourceBudget,
                instr_index: None,
                byte_offset: None,
                line: None,
                instr_text: v.name.clone(),
                message: format!(
                    "pinned register range {}{start} (+{} dwords) for '{}' overflows u16",
                    file.letter(),
                    v.dwords,
                    v.name
                ),
            })?;
            if end > limit {
                return Err(Diag {
                    severity: Severity::Error,
                    kind: DiagKind::ResourceBudget,
                    instr_index: None,
                    byte_offset: None,
                    line: None,
                    instr_text: v.name.clone(),
                    message: format!(
                        "pinned register {}[{start}:{}] for '{}' exceeds {} limit ({limit})",
                        file.letter(),
                        end - 1,
                        v.name,
                        spec.name
                    ),
                });
            }
            if (start..end).any(|r| blocked_phys[v.id.0 as usize].contains_ir(file, r)) {
                return Err(Diag {
                    severity: Severity::Error,
                    kind: DiagKind::ResourceBudget,
                    instr_index: None,
                    byte_offset: None,
                    line: None,
                    instr_text: v.name.clone(),
                    message: format!(
                        "pinned register {}[{start}:{}] for '{}' conflicts with explicit physical operand",
                        file.letter(),
                        end - 1,
                        v.name
                    ),
                });
            }
            let mut conflict_nbr: Option<usize> = None;
            interferes[v.id.0 as usize].for_each_one(|nbr| {
                if conflict_nbr.is_none() {
                    if let Some(ns) = assigned_vec[nbr] {
                        if ranges_overlap(start, v.dwords, ns, prog.values[nbr].dwords) {
                            conflict_nbr = Some(nbr);
                        }
                    }
                }
            });
            if let Some(nbr) = conflict_nbr {
                return Err(Diag {
                    severity: Severity::Error,
                    kind: DiagKind::ResourceBudget,
                    instr_index: None,
                    byte_offset: None,
                    line: None,
                    instr_text: v.name.clone(),
                    message: format!(
                        "overlapping pinned registers for live values '{}' and '{}'",
                        v.name, prog.values[nbr].name
                    ),
                });
            }
            assigned_vec[v.id.0 as usize] = Some(start);
        }

        // Sort unpinned values: widest first, then highest alignment, then highest interference degree.
        file_vals.retain(|v| v.pinned.is_none());
        file_vals.sort_by(|a, b| {
            b.dwords
                .cmp(&a.dwords)
                .then(tuple_align(b).cmp(&tuple_align(a)))
                .then(degs[b.id.0 as usize].cmp(&degs[a.id.0 as usize]))
                .then(a.id.cmp(&b.id))
        });

        let occ_words = usize::from(limit).div_ceil(64);
        let mut occupied = vec![0u64; occ_words];
        for v in file_vals {
            let align = tuple_align(v);
            occupied.fill(0);
            let bwords = blocked_phys[v.id.0 as usize].file_words(file);
            for (dst, &src) in occupied.iter_mut().zip(bwords.iter()) {
                *dst |= src;
            }
            interferes[v.id.0 as usize].for_each_one(|nbr| {
                if let Some(ns) = assigned_vec[nbr] {
                    let nw = prog.values[nbr].dwords;
                    for r in ns..ns.saturating_add(nw) {
                        let idx = usize::from(r);
                        if idx < usize::from(limit) {
                            occupied[idx >> 6] |= 1u64 << (idx & 63);
                        }
                    }
                }
            });
            let mut chosen = None;
            let mut cand = 0u16;
            while let Some(end) = cand.checked_add(v.dwords) {
                if end > limit {
                    break;
                }
                if (cand..end).all(|r| {
                    let idx = usize::from(r);
                    (occupied[idx >> 6] & (1u64 << (idx & 63))) == 0
                }) {
                    chosen = Some(cand);
                    break;
                }
                match cand.checked_add(align) {
                    Some(next) => cand = next,
                    None => break,
                }
            }
            match chosen {
                Some(slot) => {
                    assigned_vec[v.id.0 as usize] = Some(slot);
                }
                None => {
                    let pressure = compute_file_pressure(
                        prog,
                        file,
                        &file_mask[file_idx(file)],
                        &live_in,
                        &live_out,
                        &assigned_vec,
                    );
                    return Err(Diag {
                        severity: Severity::Error,
                        kind: DiagKind::ResourceBudget,
                        instr_index: Some(pressure.peak_instr_index),
                        byte_offset: None,
                        line: prog
                            .instrs
                            .get(pressure.peak_instr_index)
                            .and_then(|ins| ins.source_line.map(|l| l as usize)),
                        instr_text: v.name.clone(),
                        message: format!(
                            "cannot allocate {} dwords (align {align}) in register file '{}' for '{}' \
                             within {} limit ({limit}); peak live = {} dwords at instr {} ({:?})",
                            v.dwords,
                            file.letter(),
                            v.name,
                            spec.name,
                            pressure.peak_live_dwords,
                            pressure.peak_instr_index,
                            pressure.peak_values
                        ),
                    });
                }
            }
        }
    }

    let assigned: HashMap<ValId, u16> = assigned_vec
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| slot.map(|s| (ValId(i as u32), s)))
        .collect();

    // 5. Rewrite all virtual operands to physical operands in a fresh Program.
    let mut new_prog = prog.clone();
    new_prog.instrs = prog
        .instrs
        .iter()
        .map(|ins| rewrite_instr(ins, &prog.values, &assigned))
        .collect();

    let vgpr = compute_file_pressure(
        prog,
        RegFile::V,
        &file_mask[0],
        &live_in,
        &live_out,
        &assigned_vec,
    );
    let sgpr = compute_file_pressure(
        prog,
        RegFile::S,
        &file_mask[1],
        &live_in,
        &live_out,
        &assigned_vec,
    );
    let agpr = compute_file_pressure(
        prog,
        RegFile::A,
        &file_mask[2],
        &live_in,
        &live_out,
        &assigned_vec,
    );

    let assignments: BTreeMap<u32, u16> = assigned.into_iter().map(|(k, v)| (k.0, v)).collect();

    Ok((
        new_prog,
        AllocationReport {
            assignments,
            vgpr,
            sgpr,
            agpr,
        },
    ))
}

fn rewrite_instr(ins: &Instr, values: &[ValueDef], assigned: &HashMap<ValId, u16>) -> Instr {
    let mut out = ins.clone();
    out.dsts = ins
        .dsts
        .iter()
        .map(|op| rewrite_operand(op, values, assigned))
        .collect();
    out.srcs = ins
        .srcs
        .iter()
        .map(|op| rewrite_operand(op, values, assigned))
        .collect();
    out
}

fn rewrite_operand(op: &Operand, values: &[ValueDef], assigned: &HashMap<ValId, u16>) -> Operand {
    match op {
        Operand::Virt(id) => {
            let def = &values[id.0 as usize];
            let start = assigned[id];
            Operand::Phys {
                file: def.file,
                start,
                count: def.dwords,
            }
        }
        Operand::VirtSlice { id, offset, dwords } => {
            let def = &values[id.0 as usize];
            let start = assigned[id] + offset;
            Operand::Phys {
                file: def.file,
                start,
                count: *dwords,
            }
        }
        other => other.clone(),
    }
}

fn compute_file_pressure(
    prog: &Program,
    file: RegFile,
    fmask: &BitSet,
    live_in: &[BitSet],
    live_out: &[BitSet],
    assigned: &[Option<u16>],
) -> FilePressure {
    let mut allocated = 0u32;
    for v in &prog.values {
        if v.file == file {
            if let Some(start) = assigned[v.id.0 as usize] {
                allocated = allocated.max(u32::from(start) + u32::from(v.dwords));
            }
        }
    }
    // Account for explicit physical operands already present in the program.
    for ins in &prog.instrs {
        for op in ins.dsts.iter().chain(&ins.srcs) {
            if let Operand::Phys {
                file: f,
                start,
                count,
            } = op
            {
                if *f == file {
                    allocated = allocated.max(u32::from(*start) + u32::from(*count));
                }
            }
        }
    }

    let mut peak_live = 0u32;
    let mut peak_idx = 0usize;
    let mut peak_vals = Vec::new();
    for i in 0..prog.instrs.len() {
        for set in [&live_in[i], &live_out[i]] {
            let mut dwords = 0u32;
            set.for_each_one_masked(fmask, |vid| {
                dwords += u32::from(prog.values[vid].dwords);
            });
            if dwords > peak_live {
                peak_live = dwords;
                peak_idx = i;
                let mut names: Vec<(u16, String)> = Vec::new();
                set.for_each_one_masked(fmask, |vid| {
                    let def = &prog.values[vid];
                    names.push((def.dwords, def.name.clone()));
                });
                names.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                peak_vals = names.into_iter().take(16).map(|(_, n)| n).collect();
            }
        }
    }

    FilePressure {
        file,
        allocated_dwords: allocated,
        peak_live_dwords: peak_live,
        peak_instr_index: peak_idx,
        peak_values: peak_vals,
    }
}

const fn ranges_overlap(a_start: u16, a_len: u16, b_start: u16, b_len: u16) -> bool {
    let a0 = a_start as u32;
    let a1 = a0 + (a_len as u32);
    let b0 = b_start as u32;
    let b1 = b0 + (b_len as u32);
    a0 < b1 && b0 < a1
}

const fn file_limit(spec: &TargetSpec, file: RegFile) -> u16 {
    match file {
        RegFile::V => spec.max_vgprs_per_wave as u16,
        RegFile::S => spec.max_sgprs_per_wave as u16,
        RegFile::A => spec.max_agprs_per_wave as u16,
    }
}
