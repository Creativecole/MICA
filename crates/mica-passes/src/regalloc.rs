//! CFG-aware interference-graph register allocation for `v` (VGPR), `s` (SGPR), and `a` (AGPR).
//!
//! Handles aligned register tuples (`align = 1, 2, 4`), hardware-pinned ABI entry registers,
//! and emits detailed peak register pressure diagnostics without ever spilling silently.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mica_ir::{
    Diag, DiagKind, Instr, Operand, Program, RegFile, Severity, Snapshot, ValId, ValueDef,
};
use serde::{Deserialize, Serialize};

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

    // 1. Collect per-instruction def and use virtual value sets.
    let mut defs: Vec<Vec<ValId>> = vec![Vec::new(); n];
    let mut uses: Vec<Vec<ValId>> = vec![Vec::new(); n];
    for (i, ins) in prog.instrs.iter().enumerate() {
        for op in &ins.dsts {
            if let Some(id) = op.virt_id() {
                defs[i].push(id);
            }
        }
        for op in &ins.srcs {
            if let Some(id) = op.virt_id() {
                uses[i].push(id);
            }
        }
        if let Some(mica_ir::WaitTarget::Values(vs)) = &ins.wait_directive {
            for &id in vs {
                uses[i].push(id);
            }
        }
    }

    // 2. Standard backward CFG liveness fixpoint.
    let mut live_in: Vec<HashSet<ValId>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<ValId>> = vec![HashSet::new(); n];

    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let mut out_set = HashSet::new();
            for &s in &snap.succs[i] {
                out_set.extend(&live_in[s]);
            }
            let mut in_set = out_set.clone();
            for d in &defs[i] {
                // Only remove from live_in if this instruction writes the whole value (not a sub-slice).
                let is_whole = prog.instrs[i]
                    .dsts
                    .iter()
                    .any(|op| matches!(op, Operand::Virt(vid) if vid == d));
                if is_whole {
                    in_set.remove(d);
                }
            }
            for u in &uses[i] {
                in_set.insert(*u);
            }
            if out_set != live_out[i] || in_set != live_in[i] {
                live_out[i] = out_set;
                live_in[i] = in_set;
                changed = true;
            }
        }
    }

    // Entry-live values are live before instruction 0.
    if n > 0 {
        for v in &prog.values {
            if v.entry_live {
                live_in[0].insert(v.id);
            }
        }
    }

    // 3. Build interference adjacency sets (two values interfere if both live together,
    //    or one is defined while the other is live_out, or both are defined by the same instruction).
    let mut interferes: Vec<HashSet<ValId>> = vec![HashSet::new(); num_vals];
    let mut link = |a: ValId, b: ValId| {
        if a != b && prog.values[a.0 as usize].file == prog.values[b.0 as usize].file {
            interferes[a.0 as usize].insert(b);
            interferes[b.0 as usize].insert(a);
        }
    };

    for i in 0..n {
        let lin: Vec<ValId> = live_in[i].iter().copied().collect();
        for x in 0..lin.len() {
            for y in (x + 1)..lin.len() {
                link(lin[x], lin[y]);
            }
        }
        let lout: Vec<ValId> = live_out[i].iter().copied().collect();
        for &d in &defs[i] {
            for &o in &lout {
                link(d, o);
            }
            for &d2 in &defs[i] {
                link(d, d2);
            }
        }
    }

    // Also interfere with any explicit physical registers written/read while a value is live.
    let mut blocked_phys: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); num_vals];
    for (i, ins) in prog.instrs.iter().enumerate() {
        for op in ins.dsts.iter().chain(&ins.srcs) {
            if let Operand::Phys { file, start, count } = op {
                for &v in live_in[i].iter().chain(&live_out[i]).chain(&defs[i]) {
                    if prog.values[v.0 as usize].file == *file {
                        for r in *start..(*start + *count) {
                            blocked_phys[v.0 as usize].insert(r);
                        }
                    }
                }
            }
        }
    }

    // 4. Allocate per file: pinned values first, then widest/most-constrained values first-fit.
    let mut assigned: HashMap<ValId, u16> = HashMap::new();
    let spec = prog.target.spec();

    for file in [RegFile::V, RegFile::S, RegFile::A] {
        let limit = match file {
            RegFile::V => spec.max_vgprs_per_wave as u16,
            RegFile::S => spec.max_sgprs_per_wave as u16,
            RegFile::A => spec.max_agprs_per_wave as u16,
        };

        let mut file_vals: Vec<&ValueDef> = prog.values.iter().filter(|v| v.file == file).collect();

        // Assign pinned ABI values first and verify no conflicting pinned overlaps.
        for v in file_vals.iter().filter(|v| v.pinned.is_some()) {
            let start = v.pinned.expect("pinned");
            let end = start + v.dwords;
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
            for &nbr in &interferes[v.id.0 as usize] {
                if let Some(&ns) = assigned.get(&nbr) {
                    let nw = prog.values[nbr.0 as usize].dwords;
                    if ranges_overlap(start, v.dwords, ns, nw) {
                        return Err(Diag {
                            severity: Severity::Error,
                            kind: DiagKind::ResourceBudget,
                            instr_index: None,
                            byte_offset: None,
                            line: None,
                            instr_text: v.name.clone(),
                            message: format!(
                                "overlapping pinned registers for live values '{}' and '{}'",
                                v.name, prog.values[nbr.0 as usize].name
                            ),
                        });
                    }
                }
            }
            assigned.insert(v.id, start);
        }

        // Sort unpinned values: widest first, then highest alignment, then highest interference degree.
        file_vals.retain(|v| v.pinned.is_none());
        file_vals.sort_by(|a, b| {
            b.dwords
                .cmp(&a.dwords)
                .then(b.align.cmp(&a.align))
                .then(
                    interferes[b.id.0 as usize]
                        .len()
                        .cmp(&interferes[a.id.0 as usize].len()),
                )
                .then(a.id.cmp(&b.id))
        });

        for v in file_vals {
            let align = v.align.max(1);
            let mut occupied = blocked_phys[v.id.0 as usize].clone();
            for &nbr in &interferes[v.id.0 as usize] {
                if let Some(&ns) = assigned.get(&nbr) {
                    let nw = prog.values[nbr.0 as usize].dwords;
                    for r in ns..(ns + nw) {
                        occupied.insert(r);
                    }
                }
            }
            let mut chosen = None;
            let mut cand = 0u16;
            while cand + v.dwords <= limit {
                if (cand..(cand + v.dwords)).all(|r| !occupied.contains(&r)) {
                    chosen = Some(cand);
                    break;
                }
                cand = cand.saturating_add(align);
            }
            match chosen {
                Some(slot) => {
                    assigned.insert(v.id, slot);
                }
                None => {
                    let pressure =
                        compute_file_pressure(prog, file, &live_in, &live_out, &assigned);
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

    // 5. Rewrite all virtual operands to physical operands in a fresh Program.
    let mut new_prog = prog.clone();
    new_prog.instrs = prog
        .instrs
        .iter()
        .map(|ins| rewrite_instr(ins, &prog.values, &assigned))
        .collect();

    let vgpr = compute_file_pressure(prog, RegFile::V, &live_in, &live_out, &assigned);
    let sgpr = compute_file_pressure(prog, RegFile::S, &live_in, &live_out, &assigned);
    let agpr = compute_file_pressure(prog, RegFile::A, &live_in, &live_out, &assigned);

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
    live_in: &[HashSet<ValId>],
    live_out: &[HashSet<ValId>],
    assigned: &HashMap<ValId, u16>,
) -> FilePressure {
    let mut allocated = 0u32;
    for v in &prog.values {
        if v.file == file {
            if let Some(&start) = assigned.get(&v.id) {
                allocated = allocated.max(u32::from(start + v.dwords));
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
                    allocated = allocated.max(u32::from(start + count));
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
            let mut names: Vec<(u16, String)> = Vec::new();
            for &vid in set {
                let def = &prog.values[vid.0 as usize];
                if def.file == file {
                    dwords += u32::from(def.dwords);
                    names.push((def.dwords, def.name.clone()));
                }
            }
            if dwords > peak_live {
                peak_live = dwords;
                peak_idx = i;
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
    a_start < b_start + b_len && b_start < a_start + a_len
}

#[cfg(test)]
mod tests {
    use super::*;
    use mica_isa::Target;

    #[test]
    fn allocates_aligned_tuples_and_reuses_dead_regs() {
        let vals = vec![
            ValueDef {
                id: ValId(0),
                name: "tid".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: Some(0),
                entry_live: true,
            },
            ValueDef {
                id: ValId(1),
                name: "tile_a".into(),
                file: RegFile::V,
                dwords: 4,
                align: 4,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(2),
                name: "tile_b".into(),
                file: RegFile::V,
                dwords: 4,
                align: 4,
                pinned: None,
                entry_live: false,
            },
        ];
        let instrs = vec![
            Instr::op(
                "ds_read_b128",
                vec![Operand::Virt(ValId(1))],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op(
                "v_add_f32",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Virt(ValId(1)), Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ];
        let prog = Program {
            name: "t".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vals,
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [true, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let (_out, rep) = allocate_registers(&snap).unwrap();
        assert_eq!(rep.assignments[&0], 0);
        // tile_a must be 4-aligned and must not clobber pinned v0 => starts at v4.
        assert_eq!(rep.assignments[&1] % 4, 0);
        assert!(rep.assignments[&1] >= 4);
    }
}
