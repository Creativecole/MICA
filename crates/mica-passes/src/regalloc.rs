//! CFG-aware interference-graph register allocation for `v` (VGPR), `s` (SGPR), and `a` (AGPR).
//!
//! Handles aligned register tuples (`align = 1, 2, 4`), hardware-pinned ABI entry registers,
//! and emits detailed peak register pressure diagnostics without ever spilling silently.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mica_ir::{
    Diag, DiagKind, Instr, InstrMod, Operand, Program, RegFile, Severity, Snapshot, ValId,
    ValueDef, WaitTarget,
};
use mica_isa::{lookup_op, op::normalize_mnemonic, OpClass, TargetSpec, WaitQueue};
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
        let rmw = is_rmw_mnemonic(&ins.mnemonic);
        rmw_flags[i] = rmw;
        for op in &ins.dsts {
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
            for d in &whole_defs[i] {
                in_set.remove(d);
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
    //    or one is defined while the other is live_out, or both are defined by the same instruction,
    //    or one is an in-flight asynchronous load target while the other is live or written).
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
        for x in 0..lout.len() {
            for y in (x + 1)..lout.len() {
                link(lout[x], lout[y]);
            }
        }
        for &d in &defs[i] {
            for &o in &lout {
                link(d, o);
            }
            for &d2 in &defs[i] {
                link(d, d2);
            }
        }
    }

    // Forward in-flight asynchronous load tracking: keep unwaited load targets protected from
    // reuse by any concurrent live value or write until covered by `s_waitcnt`.
    let in_flight = compute_in_flight_async_loads(snap, &spec)?;
    for (i, pending) in in_flight.iter().enumerate() {
        for &v in pending {
            for &other in live_in[i].iter().chain(&live_out[i]).chain(&defs[i]) {
                link(v, other);
            }
        }
    }

    // Independent backward CFG liveness fixpoint over explicit `Operand::Phys` registers so
    // virtual values never clobber a live explicit physical register across instructions.
    let mut phys_defs: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_whole_defs: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_uses: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut has_explicit_phys = false;
    for (i, ins) in prog.instrs.iter().enumerate() {
        let rmw = rmw_flags[i];
        for op in &ins.dsts {
            if let Operand::Phys { file, start, count } = op {
                has_explicit_phys = true;
                let partial_exec = exec_narrowed[i] && matches!(file, RegFile::V | RegFile::A);
                let end = start.saturating_add(*count);
                for r in *start..end {
                    phys_defs[i].insert((*file, r));
                    if rmw || partial_exec {
                        phys_uses[i].insert((*file, r));
                    } else {
                        phys_whole_defs[i].insert((*file, r));
                    }
                }
            }
        }
        for op in &ins.srcs {
            if let Operand::Phys { file, start, count } = op {
                has_explicit_phys = true;
                let end = start.saturating_add(*count);
                for r in *start..end {
                    phys_uses[i].insert((*file, r));
                }
            }
        }
    }

    let mut phys_live_in: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_live_out: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    if has_explicit_phys {
        let mut phys_changed = true;
        while phys_changed {
            phys_changed = false;
            for i in (0..n).rev() {
                let mut out_set = BTreeSet::new();
                for &s in &snap.succs[i] {
                    out_set.extend(&phys_live_in[s]);
                }
                let mut in_set = out_set.clone();
                for d in &phys_whole_defs[i] {
                    in_set.remove(d);
                }
                for &u in &phys_uses[i] {
                    in_set.insert(u);
                }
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
    let mut blocked_phys: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); num_vals];
    if has_explicit_phys {
        for (i, ins) in prog.instrs.iter().enumerate() {
            for op in ins.dsts.iter().chain(&ins.srcs) {
                if let Operand::Phys { file, start, count } = op {
                    let end = start.saturating_add(*count);
                    for &v in live_in[i]
                        .iter()
                        .chain(&live_out[i])
                        .chain(&defs[i])
                        .chain(&in_flight[i])
                    {
                        if prog.values[v.0 as usize].file == *file {
                            for r in *start..end {
                                blocked_phys[v.0 as usize].insert(r);
                            }
                        }
                    }
                }
            }
            for &v in &live_in[i] {
                let v_file = prog.values[v.0 as usize].file;
                for &(p_file, r) in &phys_live_in[i] {
                    if p_file == v_file {
                        blocked_phys[v.0 as usize].insert(r);
                    }
                }
            }
            for &v in &live_out[i] {
                let v_file = prog.values[v.0 as usize].file;
                for &(p_file, r) in &phys_live_out[i] {
                    if p_file == v_file {
                        blocked_phys[v.0 as usize].insert(r);
                    }
                }
            }
            for &v in &defs[i] {
                let v_file = prog.values[v.0 as usize].file;
                for &(p_file, r) in phys_live_out[i].iter().chain(&phys_defs[i]) {
                    if p_file == v_file {
                        blocked_phys[v.0 as usize].insert(r);
                    }
                }
            }
            for &v in &in_flight[i] {
                let v_file = prog.values[v.0 as usize].file;
                for &(p_file, r) in phys_live_in[i].iter().chain(&phys_live_out[i]) {
                    if p_file == v_file {
                        blocked_phys[v.0 as usize].insert(r);
                    }
                }
            }
        }
    }

    // 4. Allocate per file: pinned values first, then widest/most-constrained values first-fit.
    let mut assigned: HashMap<ValId, u16> = HashMap::new();

    for file in [RegFile::V, RegFile::S, RegFile::A] {
        let limit = file_limit(&spec, file);

        let mut file_vals: Vec<&ValueDef> = prog.values.iter().filter(|v| v.file == file).collect();

        // Assign pinned ABI values first and verify alignment, bounds, explicit phys, and overlaps.
        for v in file_vals.iter().filter(|v| v.pinned.is_some()) {
            let start = v.pinned.expect("pinned");
            let align = v.align.max(1);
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
            if (start..end).any(|r| blocked_phys[v.id.0 as usize].contains(&r)) {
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
                    for r in ns..(ns.saturating_add(nw)) {
                        occupied.insert(r);
                    }
                }
            }
            let mut chosen = None;
            let mut cand = 0u16;
            while let Some(end) = cand.checked_add(v.dwords) {
                if end > limit {
                    break;
                }
                if (cand..end).all(|r| !occupied.contains(&r)) {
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

fn compute_exec_narrowed(prog: &Program, preds: &[Vec<usize>], reachable: &[bool]) -> Vec<bool> {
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

fn is_rmw_mnemonic(mnemonic: &str) -> bool {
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

fn validate_program_values_and_operands(prog: &Program, spec: &TargetSpec) -> Result<(), Diag> {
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

fn compute_in_flight_async_loads(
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

    #[test]
    fn rejects_misaligned_pinned_and_blocked_phys_conflicts() {
        let prog = Program {
            name: "bad_pin".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![ValueDef {
                id: ValId(0),
                name: "bad_rsrc".into(),
                file: RegFile::S,
                dwords: 4,
                align: 4,
                pinned: Some(2),
                entry_live: true,
            }],
            instrs: vec![Instr::op("s_endpgm", vec![], vec![], vec![])],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let err = allocate_registers(&snap).unwrap_err();
        assert_eq!(err.kind, DiagKind::ResourceBudget);
        assert!(err.message.contains("alignment"));

        // Explicit physical register conflict with pinned value.
        let prog_conflict = Program {
            name: "pin_phys_conflict".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![ValueDef {
                id: ValId(0),
                name: "tid".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: Some(0),
                entry_live: true,
            }],
            instrs: vec![
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Phys {
                        file: RegFile::V,
                        start: 0,
                        count: 1,
                    }],
                    vec![Operand::Int(1)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap_conflict = Snapshot::build(prog_conflict).unwrap();
        let err2 = allocate_registers(&snap_conflict).unwrap_err();
        assert_eq!(err2.kind, DiagKind::ResourceBudget);
        assert!(err2.message.contains("explicit physical"));
    }

    #[test]
    fn rejects_invalid_virt_slice_bounds() {
        let prog = Program {
            name: "bad_slice".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![ValueDef {
                id: ValId(0),
                name: "pair".into(),
                file: RegFile::V,
                dwords: 2,
                align: 2,
                pinned: None,
                entry_live: false,
            }],
            instrs: vec![
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::VirtSlice {
                        id: ValId(0),
                        offset: 2,
                        dwords: 1,
                    }],
                    vec![Operand::Int(0)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let err = allocate_registers(&snap).unwrap_err();
        assert_eq!(err.kind, DiagKind::DataflowError);
        assert!(err.message.contains("slice"));
    }

    #[test]
    fn rmw_preserves_dst_liveness_across_definition() {
        // `v_fmac_f32 acc, x, 2` reads `acc` as well as writing it, so `acc` must stay live
        // across `v_mov_b32 x, 3` and receive a distinct VGPR from `x`.
        let prog = Program {
            name: "rmw_live".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
                ValueDef {
                    id: ValId(0),
                    name: "acc".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(1),
                    name: "x".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
            ],
            instrs: vec![
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Virt(ValId(0))],
                    vec![Operand::Int(1)],
                    vec![],
                ),
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Virt(ValId(1))],
                    vec![Operand::Int(3)],
                    vec![],
                ),
                Instr::op(
                    "v_fmac_f32",
                    vec![Operand::Virt(ValId(0))],
                    vec![Operand::Virt(ValId(1)), Operand::Int(2)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let (_out, rep) = allocate_registers(&snap).unwrap();
        assert_ne!(
            rep.assignments[&0], rep.assignments[&1],
            "RMW dst `acc` must not alias `x`"
        );
    }

    #[test]
    fn protects_in_flight_dead_async_load_target_from_reuse() {
        // `dead_ld` is never read, so backward liveness considers it dead after buffer_load_dword.
        // Without forward async-load protection, `tmp` would reuse `dead_ld`'s VGPR while the
        // VMEM load is still in flight (WAW late-return hazard).
        let prog = Program {
            name: "dead_async_protect".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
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
                    name: "rsrc".into(),
                    file: RegFile::S,
                    dwords: 4,
                    align: 4,
                    pinned: Some(4),
                    entry_live: true,
                },
                ValueDef {
                    id: ValId(2),
                    name: "dead_ld".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(3),
                    name: "tmp".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
            ],
            instrs: vec![
                Instr::op(
                    "buffer_load_dword",
                    vec![Operand::Virt(ValId(2))],
                    vec![
                        Operand::Virt(ValId(0)),
                        Operand::Virt(ValId(1)),
                        Operand::Int(0),
                    ],
                    vec![InstrMod::Flag("offen".into())],
                ),
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Virt(ValId(3))],
                    vec![Operand::Int(7)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let (_out, rep) = allocate_registers(&snap).unwrap();
        assert_ne!(
            rep.assignments[&2], rep.assignments[&3],
            "unwaited dead async load destination must not be reused before s_waitcnt"
        );
    }

    #[test]
    fn protects_unwaited_ds_load_past_16_younger_ops() {
        // 16 unwaited ds_read_b32 instructions must NOT evict ld0 from in-flight protection.
        let mut values = vec![ValueDef {
            id: ValId(0),
            name: "addr".into(),
            file: RegFile::V,
            dwords: 1,
            align: 1,
            pinned: Some(0),
            entry_live: true,
        }];
        let mut instrs = Vec::new();
        for k in 0..16u32 {
            let vid = k + 1;
            values.push(ValueDef {
                id: ValId(vid),
                name: format!("ld{k}"),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            });
            instrs.push(Instr::op(
                "ds_read_b32",
                vec![Operand::Virt(ValId(vid))],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ));
        }
        values.push(ValueDef {
            id: ValId(17),
            name: "tmp".into(),
            file: RegFile::V,
            dwords: 1,
            align: 1,
            pinned: None,
            entry_live: false,
        });
        instrs.push(Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(17))],
            vec![Operand::Int(99)],
            vec![],
        ));
        instrs.push(Instr::op("s_endpgm", vec![], vec![], vec![]));
        let prog = Program {
            name: "unwaited_16_ds_alloc".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let (_out, rep) = allocate_registers(&snap).unwrap();
        let tmp_reg = rep.assignments[&17];
        for vid in 1..=16u32 {
            assert_ne!(
                tmp_reg,
                rep.assignments[&vid],
                "tmp must not reuse unwaited ds_read destination ld{}",
                vid - 1
            );
        }
    }

    #[test]
    fn avoids_clobbering_live_explicit_phys_across_instructions() {
        // Explicit v0 is written at instr 0 and read at instr 2; dead virtual %tmp written at
        // instr 1 must not be assigned v0 even though v0 is the lowest VGPR slot.
        let v0 = Operand::Phys {
            file: RegFile::V,
            start: 0,
            count: 1,
        };
        let prog = Program {
            name: "live_explicit_phys".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
                ValueDef {
                    id: ValId(0),
                    name: "tmp".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(1),
                    name: "out".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
            ],
            instrs: vec![
                Instr::op(
                    "v_mov_b32",
                    vec![v0.clone()],
                    vec![Operand::Int(123)],
                    vec![],
                ),
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Virt(ValId(0))],
                    vec![Operand::Int(7)],
                    vec![],
                ),
                Instr::op(
                    "v_add_f32",
                    vec![Operand::Virt(ValId(1))],
                    vec![v0, Operand::Int(1)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let (_out, rep) = allocate_registers(&snap).unwrap();
        assert_ne!(
            rep.assignments[&0], 0,
            "virtual %tmp must not clobber live explicit v0"
        );
    }

    #[test]
    fn rmw_s_bitset0_and_unordered_clock_protect_registers() {
        // 1) s_bitset0_b32 is RMW on its destination SGPR.
        let rmw_prog = Program {
            name: "rmw_bitset0".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
                ValueDef {
                    id: ValId(0),
                    name: "mask".into(),
                    file: RegFile::S,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(1),
                    name: "bit".into(),
                    file: RegFile::S,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
            ],
            instrs: vec![
                Instr::op(
                    "s_mov_b32",
                    vec![Operand::Virt(ValId(0))],
                    vec![Operand::Int(0xff)],
                    vec![],
                ),
                Instr::op(
                    "s_mov_b32",
                    vec![Operand::Virt(ValId(1))],
                    vec![Operand::Int(3)],
                    vec![],
                ),
                Instr::op(
                    "s_bitset0_b32",
                    vec![Operand::Virt(ValId(0))],
                    vec![Operand::Virt(ValId(1))],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(rmw_prog).unwrap();
        let (_out, rep) = allocate_registers(&snap).unwrap();
        assert_ne!(
            rep.assignments[&0], rep.assignments[&1],
            "s_bitset0_b32 RMW dst must not alias its source"
        );

        // 2) Dead s_memtime followed by ds_read + lgkmcnt(1) remains in flight because Clock is
        // unordered on LGKM, so a subsequent dead SGPR write must not reuse s_memtime's SGPRs.
        let clk_prog = Program {
            name: "clock_unordered_alloc".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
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
                    name: "clk".into(),
                    file: RegFile::S,
                    dwords: 2,
                    align: 2,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(2),
                    name: "vval".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(3),
                    name: "stmp".into(),
                    file: RegFile::S,
                    dwords: 2,
                    align: 2,
                    pinned: None,
                    entry_live: false,
                },
            ],
            instrs: vec![
                Instr::op("s_memtime", vec![Operand::Virt(ValId(1))], vec![], vec![]),
                Instr::op(
                    "ds_read_b32",
                    vec![Operand::Virt(ValId(2))],
                    vec![Operand::Virt(ValId(0))],
                    vec![],
                ),
                Instr::op(
                    "S_WAITCNT",
                    vec![],
                    vec![],
                    vec![InstrMod::WaitCnt {
                        counter: "lgkmcnt".into(),
                        value: 1,
                    }],
                ),
                Instr::op(
                    "s_mov_b64",
                    vec![Operand::Virt(ValId(3))],
                    vec![Operand::Int(0)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let clk_snap = Snapshot::build(clk_prog).unwrap();
        let (_out, clk_rep) = allocate_registers(&clk_snap).unwrap();
        assert_ne!(
            clk_rep.assignments[&1], clk_rep.assignments[&3],
            "unordered s_memtime target must remain protected after lgkmcnt(1)"
        );
    }

    #[test]
    fn exec_narrowed_vgpr_write_preserves_inactive_lanes() {
        // v_temp (id 2) is written before EXEC narrows, then v_dst (id 3) is written
        // inside narrowed EXEC while v_temp is still read later. v_dst must NOT alias v_temp!
        let prog = Program {
            name: "exec_narrow_test".into(),
            target: mica_isa::Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
                ValueDef {
                    id: ValId(0),
                    name: "saved".into(),
                    file: RegFile::S,
                    dwords: 2,
                    align: 2,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(1),
                    name: "x".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: Some(0),
                    entry_live: true,
                },
                ValueDef {
                    id: ValId(2),
                    name: "dst".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
                ValueDef {
                    id: ValId(3),
                    name: "other".into(),
                    file: RegFile::V,
                    dwords: 1,
                    align: 1,
                    pinned: None,
                    entry_live: false,
                },
            ],
            instrs: vec![
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Virt(ValId(2))],
                    vec![Operand::Int(1)],
                    vec![],
                ),
                Instr::op(
                    "s_and_saveexec_b64",
                    vec![Operand::Virt(ValId(0))],
                    vec![Operand::Named("vcc".into())],
                    vec![],
                ),
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Virt(ValId(3))],
                    vec![Operand::Virt(ValId(1))],
                    vec![],
                ),
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::Virt(ValId(2))],
                    vec![Operand::Int(2)],
                    vec![],
                ),
                Instr::op(
                    "s_mov_b64",
                    vec![Operand::Named("exec".into())],
                    vec![Operand::Virt(ValId(0))],
                    vec![],
                ),
                Instr::op(
                    "v_add_u32",
                    vec![Operand::Virt(ValId(1))],
                    vec![Operand::Virt(ValId(2)), Operand::Virt(ValId(3))],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let snap = Snapshot::build(prog).unwrap();
        let (_out, rep) = allocate_registers(&snap).unwrap();
        assert_ne!(
            rep.assignments[&2], rep.assignments[&3],
            "EXEC-masked write to dst (id 2) must preserve inactive lanes and not alias live other (id 3)"
        );
    }
}
