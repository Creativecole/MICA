//! Independent register-allocation translation validator for CDNA IR.
//!
//! Given a pre-allocation virtual [`Program`], a post-allocation physical [`Program`], and an
//! untrusted [`RegAllocClaim`], [`validate_regalloc`] independently checks value-table soundness,
//! hardware limits, tuple alignment and contiguity, pinned and entry-live invariants, explicit
//! physical operand isolation, CFG-aware backward liveness interference, forward in-flight
//! asynchronous load protection (including unordered SMEM semantics), 1-to-1 IR rewrite
//! correspondence, and resource-report consistency.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Instant;

use mica_ir::{Instr, InstrMod, Operand, Program, RegFile, ValId, ValueDef, WaitTarget};
use mica_isa::{lookup_op, op::normalize_mnemonic, OpClass, Target, TargetSpec, WaitQueue};
use serde::{Deserialize, Serialize};

use crate::program_digest;

/// Untrusted register allocation claim produced by an allocator or external tool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegAllocClaim {
    /// Assigned starting physical register index per virtual value ID.
    pub assignments: BTreeMap<u32, u16>,
    /// Claimed allocated VGPR dwords (highest register index + 1).
    pub vgpr_allocated: u32,
    /// Claimed allocated SGPR dwords.
    pub sgpr_allocated: u32,
    /// Claimed allocated AGPR dwords.
    pub agpr_allocated: u32,
    /// Optional claimed peak simultaneously live VGPR dwords.
    #[serde(default)]
    pub vgpr_peak_live: Option<u32>,
    /// Optional claimed peak simultaneously live SGPR dwords.
    #[serde(default)]
    pub sgpr_peak_live: Option<u32>,
    /// Optional claimed peak simultaneously live AGPR dwords.
    #[serde(default)]
    pub agpr_peak_live: Option<u32>,
}

/// One structured register-allocation soundness violation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegAllocViolation {
    /// Stable machine-readable violation code.
    pub code: String,
    /// Human-readable explanation of the failure.
    pub message: String,
    /// Optional instruction index in the virtual program where the violation occurred.
    pub instr_index: Option<usize>,
    /// Virtual value IDs implicated in the violation.
    pub values: Vec<u32>,
    /// Optional physical register range `(file, start, count)`.
    pub phys_range: Option<(RegFile, u16, u16)>,
}

/// Complete machine-readable report emitted by [`validate_regalloc`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegAllocValidationReport {
    /// `"CHECKED"` if zero violations were found, otherwise `"FAILED"`.
    pub status: String,
    /// Target CDNA architecture.
    pub target: Target,
    /// Kernel symbol name.
    pub kernel: String,
    /// Canonical SHA-256 hex digest of the input virtual IR program.
    pub virtual_ir_sha256: String,
    /// Canonical SHA-256 hex digest of the output physical IR program.
    pub physical_ir_sha256: String,
    /// Total number of virtual instructions validated.
    pub checked_instructions: usize,
    /// Total number of virtual values validated.
    pub checked_values: usize,
    /// Total number of distinct same-file interfering value pairs checked.
    pub interference_pairs_checked: usize,
    /// Total number of asynchronous load instructions tracked.
    pub async_loads_tracked: usize,
    /// Independently recomputed allocated dwords `[V, S, A]`.
    pub recomputed_allocated: [u32; 3],
    /// Independently recomputed peak live dwords `[V, S, A]`.
    pub recomputed_peak_live: [u32; 3],
    /// All violations detected (empty iff `status == "CHECKED"`).
    pub violations: Vec<RegAllocViolation>,
    /// Wall-clock validation elapsed time in milliseconds.
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
struct LocalCfg {
    succs: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    reachable: Vec<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PhysRange {
    file: RegFile,
    start: u16,
    count: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AsyncLoadEntry {
    val_id: Option<u32>,
    younger: usize,
    unordered: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AsyncQueueState {
    vm: BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
    lgkm: BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
}

struct ValueIndex<'a> {
    by_id: BTreeMap<u32, &'a ValueDef>,
}

impl<'a> ValueIndex<'a> {
    fn get(&self, id: u32) -> Option<&'a ValueDef> {
        self.by_id.get(&id).copied()
    }
}

/// Independently validates that `physical_prog` is a sound register-allocated translation of
/// `virtual_prog` under `claim`.
///
/// Set `allow_inserted_nops` to `false` when checking directly post-`regalloc` IR, or `true` when
/// validating post-hazards IR where pure `s_nop 0..=15` wait-state padding may have been inserted.
pub fn validate_regalloc(
    virtual_prog: &Program,
    physical_prog: &Program,
    claim: &RegAllocClaim,
    allow_inserted_nops: bool,
) -> RegAllocValidationReport {
    let t0 = Instant::now();
    let virtual_ir_sha256 = program_digest(virtual_prog);
    let physical_ir_sha256 = program_digest(physical_prog);
    let spec = virtual_prog.target.spec();
    let mut violations = Vec::new();

    // 1. Validate value table well-formedness and assignment completeness.
    let val_index = check_value_table_and_assignments(virtual_prog, claim, &spec, &mut violations);

    // 2. Validate per-value bounds, alignment, pinned constraints, and unified register limits.
    let recomputed_allocated =
        check_assignments_and_limits(virtual_prog, claim, &spec, &mut violations);

    // 3. Build an independent CFG directly from `virtual_prog.instrs` (no Snapshot dependency).
    let cfg = build_independent_cfg(&virtual_prog.instrs, &mut violations);

    // 4. Independent backward liveness fixpoint, entry-live protection, explicit phys conflicts,
    //    and pairwise interference checks.
    let (recomputed_peak_live, interference_pairs_checked) = check_liveness_and_interference(
        virtual_prog,
        &val_index,
        claim,
        &cfg,
        &spec,
        &mut violations,
    );

    // 5. Independent forward in-flight asynchronous load protection (WAW overwrite & RAW read).
    let async_loads_tracked = check_async_load_protection(
        virtual_prog,
        &val_index,
        claim,
        &cfg,
        &spec,
        &mut violations,
    );

    // 6. Verify 1-to-1 metadata and instruction rewrite correspondence + special registers.
    check_ir_correspondence(
        virtual_prog,
        physical_prog,
        &val_index,
        claim,
        allow_inserted_nops,
        &mut violations,
    );

    // 7. Verify resource report consistency (allocated dwords and optional peak live dwords).
    check_resource_consistency(
        claim,
        recomputed_allocated,
        recomputed_peak_live,
        &spec,
        &mut violations,
    );

    let status = if violations.is_empty() {
        "CHECKED".to_owned()
    } else {
        "FAILED".to_owned()
    };

    RegAllocValidationReport {
        status,
        target: virtual_prog.target,
        kernel: virtual_prog.name.clone(),
        virtual_ir_sha256,
        physical_ir_sha256,
        checked_instructions: virtual_prog.instrs.len(),
        checked_values: virtual_prog.values.len(),
        interference_pairs_checked,
        async_loads_tracked,
        recomputed_allocated,
        recomputed_peak_live,
        violations,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Parses JSON representations of `(virtual_prog, physical_prog, claim)` and runs
/// [`validate_regalloc`].
pub fn validate_regalloc_json(
    virtual_json: &str,
    physical_json: &str,
    claim_json: &str,
    allow_inserted_nops: bool,
) -> Result<RegAllocValidationReport, String> {
    let virtual_prog: Program = serde_json::from_str(virtual_json)
        .map_err(|e| format!("invalid virtual Program JSON: {e}"))?;
    let physical_prog: Program = serde_json::from_str(physical_json)
        .map_err(|e| format!("invalid physical Program JSON: {e}"))?;
    let claim: RegAllocClaim =
        serde_json::from_str(claim_json).map_err(|e| format!("invalid RegAllocClaim JSON: {e}"))?;
    Ok(validate_regalloc(
        &virtual_prog,
        &physical_prog,
        &claim,
        allow_inserted_nops,
    ))
}

fn push_violation(
    violations: &mut Vec<RegAllocViolation>,
    code: &str,
    message: String,
    instr_index: Option<usize>,
    values: Vec<u32>,
    phys_range: Option<(RegFile, u16, u16)>,
) {
    violations.push(RegAllocViolation {
        code: code.to_owned(),
        message,
        instr_index,
        values,
        phys_range,
    });
}

fn file_index(file: RegFile) -> usize {
    match file {
        RegFile::V => 0,
        RegFile::S => 1,
        RegFile::A => 2,
    }
}

fn file_limit(spec: &TargetSpec, file: RegFile) -> u16 {
    match file {
        RegFile::V => spec.max_vgprs_per_wave as u16,
        RegFile::S => spec.max_sgprs_per_wave as u16,
        RegFile::A => spec.max_agprs_per_wave as u16,
    }
}

const fn round_up_u32(val: u32, align: u32) -> u32 {
    if align == 0 {
        val
    } else {
        val.div_ceil(align) * align
    }
}

const fn ranges_overlap(a_start: u16, a_len: u16, b_start: u16, b_len: u16) -> bool {
    let a0 = a_start as u32;
    let a1 = a0 + (a_len as u32);
    let b0 = b_start as u32;
    let b1 = b0 + (b_len as u32);
    a0 < b1 && b0 < a1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SaveKey {
    Virt(u32),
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
        Operand::Virt(id) => Some(SaveKey::Virt(id.0)),
        Operand::Phys {
            file: RegFile::S,
            start,
            count: 2,
        } => Some(SaveKey::PhysS(*start)),
        _ => None,
    }
}

fn compute_exec_narrowed(prog: &Program, cfg: &LocalCfg) -> Vec<bool> {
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
            if !cfg.reachable[i] {
                continue;
            }
            let incoming = if i == 0 && cfg.preds[i].is_empty() {
                ExecState::Full
            } else {
                let mut acc: Option<ExecState> = (i == 0).then_some(ExecState::Full);
                for &p in &cfg.preds[i] {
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
            (SaveKey::Virt(id), Operand::Virt(d) | Operand::VirtSlice { id: d, .. }) => d.0 == id,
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

fn check_value_table_and_assignments<'a>(
    virtual_prog: &'a Program,
    claim: &RegAllocClaim,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> ValueIndex<'a> {
    let mut by_id = BTreeMap::new();
    let mut missing_reported = BTreeSet::new();

    for (idx, v) in virtual_prog.values.iter().enumerate() {
        if by_id.insert(v.id.0, v).is_some() {
            push_violation(
                violations,
                "VALUE_TABLE_DUPLICATE_ID",
                format!("duplicate virtual value id {} in value table", v.id.0),
                None,
                vec![v.id.0],
                None,
            );
        }
        if v.id.0 as usize != idx {
            push_violation(
                violations,
                "VALUE_TABLE_ID_MISMATCH",
                format!(
                    "value table entry {idx} ('{}') has id {} instead of {idx}",
                    v.name, v.id.0
                ),
                None,
                vec![v.id.0],
                None,
            );
        }
        if v.dwords == 0 {
            push_violation(
                violations,
                "VALUE_INVALID_DWORDS",
                format!("virtual value '{}' (id {}) has zero dwords", v.name, v.id.0),
                None,
                vec![v.id.0],
                None,
            );
        }
        if v.align == 0 {
            push_violation(
                violations,
                "VALUE_INVALID_ALIGN",
                format!(
                    "virtual value '{}' (id {}) has zero alignment",
                    v.name, v.id.0
                ),
                None,
                vec![v.id.0],
                None,
            );
        }
        if !claim.assignments.contains_key(&v.id.0) {
            missing_reported.insert(v.id.0);
            push_violation(
                violations,
                "MISSING_ASSIGNMENT",
                format!(
                    "virtual value '{}' (id {}) has no physical register assignment in claim",
                    v.name, v.id.0
                ),
                None,
                vec![v.id.0],
                None,
            );
        }
    }

    for &vid in claim.assignments.keys() {
        if !by_id.contains_key(&vid) {
            push_violation(
                violations,
                "UNKNOWN_ASSIGNMENT_ID",
                format!("claim contains assignment for unknown virtual value id {vid}"),
                None,
                vec![vid],
                None,
            );
        }
    }

    let val_index = ValueIndex { by_id };

    for (i, ins) in virtual_prog.instrs.iter().enumerate() {
        for op in ins.dsts.iter().chain(&ins.srcs) {
            match op {
                Operand::Virt(id) => {
                    if val_index.get(id.0).is_none() {
                        push_violation(
                            violations,
                            "UNKNOWN_VIRTUAL_VALUE",
                            format!(
                                "instruction {i} references unknown virtual value id {}",
                                id.0
                            ),
                            Some(i),
                            vec![id.0],
                            None,
                        );
                    } else if !claim.assignments.contains_key(&id.0)
                        && missing_reported.insert(id.0)
                    {
                        push_violation(
                            violations,
                            "MISSING_ASSIGNMENT",
                            format!(
                                "referenced virtual value id {} at instruction {i} has no assignment",
                                id.0
                            ),
                            Some(i),
                            vec![id.0],
                            None,
                        );
                    }
                }
                Operand::VirtSlice { id, offset, dwords } => {
                    if let Some(def) = val_index.get(id.0) {
                        let valid_slice = *dwords > 0
                            && offset.checked_add(*dwords).is_some_and(|e| e <= def.dwords);
                        if !valid_slice {
                            push_violation(
                                violations,
                                "INVALID_VIRT_SLICE",
                                format!(
                                    "instruction {i} slices '{}' (id {}, width {}) with offset={offset}, dwords={dwords}",
                                    def.name, id.0, def.dwords
                                ),
                                Some(i),
                                vec![id.0],
                                None,
                            );
                        }
                        if !claim.assignments.contains_key(&id.0) && missing_reported.insert(id.0) {
                            push_violation(
                                violations,
                                "MISSING_ASSIGNMENT",
                                format!(
                                    "sliced virtual value id {} at instruction {i} has no assignment",
                                    id.0
                                ),
                                Some(i),
                                vec![id.0],
                                None,
                            );
                        }
                    } else {
                        push_violation(
                            violations,
                            "UNKNOWN_VIRTUAL_VALUE",
                            format!("instruction {i} slices unknown virtual value id {}", id.0),
                            Some(i),
                            vec![id.0],
                            None,
                        );
                    }
                }
                Operand::Phys { file, start, count } => {
                    let limit = file_limit(spec, *file);
                    let valid = *count > 0 && start.checked_add(*count).is_some_and(|e| e <= limit);
                    if !valid {
                        push_violation(
                            violations,
                            "EXPLICIT_PHYS_OUT_OF_RANGE",
                            format!(
                                "instruction {i} explicit physical range {}[{start}:+{count}] exceeds {} limit ({limit})",
                                file.letter(),
                                spec.name
                            ),
                            Some(i),
                            vec![],
                            Some((*file, *start, *count)),
                        );
                    }
                }
                _ => {}
            }
        }
        if let Some(WaitTarget::Values(vs)) = &ins.wait_directive {
            for &id in vs {
                if val_index.get(id.0).is_none() {
                    push_violation(
                        violations,
                        "UNKNOWN_VIRTUAL_VALUE",
                        format!(
                            "wait directive at instruction {i} references unknown virtual value id {}",
                            id.0
                        ),
                        Some(i),
                        vec![id.0],
                        None,
                    );
                }
            }
        }
    }

    val_index
}

fn check_assignments_and_limits(
    virtual_prog: &Program,
    claim: &RegAllocClaim,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> [u32; 3] {
    let mut allocated = [0u32; 3];

    for v in &virtual_prog.values {
        let Some(&start) = claim.assignments.get(&v.id.0) else {
            continue;
        };

        if let Some(pinned) = v.pinned {
            if start != pinned {
                push_violation(
                    violations,
                    "PINNED_MISMATCH",
                    format!(
                        "pinned value '{}' (id {}) requires {}{pinned}, but claim assigns {}{start}",
                        v.name,
                        v.id.0,
                        v.file.letter(),
                        v.file.letter()
                    ),
                    None,
                    vec![v.id.0],
                    Some((v.file, start, v.dwords)),
                );
            }
        }

        let align = v.align.max(1);
        if start % align != 0 {
            push_violation(
                violations,
                "ALIGNMENT_VIOLATION",
                format!(
                    "value '{}' (id {}) assigned {}{start} violates required alignment {align}",
                    v.name,
                    v.id.0,
                    v.file.letter()
                ),
                None,
                vec![v.id.0],
                Some((v.file, start, v.dwords)),
            );
        }

        let limit = file_limit(spec, v.file);
        match start.checked_add(v.dwords) {
            Some(end) if end <= limit => {}
            _ => {
                push_violation(
                    violations,
                    "PHYS_RANGE_EXCEEDS_LIMIT",
                    format!(
                        "value '{}' (id {}) assigned {}[{start}:+{}] exceeds {} limit ({limit})",
                        v.name,
                        v.id.0,
                        v.file.letter(),
                        v.dwords,
                        spec.name
                    ),
                    None,
                    vec![v.id.0],
                    Some((v.file, start, v.dwords)),
                );
            }
        }

        let end_u32 = u32::from(start) + u32::from(v.dwords);
        let fi = file_index(v.file);
        allocated[fi] = allocated[fi].max(end_u32);
    }

    for ins in &virtual_prog.instrs {
        for op in ins.dsts.iter().chain(&ins.srcs) {
            if let Operand::Phys { file, start, count } = op {
                let end_u32 = u32::from(*start) + u32::from(*count);
                let fi = file_index(*file);
                allocated[fi] = allocated[fi].max(end_u32);
            }
        }
    }

    let vgpr_alloc = allocated[0];
    let sgpr_alloc = allocated[1];
    let agpr_alloc = allocated[2];

    if sgpr_alloc > spec.max_sgprs_per_wave {
        push_violation(
            violations,
            "SGPR_LIMIT_EXCEEDED",
            format!(
                "allocated SGPRs ({sgpr_alloc}) exceed {} hardware limit ({})",
                spec.name, spec.max_sgprs_per_wave
            ),
            None,
            vec![],
            None,
        );
    }

    if agpr_alloc > 0 {
        let unified = round_up_u32(vgpr_alloc.max(1), spec.accum_granule) + agpr_alloc;
        if unified > spec.unified_vgpr_per_simd {
            push_violation(
                violations,
                "UNIFIED_VGPR_AGPR_EXCEEDS_LIMIT",
                format!(
                    "unified VGPR+AGPR footprint ({unified} = round_up({}, {}) + {agpr_alloc}) exceeds {} SIMD limit ({})",
                    vgpr_alloc.max(1),
                    spec.accum_granule,
                    spec.name,
                    spec.unified_vgpr_per_simd
                ),
                None,
                vec![],
                None,
            );
        }
    }

    allocated
}

fn build_independent_cfg(instrs: &[Instr], violations: &mut Vec<RegAllocViolation>) -> LocalCfg {
    let n = instrs.len();
    let mut labels = BTreeMap::new();
    for (i, ins) in instrs.iter().enumerate() {
        if let Some(lbl) = &ins.label {
            if labels.insert(lbl.clone(), i).is_some() {
                push_violation(
                    violations,
                    "CFG_DUPLICATE_LABEL",
                    format!("duplicate label '{lbl}' at instruction {i}"),
                    Some(i),
                    vec![],
                    None,
                );
            }
        }
    }

    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];

    let mut add_edge = |u: usize, v: usize| {
        if !succs[u].contains(&v) {
            succs[u].push(v);
        }
        if !preds[v].contains(&u) {
            preds[v].push(u);
        }
    };

    for (i, ins) in instrs.iter().enumerate() {
        if ins.is_label() || ins.wait_directive.is_some() {
            if i + 1 < n {
                add_edge(i, i + 1);
            }
            continue;
        }
        let op_class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class);
        match op_class {
            Some(OpClass::Endpgm) => {}
            Some(OpClass::Branch) => {
                let target_lbl = ins.srcs.iter().chain(&ins.dsts).find_map(|o| match o {
                    Operand::Label(l) => Some(l.as_str()),
                    _ => None,
                });
                if let Some(lbl) = target_lbl {
                    if let Some(&dst) = labels.get(lbl) {
                        add_edge(i, dst);
                    } else {
                        push_violation(
                            violations,
                            "CFG_UNRESOLVED_BRANCH",
                            format!(
                                "instruction {i} (`{}`) branches to undefined label '{lbl}'",
                                ins.mnemonic
                            ),
                            Some(i),
                            vec![],
                            None,
                        );
                    }
                } else {
                    push_violation(
                        violations,
                        "CFG_UNRESOLVED_BRANCH",
                        format!(
                            "branch instruction {i} (`{}`) has no label operand",
                            ins.mnemonic
                        ),
                        Some(i),
                        vec![],
                        None,
                    );
                }
                let lower = ins.mnemonic.trim().to_ascii_lowercase();
                if normalize_mnemonic(&lower) != "s_branch" && i + 1 < n {
                    add_edge(i, i + 1);
                }
            }
            _ => {
                if i + 1 < n {
                    add_edge(i, i + 1);
                }
            }
        }
    }

    let mut reachable = vec![false; n];
    if n > 0 {
        let mut q = VecDeque::new();
        reachable[0] = true;
        q.push_back(0);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    q.push_back(v);
                }
            }
        }
    }

    LocalCfg {
        succs,
        preds,
        reachable,
    }
}

use crate::bitset::BitSet;

fn check_liveness_and_interference(
    virtual_prog: &Program,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    cfg: &LocalCfg,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> ([u32; 3], usize) {
    let n = virtual_prog.instrs.len();
    let exec_narrowed = compute_exec_narrowed(virtual_prog, cfg);

    // Map unique sorted virtual value IDs from `val_index` to dense slots `0..m` so malformed
    // sparse IDs cannot allocate huge bitsets while preserving deterministic ascending ID order.
    let m = val_index.by_id.len();
    let words = m.div_ceil(64);
    let mut slot_defs: Vec<&ValueDef> = Vec::with_capacity(m);
    let mut id_to_slot: BTreeMap<u32, usize> = BTreeMap::new();
    let mut slot_file: Vec<usize> = Vec::with_capacity(m);
    let mut file_mask = [BitSet::new(words), BitSet::new(words), BitSet::new(words)];
    for (&vid, &vdef) in &val_index.by_id {
        let s = slot_defs.len();
        let fi = file_index(vdef.file);
        slot_defs.push(vdef);
        id_to_slot.insert(vid, s);
        slot_file.push(fi);
        file_mask[fi].set(s);
    }

    let mut defs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut whole_defs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut uses: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, ins) in virtual_prog.instrs.iter().enumerate() {
        let rmw = is_rmw_mnemonic(&ins.mnemonic);
        for op in &ins.dsts {
            if let Some(id) = op.virt_id() {
                if let Some(&s) = id_to_slot.get(&id.0) {
                    let partial_exec =
                        exec_narrowed[i] && matches!(slot_defs[s].file, RegFile::V | RegFile::A);
                    defs[i].push(s);
                    if rmw || partial_exec {
                        uses[i].push(s);
                    } else if matches!(op, Operand::Virt(_)) {
                        whole_defs[i].push(s);
                    }
                }
            }
        }
        for op in &ins.srcs {
            if let Some(id) = op.virt_id() {
                if let Some(&s) = id_to_slot.get(&id.0) {
                    uses[i].push(s);
                }
            }
        }
        if let Some(WaitTarget::Values(vs)) = &ins.wait_directive {
            for &id in vs {
                if let Some(&s) = id_to_slot.get(&id.0) {
                    uses[i].push(s);
                }
            }
        }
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
            for &s in &cfg.succs[i] {
                out_buf.or_assign(&live_in[s]);
            }
            in_buf.copy_from(&out_buf);
            for &d in &whole_defs[i] {
                in_buf.clear(d);
            }
            for &u in &uses[i] {
                in_buf.set(u);
            }
            if out_buf != live_out[i] || in_buf != live_in[i] {
                live_out[i].copy_from(&out_buf);
                live_in[i].copy_from(&in_buf);
                changed = true;
            }
        }
    }

    // Entry-live values are live before instruction 0 and must be pairwise disjoint at entry.
    let mut entry_bits = BitSet::new(words);
    for (s, v) in slot_defs.iter().enumerate() {
        if v.entry_live {
            entry_bits.set(s);
        }
    }
    if n > 0 {
        live_in[0].or_assign(&entry_bits);
    }

    // Build exact symmetric same-file interference adjacency bitsets.
    let mut adj: Vec<BitSet> = (0..m).map(|_| BitSet::new(words)).collect();
    let add_clique = |adj: &mut [BitSet], set: &BitSet| {
        set.for_each_one(|a| {
            adj[a].or_masked(set, &file_mask[slot_file[a]]);
            adj[a].clear(a);
        });
    };
    add_clique(&mut adj, &entry_bits);
    for i in 0..n {
        add_clique(&mut adj, &live_in[i]);
        add_clique(&mut adj, &live_out[i]);
        for &d in &defs[i] {
            let f = slot_file[d];
            adj[d].or_masked(&live_out[i], &file_mask[f]);
            live_out[i].for_each_one_masked(&file_mask[f], |o| adj[o].set(d));
            for &d2 in &defs[i] {
                if d != d2 && slot_file[d2] == f {
                    adj[d].set(d2);
                    adj[d2].set(d);
                }
            }
            adj[d].clear(d);
        }
    }

    let entry_site = if n > 0 { Some(0) } else { None };
    let slot_assign: Vec<Option<u16>> = slot_defs
        .iter()
        .map(|v| claim.assignments.get(&v.id.0).copied())
        .collect();
    let mut interference_pairs_checked = 0usize;
    for a in 0..m {
        interference_pairs_checked += adj[a].count_ones_above(a);
        let Some(sa) = slot_assign[a] else {
            continue;
        };
        let va = slot_defs[a];
        adj[a].for_each_one_above(a, |b| {
            let Some(sb) = slot_assign[b] else {
                return;
            };
            let vb = slot_defs[b];
            if ranges_overlap(sa, va.dwords, sb, vb.dwords) {
                let site = if va.entry_live && vb.entry_live {
                    entry_site
                } else {
                    (0..n).find(|&i| {
                        (live_in[i].contains(a) && live_in[i].contains(b))
                            || (live_out[i].contains(a) && live_out[i].contains(b))
                            || (defs[i].contains(&a) && live_out[i].contains(b))
                            || (defs[i].contains(&b) && live_out[i].contains(a))
                            || (defs[i].contains(&a) && defs[i].contains(&b))
                    })
                };
                let code = if va.entry_live && vb.entry_live && site == entry_site {
                    "ENTRY_LIVE_OVERLAP"
                } else {
                    "LIVE_OVERLAP"
                };
                push_violation(
                    violations,
                    code,
                    format!(
                        "simultaneously live/interfering values '{}' (id {}, {}[{sa}:+{}]) and '{}' (id {}, {}[{sb}:+{}]) overlap",
                        va.name,
                        va.id.0,
                        va.file.letter(),
                        va.dwords,
                        vb.name,
                        vb.id.0,
                        vb.file.letter(),
                        vb.dwords
                    ),
                    site,
                    vec![va.id.0, vb.id.0],
                    Some((va.file, sa, va.dwords)),
                );
            }
        });
    }

    // Independent backward CFG liveness fixpoint over explicit `Operand::Phys` registers so
    // virtual values cannot clobber a live explicit physical register across instructions.
    let mut phys_defs: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_whole_defs: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut phys_uses: Vec<BTreeSet<(RegFile, u16)>> = vec![BTreeSet::new(); n];
    let mut has_explicit_phys = false;
    for (i, ins) in virtual_prog.instrs.iter().enumerate() {
        let rmw = is_rmw_mnemonic(&ins.mnemonic);
        for op in &ins.dsts {
            if let Operand::Phys { file, start, count } = op {
                has_explicit_phys = true;
                let partial_exec = exec_narrowed[i] && matches!(file, RegFile::V | RegFile::A);
                let limit = file_limit(spec, *file);
                let end = start.saturating_add(*count).min(limit);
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
                let limit = file_limit(spec, *file);
                let end = start.saturating_add(*count).min(limit);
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
                for &s in &cfg.succs[i] {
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

    // Explicit `Operand::Phys` conflict checks:
    // - Same-instruction operands in `ins.dsts U ins.srcs` against `live_in[i] U live_out[i] U defs[i]`.
    // - Cross-instruction liveness: `live_in[i]` vs `phys_live_in[i]`, `live_out[i]` vs
    //   `phys_live_out[i]`, and `defs[i]` vs `phys_live_out[i] U phys_defs[i]`.
    if has_explicit_phys {
        let mut phys_reported: BTreeSet<(usize, u32, RegFile, u16, u16)> = BTreeSet::new();
        let mut phys_reg_reported: BTreeSet<(usize, u32, RegFile, u16)> = BTreeSet::new();
        let mut active_i = BitSet::new(words);
        for (i, ins) in virtual_prog.instrs.iter().enumerate() {
            active_i.copy_from(&live_in[i]);
            active_i.or_assign(&live_out[i]);
            for &d in &defs[i] {
                active_i.set(d);
            }
            for op in ins.dsts.iter().chain(&ins.srcs) {
                let Operand::Phys { file, start, count } = op else {
                    continue;
                };
                let f = file_index(*file);
                active_i.for_each_one_masked(&file_mask[f], |s| {
                    let def = slot_defs[s];
                    if def.dwords == 0 {
                        return;
                    }
                    let Some(v_start) = slot_assign[s] else {
                        return;
                    };
                    let vid = def.id.0;
                    if ranges_overlap(*start, *count, v_start, def.dwords)
                        && phys_reported.insert((i, vid, *file, *start, *count))
                    {
                        let limit = file_limit(spec, *file);
                        let p_end = start.saturating_add(*count).min(limit);
                        for r in *start..p_end {
                            if ranges_overlap(r, 1, v_start, def.dwords) {
                                phys_reg_reported.insert((i, vid, *file, r));
                            }
                        }
                        push_violation(
                            violations,
                            "EXPLICIT_PHYS_CONFLICT",
                            format!(
                                "instruction {i} explicit physical operand {}[{start}:+{count}] conflicts with live virtual value '{}' (id {vid}, {}[{v_start}:+{}])",
                                file.letter(),
                                def.name,
                                def.file.letter(),
                                def.dwords
                            ),
                            Some(i),
                            vec![vid],
                            Some((*file, *start, *count)),
                        );
                    }
                });
            }

            let mut check_against_phys = |s: usize, phys_set: &BTreeSet<(RegFile, u16)>| {
                let def = slot_defs[s];
                if def.dwords == 0 {
                    return;
                }
                let Some(v_start) = slot_assign[s] else {
                    return;
                };
                let vid = def.id.0;
                let v_last = v_start.saturating_add(def.dwords - 1);
                for &(p_file, reg) in phys_set.range((def.file, v_start)..=(def.file, v_last)) {
                    if phys_reg_reported.insert((i, vid, p_file, reg)) {
                        push_violation(
                            violations,
                            "EXPLICIT_PHYS_CONFLICT",
                            format!(
                                "instruction {i} virtual value '{}' (id {vid}, {}[{v_start}:+{}]) conflicts with live explicit physical register {}{reg}",
                                def.name,
                                def.file.letter(),
                                def.dwords,
                                p_file.letter()
                            ),
                            Some(i),
                            vec![vid],
                            Some((p_file, reg, 1)),
                        );
                    }
                }
            };

            live_in[i].for_each_one(|s| check_against_phys(s, &phys_live_in[i]));
            live_out[i].for_each_one(|s| check_against_phys(s, &phys_live_out[i]));
            for &s in &defs[i] {
                check_against_phys(s, &phys_live_out[i]);
                check_against_phys(s, &phys_defs[i]);
            }
        }
    }

    let mut peak = [0u32; 3];
    for i in 0..n {
        for set in [&live_in[i], &live_out[i]] {
            let mut sum = [0u32; 3];
            set.for_each_one(|s| sum[slot_file[s]] += u32::from(slot_defs[s].dwords));
            for f in 0..3 {
                peak[f] = peak[f].max(sum[f]);
            }
        }
    }

    (peak, interference_pairs_checked)
}

fn operand_phys_range(
    op: &Operand,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
) -> Option<(Option<u32>, PhysRange)> {
    match op {
        Operand::Virt(id) => {
            let def = val_index.get(id.0)?;
            let start = *claim.assignments.get(&id.0)?;
            Some((
                Some(id.0),
                PhysRange {
                    file: def.file,
                    start,
                    count: def.dwords,
                },
            ))
        }
        Operand::VirtSlice { id, offset, dwords } => {
            let def = val_index.get(id.0)?;
            let base = *claim.assignments.get(&id.0)?;
            let start = base.checked_add(*offset)?;
            Some((
                Some(id.0),
                PhysRange {
                    file: def.file,
                    start,
                    count: *dwords,
                },
            ))
        }
        Operand::Phys { file, start, count } => Some((
            None,
            PhysRange {
                file: *file,
                start: *start,
                count: *count,
            },
        )),
        _ => None,
    }
}

fn is_async_load_class(class: OpClass) -> bool {
    matches!(
        class,
        OpClass::VmemLoad | OpClass::DsRead | OpClass::Smem | OpClass::ScratchLoad | OpClass::Clock
    )
}

fn merge_async_map(
    dst: &mut BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
    src: &BTreeMap<(usize, PhysRange), AsyncLoadEntry>,
) {
    for (&key, item) in src {
        if let Some(old) = dst.get_mut(&key) {
            old.younger = old.younger.min(item.younger);
            old.unordered |= item.unordered;
        } else {
            dst.insert(key, item.clone());
        }
    }
}

fn drain_queue(map: &mut BTreeMap<(usize, PhysRange), AsyncLoadEntry>, keep: usize) {
    map.retain(|_, entry| entry.younger < keep);
}

fn decode_waitcnt_simm(imm: i64) -> (u8, u8) {
    let bits = imm as u16;
    let vm_lo = (bits & 0x000F) as u8;
    let vm_hi = ((bits >> 14) & 0x0003) as u8;
    let vmcnt = vm_lo | (vm_hi << 4);
    let lgkmcnt = ((bits >> 8) & 0x000F) as u8;
    (vmcnt, lgkmcnt)
}

fn step_async_state(
    idx: usize,
    ins: &Instr,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    st: &mut AsyncQueueState,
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
                for map in [&mut st.vm, &mut st.lgkm] {
                    let min_younger = map
                        .values()
                        .filter(|e| e.val_id.is_some_and(|v| ids.contains(&v)))
                        .map(|e| e.younger)
                        .min();
                    if let Some(keep) = min_younger {
                        drain_queue(map, keep);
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
                let (vm, lgkm) = decode_waitcnt_simm(*imm);
                if usize::from(vm) < max_vm {
                    drain_queue(&mut st.vm, usize::from(vm));
                }
                if usize::from(lgkm) < max_lgkm {
                    drain_queue(&mut st.lgkm, usize::from(lgkm));
                }
            } else {
                drain_queue(&mut st.vm, 0);
                drain_queue(&mut st.lgkm, 0);
            }
        }
        return;
    }

    let Some(spec) = lookup_op(&ins.mnemonic, ins.has_lds_mod()) else {
        return;
    };
    let (queue_map, cap) = match spec.queue {
        WaitQueue::Vmcnt => (&mut st.vm, max_vm),
        WaitQueue::Lgkmcnt => (&mut st.lgkm, max_lgkm),
        _ => return,
    };

    // Never evict an unwaited in-flight entry merely because `cap` younger ops were issued;
    // saturate at `cap` so only an explicit `s_waitcnt` with `keep < cap` can drain it.
    let op_unordered = matches!(spec.class, OpClass::Smem | OpClass::Clock);
    for entry in queue_map.values_mut() {
        if !(entry.unordered || op_unordered) {
            entry.younger = entry.younger.saturating_add(1).min(cap);
        }
    }

    if is_async_load_class(spec.class) {
        for dst in &ins.dsts {
            if let Some((val_id, range)) = operand_phys_range(dst, val_index, claim) {
                queue_map.insert(
                    (idx, range),
                    AsyncLoadEntry {
                        val_id,
                        younger: 0,
                        unordered: op_unordered,
                    },
                );
            }
        }
    }
}

fn check_async_load_protection(
    virtual_prog: &Program,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    cfg: &LocalCfg,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> usize {
    let n = virtual_prog.instrs.len();
    let max_vm = usize::from(spec.max_vmcnt);
    let max_lgkm = usize::from(spec.max_lgkmcnt);

    let async_loads_tracked = virtual_prog
        .instrs
        .iter()
        .filter(|ins| {
            !ins.is_label()
                && ins.wait_directive.is_none()
                && !ins.dsts.is_empty()
                && lookup_op(&ins.mnemonic, ins.has_lds_mod())
                    .is_some_and(|s| is_async_load_class(s.class))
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
                max_vm,
                max_lgkm,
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
        let is_load = op_spec.is_some_and(|s| is_async_load_class(s.class));
        let op_queue = op_spec.map(|s| s.queue);
        let op_unordered =
            op_spec.is_some_and(|s| matches!(s.class, OpClass::Smem | OpClass::Clock));
        let rmw = is_rmw_mnemonic(&ins.mnemonic);

        let writes: Vec<(Option<u32>, PhysRange)> = ins
            .dsts
            .iter()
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
                    let same_ordered_load_same_val = is_load
                        && op_queue == Some(*q_kind)
                        && !entry.unordered
                        && !op_unordered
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

fn is_pure_inserted_nop(ins: &Instr) -> bool {
    ins.mnemonic == "s_nop"
        && ins.label.is_none()
        && ins.wait_directive.is_none()
        && ins.dsts.is_empty()
        && ins.mods.is_empty()
        && ins.lds_access.is_none()
        && !ins.store_order
        && matches!(ins.srcs.as_slice(), [Operand::Int(v)] if (0..=15).contains(v))
}

fn check_ir_correspondence(
    virtual_prog: &Program,
    physical_prog: &Program,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    allow_inserted_nops: bool,
    violations: &mut Vec<RegAllocViolation>,
) {
    // Metadata equality checks.
    if virtual_prog.name != physical_prog.name {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "kernel name mismatch: virtual '{}' vs physical '{}'",
                virtual_prog.name, physical_prog.name
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.target != physical_prog.target {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "target mismatch: virtual {} vs physical {}",
                virtual_prog.target, physical_prog.target
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.wgsize != physical_prog.wgsize {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "wgsize mismatch: virtual {} vs physical {}",
                virtual_prog.wgsize, physical_prog.wgsize
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.lds_bytes != physical_prog.lds_bytes {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "lds_bytes mismatch: virtual {} vs physical {}",
                virtual_prog.lds_bytes, physical_prog.lds_bytes
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.args != physical_prog.args {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            "kernel args metadata differs between virtual and physical programs".to_owned(),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.user_sgpr_count != physical_prog.user_sgpr_count {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "user_sgpr_count mismatch: virtual {} vs physical {}",
                virtual_prog.user_sgpr_count, physical_prog.user_sgpr_count
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.workgroup_ids != physical_prog.workgroup_ids {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            format!(
                "workgroup_ids mismatch: virtual {:?} vs physical {:?}",
                virtual_prog.workgroup_ids, physical_prog.workgroup_ids
            ),
            None,
            vec![],
            None,
        );
    }
    if virtual_prog.values != physical_prog.values {
        push_violation(
            violations,
            "METADATA_MISMATCH",
            "value table differs between virtual and physical programs".to_owned(),
            None,
            vec![],
            None,
        );
    }

    // Check every physical instruction for leftover virtual operands upfront.
    for (pi, p_ins) in physical_prog.instrs.iter().enumerate() {
        for op in p_ins.dsts.iter().chain(&p_ins.srcs) {
            if let Some(id) = op.virt_id() {
                push_violation(
                    violations,
                    "UNRESOLVED_VIRTUAL_OPERAND",
                    format!(
                        "physical instruction {pi} (`{}`) still contains virtual operand for value id {}",
                        p_ins.mnemonic, id.0
                    ),
                    Some(pi),
                    vec![id.0],
                    None,
                );
            }
        }
    }

    let v_len = virtual_prog.instrs.len();
    let p_len = physical_prog.instrs.len();

    if !allow_inserted_nops && v_len != p_len {
        push_violation(
            violations,
            "IR_LENGTH_MISMATCH",
            format!(
                "instruction count mismatch: virtual has {v_len}, physical has {p_len} (inserted nops disallowed)"
            ),
            None,
            vec![],
            None,
        );
    }

    let mut vi = 0usize;
    let mut pi = 0usize;
    while vi < v_len && pi < p_len {
        let v_ins = &virtual_prog.instrs[vi];
        let p_ins = &physical_prog.instrs[pi];
        if allow_inserted_nops
            && is_pure_inserted_nop(p_ins)
            && !(v_ins.mnemonic == "s_nop"
                && v_ins.label == p_ins.label
                && v_ins.wait_directive == p_ins.wait_directive
                && v_ins.dsts == p_ins.dsts
                && v_ins.srcs == p_ins.srcs
                && v_ins.mods == p_ins.mods
                && v_ins.lds_access == p_ins.lds_access
                && v_ins.store_order == p_ins.store_order)
        {
            pi += 1;
            continue;
        }
        compare_instruction(vi, v_ins, p_ins, val_index, claim, violations);
        vi += 1;
        pi += 1;
    }

    if allow_inserted_nops {
        while pi < p_len && is_pure_inserted_nop(&physical_prog.instrs[pi]) {
            pi += 1;
        }
    }

    if (vi != v_len || pi != p_len) && (allow_inserted_nops || v_len == p_len) {
        push_violation(
            violations,
            "IR_LENGTH_MISMATCH",
            format!(
                "instruction stream alignment failed: matched {vi}/{v_len} virtual vs {pi}/{p_len} physical instructions"
            ),
            Some(vi.min(v_len)),
            vec![],
            None,
        );
    }
}

fn compare_instruction(
    vi: usize,
    v_ins: &Instr,
    p_ins: &Instr,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    violations: &mut Vec<RegAllocViolation>,
) {
    if v_ins.mnemonic != p_ins.mnemonic
        || v_ins.label != p_ins.label
        || v_ins.wait_directive != p_ins.wait_directive
        || v_ins.mods != p_ins.mods
        || v_ins.lds_access != p_ins.lds_access
        || v_ins.store_order != p_ins.store_order
        || v_ins.dsts.len() != p_ins.dsts.len()
        || v_ins.srcs.len() != p_ins.srcs.len()
    {
        push_violation(
            violations,
            "IR_REWRITE_MISMATCH",
            format!(
                "instruction {vi} structural mismatch: virtual `{}` (label={:?}, dsts={}, srcs={}) vs physical `{}` (label={:?}, dsts={}, srcs={})",
                v_ins.mnemonic,
                v_ins.label,
                v_ins.dsts.len(),
                v_ins.srcs.len(),
                p_ins.mnemonic,
                p_ins.label,
                p_ins.dsts.len(),
                p_ins.srcs.len()
            ),
            Some(vi),
            vec![],
            None,
        );
        return;
    }

    for (pos, (v_op, p_op)) in v_ins.dsts.iter().zip(&p_ins.dsts).enumerate() {
        compare_operand(vi, "dst", pos, v_op, p_op, val_index, claim, violations);
    }
    for (pos, (v_op, p_op)) in v_ins.srcs.iter().zip(&p_ins.srcs).enumerate() {
        compare_operand(vi, "src", pos, v_op, p_op, val_index, claim, violations);
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_operand(
    vi: usize,
    role: &str,
    pos: usize,
    v_op: &Operand,
    p_op: &Operand,
    val_index: &ValueIndex<'_>,
    claim: &RegAllocClaim,
    violations: &mut Vec<RegAllocViolation>,
) {
    match v_op {
        Operand::Virt(id) => {
            let (Some(def), Some(&start)) = (val_index.get(id.0), claim.assignments.get(&id.0))
            else {
                return;
            };
            let expected = Operand::Phys {
                file: def.file,
                start,
                count: def.dwords,
            };
            if p_op != &expected {
                if let Operand::Phys {
                    file: pf,
                    start: ps,
                    count: pc,
                } = p_op
                {
                    let code = if *pf != def.file {
                        "REG_FILE_MISMATCH"
                    } else {
                        "OPERAND_REWRITE_MISMATCH"
                    };
                    push_violation(
                        violations,
                        code,
                        format!(
                            "instruction {vi} {role}[{pos}] for '{}' (id {}) expected {}[{start}:+{}], found {}[{ps}:+{pc}]",
                            def.name,
                            id.0,
                            def.file.letter(),
                            def.dwords,
                            pf.letter()
                        ),
                        Some(vi),
                        vec![id.0],
                        Some((*pf, *ps, *pc)),
                    );
                } else {
                    push_violation(
                        violations,
                        "OPERAND_REWRITE_MISMATCH",
                        format!(
                            "instruction {vi} {role}[{pos}] for '{}' (id {}) expected {expected:?}, found {p_op:?}",
                            def.name, id.0
                        ),
                        Some(vi),
                        vec![id.0],
                        None,
                    );
                }
            }
        }
        Operand::VirtSlice { id, offset, dwords } => {
            let (Some(def), Some(&base)) = (val_index.get(id.0), claim.assignments.get(&id.0))
            else {
                return;
            };
            let Some(start) = base.checked_add(*offset) else {
                return;
            };
            let expected = Operand::Phys {
                file: def.file,
                start,
                count: *dwords,
            };
            if p_op != &expected {
                if let Operand::Phys {
                    file: pf,
                    start: ps,
                    count: pc,
                } = p_op
                {
                    let code = if *pf != def.file {
                        "REG_FILE_MISMATCH"
                    } else {
                        "OPERAND_REWRITE_MISMATCH"
                    };
                    push_violation(
                        violations,
                        code,
                        format!(
                            "instruction {vi} {role}[{pos}] slice of '{}' (id {}) expected {}[{start}:+{dwords}], found {}[{ps}:+{pc}]",
                            def.name,
                            id.0,
                            def.file.letter(),
                            pf.letter()
                        ),
                        Some(vi),
                        vec![id.0],
                        Some((*pf, *ps, *pc)),
                    );
                } else {
                    push_violation(
                        violations,
                        "OPERAND_REWRITE_MISMATCH",
                        format!(
                            "instruction {vi} {role}[{pos}] slice of '{}' (id {}) expected {expected:?}, found {p_op:?}",
                            def.name, id.0
                        ),
                        Some(vi),
                        vec![id.0],
                        None,
                    );
                }
            }
        }
        Operand::Named(name) => {
            if p_op != v_op {
                push_violation(
                    violations,
                    "NAMED_REG_MISMATCH",
                    format!(
                        "instruction {vi} {role}[{pos}] special register `{name}` changed to {p_op:?}"
                    ),
                    Some(vi),
                    vec![],
                    None,
                );
            }
        }
        _ => {
            if p_op != v_op {
                push_violation(
                    violations,
                    "OPERAND_REWRITE_MISMATCH",
                    format!(
                        "instruction {vi} {role}[{pos}] expected unchanged operand {v_op:?}, found {p_op:?}"
                    ),
                    Some(vi),
                    vec![],
                    None,
                );
            }
        }
    }
}

fn check_resource_consistency(
    claim: &RegAllocClaim,
    recomputed_allocated: [u32; 3],
    recomputed_peak_live: [u32; 3],
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) {
    let claimed_alloc = [
        (
            RegFile::V,
            "VGPR",
            claim.vgpr_allocated,
            recomputed_allocated[0],
        ),
        (
            RegFile::S,
            "SGPR",
            claim.sgpr_allocated,
            recomputed_allocated[1],
        ),
        (
            RegFile::A,
            "AGPR",
            claim.agpr_allocated,
            recomputed_allocated[2],
        ),
    ];
    for (_file, label, claimed, actual) in claimed_alloc {
        if claimed != actual {
            push_violation(
                violations,
                "RESOURCE_ALLOCATED_MISMATCH",
                format!(
                    "claimed {label} allocated dwords ({claimed}) does not match independently recomputed value ({actual})"
                ),
                None,
                vec![],
                None,
            );
        }
    }

    if claim.agpr_allocated > 0 {
        let claimed_unified =
            round_up_u32(claim.vgpr_allocated.max(1), spec.accum_granule) + claim.agpr_allocated;
        if claimed_unified > spec.unified_vgpr_per_simd {
            push_violation(
                violations,
                "UNIFIED_VGPR_AGPR_EXCEEDS_LIMIT",
                format!(
                    "claimed unified VGPR+AGPR ({claimed_unified}) exceeds {} limit ({})",
                    spec.name, spec.unified_vgpr_per_simd
                ),
                None,
                vec![],
                None,
            );
        }
    }

    let claimed_peaks = [
        ("VGPR", claim.vgpr_peak_live, recomputed_peak_live[0]),
        ("SGPR", claim.sgpr_peak_live, recomputed_peak_live[1]),
        ("AGPR", claim.agpr_peak_live, recomputed_peak_live[2]),
    ];
    for (label, claimed_opt, actual) in claimed_peaks {
        if let Some(claimed) = claimed_opt {
            if claimed != actual {
                push_violation(
                    violations,
                    "RESOURCE_PEAK_LIVE_MISMATCH",
                    format!(
                        "claimed {label} peak live dwords ({claimed}) does not match independently recomputed value ({actual})"
                    ),
                    None,
                    vec![],
                    None,
                );
            }
        }
    }
}

/// Ensures `ValId` import is used across tests and helper constructors cleanly.
#[allow(dead_code)]
const fn _val_id_marker(id: ValId) -> u32 {
    id.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn val(
        id: u32,
        name: &str,
        file: RegFile,
        dwords: u16,
        align: u16,
        pinned: Option<u16>,
        entry_live: bool,
    ) -> ValueDef {
        ValueDef {
            id: ValId(id),
            name: name.to_owned(),
            file,
            dwords,
            align,
            pinned,
            entry_live,
        }
    }

    fn rewrite_program(prog: &Program, assignments: &BTreeMap<u32, u16>) -> Program {
        let mut out = prog.clone();
        for ins in &mut out.instrs {
            for op in ins.dsts.iter_mut().chain(ins.srcs.iter_mut()) {
                match op {
                    Operand::Virt(id) => {
                        let def = &prog.values[id.0 as usize];
                        *op = Operand::Phys {
                            file: def.file,
                            start: assignments[&id.0],
                            count: def.dwords,
                        };
                    }
                    Operand::VirtSlice { id, offset, dwords } => {
                        let def = &prog.values[id.0 as usize];
                        *op = Operand::Phys {
                            file: def.file,
                            start: assignments[&id.0] + *offset,
                            count: *dwords,
                        };
                    }
                    _ => {}
                }
            }
        }
        out
    }

    fn base_valid_triple() -> (Program, Program, RegAllocClaim) {
        let values = vec![
            val(0, "tid", RegFile::V, 1, 1, Some(0), true),
            val(1, "tile_a", RegFile::V, 4, 4, None, false),
            val(2, "tile_b", RegFile::V, 4, 4, None, false),
            val(3, "acc", RegFile::A, 4, 4, None, false),
            val(4, "kernarg", RegFile::S, 2, 2, Some(0), true),
        ];
        let instrs = vec![
            Instr::op(
                "ds_read_b128",
                vec![Operand::Virt(ValId(1))],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op(
                "s_waitcnt",
                vec![],
                vec![],
                vec![InstrMod::WaitCnt {
                    counter: "lgkmcnt".into(),
                    value: 0,
                }],
            ),
            Instr::op(
                "v_add_f32",
                vec![Operand::VirtSlice {
                    id: ValId(2),
                    offset: 0,
                    dwords: 1,
                }],
                vec![
                    Operand::VirtSlice {
                        id: ValId(1),
                        offset: 0,
                        dwords: 1,
                    },
                    Operand::Virt(ValId(0)),
                ],
                vec![],
            ),
            Instr::op(
                "v_mfma_f32_16x16x16_bf16",
                vec![Operand::Virt(ValId(3))],
                vec![
                    Operand::VirtSlice {
                        id: ValId(1),
                        offset: 0,
                        dwords: 2,
                    },
                    Operand::VirtSlice {
                        id: ValId(2),
                        offset: 0,
                        dwords: 2,
                    },
                    Operand::Int(0),
                ],
                vec![],
            ),
            Instr::op(
                "s_mov_b32",
                vec![Operand::Named("m0".into())],
                vec![Operand::VirtSlice {
                    id: ValId(4),
                    offset: 0,
                    dwords: 1,
                }],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ];
        let vprog = Program {
            name: "valid_kernel".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [true, false, false],
        };
        let assignments = BTreeMap::from([(0, 0), (1, 4), (2, 8), (3, 0), (4, 0)]);
        let pprog = rewrite_program(&vprog, &assignments);
        let claim = RegAllocClaim {
            assignments,
            vgpr_allocated: 12,
            sgpr_allocated: 2,
            agpr_allocated: 4,
            vgpr_peak_live: Some(9), // tid(1) + tile_a(4) + tile_b(4) at instr 2
            sgpr_peak_live: Some(2), // kernarg(2)
            agpr_peak_live: Some(0), // acc is defined at instr 3 and never read afterward
        };
        (vprog, pprog, claim)
    }

    #[test]
    fn accepts_clean_valid_allocation_and_inserted_nops() {
        let (vprog, mut pprog, claim) = base_valid_triple();
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(
            rep.status, "CHECKED",
            "unexpected violations: {:?}",
            rep.violations
        );
        assert!(rep.violations.is_empty());
        assert_eq!(rep.recomputed_allocated, [12, 2, 4]);
        assert_eq!(rep.recomputed_peak_live, [9, 2, 0]);
        assert_eq!(rep.async_loads_tracked, 1);
        assert!(rep.interference_pairs_checked >= 3);

        // Insert a pure hazard `s_nop 0` before s_endpgm: rejected when allow_inserted_nops=false,
        // accepted when allow_inserted_nops=true.
        pprog
            .instrs
            .insert(5, Instr::op("s_nop", vec![], vec![Operand::Int(0)], vec![]));
        let strict_rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(strict_rep.status, "FAILED");
        assert!(strict_rep
            .violations
            .iter()
            .any(|v| v.code == "IR_LENGTH_MISMATCH"));

        let post_hazards_rep = validate_regalloc(&vprog, &pprog, &claim, true);
        assert_eq!(
            post_hazards_rep.status, "CHECKED",
            "unexpected violations: {:?}",
            post_hazards_rep.violations
        );
    }

    #[test]
    fn mutation_1_live_overlap_caught() {
        let (vprog, _, mut claim) = base_valid_triple();
        // Overlap tile_b (id 2) onto tile_a (id 1) at v[4:7].
        claim.assignments.insert(2, 4);
        claim.vgpr_allocated = 8;
        let pprog = rewrite_program(&vprog, &claim.assignments);
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
    }

    #[test]
    fn mutation_2_partial_tuple_overlap_caught() {
        let (mut vprog, _, mut claim) = base_valid_triple();
        // Set tile_b align=2 and place at v[6:9], overlapping tile_a v[4:7] on v[6:7].
        vprog.values[2].align = 2;
        claim.assignments.insert(2, 6);
        claim.vgpr_allocated = 10;
        let pprog = rewrite_program(&vprog, &claim.assignments);
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
    }

    #[test]
    fn mutation_3_broken_pinned_caught() {
        let (vprog, _, mut claim) = base_valid_triple();
        claim.assignments.insert(0, 1); // tid pinned to v0
        let pprog = rewrite_program(&vprog, &claim.assignments);
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep.violations.iter().any(|v| v.code == "PINNED_MISMATCH"));
    }

    #[test]
    fn mutation_4_broken_alignment_caught_for_pinned_and_unpinned() {
        let (mut vprog, _, mut claim) = base_valid_triple();
        // Unpinned 4-aligned tile_a placed at v2.
        claim.assignments.insert(1, 2);
        let pprog = rewrite_program(&vprog, &claim.assignments);
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "ALIGNMENT_VIOLATION" && v.values == vec![1]));

        // Pinned 4-aligned value pinned to misaligned s1.
        vprog.values[4].align = 2;
        vprog.values[4].pinned = Some(1);
        claim.assignments.insert(1, 4);
        claim.assignments.insert(4, 1);
        claim.sgpr_allocated = 3;
        let pprog2 = rewrite_program(&vprog, &claim.assignments);
        let rep2 = validate_regalloc(&vprog, &pprog2, &claim, false);
        assert_eq!(rep2.status, "FAILED");
        assert!(rep2
            .violations
            .iter()
            .any(|v| v.code == "ALIGNMENT_VIOLATION" && v.values == vec![4]));
    }

    #[test]
    fn mutation_5_exceeds_hardware_limit_caught() {
        let (vprog, _, mut claim) = base_valid_triple();
        claim.assignments.insert(2, 256);
        claim.vgpr_allocated = 260;
        let pprog = rewrite_program(&vprog, &claim.assignments);
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "PHYS_RANGE_EXCEEDS_LIMIT"));
    }

    #[test]
    fn mutation_6_reg_file_mismatch_caught() {
        let (vprog, mut pprog, claim) = base_valid_triple();
        // Corrupt dst of ds_read_b128 from V to S in physical IR.
        pprog.instrs[0].dsts[0] = Operand::Phys {
            file: RegFile::S,
            start: 4,
            count: 4,
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep.violations.iter().any(|v| v.code == "REG_FILE_MISMATCH"));
    }

    #[test]
    fn mutation_7_deleted_assignment_caught() {
        let (vprog, pprog, mut claim) = base_valid_triple();
        claim.assignments.remove(&2);
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "MISSING_ASSIGNMENT" && v.values == vec![2]));
    }

    #[test]
    fn mutation_8_mutated_single_src_operand_in_physical_ir_caught() {
        let (vprog, mut pprog, claim) = base_valid_triple();
        pprog.instrs[2].srcs[1] = Operand::Phys {
            file: RegFile::V,
            start: 99,
            count: 1,
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "OPERAND_REWRITE_MISMATCH" && v.instr_index == Some(2)));
    }

    #[test]
    fn mutation_9_loop_backedge_early_reuse_caught() {
        // Value `acc` is live across the loop backedge; reusing its register for `tmp` inside
        // the loop body must be caught by backward CFG fixpoint liveness.
        let values = vec![
            val(0, "cnt", RegFile::S, 1, 1, Some(2), true),
            val(1, "acc", RegFile::V, 1, 1, None, false),
            val(2, "tmp", RegFile::V, 1, 1, None, false),
        ];
        let instrs = vec![
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(1))],
                vec![Operand::Int(0)],
                vec![],
            ),
            Instr::label(".Lloop"),
            Instr::op(
                "v_add_f32",
                vec![Operand::Virt(ValId(1))],
                vec![Operand::Virt(ValId(1)), Operand::Int(1)],
                vec![],
            ),
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Int(42)],
                vec![],
            ),
            Instr::op(
                "s_sub_u32",
                vec![Operand::Virt(ValId(0))],
                vec![Operand::Virt(ValId(0)), Operand::Int(1)],
                vec![],
            ),
            Instr::op(
                "s_cbranch_scc0",
                vec![],
                vec![Operand::Label(".Lloop".into())],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ];
        let vprog = Program {
            name: "loop_test".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [true, false, false],
        };
        // Illegal reuse: `tmp` (2) shares v0 with `acc` (1), which is live around `.Lloop`.
        let bad_assign = BTreeMap::from([(0, 2), (1, 0), (2, 0)]);
        let pprog = rewrite_program(&vprog, &bad_assign);
        let claim = RegAllocClaim {
            assignments: bad_assign,
            vgpr_allocated: 1,
            sgpr_allocated: 3,
            agpr_allocated: 0,
            vgpr_peak_live: Some(1),
            sgpr_peak_live: Some(1),
            agpr_peak_live: Some(0),
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
    }

    #[test]
    fn mutation_10_unwaited_async_load_overwrite_and_unordered_smem_caught() {
        // Dead async buffer_load targeting v4; allocator reuses v4 for `tmp` before vmcnt(0).
        let values = vec![
            val(0, "tid", RegFile::V, 1, 1, Some(0), true),
            val(1, "rsrc", RegFile::S, 4, 4, Some(4), true),
            val(2, "dead_ld", RegFile::V, 1, 1, None, false),
            val(3, "tmp", RegFile::V, 1, 1, None, false),
        ];
        let instrs = vec![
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
        ];
        let vprog = Program {
            name: "dead_async".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        // Both dead_ld and tmp assigned v1: no liveness overlap, but ASYNC_LOAD_OVERWRITE!
        let assign = BTreeMap::from([(0, 0), (1, 4), (2, 1), (3, 1)]);
        let pprog = rewrite_program(&vprog, &assign);
        let claim = RegAllocClaim {
            assignments: assign,
            vgpr_allocated: 2,
            sgpr_allocated: 8,
            agpr_allocated: 0,
            vgpr_peak_live: Some(1),
            sgpr_peak_live: Some(4),
            agpr_peak_live: Some(0),
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "ASYNC_LOAD_OVERWRITE"));

        // Unordered SMEM: s_load_dword followed by ds_read + lgkmcnt(1) STILL leaves s_load in flight!
        let smem_vals = vec![
            val(0, "kptr", RegFile::S, 2, 2, Some(0), true),
            val(1, "tid", RegFile::V, 1, 1, Some(0), true),
            val(2, "sval", RegFile::S, 1, 1, None, false),
            val(3, "vval", RegFile::V, 1, 1, None, false),
            val(4, "sout", RegFile::S, 1, 1, None, false),
        ];
        let smem_instrs = vec![
            Instr::op(
                "s_load_dword",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Virt(ValId(0)), Operand::Int(0)],
                vec![],
            ),
            Instr::op(
                "ds_read_b32",
                vec![Operand::Virt(ValId(3))],
                vec![Operand::Virt(ValId(1))],
                vec![],
            ),
            Instr::op(
                "s_waitcnt",
                vec![],
                vec![],
                vec![InstrMod::WaitCnt {
                    counter: "lgkmcnt".into(),
                    value: 1,
                }],
            ),
            Instr::op(
                "s_mov_b32",
                vec![Operand::Virt(ValId(4))],
                vec![Operand::Virt(ValId(2))],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ];
        let smem_vprog = Program {
            name: "smem_unordered".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: smem_vals,
            instrs: smem_instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let smem_assign = BTreeMap::from([(0, 0), (1, 0), (2, 2), (3, 1), (4, 3)]);
        let smem_pprog = rewrite_program(&smem_vprog, &smem_assign);
        let smem_claim = RegAllocClaim {
            assignments: smem_assign,
            vgpr_allocated: 2,
            sgpr_allocated: 4,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let smem_rep = validate_regalloc(&smem_vprog, &smem_pprog, &smem_claim, false);
        assert_eq!(smem_rep.status, "FAILED");
        assert!(smem_rep
            .violations
            .iter()
            .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"));
    }

    #[test]
    fn mutation_11_forged_resource_stats_caught() {
        let (vprog, pprog, mut claim) = base_valid_triple();
        claim.vgpr_allocated = 4; // forged lower than actual 12
        claim.vgpr_peak_live = Some(2); // forged lower than actual 9
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "RESOURCE_ALLOCATED_MISMATCH"));
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "RESOURCE_PEAK_LIVE_MISMATCH"));
    }

    #[test]
    fn rmw_instruction_preserves_dst_liveness_across_definition() {
        // `v_fmac_f32 acc, x, y` reads AND writes `acc`; `x` cannot share a register with `acc`!
        let values = vec![
            val(0, "acc", RegFile::V, 1, 1, None, false),
            val(1, "x", RegFile::V, 1, 1, None, false),
        ];
        let instrs = vec![
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(0))],
                vec![Operand::Int(1)],
                vec![],
            ),
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(1))],
                vec![Operand::Int(2)],
                vec![],
            ),
            Instr::op(
                "v_fmac_f32",
                vec![Operand::Virt(ValId(0))],
                vec![Operand::Virt(ValId(1)), Operand::Int(3)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ];
        let vprog = Program {
            name: "rmw_test".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        // Illegal: assigning both `acc` and `x` to v0 clobbers `acc` before `v_fmac_f32`!
        let assign = BTreeMap::from([(0, 0), (1, 0)]);
        let pprog = rewrite_program(&vprog, &assign);
        let claim = RegAllocClaim {
            assignments: assign,
            vgpr_allocated: 1,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
    }

    #[test]
    fn explicit_phys_conflict_and_named_reg_corruption_caught() {
        let (mut vprog, mut pprog, claim) = base_valid_triple();
        // Corrupt named register `m0` -> `vcc` in physical IR.
        pprog.instrs[4].dsts[0] = Operand::Named("vcc".into());
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "NAMED_REG_MISMATCH"));

        // Explicit Operand::Phys v5 conflicts with live tile_a (v[4:7]) at instr 2.
        vprog.instrs[2].srcs.push(Operand::Phys {
            file: RegFile::V,
            start: 5,
            count: 1,
        });
        let pprog2 = rewrite_program(&vprog, &claim.assignments);
        let rep2 = validate_regalloc(&vprog, &pprog2, &claim, false);
        assert_eq!(rep2.status, "FAILED");
        assert!(rep2
            .violations
            .iter()
            .any(|v| v.code == "EXPLICIT_PHYS_CONFLICT"));
    }

    #[test]
    fn validate_regalloc_json_roundtrips() {
        let (vprog, pprog, claim) = base_valid_triple();
        let vj = serde_json::to_string(&vprog).unwrap();
        let pj = serde_json::to_string(&pprog).unwrap();
        let cj = serde_json::to_string(&claim).unwrap();
        let rep = validate_regalloc_json(&vj, &pj, &cj, false).unwrap();
        assert_eq!(rep.status, "CHECKED");
    }

    #[test]
    fn rejects_entry_live_overlap_and_cfg_errors() {
        // Two entry-live SGPRs overlapping in a 0-instruction program.
        let vprog = Program {
            name: "entry_overlap".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
                val(0, "kptr", RegFile::S, 2, 2, Some(0), true),
                val(1, "wgid", RegFile::S, 1, 1, Some(1), true),
            ],
            instrs: vec![],
            user_sgpr_count: 2,
            workgroup_ids: [true, false, false],
        };
        let assign = BTreeMap::from([(0, 0), (1, 1)]);
        let claim = RegAllocClaim {
            assignments: assign,
            vgpr_allocated: 0,
            sgpr_allocated: 2,
            agpr_allocated: 0,
            vgpr_peak_live: Some(0),
            sgpr_peak_live: Some(0),
            agpr_peak_live: Some(0),
        };
        let rep = validate_regalloc(&vprog, &vprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep
            .violations
            .iter()
            .any(|v| v.code == "ENTRY_LIVE_OVERLAP"));

        // Duplicate label & unresolved branch.
        let cfg_prog = Program {
            name: "bad_cfg".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![],
            instrs: vec![
                Instr::label(".Ldup"),
                Instr::label(".Ldup"),
                Instr::op(
                    "s_branch",
                    vec![],
                    vec![Operand::Label(".Lmissing".into())],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let empty_claim = RegAllocClaim {
            assignments: BTreeMap::new(),
            vgpr_allocated: 0,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let cfg_rep = validate_regalloc(&cfg_prog, &cfg_prog, &empty_claim, false);
        assert_eq!(cfg_rep.status, "FAILED");
        assert!(cfg_rep
            .violations
            .iter()
            .any(|v| v.code == "CFG_DUPLICATE_LABEL"));
        assert!(cfg_rep
            .violations
            .iter()
            .any(|v| v.code == "CFG_UNRESOLVED_BRANCH"));
    }

    #[test]
    fn rejects_malformed_value_table_and_unresolved_virtual_without_panicking() {
        let vprog = Program {
            name: "malformed".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![val(5, "bad_id", RegFile::V, 0, 0, None, false)],
            instrs: vec![
                Instr::op(
                    "v_mov_b32",
                    vec![Operand::VirtSlice {
                        id: ValId(5),
                        offset: 0,
                        dwords: 1,
                    }],
                    vec![Operand::Virt(ValId(99))],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let claim = RegAllocClaim {
            assignments: BTreeMap::from([(5, 0), (123, 0)]),
            vgpr_allocated: 0,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        // Passing virtual_prog as physical_prog leaves unresolved virtual operands.
        let rep = validate_regalloc(&vprog, &vprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        let codes: BTreeSet<&str> = rep.violations.iter().map(|v| v.code.as_str()).collect();
        assert!(codes.contains("VALUE_TABLE_ID_MISMATCH"));
        assert!(codes.contains("VALUE_INVALID_DWORDS"));
        assert!(codes.contains("VALUE_INVALID_ALIGN"));
        assert!(codes.contains("UNKNOWN_ASSIGNMENT_ID"));
        assert!(codes.contains("UNKNOWN_VIRTUAL_VALUE"));
        assert!(codes.contains("INVALID_VIRT_SLICE"));
        assert!(codes.contains("UNRESOLVED_VIRTUAL_OPERAND"));
    }

    #[test]
    fn rejects_multi_dst_overlap_and_invalid_inserted_nop() {
        let values = vec![
            val(0, "d0", RegFile::V, 1, 1, None, false),
            val(1, "d1", RegFile::V, 1, 1, None, false),
        ];
        let vprog = Program {
            name: "multi_dst".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs: vec![
                Instr::op(
                    "v_add_co_u32",
                    vec![Operand::Virt(ValId(0)), Operand::Virt(ValId(1))],
                    vec![Operand::Int(1), Operand::Int(2)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        // Illegal: two destinations of the same instruction assigned the same register v0.
        let bad_assign = BTreeMap::from([(0, 0), (1, 0)]);
        let bad_pprog = rewrite_program(&vprog, &bad_assign);
        let bad_claim = RegAllocClaim {
            assignments: bad_assign,
            vgpr_allocated: 1,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let rep = validate_regalloc(&vprog, &bad_pprog, &bad_claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));

        // Valid assignment, but physical IR inserts an illegal `s_nop 20` (> 15) under allow_inserted_nops=true.
        let good_assign = BTreeMap::from([(0, 0), (1, 1)]);
        let mut pprog_bad_nop = rewrite_program(&vprog, &good_assign);
        pprog_bad_nop.instrs.insert(
            1,
            Instr::op("s_nop", vec![], vec![Operand::Int(20)], vec![]),
        );
        let good_claim = RegAllocClaim {
            assignments: good_assign,
            vgpr_allocated: 2,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: Some(0),
            sgpr_peak_live: Some(0),
            agpr_peak_live: Some(0),
        };
        let rep_nop = validate_regalloc(&vprog, &pprog_bad_nop, &good_claim, true);
        assert_eq!(rep_nop.status, "FAILED");
        assert!(rep_nop
            .violations
            .iter()
            .any(|v| v.code == "IR_REWRITE_MISMATCH" || v.code == "IR_LENGTH_MISMATCH"));
    }

    #[test]
    fn rejects_sgpr_and_unified_vgpr_agpr_limits() {
        let vprog = Program {
            name: "limit_test".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![
                val(0, "s_over", RegFile::S, 4, 4, None, false),
                val(1, "v_hi", RegFile::V, 4, 4, None, false),
                val(2, "a_hi", RegFile::A, 4, 4, None, false),
            ],
            instrs: vec![Instr::op("s_endpgm", vec![], vec![], vec![])],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let assign = BTreeMap::from([(0, 100), (1, 256), (2, 256)]);
        let claim = RegAllocClaim {
            assignments: assign,
            vgpr_allocated: 260,
            sgpr_allocated: 104,
            agpr_allocated: 260,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let rep = validate_regalloc(&vprog, &vprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        let codes: BTreeSet<&str> = rep.violations.iter().map(|v| v.code.as_str()).collect();
        assert!(codes.contains("SGPR_LIMIT_EXCEEDED"));
        assert!(codes.contains("UNIFIED_VGPR_AGPR_EXCEEDS_LIMIT"));
        assert!(codes.contains("PHYS_RANGE_EXCEEDS_LIMIT"));
    }

    #[test]
    fn rejects_async_overwrite_and_read_after_16_unwaited_ds_reads() {
        // 16 unwaited ds_read_b32 instructions (exceeding max_lgkmcnt = 15) must NOT evict
        // the earliest load targeting v1 when no `s_waitcnt` is issued.
        let mut base_values = vec![val(0, "addr", RegFile::V, 1, 1, Some(0), true)];
        let mut base_instrs = Vec::new();
        let mut base_assign = BTreeMap::from([(0u32, 0u16)]);
        for k in 0..16u32 {
            let vid = k + 1;
            base_values.push(val(vid, &format!("ld{k}"), RegFile::V, 1, 1, None, false));
            base_assign.insert(vid, vid as u16);
            base_instrs.push(Instr::op(
                "ds_read_b32",
                vec![Operand::Virt(ValId(vid))],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ));
        }

        // Case 1: Overwrite v1 (same physical reg as dead ld0) without any s_waitcnt.
        let mut ow_values = base_values.clone();
        ow_values.push(val(17, "clobber", RegFile::V, 1, 1, None, false));
        let mut ow_instrs = base_instrs.clone();
        ow_instrs.push(Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(17))],
            vec![Operand::Int(99)],
            vec![],
        ));
        ow_instrs.push(Instr::op("s_endpgm", vec![], vec![], vec![]));
        let mut ow_assign = base_assign.clone();
        ow_assign.insert(17, 1);
        let ow_vprog = Program {
            name: "unwaited_16_ds_overwrite".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: ow_values,
            instrs: ow_instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let ow_pprog = rewrite_program(&ow_vprog, &ow_assign);
        let ow_claim = RegAllocClaim {
            assignments: ow_assign,
            vgpr_allocated: 17,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let ow_rep = validate_regalloc(&ow_vprog, &ow_pprog, &ow_claim, false);
        assert_eq!(ow_rep.status, "FAILED");
        assert!(
            ow_rep
                .violations
                .iter()
                .any(|v| v.code == "ASYNC_LOAD_OVERWRITE"),
            "expected ASYNC_LOAD_OVERWRITE, got: {:?}",
            ow_rep.violations
        );

        // Case 2: Read v1 (ld0) after 16 unwaited ds_read_b32 with no s_waitcnt.
        let mut rd_values = base_values;
        rd_values.push(val(17, "out", RegFile::V, 1, 1, None, false));
        let mut rd_instrs = base_instrs;
        rd_instrs.push(Instr::op(
            "v_add_f32",
            vec![Operand::Virt(ValId(17))],
            vec![Operand::Virt(ValId(1)), Operand::Int(1)],
            vec![],
        ));
        rd_instrs.push(Instr::op("s_endpgm", vec![], vec![], vec![]));
        let mut rd_assign = base_assign;
        rd_assign.insert(17, 17);
        let rd_vprog = Program {
            name: "unwaited_16_ds_read".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: rd_values,
            instrs: rd_instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let rd_pprog = rewrite_program(&rd_vprog, &rd_assign);
        let rd_claim = RegAllocClaim {
            assignments: rd_assign.clone(),
            vgpr_allocated: 18,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let rd_rep = validate_regalloc(&rd_vprog, &rd_pprog, &rd_claim, false);
        assert_eq!(rd_rep.status, "FAILED");
        assert!(
            rd_rep
                .violations
                .iter()
                .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"),
            "expected ASYNC_LOAD_UNWAITED_READ, got: {:?}",
            rd_rep.violations
        );

        // Case 3: `s_waitcnt lgkmcnt(15)` (equal to max_lgkmcnt) must NOT drain ld0, whereas
        // `s_waitcnt lgkmcnt(14)` drains ld0 (younger saturated at 15 >= 14) and passes.
        let mut wait15_vprog = rd_vprog.clone();
        wait15_vprog.instrs.insert(
            16,
            Instr::op(
                "s_waitcnt",
                vec![],
                vec![],
                vec![InstrMod::WaitCnt {
                    counter: "lgkmcnt".into(),
                    value: 15,
                }],
            ),
        );
        let wait15_pprog = rewrite_program(&wait15_vprog, &rd_assign);
        let wait15_rep = validate_regalloc(&wait15_vprog, &wait15_pprog, &rd_claim, false);
        assert_eq!(wait15_rep.status, "FAILED");
        assert!(wait15_rep
            .violations
            .iter()
            .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"));

        let mut wait14_vprog = rd_vprog;
        wait14_vprog.instrs.insert(
            16,
            Instr::op(
                "s_waitcnt",
                vec![],
                vec![],
                vec![InstrMod::WaitCnt {
                    counter: "lgkmcnt".into(),
                    value: 14,
                }],
            ),
        );
        let wait14_pprog = rewrite_program(&wait14_vprog, &rd_assign);
        let wait14_rep = validate_regalloc(&wait14_vprog, &wait14_pprog, &rd_claim, false);
        assert_eq!(
            wait14_rep.status, "CHECKED",
            "expected lgkmcnt(14) to drain ld0 cleanly, got: {:?}",
            wait14_rep.violations
        );
    }

    #[test]
    fn rejects_virtual_value_clobbering_live_explicit_phys_across_instructions() {
        // Explicit v5 is written at instr 0 and read at instr 2; assigning %tmp to v5 at instr 1
        // clobbers live v5 across instructions.
        let v5 = Operand::Phys {
            file: RegFile::V,
            start: 5,
            count: 1,
        };
        let values = vec![
            val(0, "tmp", RegFile::V, 1, 1, None, false),
            val(1, "out", RegFile::V, 1, 1, None, false),
        ];
        let instrs = vec![
            Instr::op(
                "v_mov_b32",
                vec![v5.clone()],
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
                vec![v5.clone(), Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ];
        let vprog = Program {
            name: "explicit_phys_cross_instr".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: values.clone(),
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let assign = BTreeMap::from([(0, 5), (1, 6)]);
        let pprog = rewrite_program(&vprog, &assign);
        let claim = RegAllocClaim {
            assignments: assign.clone(),
            vgpr_allocated: 7,
            sgpr_allocated: 0,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(
            rep.violations
                .iter()
                .any(|v| v.code == "EXPLICIT_PHYS_CONFLICT" && v.instr_index == Some(1)),
            "expected cross-instruction EXPLICIT_PHYS_CONFLICT at instr 1, got: {:?}",
            rep.violations
        );

        // Also check the strictly cross-instruction case where %tmp is dead before v5 is read
        // (so %tmp is not live at instr 0 or instr 2, only defined at instr 1).
        let dead_tmp_vprog = Program {
            name: "explicit_phys_dead_clobber".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs: vec![
                Instr::op(
                    "v_mov_b32",
                    vec![v5.clone()],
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
                    vec![v5, Operand::Int(1)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let dead_tmp_pprog = rewrite_program(&dead_tmp_vprog, &assign);
        let dead_rep = validate_regalloc(&dead_tmp_vprog, &dead_tmp_pprog, &claim, false);
        assert_eq!(dead_rep.status, "FAILED");
        assert!(
            dead_rep
                .violations
                .iter()
                .any(|v| v.code == "EXPLICIT_PHYS_CONFLICT" && v.instr_index == Some(1)),
            "expected cross-instruction EXPLICIT_PHYS_CONFLICT at instr 1, got: {:?}",
            dead_rep.violations
        );
    }

    #[test]
    fn rejects_rmw_s_bitset0_b32_overlap() {
        // `s_bitset0_b32 mask, bit` is read-modify-write on `mask`, so `mask` remains live across
        // `bit`'s definition and cannot share `s0` with `bit`.
        let values = vec![
            val(0, "mask", RegFile::S, 1, 1, None, false),
            val(1, "bit", RegFile::S, 1, 1, None, false),
        ];
        let instrs = vec![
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
        ];
        let vprog = Program {
            name: "rmw_s_bitset0".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values,
            instrs,
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let assign = BTreeMap::from([(0, 0), (1, 0)]);
        let pprog = rewrite_program(&vprog, &assign);
        let claim = RegAllocClaim {
            assignments: assign,
            vgpr_allocated: 0,
            sgpr_allocated: 1,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(
            rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"),
            "expected LIVE_OVERLAP for s_bitset0_b32 RMW dst alias, got: {:?}",
            rep.violations
        );
    }

    #[test]
    fn clock_op_is_unordered_and_waitcnt_is_case_insensitive() {
        // `s_memtime` is unordered on LGKM: a younger `ds_read_b32` + `lgkmcnt(1)` must NOT drain
        // `s_memtime`, whereas an uppercase `S_WAITCNT lgkmcnt(0)` drains it cleanly.
        let values = vec![
            val(0, "tid", RegFile::V, 1, 1, Some(0), true),
            val(1, "clk", RegFile::S, 2, 2, None, false),
            val(2, "vval", RegFile::V, 1, 1, None, false),
            val(3, "clk_out", RegFile::S, 2, 2, None, false),
        ];
        let mk_prog = |wait_mnem: &str, lgkm: u8| Program {
            name: "clock_unordered".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: values.clone(),
            instrs: vec![
                Instr::op("s_memtime", vec![Operand::Virt(ValId(1))], vec![], vec![]),
                Instr::op(
                    "ds_read_b32",
                    vec![Operand::Virt(ValId(2))],
                    vec![Operand::Virt(ValId(0))],
                    vec![],
                ),
                Instr::op(
                    wait_mnem,
                    vec![],
                    vec![],
                    vec![InstrMod::WaitCnt {
                        counter: "lgkmcnt".into(),
                        value: lgkm,
                    }],
                ),
                Instr::op(
                    "s_mov_b64",
                    vec![Operand::Virt(ValId(3))],
                    vec![Operand::Virt(ValId(1))],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let assign = BTreeMap::from([(0, 0), (1, 2), (2, 1), (3, 4)]);
        let claim = RegAllocClaim {
            assignments: assign.clone(),
            vgpr_allocated: 2,
            sgpr_allocated: 6,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };

        // lgkmcnt(1) leaves unordered s_memtime in flight -> FAILED (ASYNC_LOAD_UNWAITED_READ).
        let vprog1 = mk_prog("s_waitcnt", 1);
        let pprog1 = rewrite_program(&vprog1, &assign);
        let rep1 = validate_regalloc(&vprog1, &pprog1, &claim, false);
        assert_eq!(rep1.status, "FAILED");
        assert!(rep1
            .violations
            .iter()
            .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"));

        // Uppercase `S_WAITCNT` with lgkmcnt(0) drains s_memtime -> CHECKED.
        let vprog0 = mk_prog("S_WAITCNT", 0);
        let pprog0 = rewrite_program(&vprog0, &assign);
        let rep0 = validate_regalloc(&vprog0, &pprog0, &claim, false);
        assert_eq!(
            rep0.status, "CHECKED",
            "expected uppercase S_WAITCNT lgkmcnt(0) to drain s_memtime, got: {:?}",
            rep0.violations
        );
    }

    #[test]
    fn rejects_overlap_across_exec_narrowed_vgpr_write() {
        let vprog = Program {
            name: "exec_narrow_verify".into(),
            target: Target::Gfx942,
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
        let mut bad_assign = BTreeMap::new();
        bad_assign.insert(0, 2);
        bad_assign.insert(1, 0);
        bad_assign.insert(2, 1);
        bad_assign.insert(3, 1); // overlaps dst across EXEC-narrowed write!
        let pprog = rewrite_program(&vprog, &bad_assign);
        let claim = RegAllocClaim {
            assignments: bad_assign,
            vgpr_allocated: 2,
            sgpr_allocated: 4,
            agpr_allocated: 0,
            vgpr_peak_live: None,
            sgpr_peak_live: None,
            agpr_peak_live: None,
        };
        let rep = validate_regalloc(&vprog, &pprog, &claim, false);
        assert_eq!(rep.status, "FAILED");
        assert!(
            rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"),
            "expected LIVE_OVERLAP for EXEC-narrowed partial write, got {:?}",
            rep.violations
        );
    }
}
