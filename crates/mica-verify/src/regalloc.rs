//! Independent register-allocation translation validator for CDNA IR.
//!
//! Given a pre-allocation virtual [`Program`], a post-allocation physical [`Program`], and an
//! untrusted [`RegAllocClaim`], [`validate_regalloc`] independently checks value-table soundness,
//! hardware limits, tuple alignment and contiguity, pinned and entry-live invariants, explicit
//! physical operand isolation, CFG-aware backward liveness interference, forward in-flight
//! asynchronous load protection (including unordered SMEM semantics), 1-to-1 IR rewrite
//! correspondence, and resource-report consistency.

mod async_loads;
mod cfg;
mod correspondence;
mod effects;
mod limits;
mod liveness;

use async_loads::check_async_load_protection;
use cfg::build_independent_cfg;
use correspondence::check_ir_correspondence;
use limits::check_assignments_and_limits;
use limits::check_resource_consistency;
use limits::check_value_table_and_assignments;
use liveness::check_liveness_and_interference;

use mica_ir::{Operand, Program, RegFile, ValueDef};
use mica_isa::{Target, TargetSpec};
use std::collections::BTreeMap;

use crate::program_digest;
use serde::{Deserialize, Serialize};
use std::time::Instant;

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

struct ValueIndex<'a> {
    by_id: BTreeMap<u32, &'a ValueDef>,
}

impl<'a> ValueIndex<'a> {
    fn get(&self, id: u32) -> Option<&'a ValueDef> {
        self.by_id.get(&id).copied()
    }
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

#[cfg(test)]
mod tests;
