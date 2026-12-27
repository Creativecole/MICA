//! Deterministic compilation pipeline:
//!
//! 1. Build immutable CFG [`Snapshot`] and validate labels/branches.
//! 2. Lower explicit [`mica_ir::WaitTarget`] directives into minimal exact `s_waitcnt` counts.
//! 3. Allocate aligned physical registers (`v`, `s`, `a`) with peak pressure reporting.
//! 4. Insert minimal `s_nop` hardware wait-state padding (never reordering instructions).
//! 5. Run static safety checks (`TargetUnsupported`, `LdsRace`, `AddrOverflow32`, `TruncatingCvt`)
//!    and validate hardware occupancy / resource budgets.
//! 6. Render AMDHSA `.s` assembly + `.amdhsa_kernel` descriptor + `.amdgpu_metadata` YAML.
//! 7. Verify rendered assembly with the independent assembly wait verifier (`verify_asm_waits`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use mica_audit::{compute_ir_instruction_mix, InstructionMix};
use mica_ir::{Diag, DiagKind, Program, Severity, Snapshot};
use mica_isa::{Residency, Target};
use mica_passes::{
    allocate_registers, audit_hazards, audit_program, insert_hazards, lower_waits,
    verify_asm_waits, AllocationReport, StaticAuditOptions,
};
use serde::{Deserialize, Serialize};

/// Configuration flags for [`compile_program`].
#[derive(Clone, Copy, Debug)]
pub struct CompileOptions {
    /// Try local scheduling and retain the baseline if pressure grows.
    pub schedule: bool,
    /// Automatically insert minimal `s_nop` wait-state padding for CDNA hazards.
    pub insert_hazards: bool,
    /// Run the independent register-allocation translation validator immediately after `regalloc`.
    pub verify_regalloc: bool,
    /// Run the independent assembly wait verifier over the rendered `.s` output.
    pub verify_waits: bool,
    /// Static warning/error audit options.
    pub audit: StaticAuditOptions,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            schedule: false,
            insert_hazards: true,
            verify_regalloc: true,
            verify_waits: true,
            audit: StaticAuditOptions::default(),
        }
    }
}

/// Machine-readable resource and scheduling manifest emitted alongside every compiled kernel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelManifest {
    /// Kernel symbol name.
    pub symbol: String,
    /// Target architecture.
    pub target: Target,
    /// Workgroup size (work-items per workgroup).
    pub wgsize: u32,
    /// Static LDS size in bytes.
    pub lds_bytes: u32,
    /// Total kernarg byte size.
    pub kernarg_bytes: u32,
    /// Allocated architected VGPRs.
    pub vgprs: u32,
    /// Allocated architected AGPRs.
    pub agprs: u32,
    /// Allocated SGPRs.
    pub sgprs: u32,
    /// Hardware-initialized user SGPR count.
    pub user_sgpr_count: u32,
    /// Enabled workgroup ID SGPR delivery flags `[x, y, z]`.
    pub workgroup_ids: [bool; 3],
    /// Computed occupancy / workgroup residency report.
    pub residency: Residency,
    /// Register allocation and peak live pressure report.
    pub allocation: AllocationReport,
    /// Number of hazard `s_nop` instructions inserted.
    pub hazards_inserted: usize,
    /// Instruction mix breakdown.
    pub mix: InstructionMix,
    /// Per-pass compilation timings in milliseconds.
    pub pass_times_ms: BTreeMap<String, f64>,
}

/// Complete output of compiling one kernel program.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompileArtifact {
    /// Complete AMDHSA `.s` assembly listing.
    pub asm: String,
    /// Final physical IR program (for native ELF code-object emission).
    pub physical_program: Program,
    /// Pre-regalloc virtual IR program (after wait lowering, prior to register allocation),
    /// retained so independent validators can audit the compiled translation triple.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_regalloc_program: Option<Program>,
    /// Resource, residency, and pass-timing manifest.
    pub manifest: KernelManifest,
    /// Non-fatal diagnostics (warnings/info). Fatal errors fail compilation immediately.
    pub diagnostics: Vec<Diag>,
    /// Concise human-readable compilation summary.
    pub summary: String,
}

/// Converts a compiler [`AllocationReport`] into an untrusted [`mica_verify::RegAllocClaim`].
pub fn regalloc_claim_from_report(report: &AllocationReport) -> mica_verify::RegAllocClaim {
    mica_verify::RegAllocClaim {
        assignments: report.assignments.clone(),
        vgpr_allocated: report.vgpr.allocated_dwords,
        sgpr_allocated: report.sgpr.allocated_dwords,
        agpr_allocated: report.agpr.allocated_dwords,
        vgpr_peak_live: Some(report.vgpr.peak_live_dwords),
        sgpr_peak_live: Some(report.sgpr.peak_live_dwords),
        agpr_peak_live: Some(report.agpr.peak_live_dwords),
    }
}

/// Independently validates the register allocation triple stored inside a compiled
/// [`CompileArtifact`] (allowing inserted pure `s_nop` hazard padding in `physical_program`).
pub fn validate_compiled_regalloc(
    artifact: &CompileArtifact,
) -> Result<mica_verify::RegAllocValidationReport, String> {
    let virtual_prog = artifact.pre_regalloc_program.as_ref().ok_or_else(|| {
        "CompileArtifact does not contain `pre_regalloc_program` for register allocation validation"
            .to_owned()
    })?;
    let claim = regalloc_claim_from_report(&artifact.manifest.allocation);
    Ok(mica_verify::validate_regalloc(
        virtual_prog,
        &artifact.physical_program,
        &claim,
        true,
    ))
}

/// Deserializes a [`CompileArtifact`] from JSON and validates its register allocation triple.
pub fn validate_compiled_regalloc_json(
    artifact_json: &str,
) -> Result<mica_verify::RegAllocValidationReport, String> {
    let artifact: CompileArtifact = serde_json::from_str(artifact_json)
        .map_err(|e| format!("invalid CompileArtifact JSON: {e}"))?;
    validate_compiled_regalloc(&artifact)
}

/// Compiles `program` through the deterministic CDNA pipeline.
///
/// Any fatal error (undefined label, register budget overflow, unsupported target op,
/// cross-wavefront LDS race, unresolved hazard, or uncovered wait count) fails explicitly
/// with structured [`Diag`] records.
pub fn compile_program(
    program: &Program,
    opts: CompileOptions,
) -> Result<CompileArtifact, Vec<Diag>> {
    let mut pass_times = BTreeMap::new();

    // 1. Validate initial CFG.
    let t0 = Instant::now();
    let snap0 = Snapshot::build(program.clone()).map_err(|e| {
        vec![Diag {
            severity: Severity::Error,
            kind: DiagKind::DataflowError,
            instr_index: None,
            byte_offset: None,
            line: None,
            instr_text: String::new(),
            message: e.message,
        }]
    })?;
    pass_times.insert("cfg_build".to_owned(), ms(t0));

    if opts.schedule {
        let options = CompileOptions {
            schedule: false,
            ..opts
        };
        let base = compile_program(program, options)?;
        let candidate = mica_passes::schedule::schedule(&snap0);
        if &candidate != program {
            if let Ok(optimized) = compile_program(&candidate, options) {
                let a = &base.manifest.allocation;
                let b = &optimized.manifest.allocation;
                if [(&a.vgpr, &b.vgpr), (&a.sgpr, &b.sgpr), (&a.agpr, &b.agpr)]
                    .iter()
                    .all(|(old, new)| {
                        new.allocated_dwords <= old.allocated_dwords
                            && new.peak_live_dwords <= old.peak_live_dwords
                    })
                {
                    return Ok(optimized);
                }
            }
        }
        return Ok(base);
    }

    // 2. Lower high-level wait directives to minimal exact `s_waitcnt`.
    let t1 = Instant::now();
    let waited_prog = lower_waits(&snap0).map_err(|d| vec![d])?;
    pass_times.insert("waitcnt_lower".to_owned(), ms(t1));

    // 3. Allocate aligned physical registers.
    let t2 = Instant::now();
    let snap1 = Snapshot::build(waited_prog).map_err(|e| {
        vec![Diag {
            severity: Severity::Error,
            kind: DiagKind::DataflowError,
            instr_index: None,
            byte_offset: None,
            line: None,
            instr_text: String::new(),
            message: e.message,
        }]
    })?;
    let (placed_prog, alloc_rep) = allocate_registers(&snap1).map_err(|d| vec![d])?;
    pass_times.insert("regalloc".to_owned(), ms(t2));

    // 3b. Independent register-allocation translation validation gate.
    let t_val = Instant::now();
    if opts.verify_regalloc {
        let claim = regalloc_claim_from_report(&alloc_rep);
        let val_rep = mica_verify::validate_regalloc(&snap1.program, &placed_prog, &claim, false);
        if !val_rep.violations.is_empty() {
            let errs: Vec<Diag> = val_rep
                .violations
                .into_iter()
                .map(|v| Diag {
                    severity: Severity::Error,
                    kind: DiagKind::DataflowError,
                    instr_index: v.instr_index,
                    byte_offset: None,
                    line: v
                        .instr_index
                        .and_then(|idx| snap1.program.instrs.get(idx))
                        .and_then(|ins| ins.source_line.map(|l| l as usize)),
                    instr_text: v
                        .instr_index
                        .and_then(|idx| placed_prog.instrs.get(idx))
                        .map(|ins| ins.render(&placed_prog.values).trim().to_owned())
                        .unwrap_or_default(),
                    message: format!("regalloc validation [{}]: {}", v.code, v.message),
                })
                .collect();
            return Err(errs);
        }
    }
    pass_times.insert("verify_regalloc".to_owned(), ms(t_val));
    let pre_regalloc_program = snap1.program;

    // 4. Insert minimal CDNA hardware hazard padding (never reordering instructions).
    let t3 = Instant::now();
    let snap2 = Snapshot::build(placed_prog).map_err(|e| {
        vec![Diag {
            severity: Severity::Error,
            kind: DiagKind::DataflowError,
            instr_index: None,
            byte_offset: None,
            line: None,
            instr_text: String::new(),
            message: e.message,
        }]
    })?;
    let (snap_final, hazards_inserted) = if opts.insert_hazards {
        let (padded_prog, inserted) = insert_hazards(&snap2);
        let built = Snapshot::build(padded_prog).map_err(|e| {
            vec![Diag {
                severity: Severity::Error,
                kind: DiagKind::DataflowError,
                instr_index: None,
                byte_offset: None,
                line: None,
                instr_text: String::new(),
                message: e.message,
            }]
        })?;
        (built, inserted)
    } else {
        (snap2, 0)
    };
    pass_times.insert("hazards".to_owned(), ms(t3));

    // 5. Static safety verification + occupancy budget check.
    let t4 = Instant::now();
    let mut diags = audit_program(&snap_final, opts.audit);
    if opts.insert_hazards {
        diags.extend(audit_hazards(&snap_final));
    }
    let final_prog = snap_final.program;

    if !(2..=16).contains(&final_prog.user_sgpr_count) {
        return Err(vec![Diag {
            severity: Severity::Error,
            kind: DiagKind::ResourceBudget,
            instr_index: None,
            byte_offset: None,
            line: None,
            instr_text: final_prog.name.clone(),
            message: format!(
                "user_sgpr_count ({}) must be within AMDHSA hardware range 2..=16",
                final_prog.user_sgpr_count
            ),
        }]);
    }

    let vgprs = alloc_rep.vgpr.allocated_dwords.max(1);
    let agprs = alloc_rep.agpr.allocated_dwords;
    let sgprs = alloc_rep
        .sgpr
        .allocated_dwords
        .max(final_prog.user_sgpr_count + 4);
    let max_sgprs = final_prog.target.spec().max_sgprs_per_wave;
    if sgprs > max_sgprs {
        return Err(vec![Diag {
            severity: Severity::Error,
            kind: DiagKind::ResourceBudget,
            instr_index: None,
            byte_offset: None,
            line: None,
            instr_text: final_prog.name.clone(),
            message: format!(
                "allocated SGPRs ({sgprs}) exceed {} hardware limit ({max_sgprs})",
                final_prog.target.name()
            ),
        }]);
    }

    let residency = final_prog
        .target
        .residency_with_sgprs(
            vgprs,
            agprs,
            final_prog.lds_bytes,
            final_prog.wgsize,
            sgprs + 6,
        )
        .map_err(|msg| {
            vec![Diag {
                severity: Severity::Error,
                kind: DiagKind::ResourceBudget,
                instr_index: None,
                byte_offset: None,
                line: None,
                instr_text: final_prog.name.clone(),
                message: msg,
            }]
        })?;
    pass_times.insert("static_checks".to_owned(), ms(t4));

    // 6. Render AMDHSA `.s` assembly.
    let t5 = Instant::now();
    let asm = render_amdhsa_asm(&final_prog, vgprs, agprs, sgprs);
    pass_times.insert("render_asm".to_owned(), ms(t5));

    // 7. Independent assembly wait verifier gate (reads rendered `.s` without sharing pass state).
    let t6 = Instant::now();
    if opts.verify_waits {
        diags.extend(verify_asm_waits(&asm, final_prog.target));
    }
    let mix = compute_ir_instruction_mix(&final_prog.instrs);
    pass_times.insert("verify_waits".to_owned(), ms(t6));

    // Fail compilation if any fatal Error diagnostic was produced.
    let errors: Vec<Diag> = diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .cloned()
        .collect();
    if !errors.is_empty() {
        return Err(errors);
    }

    let summary = format!(
        "{} ({}): {} instrs (mfma={}, vmem={}, dma={}, ds={}, wait={}, nop={}) | \
         vgpr={vgprs} agpr={agprs} sgpr={sgprs} lds={}B | {} WG/CU ({:.1}% occ, limiter={})",
        final_prog.name,
        final_prog.target.name(),
        mix.total,
        mix.mfma,
        mix.vmem_load + mix.vmem_store,
        mix.vmem_lds_dma,
        mix.ds_read + mix.ds_write,
        mix.waitcnt,
        mix.nop,
        final_prog.lds_bytes,
        residency.wgs_per_cu,
        residency.occupancy_pct,
        residency.limiter,
    );

    let manifest = KernelManifest {
        symbol: final_prog.name.clone(),
        target: final_prog.target,
        wgsize: final_prog.wgsize,
        lds_bytes: final_prog.lds_bytes,
        kernarg_bytes: final_prog.kernarg_size(),
        vgprs,
        agprs,
        sgprs,
        user_sgpr_count: final_prog.user_sgpr_count,
        workgroup_ids: final_prog.workgroup_ids,
        residency,
        allocation: alloc_rep,
        hazards_inserted,
        mix,
        pass_times_ms: pass_times,
    };

    Ok(CompileArtifact {
        asm,
        physical_program: final_prog,
        pre_regalloc_program: Some(pre_regalloc_program),
        manifest,
        diagnostics: diags,
        summary,
    })
}

fn render_amdhsa_asm(prog: &Program, vgprs: u32, agprs: u32, sgprs: u32) -> String {
    let mut s = String::with_capacity(prog.instrs.len().saturating_mul(44) + 1280);
    let name = &prog.name;
    let target = prog.target;
    let accum_offset = vgprs.div_ceil(4) * 4;
    let next_free_vgpr = if agprs > 0 {
        accum_offset + agprs
    } else {
        vgprs
    };
    let kernarg_size = prog.kernarg_size();
    let kernarg_align = prog.kernarg_align();

    let _ = writeln!(s, "\t.amdhsa_code_object_version 5");
    let _ = writeln!(s, "\t.amdgcn_target \"{}\"", target.triple());
    let _ = writeln!(s, "\t.text");
    let _ = writeln!(s, "\t.globl {name}");
    let _ = writeln!(s, "\t.p2align 8");
    let _ = writeln!(s, "\t.type {name},@function");
    let _ = writeln!(s, "{name}:");

    for ins in &prog.instrs {
        s.push_str(&ins.render(&prog.values));
        s.push('\n');
    }

    let _ = writeln!(s, ".Lfunc_end_{name}:");
    let _ = writeln!(s, "\t.size {name}, .Lfunc_end_{name}-{name}\n");

    // AMDHSA kernel descriptor block (.rodata).
    let _ = writeln!(s, "\t.rodata");
    let _ = writeln!(s, "\t.p2align 6");
    let _ = writeln!(s, "\t.amdhsa_kernel {name}");
    let _ = writeln!(s, "\t\t.amdhsa_group_segment_fixed_size {}", prog.lds_bytes);
    let _ = writeln!(s, "\t\t.amdhsa_private_segment_fixed_size 0");
    let _ = writeln!(s, "\t\t.amdhsa_kernarg_size {kernarg_size}");
    let _ = writeln!(s, "\t\t.amdhsa_user_sgpr_count {}", prog.user_sgpr_count);
    let _ = writeln!(s, "\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1");
    let _ = writeln!(
        s,
        "\t\t.amdhsa_system_sgpr_workgroup_id_x {}",
        u8::from(prog.workgroup_ids[0])
    );
    let _ = writeln!(
        s,
        "\t\t.amdhsa_system_sgpr_workgroup_id_y {}",
        u8::from(prog.workgroup_ids[1])
    );
    let _ = writeln!(
        s,
        "\t\t.amdhsa_system_sgpr_workgroup_id_z {}",
        u8::from(prog.workgroup_ids[2])
    );
    let _ = writeln!(s, "\t\t.amdhsa_system_vgpr_workitem_id 0");
    let _ = writeln!(s, "\t\t.amdhsa_accum_offset {accum_offset}");
    let _ = writeln!(s, "\t\t.amdhsa_next_free_vgpr {next_free_vgpr}");
    let _ = writeln!(s, "\t\t.amdhsa_next_free_sgpr {sgprs}");
    let _ = writeln!(s, "\t\t.amdhsa_ieee_mode 1");
    let _ = writeln!(s, "\t\t.amdhsa_dx10_clamp 1");
    let _ = writeln!(s, "\t.end_amdhsa_kernel\n");

    // AMDHSA Code Object v5 YAML metadata block.
    let _ = writeln!(s, "\t.amdgpu_metadata");
    let _ = writeln!(s, "---");
    let _ = writeln!(s, "amdhsa.version:\n  - 1\n  - 2");
    let _ = writeln!(s, "amdhsa.target: '{}'", target.triple());
    let _ = writeln!(s, "amdhsa.kernels:");
    let _ = writeln!(s, "  - .name: '{name}'");
    let _ = writeln!(s, "    .symbol: '{name}.kd'");
    let _ = writeln!(s, "    .kernarg_segment_size: {kernarg_size}");
    let _ = writeln!(s, "    .kernarg_segment_align: {kernarg_align}");
    let _ = writeln!(s, "    .group_segment_fixed_size: {}", prog.lds_bytes);
    let _ = writeln!(s, "    .private_segment_fixed_size: 0");
    let _ = writeln!(s, "    .wavefront_size: 64");
    let _ = writeln!(s, "    .sgpr_count: {sgprs}");
    let _ = writeln!(s, "    .vgpr_count: {next_free_vgpr}");
    let _ = writeln!(s, "    .agpr_count: {agprs}");
    let _ = writeln!(s, "    .max_flat_workgroup_size: {}", prog.wgsize);
    if !prog.args.is_empty() {
        let _ = writeln!(s, "    .args:");
        for arg in &prog.args {
            // LLVM YAML interprets bare argument names such as y and n as booleans.
            let _ = writeln!(s, "      - .name: arg_{}", arg.name);
            let _ = writeln!(s, "        .value_kind: {}", arg.kind);
            if arg.kind == "global_buffer" {
                let _ = writeln!(s, "        .address_space: global");
            }
            let _ = writeln!(s, "        .size: {}", arg.size);
            let _ = writeln!(s, "        .offset: {}", arg.offset);
        }
    }
    let _ = writeln!(s, "...");
    let _ = writeln!(s, "\t.end_amdgpu_metadata");
    s
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use mica_ir::{Instr, Operand, RegFile, ValId, ValueDef};

    #[test]
    fn compile_populates_pre_regalloc_and_validates_compiled_artifact() {
        let prog = Program {
            name: "verify_pipe".into(),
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
                    "v_add_u32",
                    vec![Operand::Virt(ValId(1))],
                    vec![Operand::Virt(ValId(0)), Operand::Int(1)],
                    vec![],
                ),
                Instr::op("s_endpgm", vec![], vec![], vec![]),
            ],
            user_sgpr_count: 2,
            workgroup_ids: [false, false, false],
        };
        let mut artifact = compile_program(&prog, CompileOptions::default()).expect("compile ok");
        assert!(artifact.pre_regalloc_program.is_some());
        assert!(artifact
            .manifest
            .pass_times_ms
            .contains_key("verify_regalloc"));

        let json = serde_json::to_string(&artifact).unwrap();
        let rep = validate_compiled_regalloc_json(&json).unwrap();
        assert_eq!(rep.status, "CHECKED");
        assert!(rep.violations.is_empty());

        // Mutating a physical operand in the artifact must be caught.
        artifact.physical_program.instrs[0].dsts[0] = Operand::Phys {
            file: RegFile::V,
            start: 42,
            count: 1,
        };
        let bad_json = serde_json::to_string(&artifact).unwrap();
        let bad_rep = validate_compiled_regalloc_json(&bad_json).unwrap();
        assert_eq!(bad_rep.status, "FAILED");
        assert!(bad_rep
            .violations
            .iter()
            .any(|v| v.code == "OPERAND_REWRITE_MISMATCH"));
    }
}
