//! High-level static kernel auditor combining ELF64 inspection, binary decoding,
//! independent CFG waitcnt checking, CDNA manual wait-state hazards, 32-bit address
//! wraparound linting, register-spill detection, and static instruction-mix profiling.

use mica_ir::Diag;
use mica_isa::{
    asm::{parse_asm, AsmItem},
    decode_stream_for_target, lookup_op, OpClass, Residency, Target,
};
use mica_passes::{
    checks::{audit_asm_static, StaticAuditOptions},
    hazards::audit_asm_hazards_for_target,
    waitcnt::verify_asm_waits,
};
use serde::{Deserialize, Serialize};

use crate::elf::{read_code_object, KernelDescInfo};

/// Instruction mix breakdown for static performance and roofline diagnosis.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionMix {
    /// Total parsed/decoded instructions.
    pub total: usize,
    /// Matrix FMA instructions (`v_mfma_*`).
    pub mfma: usize,
    /// Vector ALU instructions.
    pub valu: usize,
    /// Scalar ALU instructions.
    pub salu: usize,
    /// Scalar memory loads (`s_load_*`).
    pub smem: usize,
    /// Vector memory loads (excluding LDS DMA and scratch).
    pub vmem_load: usize,
    /// Vector memory stores and atomics.
    pub vmem_store: usize,
    /// Direct VMEM-to-LDS DMA transfers (`buffer_load_* ... lds`).
    pub vmem_lds_dma: usize,
    /// Scratch loads/stores (register spilling).
    pub scratch: usize,
    /// LDS reads (`ds_read*`).
    pub ds_read: usize,
    /// LDS writes (`ds_write*`).
    pub ds_write: usize,
    /// Explicit `s_waitcnt` instructions.
    pub waitcnt: usize,
    /// Workgroup barriers (`s_barrier`).
    pub barrier: usize,
    /// Explicit wait-state padding (`s_nop`).
    pub nop: usize,
    /// Control-flow branches.
    pub branch: usize,
    /// Unrecognized / other mnemonics.
    pub other: usize,
}

/// Complete audit report for one kernel (from `.s` assembly or ELF64 `.co` binary).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Kernel symbol name.
    pub kernel: String,
    /// Target architecture.
    pub target: Target,
    /// Decoded 64-byte descriptor fields (when audited from `.co`).
    pub descriptor: Option<KernelDescInfo>,
    /// Computed occupancy/residency (when descriptor & workgroup size are known).
    pub residency: Option<Residency>,
    /// Static instruction mix.
    pub mix: InstructionMix,
    /// Whether instruction decoding and control-flow recovery completed.
    pub decoded_ok: bool,
    /// Optional note explaining partial decode refusal.
    pub decode_note: Option<String>,
    /// All static findings (`WaitCount`, `Hazard`, `AddrOverflow32`, `TruncatingCvt`, `RegisterSpill`, etc.).
    pub findings: Vec<Diag>,
}

/// Audits a single AMDGCN `.s` assembly or `llvm-objdump -d` disassembly string.
pub fn audit_asm(asm_text: &str, target: Target, kernel_name: &str) -> AuditReport {
    let mix = compute_instruction_mix(asm_text);
    let mut findings = verify_asm_waits(asm_text, target);
    findings.extend(audit_asm_hazards_for_target(asm_text, target));
    findings.extend(audit_asm_static(
        asm_text,
        target,
        StaticAuditOptions::default(),
    ));

    let decode_note = findings
        .iter()
        .find(|d| d.kind == mica_ir::DiagKind::DataflowError)
        .map(|d| d.message.clone())
        .or_else(|| {
            parse_asm(asm_text)
                .ok()?
                .into_iter()
                .find_map(|item| match item {
                    AsmItem::Instruction(ins)
                        if lookup_op(&ins.mnemonic, ins.has_lds_mod()).is_none() =>
                    {
                        Some(format!(
                            "line {}: unknown instruction {}",
                            ins.line, ins.mnemonic
                        ))
                    }
                    _ => None,
                })
        });
    AuditReport {
        kernel: kernel_name.to_owned(),
        target,
        descriptor: None,
        residency: None,
        mix,
        decoded_ok: decode_note.is_none(),
        decode_note,
        findings,
    }
}

/// Audits every kernel inside an ELF64 AMDGPU `.co` code object (or offload bundle).
///
/// Estimates residency when descriptor and workgroup metadata are present. Uses the native
/// reversible CDNA codec and runs full CFG waitcnt, hazard, spill, and 4 GiB overflow audits.
pub fn audit_code_object(
    raw_bytes: &[u8],
    target_hint: Option<Target>,
) -> Result<Vec<AuditReport>, String> {
    let (image, _) =
        crate::bundle::select_bundle_slice(raw_bytes, target_hint).map_err(|err| err.0)?;
    let obj = read_code_object(image).map_err(|e| e.0)?;
    let mut reports = Vec::with_capacity(obj.kernels.len());

    for k in &obj.kernels {
        let wgsize = k
            .metadata
            .as_ref()
            .and_then(|m| m.get(".max_flat_workgroup_size"))
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok());

        let residency = k.descriptor.as_ref().and_then(|d| {
            obj.target
                .residency_with_sgprs(
                    d.vgpr_split,
                    d.agpr_count,
                    d.lds_bytes,
                    wgsize?,
                    d.allocated_sgprs,
                )
                .ok()
        });

        match decode_stream_for_target(&k.code_bytes, obj.target) {
            Ok(mut words) => {
                let mut entry = 0;
                if words.iter().any(|w| w.text.contains(".Lffffffff")) {
                    if let Some((code, start)) = crate::elf::enclosing_text(image, k) {
                        if let Ok(full) = decode_stream_for_target(code, obj.target) {
                            words = full;
                            entry = start;
                        }
                    }
                }
                // Reconstruct label-annotated assembly text with byte offsets preserved.
                let mut targets = std::collections::BTreeSet::new();
                for w in &words {
                    if let Some(lbl) = w
                        .text
                        .split_whitespace()
                        .last()
                        .filter(|s| s.starts_with(".L"))
                    {
                        targets.insert(lbl.to_owned());
                    }
                }
                let mut asm = String::new();
                if entry != 0 {
                    targets.insert(format!(".L{entry:x}"));
                    asm.push_str(&format!("s_branch .L{entry:x}\n"));
                }
                for w in &words {
                    let lbl = format!(".L{:x}", w.offset);
                    if targets.contains(&lbl) {
                        asm.push_str(&format!("{lbl}:\n"));
                    }
                    asm.push_str(&format!("\t{} // {:08x}:\n", w.text, w.offset));
                }
                let mut rep = audit_asm(&asm, obj.target, &k.name);
                rep.descriptor = k.descriptor.clone();
                rep.residency = residency;
                reports.push(rep);
            }
            Err(err) => {
                reports.push(AuditReport {
                    kernel: k.name.clone(),
                    target: obj.target,
                    descriptor: k.descriptor.clone(),
                    residency,
                    mix: InstructionMix::default(),
                    decoded_ok: false,
                    decode_note: Some(format!(
                        "native codec stopped ({err}); pass `llvm-objdump -d --mcpu={}` text to `audit_asm` for full ISA coverage",
                        obj.target.name()
                    )),
                    findings: Vec::new(),
                });
            }
        }
    }

    Ok(reports)
}

/// Computes static instruction mix directly from IR instructions without rendering or reparsing `.s`.
pub fn compute_ir_instruction_mix(instrs: &[mica_ir::Instr]) -> InstructionMix {
    let mut mix = InstructionMix::default();
    for ins in instrs {
        if ins.is_label() || ins.wait_directive.is_some() {
            continue;
        }
        mix.total += 1;
        classify_mix_op(&mut mix, &ins.mnemonic, ins.has_lds_mod());
    }
    mix
}

fn classify_mix_op(mix: &mut InstructionMix, mnemonic: &str, has_lds: bool) {
    match lookup_op(mnemonic, has_lds).map(|o| o.class) {
        Some(OpClass::Mfma) => mix.mfma += 1,
        Some(OpClass::Valu) => mix.valu += 1,
        Some(OpClass::Salu | OpClass::Clock) => mix.salu += 1,
        Some(OpClass::Smem) => mix.smem += 1,
        Some(OpClass::VmemLoad) => mix.vmem_load += 1,
        Some(OpClass::VmemStore) => mix.vmem_store += 1,
        Some(OpClass::VmemLdsDma) => mix.vmem_lds_dma += 1,
        Some(OpClass::ScratchLoad | OpClass::ScratchStore) => mix.scratch += 1,
        Some(OpClass::DsRead) => mix.ds_read += 1,
        Some(OpClass::DsWrite) => mix.ds_write += 1,
        Some(OpClass::Wait) => mix.waitcnt += 1,
        Some(OpClass::Barrier) => mix.barrier += 1,
        Some(OpClass::Nop) => mix.nop += 1,
        Some(OpClass::Branch | OpClass::Endpgm) => mix.branch += 1,
        None => mix.other += 1,
    }
}

fn compute_instruction_mix(asm_text: &str) -> InstructionMix {
    let mut mix = InstructionMix::default();
    let Ok(items) = parse_asm(asm_text) else {
        return mix;
    };
    for item in items {
        let AsmItem::Instruction(ins) = item else {
            continue;
        };
        mix.total += 1;
        classify_mix_op(&mut mix, &ins.mnemonic, ins.has_lds_mod());
    }
    mix
}
