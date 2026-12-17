//! High-level static kernel auditor combining ELF64 inspection, binary decoding,
//! independent CFG waitcnt checking, CDNA manual wait-state hazards, 32-bit address
//! wraparound linting, register-spill detection, and static instruction-mix profiling.

use cdna_ir::Diag;
use cdna_isa::{
    asm::{parse_asm, AsmItem},
    decode_stream_for_target, lookup_op, OpClass, Residency, Target,
};
use cdna_passes::{
    checks::{audit_asm_static, StaticAuditOptions},
    hazards::audit_asm_hazards,
    waitcnt::verify_asm_waits,
};
use serde::{Deserialize, Serialize};

use crate::elf::{read_code_object, unbundle_offload, KernelDescInfo};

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
    /// Whether native binary decoding succeeded (or assembly text was provided directly).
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
    findings.extend(audit_asm_hazards(asm_text));
    findings.extend(audit_asm_static(
        asm_text,
        target,
        StaticAuditOptions::default(),
    ));

    AuditReport {
        kernel: kernel_name.to_owned(),
        target,
        descriptor: None,
        residency: None,
        mix,
        decoded_ok: true,
        decode_note: None,
        findings,
    }
}

/// Audits every kernel inside an ELF64 AMDGPU `.co` code object (or offload bundle).
///
/// Always extracts descriptor resources and residency; decodes machine code via the native
/// reversible CDNA codec and runs full CFG waitcnt, hazard, spill, and 4 GiB overflow audits.
pub fn audit_code_object(
    raw_bytes: &[u8],
    target_hint: Option<Target>,
) -> Result<Vec<AuditReport>, String> {
    let elf_bytes = if let Some(t) = target_hint {
        unbundle_offload(raw_bytes, t).map_err(|e| e.0)?
    } else {
        raw_bytes.to_vec()
    };
    let obj = read_code_object(&elf_bytes).map_err(|e| e.0)?;
    let mut reports = Vec::with_capacity(obj.kernels.len());

    for k in &obj.kernels {
        let wgsize = k
            .metadata
            .as_ref()
            .and_then(|m| m.get(".max_flat_workgroup_size"))
            .and_then(|v| v.as_u64())
            .map(|v| (v as u32).clamp(64, 1024))
            .unwrap_or(256);

        let residency = k.descriptor.as_ref().and_then(|d| {
            obj.target
                .residency(d.vgpr_split, d.agpr_count, d.lds_bytes, wgsize)
                .ok()
        });

        match decode_stream_for_target(&k.code_bytes, obj.target) {
            Ok(words) => {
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
        match lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class) {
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
    mix
}
