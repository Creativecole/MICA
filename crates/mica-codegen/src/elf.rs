//! Native AMDGPU ELF64 code-object (`.co`) emitter and external LLVM/LLD driver.
//!
//! Emits a self-contained `ET_DYN` `EM_AMDGPU` ELF64 file containing:
//! - `.text`: 256-byte aligned CDNA machine code with resolved PC-relative branches
//! - `.rodata`: 64-byte AMDHSA Kernel Descriptor (`<symbol>.kd`)
//! - `.note`: `NT_AMDGPU_METADATA` (type 32) encoded in canonical MessagePack v1.2
//! - `.symtab`, `.strtab`, `.shstrtab`

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::Command;

use mica_audit::{encode_msgpack, MpValue};
use mica_isa::{
    asm::{parse_asm, AsmItem, ParsedInstruction, ParsedOperand},
    Target,
};

use crate::pipeline::CompileArtifact;

const EM_AMDGPU: u16 = 224;
const ET_DYN: u16 = 3;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_NOTE: u32 = 7;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const NT_AMDGPU_METADATA: u32 = 32;

/// Encodes a compiled kernel directly into an AMDGPU ELF64 `.co` byte vector using the
/// native reversible CDNA codec (zero external assembler dependencies).
pub fn emit_code_object(artifact: &CompileArtifact) -> Result<Vec<u8>, String> {
    let code = assemble_text_body_for_target(&artifact.asm, artifact.manifest.target)?;
    let m = &artifact.manifest;

    // Virtual address layout: .text at 0x100 (256-byte aligned), .rodata at next 64B boundary.
    let text_vaddr: u64 = 0x100;
    let text_padded_len = align_up(code.len().max(4), 64);
    let rodata_vaddr: u64 = text_vaddr + text_padded_len as u64;
    let entry_offset: i64 = (text_vaddr as i64) - (rodata_vaddr as i64);

    let mut kd = build_kernel_descriptor(
        m.lds_bytes,
        entry_offset,
        m.vgprs,
        m.agprs,
        m.sgprs,
        m.user_sgpr_count,
        m.workgroup_ids,
    );
    kd[8..12].copy_from_slice(&m.kernarg_bytes.to_le_bytes());
    let note_bytes = build_amdgpu_metadata_note(artifact);

    // String tables
    let mut shstrtab = vec![0u8];
    let sh_text_name = push_cstr(&mut shstrtab, ".text");
    let sh_rodata_name = push_cstr(&mut shstrtab, ".rodata");
    let sh_note_name = push_cstr(&mut shstrtab, ".note");
    let sh_symtab_name = push_cstr(&mut shstrtab, ".symtab");
    let sh_strtab_name = push_cstr(&mut shstrtab, ".strtab");
    let sh_shstrtab_name = push_cstr(&mut shstrtab, ".shstrtab");

    let mut strtab = vec![0u8];
    let sym_func_name = push_cstr(&mut strtab, &m.symbol);
    let sym_kd_name = push_cstr(&mut strtab, &format!("{}.kd", m.symbol));

    // Symbol table: [null, <symbol> (STT_FUNC in .text=1), <symbol>.kd (STT_OBJECT in .rodata=2)]
    let mut symtab = Vec::with_capacity(24 * 3);
    symtab.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    push_elf64_sym(
        &mut symtab,
        sym_func_name,
        (1 << 4) | 2,
        1,
        text_vaddr,
        code.len() as u64,
    );
    push_elf64_sym(&mut symtab, sym_kd_name, (1 << 4) | 1, 2, rodata_vaddr, 64);

    // File layout: ELF64 header (64B) -> .text (at 0x100) -> .rodata -> .note -> .symtab -> .strtab -> .shstrtab -> SHT
    let mut out = vec![0u8; 0x100];
    let text_off = out.len() as u64;
    out.extend_from_slice(&code);
    pad_to(&mut out, 64);

    let rodata_off = out.len() as u64;
    out.extend_from_slice(&kd);
    pad_to(&mut out, 8);

    let note_off = out.len() as u64;
    out.extend_from_slice(&note_bytes);
    pad_to(&mut out, 8);

    // Map headers, code, descriptor and metadata at identical file/virtual offsets.
    // PT_NOTE also exposes the AMDHSA metadata to segment-based readers.
    let mapped_size = out.len() as u64;
    let mut phdrs = Vec::new();
    for (kind, flags, offset, size, align) in [
        (1u32, 5u32, 0u64, mapped_size, 4096u64), // PT_LOAD, PF_R | PF_X
        (4, 4, note_off, note_bytes.len() as u64, 4), // PT_NOTE, PF_R
    ] {
        phdrs.extend_from_slice(&kind.to_le_bytes());
        phdrs.extend_from_slice(&flags.to_le_bytes());
        for field in [offset, offset, offset, size, size, align] {
            phdrs.extend_from_slice(&field.to_le_bytes());
        }
    }
    out[64..64 + phdrs.len()].copy_from_slice(&phdrs);

    let symtab_off = out.len() as u64;
    out.extend_from_slice(&symtab);
    pad_to(&mut out, 8);

    let strtab_off = out.len() as u64;
    out.extend_from_slice(&strtab);
    pad_to(&mut out, 8);

    let shstrtab_off = out.len() as u64;
    out.extend_from_slice(&shstrtab);
    pad_to(&mut out, 8);

    let shoff = out.len() as u64;
    // 7 section headers: null, .text, .rodata, .note, .symtab, .strtab, .shstrtab
    out.extend_from_slice(&[0u8; 64]); // 0: SHT_NULL
    push_shdr(
        &mut out,
        sh_text_name,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        text_vaddr,
        text_off,
        code.len() as u64,
        0,
        0,
        256,
        0,
    );
    push_shdr(
        &mut out,
        sh_rodata_name,
        SHT_PROGBITS,
        SHF_ALLOC,
        rodata_vaddr,
        rodata_off,
        64,
        0,
        0,
        64,
        0,
    );
    push_shdr(
        &mut out,
        sh_note_name,
        SHT_NOTE,
        SHF_ALLOC,
        note_off,
        note_off,
        note_bytes.len() as u64,
        0,
        0,
        4,
        0,
    );
    push_shdr(
        &mut out,
        sh_symtab_name,
        SHT_SYMTAB,
        0,
        0,
        symtab_off,
        symtab.len() as u64,
        5,
        1,
        8,
        24,
    );
    push_shdr(
        &mut out,
        sh_strtab_name,
        SHT_STRTAB,
        0,
        0,
        strtab_off,
        strtab.len() as u64,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        &mut out,
        sh_shstrtab_name,
        SHT_STRTAB,
        0,
        0,
        shstrtab_off,
        shstrtab.len() as u64,
        0,
        0,
        1,
        0,
    );

    // Patch ELF64 header at offset 0.
    let mut ehdr = [0u8; 64];
    ehdr[0..4].copy_from_slice(b"\x7fELF");
    ehdr[4] = 2; // ELFCLASS64
    ehdr[5] = 1; // ELFDATA2LSB
    ehdr[6] = 1; // EV_CURRENT
    ehdr[7] = 64; // ELFOSABI_AMDGPU_HSA
    ehdr[8] = 3; // ELFABIVERSION_AMDGPU_HSA_V5
    ehdr[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
    ehdr[18..20].copy_from_slice(&EM_AMDGPU.to_le_bytes());
    ehdr[20..24].copy_from_slice(&1u32.to_le_bytes());
    ehdr[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    ehdr[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    ehdr[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum
    ehdr[40..48].copy_from_slice(&shoff.to_le_bytes());
    ehdr[48..52].copy_from_slice(&m.target.elf_flags().to_le_bytes());
    ehdr[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    ehdr[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    ehdr[60..62].copy_from_slice(&7u16.to_le_bytes()); // e_shnum
    ehdr[62..64].copy_from_slice(&6u16.to_le_bytes()); // e_shstrndx
    out[0..64].copy_from_slice(&ehdr);

    Ok(out)
}

/// Assembles `.s` via an external ROCm/LLVM toolchain (`clang` or `llvm-mc` + `ld.lld`)
/// when targeting full ISA coverage on a ROCm host.
pub fn assemble_external(
    asm_path: &Path,
    out_co_path: &Path,
    target: mica_isa::Target,
) -> Result<(), String> {
    // Reserve a scratch file without overwriting a caller's existing object.
    let obj_path = out_co_path.with_extension("mica.tmp.o");
    std::fs::File::create_new(&obj_path)
        .map_err(|e| format!("cannot reserve temporary object: {e}"))?;
    let result = assemble_and_link(asm_path, out_co_path, target, &obj_path);
    let _ = std::fs::remove_file(obj_path);
    result
}

// The assembler triple changed independently of the AMDHSA target ID
// embedded in .amdgcn_target, ELF metadata and offload bundles.
fn assembler_triple(target: Target, banner: &str) -> &'static str {
    let major = banner
        .split_once("LLVM version ")
        .and_then(|(_, version)| version.split('.').next()?.parse::<u32>().ok());
    match (major, target) {
        (Some(24..), Target::Gfx942) => "amdgpu9.42-amd-amdhsa",
        (Some(24..), Target::Gfx950) => "amdgpu9.50-amd-amdhsa",
        _ => "amdgcn-amd-amdhsa",
    }
}

fn assemble_and_link(
    asm_path: &Path,
    out_co_path: &Path,
    target: mica_isa::Target,
    obj_path: &Path,
) -> Result<(), String> {
    // An explicit directory selects the entire toolchain, even when a host
    // clang on PATH also supports AMDGPU.
    let bin = std::env::var_os("MICA_LLVM_BIN").filter(|v| !v.is_empty());
    let tool = |name: &str| match &bin {
        Some(dir) => Path::new(dir).join(name),
        None => name.into(),
    };
    let cpu = format!("-mcpu={}", target.name());
    let assembled = bin.is_none()
        && Command::new("clang")
            .args([
                "-x",
                "assembler",
                "-target",
                "amdgcn-amd-amdhsa",
                &cpu,
                "-c",
            ])
            .arg(asm_path)
            .arg("-o")
            .arg(obj_path)
            .output()
            .is_ok_and(|o| o.status.success());

    if !assembled {
        let mc = tool("llvm-mc");
        let version = Command::new(&mc)
            .arg("--version")
            .output()
            .map_err(|e| format!("failed to invoke llvm-mc: {e}"))?;
        if !version.status.success() {
            return Err("llvm-mc --version failed".into());
        }
        let triple = assembler_triple(target, &String::from_utf8_lossy(&version.stdout));
        let result = Command::new(mc)
            .args([&format!("-triple={triple}"), &cpu, "-filetype=obj"])
            .arg(asm_path)
            .arg("-o")
            .arg(obj_path)
            .output()
            .map_err(|e| format!("failed to invoke llvm-mc: {e}"))?;
        if !result.status.success() {
            return Err(format!(
                "llvm-mc failed: {}",
                String::from_utf8_lossy(&result.stderr)
            ));
        }
    }

    let link = Command::new(tool(if cfg!(windows) {
        "ld.lld.exe"
    } else {
        "ld.lld"
    }))
    .arg("-shared")
    .arg(obj_path)
    .arg("-o")
    .arg(out_co_path)
    .output()
    .map_err(|e| format!("failed to invoke ld.lld: {e}"))?;
    if !link.status.success() {
        return Err(format!(
            "ld.lld failed: {}",
            String::from_utf8_lossy(&link.stderr)
        ));
    }
    Ok(())
}

pub(crate) fn assemble_text_body_for_target(asm: &str, target: Target) -> Result<Vec<u8>, String> {
    let items = parse_asm(asm).map_err(|e| e.to_string())?;
    let mut instrs: Vec<ParsedInstruction> = Vec::new();
    let mut label_to_idx: HashMap<String, usize> = HashMap::new();
    for item in items {
        match item {
            AsmItem::Label { name, .. } => {
                label_to_idx.insert(name, instrs.len());
            }
            AsmItem::Instruction(ins) => instrs.push(ins),
            AsmItem::Directive { .. } => {}
        }
    }

    // Pass 1: measure instruction byte offsets.
    let mut offsets = Vec::with_capacity(instrs.len() + 1);
    let mut cur = 0usize;
    for ins in &instrs {
        offsets.push(cur);
        let probe = mica_isa::encode_instruction_for_target(ins, Some(0), target)
            .map_err(|e| format!("at +{cur:#x} ({}): {e}", ins.mnemonic))?;
        cur += probe.len();
    }
    offsets.push(cur);

    // Pass 2: encode with exact PC-relative branch offsets.
    let mut out = Vec::with_capacity(cur);
    for (i, ins) in instrs.iter().enumerate() {
        let rel = if ins.mnemonic.starts_with("s_branch") || ins.mnemonic.starts_with("s_cbranch_")
        {
            if let Some(ParsedOperand::Symbol(lbl)) = ins.operands.first() {
                let &target_idx = label_to_idx
                    .get(lbl)
                    .ok_or_else(|| format!("undefined branch label '{lbl}'"))?;
                let delta_bytes = (offsets[target_idx] as isize) - ((offsets[i] + 4) as isize);
                Some(
                    i16::try_from(delta_bytes / 4)
                        .map_err(|_| format!("branch to '{lbl}' out of range"))?,
                )
            } else if let Some(ParsedOperand::Int(n)) = ins.operands.first() {
                Some(i16::try_from(*n).map_err(|_| "branch displacement out of range")?)
            } else {
                return Err("missing or invalid branch target".into());
            }
        } else {
            None
        };
        let enc =
            mica_isa::encode_instruction_for_target(ins, rel, target).map_err(|e| e.to_string())?;
        out.extend_from_slice(&enc);
    }
    Ok(out)
}

fn build_kernel_descriptor(
    lds_bytes: u32,
    entry_offset: i64,
    vgprs: u32,
    agprs: u32,
    sgprs: u32,
    user_sgprs: u32,
    wgids: [bool; 3],
) -> [u8; 64] {
    let mut kd = [0u8; 64];
    kd[0..4].copy_from_slice(&lds_bytes.to_le_bytes());
    kd[16..24].copy_from_slice(&entry_offset.to_le_bytes());

    let accum_offset = vgprs.max(1).div_ceil(4) * 4;
    let total_unified = if agprs > 0 {
        (accum_offset + agprs).div_ceil(8) * 8
    } else {
        vgprs.max(1).div_ceil(8) * 8
    };
    let vgpr_gran = (total_unified / 8).saturating_sub(1) & 0x3F;
    let accum_gran = (accum_offset / 4).saturating_sub(1) & 0x3F;
    // Match LLVM default reservations for VCC, flat scratch and XNACK.
    let sgpr_gran = ((sgprs + 6).div_ceil(8)).saturating_sub(1) & 0x0F;

    let rsrc3: u32 = accum_gran;
    let rsrc1: u32 = vgpr_gran | (sgpr_gran << 6) | (0xC << 16) | (1 << 21) | (1 << 23);
    let rsrc2: u32 = ((user_sgprs & 0x1F) << 1)
        | (u32::from(wgids[0]) << 7)
        | (u32::from(wgids[1]) << 8)
        | (u32::from(wgids[2]) << 9);
    let props: u16 = 1 << 3; // ENABLE_SGPR_KERNARG_SEGMENT_PTR

    kd[44..48].copy_from_slice(&rsrc3.to_le_bytes());
    kd[48..52].copy_from_slice(&rsrc1.to_le_bytes());
    kd[52..56].copy_from_slice(&rsrc2.to_le_bytes());
    kd[56..58].copy_from_slice(&props.to_le_bytes());
    kd
}

fn build_amdgpu_metadata_note(artifact: &CompileArtifact) -> Vec<u8> {
    let m = &artifact.manifest;
    let mut kmap = BTreeMap::new();
    kmap.insert(".name".to_owned(), MpValue::Str(m.symbol.clone()));
    kmap.insert(
        ".symbol".to_owned(),
        MpValue::Str(format!("{}.kd", m.symbol)),
    );
    kmap.insert(
        ".kernarg_segment_size".to_owned(),
        MpValue::UInt(u64::from(m.kernarg_bytes)),
    );
    kmap.insert(".kernarg_segment_align".to_owned(), MpValue::UInt(8));
    kmap.insert(
        ".group_segment_fixed_size".to_owned(),
        MpValue::UInt(u64::from(m.lds_bytes)),
    );
    kmap.insert(".private_segment_fixed_size".to_owned(), MpValue::UInt(0));
    kmap.insert(".wavefront_size".to_owned(), MpValue::UInt(64));
    kmap.insert(".sgpr_count".to_owned(), MpValue::UInt(u64::from(m.sgprs)));
    let unified = if m.agprs == 0 {
        m.vgprs
    } else {
        m.vgprs.max(1).next_multiple_of(4) + m.agprs
    };
    kmap.insert(".vgpr_count".to_owned(), MpValue::UInt(u64::from(unified)));
    kmap.insert(".agpr_count".to_owned(), MpValue::UInt(u64::from(m.agprs)));
    kmap.insert(
        ".max_flat_workgroup_size".to_owned(),
        MpValue::UInt(u64::from(m.wgsize)),
    );

    let args = artifact
        .physical_program
        .args
        .iter()
        .map(|arg| {
            let mut fields = BTreeMap::from([
                (
                    ".name".to_owned(),
                    MpValue::Str(format!("arg_{}", arg.name)),
                ),
                (".value_kind".to_owned(), MpValue::Str(arg.kind.clone())),
                (".size".to_owned(), MpValue::UInt(u64::from(arg.size))),
                (".offset".to_owned(), MpValue::UInt(u64::from(arg.offset))),
            ]);
            if arg.kind == "global_buffer" {
                fields.insert(".address_space".to_owned(), MpValue::Str("global".into()));
            }
            MpValue::Map(fields)
        })
        .collect();
    kmap.insert(".args".into(), MpValue::Array(args));
    let mut root = BTreeMap::new();
    root.insert(
        "amdhsa.target".into(),
        MpValue::Str(m.target.triple().into()),
    );
    root.insert(
        "amdhsa.version".to_owned(),
        MpValue::Array(vec![MpValue::UInt(1), MpValue::UInt(2)]),
    );
    root.insert(
        "amdhsa.kernels".to_owned(),
        MpValue::Array(vec![MpValue::Map(kmap)]),
    );

    let payload = encode_msgpack(&MpValue::Map(root));
    let name = b"AMDGPU\0";
    let mut note = Vec::new();
    note.extend_from_slice(&(name.len() as u32).to_le_bytes());
    note.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    note.extend_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
    note.extend_from_slice(name);
    pad_to(&mut note, 4);
    note.extend_from_slice(&payload);
    pad_to(&mut note, 4);
    note
}

fn push_cstr(tab: &mut Vec<u8>, s: &str) -> u32 {
    let off = tab.len() as u32;
    tab.extend_from_slice(s.as_bytes());
    tab.push(0);
    off
}

fn push_elf64_sym(out: &mut Vec<u8>, name: u32, info: u8, shndx: u16, value: u64, size: u64) {
    out.extend_from_slice(&name.to_le_bytes());
    out.push(info);
    out.push(0);
    out.extend_from_slice(&shndx.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn push_shdr(
    out: &mut Vec<u8>,
    name: u32,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
) {
    out.extend_from_slice(&name.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&addr.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&link.to_le_bytes());
    out.extend_from_slice(&info.to_le_bytes());
    out.extend_from_slice(&align.to_le_bytes());
    out.extend_from_slice(&entsize.to_le_bytes());
}

const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let target = align_up(buf.len(), align);
    buf.resize(target, 0);
}
