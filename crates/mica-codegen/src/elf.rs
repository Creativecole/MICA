//! Native AMDGPU ELF64 code-object (`.co`) emitter and external LLVM/LLD driver.
//!
//! Emits a self-contained `ET_DYN` `EM_AMDGPU` ELF64 shared object matching `ld.lld -shared`:
//! - `PT_PHDR`, separated `R` / `RX` / `RW` `PT_LOAD` segments, `PT_DYNAMIC`, and `PT_NOTE`
//! - `.note`: `NT_AMDGPU_METADATA` (type 32) encoded in canonical MessagePack v1.2
//! - `.dynsym`, `.hash`, `.dynstr`, `.dynamic`: standard dynamic symbol resolution
//! - `.rodata`: 64-byte AMDHSA Kernel Descriptor (`<symbol>.kd`)
//! - `.text`: 256-byte aligned CDNA machine code + 256-byte `s_code_end` SQC prefetch guard
//! - `.symtab`, `.strtab`, `.shstrtab`

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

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
const SHT_HASH: u32 = 5;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOTE: u32 = 7;
const SHT_DYNSYM: u32 = 11;
const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_NOTE: u32 = 4;
const PT_PHDR: u32 = 6;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;
const STV_DEFAULT: u8 = 0;
const STV_PROTECTED: u8 = 3;
const NT_AMDGPU_METADATA: u32 = 32;
const PAGE_SIZE: usize = 0x1000;
const SQC_GUARD_BYTES: usize = 256;
const S_CODE_END_WORD: u32 = 0xbf9f_0000;

static TMP_OBJ_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Encodes a compiled kernel directly into an AMDGPU ELF64 `.co` byte vector using the
/// native reversible CDNA codec (zero external assembler dependencies).
pub fn emit_code_object(artifact: &CompileArtifact) -> Result<Vec<u8>, String> {
    let code = assemble_text_body_for_target(&artifact.asm, artifact.manifest.target)?;
    if code.is_empty() {
        return Err("cannot emit code object with empty .text section".into());
    }
    let m = &artifact.manifest;
    let note_bytes = build_amdgpu_metadata_note(artifact);

    // String tables.
    let mut shstrtab = vec![0u8];
    let sh_note_name = push_cstr(&mut shstrtab, ".note");
    let sh_dynsym_name = push_cstr(&mut shstrtab, ".dynsym");
    let sh_hash_name = push_cstr(&mut shstrtab, ".hash");
    let sh_dynstr_name = push_cstr(&mut shstrtab, ".dynstr");
    let sh_rodata_name = push_cstr(&mut shstrtab, ".rodata");
    let sh_text_name = push_cstr(&mut shstrtab, ".text");
    let sh_dynamic_name = push_cstr(&mut shstrtab, ".dynamic");
    let sh_symtab_name = push_cstr(&mut shstrtab, ".symtab");
    let sh_strtab_name = push_cstr(&mut shstrtab, ".strtab");
    let sh_shstrtab_name = push_cstr(&mut shstrtab, ".shstrtab");

    let mut dynstr = vec![0u8];
    let sym_func_name = push_cstr(&mut dynstr, &m.symbol);
    let sym_kd_name = push_cstr(&mut dynstr, &format!("{}.kd", m.symbol));

    // SysV ELF hash table: nbucket=1, nchain=3 -> bucket[0]=1, chain=[0, 2, 0].
    let mut hash_bytes = Vec::with_capacity(24);
    for w in [1u32, 3, 1, 0, 2, 0] {
        hash_bytes.extend_from_slice(&w.to_le_bytes());
    }

    // Reserve ELF64 header (64B) + 6 program headers (6 * 56 = 336B).
    let phdr_count: u16 = 6;
    let phdr_end = 64 + usize::from(phdr_count) * 56;
    let mut out = vec![0u8; phdr_end];

    // Segment 1 (PT_LOAD PF_R): headers + .note + .dynsym + .hash + .dynstr + .rodata.
    pad_to(&mut out, 4);
    let note_off = out.len() as u64;
    out.extend_from_slice(&note_bytes);

    pad_to(&mut out, 8);
    let dynsym_off = out.len() as u64;
    let dynsym_size: u64 = 24 * 3;
    out.resize(out.len() + dynsym_size as usize, 0);

    pad_to(&mut out, 4);
    let hash_off = out.len() as u64;
    out.extend_from_slice(&hash_bytes);

    let dynstr_off = out.len() as u64;
    out.extend_from_slice(&dynstr);

    pad_to(&mut out, 64);
    let rodata_off = out.len() as u64;
    out.resize(out.len() + 64, 0);
    let ro_load_size = out.len() as u64;

    // Segment 2 (PT_LOAD PF_R | PF_X): page-aligned .text + 256-byte SQC prefetch guard.
    // `.text` sh_size remains `code.len()` (matching llvm-mc/ld.lld), while the RX PT_LOAD
    // segment maps the trailing 256 bytes of `s_code_end` so SQC prefetch never hits unmapped memory.
    pad_to(&mut out, PAGE_SIZE);
    let text_off = out.len() as u64;
    let text_vaddr = text_off;
    out.extend_from_slice(&code);
    for _ in 0..(SQC_GUARD_BYTES / 4) {
        out.extend_from_slice(&S_CODE_END_WORD.to_le_bytes());
    }
    let text_load_size = (code.len() + SQC_GUARD_BYTES) as u64;

    // Segment 3 (PT_LOAD PF_R | PF_W): page-aligned .dynamic.
    pad_to(&mut out, PAGE_SIZE);
    let dynamic_off = out.len() as u64;
    let dynamic_vaddr = dynamic_off;
    let dynamic_entries: [(u64, u64); 6] = [
        (4, hash_off),             // DT_HASH
        (5, dynstr_off),           // DT_STRTAB
        (6, dynsym_off),           // DT_SYMTAB
        (10, dynstr.len() as u64), // DT_STRSZ
        (11, 24),                  // DT_SYMENT
        (0, 0),                    // DT_NULL
    ];
    for (tag, val) in dynamic_entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    let dynamic_size = (dynamic_entries.len() * 16) as u64;

    // Now that rodata_off and text_vaddr are finalized, build and patch KD and .dynsym.
    let rodata_vaddr = rodata_off;
    let entry_offset: i64 = (text_vaddr as i64) - (rodata_vaddr as i64);
    let mut kd = build_kernel_descriptor(
        m.lds_bytes,
        entry_offset,
        m.vgprs,
        m.agprs,
        m.sgprs,
        m.user_sgpr_count,
        m.workgroup_ids,
    )?;
    kd[8..12].copy_from_slice(&m.kernarg_bytes.to_le_bytes());
    out[rodata_off as usize..rodata_off as usize + 64].copy_from_slice(&kd);

    // Symbol table entries:
    // 0: STN_UNDEF
    // 1: <symbol>    (STB_GLOBAL | STT_FUNC, STV_PROTECTED, shndx = 6 (.text))
    // 2: <symbol>.kd (STB_GLOBAL | STT_OBJECT, STV_DEFAULT, shndx = 5 (.rodata))
    let mut symtab = Vec::with_capacity(24 * 3);
    symtab.extend_from_slice(&[0u8; 24]);
    push_elf64_sym(
        &mut symtab,
        sym_func_name,
        (1 << 4) | 2,
        STV_PROTECTED,
        6,
        text_vaddr,
        code.len() as u64,
    );
    push_elf64_sym(
        &mut symtab,
        sym_kd_name,
        (1 << 4) | 1,
        STV_DEFAULT,
        5,
        rodata_vaddr,
        64,
    );
    out[dynsym_off as usize..dynsym_off as usize + symtab.len()].copy_from_slice(&symtab);

    // Write 6 program headers at offset 64.
    let mut phdrs = Vec::with_capacity(usize::from(phdr_count) * 56);
    for (kind, flags, offset, size, align) in [
        (PT_PHDR, PF_R, 64u64, u64::from(phdr_count) * 56, 8u64),
        (PT_LOAD, PF_R, 0u64, ro_load_size, PAGE_SIZE as u64),
        (
            PT_LOAD,
            PF_R | PF_X,
            text_off,
            text_load_size,
            PAGE_SIZE as u64,
        ),
        (
            PT_LOAD,
            PF_R | PF_W,
            dynamic_off,
            dynamic_size,
            PAGE_SIZE as u64,
        ),
        (PT_DYNAMIC, PF_R | PF_W, dynamic_off, dynamic_size, 8u64),
        (PT_NOTE, PF_R, note_off, note_bytes.len() as u64, 4u64),
    ] {
        phdrs.extend_from_slice(&kind.to_le_bytes());
        phdrs.extend_from_slice(&flags.to_le_bytes());
        for field in [offset, offset, offset, size, size, align] {
            phdrs.extend_from_slice(&field.to_le_bytes());
        }
    }
    out[64..64 + phdrs.len()].copy_from_slice(&phdrs);

    // Non-ALLOC sections: .symtab, .strtab, .shstrtab.
    pad_to(&mut out, 8);
    let symtab_off = out.len() as u64;
    out.extend_from_slice(&symtab);
    pad_to(&mut out, 8);

    let strtab_off = out.len() as u64;
    out.extend_from_slice(&dynstr);
    pad_to(&mut out, 8);

    let shstrtab_off = out.len() as u64;
    out.extend_from_slice(&shstrtab);
    pad_to(&mut out, 8);

    let shoff = out.len() as u64;
    // 11 section headers:
    // 0: NULL, 1: .note, 2: .dynsym, 3: .hash, 4: .dynstr, 5: .rodata,
    // 6: .text, 7: .dynamic, 8: .symtab, 9: .strtab, 10: .shstrtab
    out.extend_from_slice(&[0u8; 64]);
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
        sh_dynsym_name,
        SHT_DYNSYM,
        SHF_ALLOC,
        dynsym_off,
        dynsym_off,
        dynsym_size,
        4,
        1,
        8,
        24,
    );
    push_shdr(
        &mut out,
        sh_hash_name,
        SHT_HASH,
        SHF_ALLOC,
        hash_off,
        hash_off,
        hash_bytes.len() as u64,
        2,
        0,
        4,
        4,
    );
    push_shdr(
        &mut out,
        sh_dynstr_name,
        SHT_STRTAB,
        SHF_ALLOC,
        dynstr_off,
        dynstr_off,
        dynstr.len() as u64,
        0,
        0,
        1,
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
        sh_dynamic_name,
        SHT_DYNAMIC,
        SHF_ALLOC | SHF_WRITE,
        dynamic_vaddr,
        dynamic_off,
        dynamic_size,
        4,
        0,
        8,
        16,
    );
    push_shdr(
        &mut out,
        sh_symtab_name,
        SHT_SYMTAB,
        0,
        0,
        symtab_off,
        symtab.len() as u64,
        9,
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
        dynstr.len() as u64,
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
    ehdr[40..48].copy_from_slice(&shoff.to_le_bytes());
    ehdr[48..52].copy_from_slice(&m.target.elf_flags().to_le_bytes());
    ehdr[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    ehdr[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    ehdr[56..58].copy_from_slice(&phdr_count.to_le_bytes()); // e_phnum
    ehdr[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    ehdr[60..62].copy_from_slice(&11u16.to_le_bytes()); // e_shnum
    ehdr[62..64].copy_from_slice(&10u16.to_le_bytes()); // e_shstrndx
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
    // Reserve a unique scratch file per process/call without overwriting any existing object.
    let pid = std::process::id();
    let seq = TMP_OBJ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let obj_path = out_co_path.with_extension(format!("mica.{pid}.{seq}.tmp.o"));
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
            AsmItem::Label { name, line } => {
                if label_to_idx.insert(name.clone(), instrs.len()).is_some() {
                    return Err(format!("line {line}: duplicate label '{name}'"));
                }
            }
            AsmItem::Instruction(ins) => instrs.push(ins),
            AsmItem::Directive { .. } => {}
        }
    }

    // Single-pass encode with PC-relative branch/call fixup list so non-branch instructions
    // are encoded once instead of twice.
    let mut offsets = Vec::with_capacity(instrs.len() + 1);
    let mut out = Vec::with_capacity(instrs.len().saturating_mul(6));
    let mut fixups: Vec<(usize, usize, usize, String)> = Vec::new();

    for (i, ins) in instrs.iter().enumerate() {
        let byte_off = out.len();
        offsets.push(byte_off);
        let is_two_op_branch = matches!(ins.mnemonic.as_str(), "s_call_b64" | "s_cbranch_i_fork");
        let is_branch = is_two_op_branch
            || ins.mnemonic.starts_with("s_branch")
            || ins.mnemonic.starts_with("s_cbranch_");
        let rel = if is_branch {
            let target_op = if is_two_op_branch {
                ins.operands.get(1)
            } else {
                ins.operands.first()
            };
            match target_op {
                Some(ParsedOperand::Symbol(lbl)) => {
                    fixups.push((i, byte_off, 0, lbl.clone()));
                    Some(0)
                }
                Some(ParsedOperand::Int(n)) => {
                    Some(i16::try_from(*n).map_err(|_| "branch displacement out of range")?)
                }
                _ => {
                    return Err(format!(
                        "missing or invalid branch target in '{}'",
                        ins.text
                    ))
                }
            }
        } else {
            None
        };
        let enc = mica_isa::encode_instruction_for_target(ins, rel, target)
            .map_err(|e| format!("at +{byte_off:#x} ({}): {e}", ins.mnemonic))?;
        if let Some(last) = fixups.last_mut() {
            if last.0 == i {
                last.2 = enc.len();
            }
        }
        out.extend_from_slice(&enc);
    }
    offsets.push(out.len());

    // Patch only branch/call instructions with symbolic label targets.
    for (i, byte_off, expected_len, lbl) in fixups {
        let &target_idx = label_to_idx
            .get(&lbl)
            .ok_or_else(|| format!("undefined branch label '{lbl}'"))?;
        let delta_bytes = (offsets[target_idx] as isize) - ((byte_off + 4) as isize);
        let rel = i16::try_from(delta_bytes / 4)
            .map_err(|_| format!("branch to '{lbl}' out of range"))?;
        let enc = mica_isa::encode_instruction_for_target(&instrs[i], Some(rel), target)
            .map_err(|e| e.to_string())?;
        if enc.len() != expected_len {
            return Err(format!(
                "branch instruction '{}' changed size during fixup ({expected_len} -> {})",
                instrs[i].mnemonic,
                enc.len()
            ));
        }
        out[byte_off..byte_off + expected_len].copy_from_slice(&enc);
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
) -> Result<[u8; 64], String> {
    if !(2..=16).contains(&user_sgprs) {
        return Err(format!(
            "user_sgpr_count {user_sgprs} out of AMDHSA hardware range 2..=16"
        ));
    }
    if sgprs > 102 {
        return Err(format!(
            "sgpr count {sgprs} exceeds CDNA hardware limit 102"
        ));
    }
    if vgprs > 256 || agprs > 256 {
        return Err(format!(
            "vgpr ({vgprs}) / agpr ({agprs}) count exceeds per-file hardware limit 256"
        ));
    }
    let accum_offset = vgprs.max(1).div_ceil(4) * 4;
    let total_unified = if agprs > 0 {
        (accum_offset + agprs).div_ceil(8) * 8
    } else {
        vgprs.max(1).div_ceil(8) * 8
    };
    if total_unified > 512 {
        return Err(format!(
            "unified VGPR+AGPR footprint ({total_unified}) exceeds CDNA hardware limit 512"
        ));
    }

    let mut kd = [0u8; 64];
    kd[0..4].copy_from_slice(&lds_bytes.to_le_bytes());
    kd[16..24].copy_from_slice(&entry_offset.to_le_bytes());

    let vgpr_gran = (total_unified / 8).saturating_sub(1);
    let accum_gran = (accum_offset / 4).saturating_sub(1);
    // Match LLVM default reservations for VCC, flat scratch and XNACK.
    let sgpr_gran = ((sgprs + 6).div_ceil(8)).saturating_sub(1);
    if vgpr_gran > 0x3F || accum_gran > 0x3F || sgpr_gran > 0x0F {
        return Err("kernel descriptor register granule bitfield overflow".into());
    }

    let rsrc3: u32 = accum_gran;
    let rsrc1: u32 = vgpr_gran | (sgpr_gran << 6) | (0xC << 16) | (1 << 21) | (1 << 23);
    let rsrc2: u32 = (user_sgprs << 1)
        | (u32::from(wgids[0]) << 7)
        | (u32::from(wgids[1]) << 8)
        | (u32::from(wgids[2]) << 9);
    let props: u16 = 1 << 3; // ENABLE_SGPR_KERNARG_SEGMENT_PTR

    kd[44..48].copy_from_slice(&rsrc3.to_le_bytes());
    kd[48..52].copy_from_slice(&rsrc1.to_le_bytes());
    kd[52..56].copy_from_slice(&rsrc2.to_le_bytes());
    kd[56..58].copy_from_slice(&props.to_le_bytes());
    Ok(kd)
}

fn build_amdgpu_metadata_note(artifact: &CompileArtifact) -> Vec<u8> {
    let m = &artifact.manifest;
    let kernarg_align = artifact.physical_program.kernarg_align();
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
    kmap.insert(
        ".kernarg_segment_align".to_owned(),
        MpValue::UInt(u64::from(kernarg_align)),
    );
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

fn push_elf64_sym(
    out: &mut Vec<u8>,
    name: u32,
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
) {
    out.extend_from_slice(&name.to_le_bytes());
    out.push(info);
    out.push(other);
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
