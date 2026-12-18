//! Pure-Rust ELF64 AMDGPU code object (`.co`) and `__CLANG_OFFLOAD_BUNDLE__` reader.
//!
//! Extracts target architecture (`e_flags`), sections, kernel symbols, code byte slices,
//! 64-byte AMDHSA kernel descriptors (`<name>.kd`), and `NT_AMDGPU_METADATA` MessagePack notes.

use std::fmt;

use mica_isa::Target;
use serde::{Deserialize, Serialize};

use crate::msgpack::{decode_msgpack, MpValue};

/// Refusal returned when an ELF64 image is malformed or unsupported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfError(pub String);

impl fmt::Display for ElfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ElfError {}

const EM_AMDGPU: u16 = 224;
const SHT_SYMTAB: u32 = 2;
const SHT_NOTE: u32 = 7;
const SHT_DYNSYM: u32 = 11;
const SHF_EXECINSTR: u64 = 4;
const STT_FUNC: u8 = 2;
const NT_AMDGPU_METADATA: u32 = 32;

/// Decoded hardware fields from a 64-byte AMDHSA kernel descriptor (`<kernel>.kd`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelDescInfo {
    /// Static LDS size in bytes (`group_segment_fixed_size`).
    pub lds_bytes: u32,
    /// Per-lane scratch size in bytes (`private_segment_fixed_size`).
    pub private_bytes: u32,
    /// Signed byte offset from descriptor address to kernel code entry.
    pub entry_byte_offset: i64,
    /// Allocated unified VGPR + AGPR count (after 8-register hardware granule).
    pub allocated_unified_vgprs: u32,
    /// Architected VGPR count (`accum_offset` split boundary on CDNA).
    pub vgpr_split: u32,
    /// Architected AGPR count (`allocated_unified_vgprs - vgpr_split`).
    pub agpr_count: u32,
    /// Allocated SGPR count (after 8-register hardware granule).
    pub allocated_sgprs: u32,
    /// Number of hardware-initialized user SGPRs (`USER_SGPR_COUNT`).
    pub user_sgpr_count: u32,
    /// Enabled workgroup ID SGPR flags `[x, y, z]`.
    pub workgroup_ids: [bool; 3],
    /// Float rounding mode nibble from `COMPUTE_PGM_RSRC1[15:12]`.
    pub float_round_mode: u8,
    /// Float denormal mode nibble from `COMPUTE_PGM_RSRC1[19:16]`.
    pub float_denorm_mode: u8,
    /// True if `COMPUTE_PGM_RSRC1.FP16_OVFL` (bit 26) is set.
    pub fp16_ovfl: bool,
}

/// One kernel discovered inside an ELF64 AMDGPU code object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelEntry {
    /// Kernel symbol name.
    pub name: String,
    /// Virtual address of kernel code entry.
    pub vaddr: u64,
    /// Byte slice of kernel machine code in the ELF file.
    #[serde(skip)]
    pub code_bytes: Vec<u8>,
    /// Code length in bytes.
    pub code_size: usize,
    /// Decoded 64-byte AMDHSA kernel descriptor, when `<name>.kd` is present.
    pub descriptor: Option<KernelDescInfo>,
    /// Metadata map from `amdhsa.kernels`, when present.
    pub metadata: Option<MpValue>,
}

/// Parsed AMDGPU ELF64 code object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CodeObject {
    /// Target architecture decoded from ELF `e_flags`.
    pub target: Target,
    /// Raw ELF `e_flags`.
    pub e_flags: u32,
    /// Discovered kernels in virtual address order.
    pub kernels: Vec<KernelEntry>,
    /// Decoded top-level `NT_AMDGPU_METADATA` document, if present.
    pub metadata: Option<MpValue>,
}

/// Unpacks a `__CLANG_OFFLOAD_BUNDLE__` archive to select the ELF entry matching `target`,
/// or returns `bytes` unchanged if the input is already a raw ELF image.
pub fn unbundle_offload(bytes: &[u8], target: Target) -> Result<Vec<u8>, ElfError> {
    const MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
    if bytes.starts_with(b"CCOB") {
        return Err(ElfError(
            "compressed clang offload bundle (CCOB): unbundle with clang-offload-bundler first"
                .into(),
        ));
    }
    if !bytes.starts_with(MAGIC) {
        return Ok(bytes.to_vec());
    }
    let read_u64 = |at: usize| -> Result<u64, ElfError> {
        bytes
            .get(at..at + 8)
            .map(|s| u64::from_le_bytes(s.try_into().expect("8")))
            .ok_or_else(|| ElfError("truncated clang offload bundle".into()))
    };
    let count = read_u64(MAGIC.len())? as usize;
    let mut at = MAGIC.len() + 8;
    let mut found_ids = Vec::new();
    for _ in 0..count {
        let offset = read_u64(at)? as usize;
        let size = read_u64(at + 8)? as usize;
        let id_len = read_u64(at + 16)? as usize;
        let id_bytes = bytes
            .get(at + 24..at + 24 + id_len)
            .ok_or_else(|| ElfError("truncated offload bundle id".into()))?;
        let id = String::from_utf8_lossy(id_bytes).into_owned();
        at += 24 + id_len;
        let arch = id.rsplit("--").next().unwrap_or("");
        if arch.split(':').next() == Some(target.name()) {
            return bytes
                .get(offset..offset + size)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| ElfError("offload bundle entry out of bounds".into()));
        }
        found_ids.push(id);
    }
    Err(ElfError(format!(
        "offload bundle contains no {} entry (found {found_ids:?})",
        target.name()
    )))
}

#[derive(Clone)]
struct RawSection {
    kind: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
}

#[derive(Clone)]
struct RawSym {
    name: String,
    kind: u8,
    section: u16,
    value: u64,
    size: u64,
}

/// Parses an ELF64 AMDGPU code object (`.co`) from raw bytes.
pub fn read_code_object(img: &[u8]) -> Result<CodeObject, ElfError> {
    if img.len() < 64 || &img[0..4] != b"\x7fELF" {
        return Err(ElfError(
            "not an ELF binary (missing \\x7fELF magic)".into(),
        ));
    }
    if img[4] != 2 || img[5] != 1 {
        return Err(ElfError(
            "expected 64-bit little-endian ELF (ELF64 LSB)".into(),
        ));
    }
    let e_machine = r_u16(img, 18)?;
    if e_machine != EM_AMDGPU {
        return Err(ElfError(format!(
            "ELF e_machine is {e_machine}, expected EM_AMDGPU ({EM_AMDGPU})"
        )));
    }
    let e_flags = r_u32(img, 48)?;
    let target = Target::from_elf_mach(e_flags).map_err(ElfError)?;

    let shoff = r_u64(img, 40)? as usize;
    let shentsize = usize::from(r_u16(img, 58)?);
    let shnum = usize::from(r_u16(img, 60)?);
    if shentsize < 64 || shnum == 0 {
        return Err(ElfError("ELF has no valid section header table".into()));
    }

    let mut sections = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let base = shoff + i * shentsize;
        sections.push(RawSection {
            kind: r_u32(img, base + 4)?,
            flags: r_u64(img, base + 8)?,
            addr: r_u64(img, base + 16)?,
            offset: r_u64(img, base + 24)?,
            size: r_u64(img, base + 32)?,
            link: r_u32(img, base + 40)?,
        });
    }

    // Parse symbols from .symtab and .dynsym.
    let mut syms = Vec::new();
    for sec in &sections {
        if sec.kind == SHT_SYMTAB || sec.kind == SHT_DYNSYM {
            let str_sec = sections.get(sec.link as usize);
            let strtab = str_sec
                .and_then(|s| img.get(s.offset as usize..(s.offset + s.size) as usize))
                .unwrap_or(&[]);
            let count = (sec.size as usize) / 24;
            for i in 0..count {
                let b = sec.offset as usize + i * 24;
                let st_name = r_u32(img, b)? as usize;
                let st_info = *img
                    .get(b + 4)
                    .ok_or_else(|| ElfError("truncated sym".into()))?;
                let st_shndx = r_u16(img, b + 6)?;
                let st_value = r_u64(img, b + 8)?;
                let st_size = r_u64(img, b + 16)?;
                let name = read_cstr(strtab, st_name);
                if !name.is_empty() {
                    syms.push(RawSym {
                        name,
                        kind: st_info & 0x0F,
                        section: st_shndx,
                        value: st_value,
                        size: st_size,
                    });
                }
            }
        }
    }

    // Parse NT_AMDGPU_METADATA MessagePack notes.
    let mut metadata: Option<MpValue> = None;
    for sec in &sections {
        if sec.kind != SHT_NOTE {
            continue;
        }
        let Some(data) = img.get(sec.offset as usize..(sec.offset + sec.size) as usize) else {
            continue;
        };
        let mut at = 0usize;
        while at + 12 <= data.len() {
            let namesz = r_u32(data, at)? as usize;
            let descsz = r_u32(data, at + 4)? as usize;
            let ntype = r_u32(data, at + 8)?;
            let name_start = at + 12;
            let desc_start = align4(name_start + namesz);
            let next = align4(desc_start + descsz);
            if desc_start + descsz > data.len() {
                break;
            }
            if ntype == NT_AMDGPU_METADATA {
                let desc = &data[desc_start..desc_start + descsz];
                if let Ok(mp) = decode_msgpack(desc) {
                    metadata = Some(mp);
                    break;
                }
            }
            at = next;
        }
    }

    // Build per-kernel metadata map by kernel symbol name.
    let mut kernel_meta = std::collections::HashMap::new();
    if let Some(MpValue::Array(ks)) = metadata.as_ref().and_then(|m| m.get("amdhsa.kernels")) {
        for k in ks {
            if let Some(sym) = k.get(".symbol").and_then(MpValue::as_str) {
                let clean = sym.strip_suffix(".kd").unwrap_or(sym).to_owned();
                kernel_meta.insert(clean, k.clone());
            } else if let Some(name) = k.get(".name").and_then(MpValue::as_str) {
                kernel_meta.insert(name.to_owned(), k.clone());
            }
        }
    }

    // Map `<name>.kd` symbols to 64-byte descriptor records.
    let mut descriptors = std::collections::HashMap::new();
    for s in &syms {
        if let Some(kname) = s.name.strip_suffix(".kd") {
            if let Some(sec) = sections.get(usize::from(s.section)) {
                let rel = s.value.saturating_sub(sec.addr) as usize;
                let file_off = sec.offset as usize + rel;
                if let Some(raw_kd) = img.get(file_off..file_off + 64) {
                    let kd: [u8; 64] = raw_kd.try_into().expect("64 bytes");
                    descriptors.insert(kname.to_owned(), decode_kernel_descriptor(&kd));
                }
            }
        }
    }

    // Collect kernel functions in executable sections.
    let mut kernels = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for s in &syms {
        if s.kind != STT_FUNC || s.section == 0 || !seen.insert(s.name.clone()) {
            continue;
        }
        let Some(sec) = sections.get(usize::from(s.section)) else {
            continue;
        };
        if sec.flags & SHF_EXECINSTR == 0 {
            continue;
        }
        let rel = s.value.saturating_sub(sec.addr) as usize;
        let file_off = sec.offset as usize + rel;
        let max_avail = (sec.offset + sec.size) as usize;
        let code_len = if s.size > 0 {
            (s.size as usize).min(max_avail.saturating_sub(file_off))
        } else {
            max_avail.saturating_sub(file_off)
        };
        let code_bytes = img
            .get(file_off..file_off + code_len)
            .unwrap_or(&[])
            .to_vec();
        let descriptor = descriptors.get(&s.name).cloned();
        let meta = kernel_meta.get(&s.name).cloned();
        kernels.push(KernelEntry {
            name: s.name.clone(),
            vaddr: s.value,
            code_size: code_bytes.len(),
            code_bytes,
            descriptor,
            metadata: meta,
        });
    }
    kernels.sort_by_key(|k| k.vaddr);

    Ok(CodeObject {
        target,
        e_flags,
        kernels,
        metadata,
    })
}

/// Decodes a 64-byte AMDHSA kernel descriptor (`amdhsa_kernel_descriptor_t`) on CDNA 3/4.
pub fn decode_kernel_descriptor(kd: &[u8; 64]) -> KernelDescInfo {
    let w = |off: usize| u32::from_le_bytes(kd[off..off + 4].try_into().expect("4"));
    let lds_bytes = w(0);
    let private_bytes = w(4);
    let entry_byte_offset = i64::from_le_bytes(kd[16..24].try_into().expect("8"));
    let rsrc3 = w(44);
    let rsrc1 = w(48);
    let rsrc2 = w(52);

    // On CDNA 3/4, GRANULATED_WORKITEM_VGPR_COUNT is in rsrc1[5:0] (granule 8),
    // and ACCUM_OFFSET is in rsrc3[5:0] (granule 4, dividing architected VGPRs from AGPRs).
    let total_unified = ((rsrc1 & 0x3F) + 1) * 8;
    let accum_offset = ((rsrc3 & 0x3F) + 1) * 4;
    let vgpr_split = accum_offset.min(total_unified);
    let agpr_count = total_unified.saturating_sub(vgpr_split);

    let sgpr_blocks = (rsrc1 >> 6) & 0x0F;
    let allocated_sgprs = (sgpr_blocks + 1) * 8;
    let float_round_mode = ((rsrc1 >> 12) & 0x0F) as u8;
    let float_denorm_mode = ((rsrc1 >> 16) & 0x0F) as u8;
    let fp16_ovfl = ((rsrc1 >> 26) & 1) != 0;

    let user_sgpr_count = (rsrc2 >> 1) & 0x1F;
    let workgroup_ids = [
        ((rsrc2 >> 7) & 1) != 0,
        ((rsrc2 >> 8) & 1) != 0,
        ((rsrc2 >> 9) & 1) != 0,
    ];

    KernelDescInfo {
        lds_bytes,
        private_bytes,
        entry_byte_offset,
        allocated_unified_vgprs: total_unified,
        vgpr_split,
        agpr_count,
        allocated_sgprs,
        user_sgpr_count,
        workgroup_ids,
        float_round_mode,
        float_denorm_mode,
        fp16_ovfl,
    }
}

fn r_u16(b: &[u8], at: usize) -> Result<u16, ElfError> {
    b.get(at..at + 2)
        .map(|s| u16::from_le_bytes(s.try_into().expect("2")))
        .ok_or_else(|| ElfError(format!("ELF read out of bounds at {at:#x}")))
}

fn r_u32(b: &[u8], at: usize) -> Result<u32, ElfError> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes(s.try_into().expect("4")))
        .ok_or_else(|| ElfError(format!("ELF read out of bounds at {at:#x}")))
}

fn r_u64(b: &[u8], at: usize) -> Result<u64, ElfError> {
    b.get(at..at + 8)
        .map(|s| u64::from_le_bytes(s.try_into().expect("8")))
        .ok_or_else(|| ElfError(format!("ELF read out of bounds at {at:#x}")))
}

fn read_cstr(table: &[u8], off: usize) -> String {
    let Some(rest) = table.get(off..) else {
        return String::new();
    };
    let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
    String::from_utf8_lossy(&rest[..end]).into_owned()
}

const fn align4(n: usize) -> usize {
    (n + 3) & !3
}
