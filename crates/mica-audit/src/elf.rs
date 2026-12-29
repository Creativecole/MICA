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
    /// Descriptor address and original bytes for consumers that validate the launch ABI.
    #[serde(skip)]
    pub descriptor_image: Option<(u64, [u8; 64])>,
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

pub use crate::bundle::unbundle_offload;

#[derive(Clone)]
struct RawSection {
    name_offset: u32,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
}

#[derive(Clone)]
struct RawSym {
    local: bool,
    name: String,
    kind: u8,
    section: u16,
    value: u64,
    size: u64,
}

fn section_table(img: &[u8]) -> Result<(Target, u32, Vec<RawSection>), ElfError> {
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

    if shoff > img.len() || shnum > (img.len() - shoff) / shentsize {
        return Err(ElfError("section header table outside ELF image".into()));
    }
    let mut sections = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let base = shoff + i * shentsize;
        sections.push(RawSection {
            name_offset: r_u32(img, base)?,
            kind: r_u32(img, base + 4)?,
            flags: r_u64(img, base + 8)?,
            addr: r_u64(img, base + 16)?,
            offset: r_u64(img, base + 24)?,
            size: r_u64(img, base + 32)?,
            link: r_u32(img, base + 40)?,
        });
    }

    for sec in &sections {
        // SHT_NOBITS occupies virtual memory only.
        if sec.kind != 8
            && sec
                .offset
                .checked_add(sec.size)
                .is_none_or(|end| end > img.len() as u64)
        {
            return Err(ElfError("section outside ELF image".into()));
        }
    }

    Ok((target, e_flags, sections))
}

/// Locate the complete executable .text range without relying on kernel symbols.
/// Refuse multiple executable sections to avoid reporting partial coverage.
pub fn text_range(img: &[u8]) -> Result<(Target, std::ops::Range<usize>), ElfError> {
    let (target, _, sections) = section_table(img)?;
    let names = sections
        .get(usize::from(r_u16(img, 62)?))
        .filter(|s| s.kind == 3)
        .ok_or_else(|| ElfError("invalid section name table".into()))?;
    let names = &img[names.offset as usize..(names.offset + names.size) as usize];
    let mut executable = sections
        .iter()
        .filter(|s| s.flags & SHF_EXECINSTR != 0 && s.size > 0);
    let text = executable
        .next()
        .ok_or_else(|| ElfError("missing or empty executable .text".into()))?;
    if executable.next().is_some() {
        return Err(ElfError(
            "multiple executable sections are unsupported".into(),
        ));
    }
    let name = names
        .get(text.name_offset as usize..)
        .and_then(|s| std::ffi::CStr::from_bytes_until_nul(s).ok());
    if text.kind != 1 || name != Some(c".text") || text.flags & 0x800 != 0 {
        return Err(ElfError(
            "expected an uncompressed executable .text section".into(),
        ));
    }
    Ok((
        target,
        text.offset as usize..(text.offset + text.size) as usize,
    ))
}

pub(crate) fn enclosing_text<'a>(image: &'a [u8], k: &KernelEntry) -> Option<(&'a [u8], usize)> {
    let (_, range) = text_range(image).ok()?;
    let section = section_table(image)
        .ok()?
        .2
        .into_iter()
        .find(|s| s.offset == range.start as u64 && s.flags & 4 != 0)?;
    let start = usize::try_from(k.vaddr.checked_sub(section.addr)?).ok()?;
    let code = image.get(range)?;
    (code.get(start..start.checked_add(k.code_size)?)? == k.code_bytes).then_some((code, start))
}

fn scan_amdgpu_metadata_notes(data: &[u8]) -> Option<MpValue> {
    let mut at = 0usize;
    while at.checked_add(12).is_some_and(|e| e <= data.len()) {
        let namesz = r_u32(data, at).ok()? as usize;
        let descsz = r_u32(data, at + 4).ok()? as usize;
        let ntype = r_u32(data, at + 8).ok()?;
        let name_start = at + 12;
        let name_end = name_start.checked_add(namesz)?;
        let desc_start = align4_checked(name_end)?;
        let desc_end = desc_start.checked_add(descsz)?;
        let next = align4_checked(desc_end)?;
        if desc_end > data.len() {
            break;
        }
        if ntype == NT_AMDGPU_METADATA {
            let owner = &data[name_start..name_end];
            if owner == b"AMDGPU\0" || owner == b"AMDGPU" {
                let desc = &data[desc_start..desc_end];
                if let Ok(mp) = decode_msgpack(desc) {
                    return Some(mp);
                }
            }
        }
        if next <= at {
            break;
        }
        at = next;
    }
    None
}

/// Parses an ELF64 AMDGPU code object from raw bytes.
pub fn read_code_object(img: &[u8]) -> Result<CodeObject, ElfError> {
    let (target, e_flags, sections) = section_table(img)?;
    let syms = parse_raw_symbols(img, &sections)?;

    // Parse NT_AMDGPU_METADATA MessagePack notes (SHT_NOTE sections, falling back to PT_NOTE).
    let mut metadata: Option<MpValue> = None;
    for sec in &sections {
        if sec.kind != SHT_NOTE {
            continue;
        }
        let Some(data) = img.get(sec.offset as usize..(sec.offset + sec.size) as usize) else {
            continue;
        };
        if let Some(mp) = scan_amdgpu_metadata_notes(data) {
            metadata = Some(mp);
            break;
        }
    }
    if metadata.is_none() {
        let phoff = r_u64(img, 32)? as usize;
        let phentsize = usize::from(r_u16(img, 54)?);
        let phnum = usize::from(r_u16(img, 56)?);
        if phentsize >= 56 && phoff <= img.len() && phnum <= (img.len() - phoff) / phentsize {
            for i in 0..phnum {
                let base = phoff + i * phentsize;
                if r_u32(img, base)? == 4 {
                    let p_offset = r_u64(img, base + 8)? as usize;
                    let p_filesz = r_u64(img, base + 32)? as usize;
                    if let Some(data) = p_offset
                        .checked_add(p_filesz)
                        .and_then(|end| img.get(p_offset..end))
                    {
                        if let Some(mp) = scan_amdgpu_metadata_notes(data) {
                            metadata = Some(mp);
                            break;
                        }
                    }
                }
            }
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
                if sec.kind == 8
                    || s.value < sec.addr
                    || s.value - sec.addr > sec.size
                    || sec.size - (s.value - sec.addr) < 64
                {
                    return Err(ElfError("invalid kernel descriptor location".into()));
                }
                let rel = (s.value - sec.addr) as usize;
                let file_off = sec.offset as usize + rel;
                if let Some(raw_kd) = img.get(file_off..file_off + 64) {
                    let kd: [u8; 64] = raw_kd.try_into().expect("64 bytes");
                    descriptors.insert(kname.to_owned(), (s.value, kd));
                }
            }
        }
    }

    // Collect kernel functions in executable sections.
    let mut kernels = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for s in &syms {
        if s.kind != STT_FUNC || s.section == 0 || !seen.insert((&s.name, s.section, s.value)) {
            continue;
        }
        let Some(sec) = sections.get(usize::from(s.section)) else {
            continue;
        };
        if sec.flags & SHF_EXECINSTR == 0 {
            continue;
        }
        if sec.kind == 8
            || s.value < sec.addr
            || s.value - sec.addr > sec.size
            || s.size > sec.size - (s.value - sec.addr)
        {
            return Err(ElfError("invalid kernel code range".into()));
        }
        let rel = (s.value - sec.addr) as usize;
        let file_off = sec.offset as usize + rel;
        let max_avail = (sec.offset + sec.size) as usize;
        let code_len = if s.size > 0 {
            (s.size as usize).min(max_avail.saturating_sub(file_off))
        } else {
            syms.iter()
                .filter(|next| {
                    next.kind == STT_FUNC && next.section == s.section && next.value > s.value
                })
                .map(|next| next.value - s.value)
                .min()
                .unwrap_or(u64::MAX)
                .min(max_avail.saturating_sub(file_off) as u64) as usize
        };
        let code_bytes = img
            .get(file_off..file_off + code_len)
            .unwrap_or(&[])
            .to_vec();
        let descriptor_image = descriptors.get(&s.name).copied();
        let meta = kernel_meta.get(&s.name).cloned();
        let descriptor = descriptor_image.as_ref().map(|(_, kd)| {
            let mut d = decode_kernel_descriptor(kd);
            // In CDNA 3/4 KDs, accum_offset is 4-aligned while total_unified is 8-aligned,
            // so a 0-AGPR kernel with vgprs % 8 in 1..=4 has total_unified - accum_offset == 4.
            // Refine with MsgPack `.agpr_count` when present to avoid a false 4-AGPR report.
            if let Some(agpr_meta) = meta
                .as_ref()
                .and_then(|m| m.get(".agpr_count"))
                .and_then(MpValue::as_u64)
            {
                if agpr_meta == 0 {
                    d.agpr_count = 0;
                    d.vgpr_split = d.allocated_unified_vgprs;
                }
            }
            d
        });
        kernels.push(KernelEntry {
            name: s.name.clone(),
            vaddr: s.value,
            code_size: code_bytes.len(),
            code_bytes,
            descriptor,
            descriptor_image,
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

fn field<const N: usize>(image: &[u8], at: usize) -> Result<[u8; N], ElfError> {
    image
        .get(at..)
        .and_then(<[u8]>::first_chunk::<N>)
        .copied()
        .ok_or_else(|| ElfError(format!("ELF read out of bounds at {at:#x}")))
}

fn r_u16(b: &[u8], at: usize) -> Result<u16, ElfError> {
    field(b, at).map(u16::from_le_bytes)
}

fn r_u32(b: &[u8], at: usize) -> Result<u32, ElfError> {
    field(b, at).map(u32::from_le_bytes)
}

fn r_u64(b: &[u8], at: usize) -> Result<u64, ElfError> {
    field(b, at).map(u64::from_le_bytes)
}

fn align4_checked(n: usize) -> Option<usize> {
    n.checked_add(3).map(|v| v & !3)
}

/// Verified isolated kernel code slice eligible for in-place binary rewriting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelTextSlice {
    /// Kernel symbol name.
    pub name: String,
    /// Target architecture inferred from ELF `e_flags`.
    pub target: Target,
    /// Byte offset of this kernel slice within the input image (including any offload bundle offset).
    pub file_offset: usize,
    /// Length of this kernel slice in bytes (positive multiple of 4).
    pub len: usize,
}

fn parse_raw_symbols(img: &[u8], sections: &[RawSection]) -> Result<Vec<RawSym>, ElfError> {
    let mut syms: Vec<RawSym> = Vec::new();
    let mut seen: std::collections::HashMap<(String, u8, u16, u64), usize> =
        std::collections::HashMap::new();
    // Prefer `.symtab` entries, then merge any `.dynsym`-only entries without duplicating
    // identical `(name, kind, section, value)` records.
    for target_kind in [SHT_SYMTAB, SHT_DYNSYM] {
        for sec in sections {
            if sec.kind != target_kind {
                continue;
            }
            let strtab = sections
                .get(sec.link as usize)
                .filter(|s| s.kind == 3)
                .and_then(|s| img.get(s.offset as usize..(s.offset + s.size) as usize))
                .ok_or_else(|| ElfError("invalid symbol string table link".into()))?;
            if sec.size % 24 != 0 {
                return Err(ElfError("invalid symbol table size".into()));
            }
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
                if st_name == 0 {
                    continue;
                }
                let name = strtab
                    .get(st_name..)
                    .and_then(|bytes| std::ffi::CStr::from_bytes_until_nul(bytes).ok())
                    .ok_or_else(|| ElfError(format!("invalid symbol string at index {st_name}")))?;
                if !name.is_empty() {
                    let name_str = name.to_string_lossy().into_owned();
                    let kind = st_info & 0x0F;
                    let key = (name_str.clone(), kind, st_shndx, st_value);
                    if seen.contains_key(&key) {
                        continue;
                    }
                    seen.insert(key, syms.len());
                    syms.push(RawSym {
                        name: name_str,
                        kind,
                        local: st_info >> 4 == 0,
                        section: st_shndx,
                        value: st_value,
                        size: st_size,
                    });
                }
            }
        }
    }
    Ok(syms)
}

/// Select one function for analysis without guessing an entry point from section order.
/// Return its file offset including any offload bundle directory.
pub fn select_kernel(
    image: &[u8],
    expected: Option<Target>,
    symbol: Option<&str>,
) -> Result<(Target, usize, KernelEntry), ElfError> {
    let mut selected = None;
    for (elf, base, arch) in crate::bundle::rewrite_members(image)? {
        if arch.zip(expected).is_some_and(|(a, b)| a != b) {
            continue;
        }
        let (target, range) = text_range(elf)?;
        if arch.or(expected).is_some_and(|hint| hint != target) {
            return Err(ElfError("target mismatch for kernel analysis".into()));
        }
        let object = read_code_object(elf)?;
        for k in object.kernels {
            if symbol.is_some_and(|name| name != k.name) {
                continue;
            }
            if selected.is_some() {
                return Err(ElfError(
                    "ambiguous kernel selection; specify --target and --symbol".into(),
                ));
            }
            let (_, start) = enclosing_text(elf, &k)
                .ok_or_else(|| ElfError("kernel outside executable section".into()))?;
            if let (Some((addr, _)), Some(desc)) = (&k.descriptor_image, &k.descriptor) {
                if addr.checked_add_signed(desc.entry_byte_offset) != Some(k.vaddr) {
                    return Err(ElfError("kernel descriptor entry mismatch".into()));
                }
            }
            selected = Some((target, base + range.start + start, k));
        }
    }
    selected.ok_or_else(|| ElfError("no matching kernel for requested target and symbol".into()))
}

// A split entry can tail-dispatch through a stub before the first symbol.
// Match the complete encoding, including the carry into the high PC word.
// Neither the stub nor the selector is part of the mutable slice.
fn split_dispatch_prefix(text: &[u8], kernels: &[KernelEntry], target: Target) -> Option<usize> {
    use mica_isa::{encode_instruction_for_target, parse_asm, AsmItem};

    let [split, direct] = kernels else {
        return None;
    };
    if target != Target::Gfx950 || split.vaddr % 4 != 0 || direct.vaddr % 4 != 0 {
        return None;
    }
    let pc = split.vaddr.checked_sub(0x100)?.checked_add(0x10)?;
    let delta = u32::try_from(direct.vaddr.checked_sub(pc)?).ok()?;
    // Both paths leave the kernarg pointer intact and have drained all
    // loads before entering either independently verified body.
    let stub = format!(
        "
        s_mov_b32 s2, s16
        s_mov_b32 s3, s17
        s_mov_b32 s4, s18
        s_getpc_b64 s[6:7]
        s_add_u32 s6, s6, {delta}
        s_addc_u32 s7, s7, 0
        s_setpc_b64 s[6:7]"
    );
    let loader = "
        s_load_dwordx2 s[2:3], s[0:1], 0x30
        s_load_dwordx8 s[4:11], s[0:1], 0x38
        s_load_dwordx4 s[12:15], s[0:1], 0x58
        s_waitcnt lgkmcnt(0)
        s_branch .Lselector";
    let selector = "s_cmp_eq_u32 s4, 1\ns_cbranch_scc0 .Lstub";
    let mut expected = Vec::new();
    for (start, asm) in [(0, stub.as_str()), (0x100, loader), (0x200, selector)] {
        while expected.len() < start {
            expected.extend(0xbf800000u32.to_le_bytes());
        }
        for item in parse_asm(asm).ok()? {
            let AsmItem::Instruction(ins) = item else {
                return None;
            };
            let dest = match ins.mnemonic.as_str() {
                "s_branch" => Some(0x200),
                "s_cbranch_scc0" => Some(0),
                _ => None,
            };
            let rel = dest.map(|byte| (byte - expected.len() as i16 - 4) / 4);
            expected.extend(encode_instruction_for_target(&ins, rel, target).ok()?);
        }
    }
    let frozen = expected.len() - 0x100;
    (split.code_size > frozen && text.starts_with(&expected)).then_some(frozen)
}

/// Return disjoint kernel slices in file order. An unsafe member rejects the whole rewrite.
pub fn rewritable_kernel_slices(image: &[u8]) -> Result<Vec<KernelTextSlice>, ElfError> {
    let mut slices = Vec::new();
    for (elf, base, expected) in crate::bundle::rewrite_members(image)? {
        let (target, text) = text_range(elf)?;
        if expected.is_some_and(|arch| arch != target) {
            return Err(ElfError("bundle target does not match ELF".into()));
        }
        if !matches!(r_u16(elf, 16)?, 2 | 3) {
            return Err(ElfError("expected a linked ELF".into()));
        }
        let (_, _, sections) = section_table(elf)?;
        let (idx, sec) = sections
            .iter()
            .enumerate()
            .find(|(_, s)| s.flags & SHF_EXECINSTR != 0 && s.size != 0)
            .ok_or_else(|| ElfError("missing executable section".into()))?;
        let start = sec.offset;
        let end = start + sec.size;
        let overlaps =
            |off: u64, size: u64| size != 0 && off < end && off.saturating_add(size) > start;
        if start < 64
            || sec.addr.checked_add(sec.size).is_none()
            || overlaps(
                r_u64(elf, 40)?,
                u64::from(r_u16(elf, 58)?) * u64::from(r_u16(elf, 60)?),
            )
            || overlaps(
                r_u64(elf, 32)?,
                u64::from(r_u16(elf, 54)?) * u64::from(r_u16(elf, 56)?),
            )
            || sections
                .iter()
                .enumerate()
                .any(|(i, s)| i != idx && s.kind != 8 && overlaps(s.offset, s.size))
        {
            return Err(ElfError("invalid or overlapping executable section".into()));
        }
        if sections
            .iter()
            .any(|s| matches!(s.kind, 4 | 9 | 19) && s.size != 0)
        {
            return Err(ElfError("expected kernel text without relocations".into()));
        }
        let obj = read_code_object(elf)?;
        if obj.kernels.is_empty() {
            return Err(ElfError("expected at least one kernel".into()));
        }
        let syms = parse_raw_symbols(elf, &sections)?;
        let mut cursor = text.start;
        let padding = |bytes: &[u8]| {
            bytes.len() % 4 == 0
                && bytes.chunks_exact(4).all(|word| {
                    word == 0xbf9f0000u32.to_le_bytes() || word == 0xbf800000u32.to_le_bytes()
                })
        };
        for k in &obj.kernels {
            if k.vaddr < sec.addr
                || k.vaddr >= sec.addr + sec.size
                || k.code_size as u64 > sec.size - (k.vaddr - sec.addr)
            {
                return Err(ElfError("kernel outside executable section".into()));
            }
            let offset = text.start + (k.vaddr - sec.addr) as usize;
            let limit = k.vaddr + k.code_size as u64;
            if offset < cursor || k.code_size == 0 || k.code_size % 4 != 0 {
                return Err(ElfError(
                    "overlapping, unaligned or unaccounted kernel text".into(),
                ));
            }
            let frozen = if padding(&elf[cursor..offset]) {
                0
            } else if cursor == text.start
                && offset - cursor == 0x100
                && !syms.iter().any(|s| {
                    usize::from(s.section) == idx
                        && s.value < k.vaddr
                        && !(s.local && s.kind == 0 && s.size == 0)
                })
            {
                split_dispatch_prefix(&elf[text.clone()], &obj.kernels, target)
                    .ok_or_else(|| ElfError("unrecognized kernel dispatch prefix".into()))?
            } else {
                return Err(ElfError(
                    "unaccounted executable code between kernels".into(),
                ));
            };
            if let (Some((addr, _)), Some(desc)) = (&k.descriptor_image, &k.descriptor) {
                if addr.checked_add_signed(desc.entry_byte_offset) != Some(k.vaddr) {
                    return Err(ElfError("kernel descriptor entry mismatch".into()));
                }
            } else if obj.kernels.len() > 1 {
                return Err(ElfError(
                    "missing kernel descriptor in multi-kernel image".into(),
                ));
            }
            // Local zero-sized NOTYPE branch labels are not additional entry points.
            if syms.iter().any(|s| {
                usize::from(s.section) == idx
                    && s.value > k.vaddr
                    && s.value < limit
                    && !(s.local && s.kind == 0 && s.size == 0)
            }) {
                return Err(ElfError("extra symbol inside kernel text".into()));
            }
            slices.push(KernelTextSlice {
                name: k.name.clone(),
                target,
                file_offset: base + offset + frozen,
                len: k.code_size - frozen,
            });
            cursor = offset + k.code_size;
        }
        if !padding(&elf[cursor..text.end]) {
            return Err(ElfError("unaccounted trailing executable code".into()));
        }
    }
    Ok(slices)
}

/// Restrict in-place text rewrites to a linked image with one entry and no relocations.
pub fn single_entry_text(image: &[u8]) -> Result<(), ElfError> {
    let obj = read_code_object(image)?;
    let [k] = obj.kernels.as_slice() else {
        return Err(ElfError("expected one kernel".into()));
    };
    let trailing_padding = |tail: &[u8]| {
        tail.len() % 4 == 0
            && tail.chunks_exact(4).all(|word| {
                word == 0xbf9f0000u32.to_le_bytes() || word == 0xbf800000u32.to_le_bytes()
            })
    };
    if !matches!(
        enclosing_text(image, k),
        Some((bytes, 0)) if bytes.len() >= k.code_size && trailing_padding(&bytes[k.code_size..])
    ) || section_table(image)?
        .2
        .iter()
        .any(|s| matches!(s.kind, 4 | 9) && s.size != 0)
    {
        return Err(ElfError(
            "expected one full text symbol without relocations".into(),
        ));
    }
    Ok(())
}
