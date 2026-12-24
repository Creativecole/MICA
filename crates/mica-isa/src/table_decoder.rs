//! Full table-driven AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) machine-code decoder.
//!
//! Decode tables in `crates/mica-isa/data/{gfx942,gfx950}/isa_table.json` are generated
//! deterministically by `tools/isagen.py` from AMD's official MIT-licensed Machine-Readable
//! GPU ISA XML specifications (`amdgpu_isa_cdna3.xml`, `amdgpu_isa_cdna4.xml`).
//!
//! All 20 CDNA encoding families are decoded without external tools (`llvm-objdump` is not
//! required on Windows or Linux): `SOPP`, `SOP1`, `SOPC`, `SOPK`, `SOP2`, `SMEM`, `VOP1`,
//! `VOPC`, `VOP2` (including `DPP16`, `SDWA`, and 32-bit literals), `VOP3`, `VOP3SD`,
//! `VOP3P`, `VOP3P_MFMA`, `VOP3PX2` (128-bit CDNA 4 scaled MFMA), `DS`, `MUBUF`, `MTBUF`,
//! `FLAT`, `GLOBAL`, and `SCRATCH`.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use serde::Deserialize;

use crate::encoding::{decode_waitcnt_simm16, CodecError, DecodedWord};
use crate::target::Target;

const GFX942_TABLE_JSON: &str = include_str!("../data/gfx942/isa_table.json");
const GFX950_TABLE_JSON: &str = include_str!("../data/gfx950/isa_table.json");

#[derive(Clone, Debug, Deserialize)]
struct RawTable {
    ops: Vec<RawOpEntry>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RawOpEntry {
    pub(crate) fam: String,
    pub(crate) op: u16,
    pub(crate) mnem: String,
    pub(crate) lit: bool,
    pub(crate) ops: Vec<RawOperand>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RawOperand {
    pub(crate) field: String,
    pub(crate) dwords: u32,
    #[allow(dead_code)]
    pub(crate) out: bool,
    #[allow(dead_code)]
    #[serde(rename = "in")]
    pub(crate) input: bool,
    pub(crate) kind: String,
    #[allow(dead_code)]
    pub(crate) fmt: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Family {
    Sopp,
    Sop1,
    Sopc,
    Sopk,
    Sop2,
    Smem,
    Vop1,
    Vopc,
    Vop2,
    Vop3,
    Vop3Sd,
    Vop3P,
    Vop3PMfma,
    Vop3Px2,
    Ds,
    Mubuf,
    Mtbuf,
    Flat,
    Global,
    Scratch,
}

impl Family {
    pub(crate) fn from_str_tag(s: &str) -> Option<Self> {
        match s {
            "SOPP" => Some(Self::Sopp),
            "SOP1" => Some(Self::Sop1),
            "SOPC" => Some(Self::Sopc),
            "SOPK" => Some(Self::Sopk),
            "SOP2" => Some(Self::Sop2),
            "SMEM" => Some(Self::Smem),
            "VOP1" => Some(Self::Vop1),
            "VOPC" => Some(Self::Vopc),
            "VOP2" => Some(Self::Vop2),
            "VOP3" => Some(Self::Vop3),
            "VOP3SD" => Some(Self::Vop3Sd),
            "VOP3P" => Some(Self::Vop3P),
            "VOP3P_MFMA" => Some(Self::Vop3PMfma),
            "VOP3PX2" => Some(Self::Vop3Px2),
            "DS" => Some(Self::Ds),
            "MUBUF" => Some(Self::Mubuf),
            "MTBUF" => Some(Self::Mtbuf),
            "FLAT" => Some(Self::Flat),
            "GLOBAL" => Some(Self::Global),
            "SCRATCH" => Some(Self::Scratch),
            _ => None,
        }
    }
}

struct TargetTable {
    by_key: HashMap<(Family, u16), RawOpEntry>,
    by_mnem: HashMap<String, Vec<RawOpEntry>>,
    e32_mnems: HashSet<String>,
    mnemonics: HashSet<String>,
}

impl TargetTable {
    fn parse(json: &str) -> Self {
        let raw: RawTable = serde_json::from_str(json).expect("embedded ISA table JSON is valid");
        let mut by_key = HashMap::with_capacity(raw.ops.len());
        let mut by_mnem: HashMap<String, Vec<RawOpEntry>> = HashMap::with_capacity(raw.ops.len());
        let mut e32_mnems = HashSet::new();
        let mut mnemonics = HashSet::with_capacity(raw.ops.len());
        for entry in raw.ops {
            mnemonics.insert(entry.mnem.clone());
            if let Some(fam) = Family::from_str_tag(&entry.fam) {
                if matches!(fam, Family::Vop1 | Family::Vop2 | Family::Vopc) {
                    e32_mnems.insert(entry.mnem.clone());
                }
                by_mnem
                    .entry(entry.mnem.clone())
                    .or_default()
                    .push(entry.clone());
                by_key.insert((fam, entry.op), entry);
            }
        }
        Self {
            by_key,
            by_mnem,
            e32_mnems,
            mnemonics,
        }
    }

    fn get(&self, fam: Family, op: u16) -> Option<&RawOpEntry> {
        self.by_key.get(&(fam, op))
    }
}

fn table_for(target: Target) -> &'static TargetTable {
    static GFX942: OnceLock<TargetTable> = OnceLock::new();
    static GFX950: OnceLock<TargetTable> = OnceLock::new();
    match target {
        Target::Gfx942 => GFX942.get_or_init(|| TargetTable::parse(GFX942_TABLE_JSON)),
        Target::Gfx950 => GFX950.get_or_init(|| TargetTable::parse(GFX950_TABLE_JSON)),
    }
}

pub(crate) fn lookup_entries(target: Target, mnem: &str) -> &'static [RawOpEntry] {
    table_for(target)
        .by_mnem
        .get(mnem)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Returns true if `norm_mnemonic` appears in the official AMD CDNA 3 or CDNA 4 ISA tables.
pub fn is_known_isa_mnemonic(norm_mnemonic: &str) -> bool {
    table_for(Target::Gfx942).mnemonics.contains(norm_mnemonic)
        || table_for(Target::Gfx950).mnemonics.contains(norm_mnemonic)
}

/// Returns true if `norm_mnemonic` exists in CDNA 4 (`gfx950`) only and not CDNA 3 (`gfx942`).
pub fn is_gfx950_only_mnemonic(norm_mnemonic: &str) -> bool {
    table_for(Target::Gfx950).mnemonics.contains(norm_mnemonic)
        && !table_for(Target::Gfx942).mnemonics.contains(norm_mnemonic)
}

/// Decodes a raw AMDGCN machine-code stream for `target` using the embedded AMD XML ISA tables.
pub fn decode_stream_for_target(
    bytes: &[u8],
    target: Target,
) -> Result<Vec<DecodedWord>, CodecError> {
    decode_section(bytes, target, false)
}

/// Decode all words, including explicit linker padding between functions.
pub fn decode_text_section(bytes: &[u8], target: Target) -> Result<Vec<DecodedWord>, CodecError> {
    decode_section(bytes, target, true)
}

fn decode_section(
    bytes: &[u8],
    target: Target,
    retain_padding: bool,
) -> Result<Vec<DecodedWord>, CodecError> {
    if bytes.len() % 4 != 0 {
        return Err(CodecError::new(
            Some(bytes.len()),
            "code byte stream length must be a multiple of 4",
        ));
    }
    let tbl = table_for(target);
    let mut out = Vec::new();
    let mut off = 0usize;

    while off < bytes.len() {
        let w0 = read_u32(bytes, off)?;
        // LLVM emits `s_code_end` (0xBF9F0000) as trailing padding between kernels in `.text`.
        if w0 == 0xBF9F_0000 {
            if retain_padding {
                out.push(DecodedWord {
                    offset: off,
                    size: 4,
                    text: "s_code_end".into(),
                });
                off += 4;
                continue;
            }
            if !bytes[off..]
                .chunks_exact(4)
                .all(|word| word == 0xBF9F_0000u32.to_le_bytes())
            {
                return Err(CodecError::new(
                    Some(off),
                    "unexpected data after s_code_end padding",
                ));
            }
            break;
        }
        let (size, text) = decode_one(bytes, off, w0, target, tbl)?;
        out.push(DecodedWord {
            offset: off,
            size,
            text,
        });
        off += size;
    }

    Ok(out)
}

fn decode_one(
    bytes: &[u8],
    off: usize,
    w0: u32,
    target: Target,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    // --- 1. SOPP / SOPC / SOP1 (bits [31:23] = 0x17F / 0x17E / 0x17D) ---
    match w0 >> 23 {
        0x17F => return decode_sopp(off, w0, tbl),
        0x17E => return decode_sopc(bytes, off, w0, tbl),
        0x17D => return decode_sop1(bytes, off, w0, tbl),
        _ => {}
    }

    // --- 2. SOPK (bits [31:28] == 0b1011 = 0xB, excluding SOP1/SOPC/SOPP above) ---
    if (w0 >> 28) == 0xB {
        return decode_sopk(bytes, off, w0, tbl);
    }

    // --- 3. SOP2 (bits [31:30] == 0b10, excluding SOPK/SOP1/SOPC/SOPP above) ---
    if (w0 >> 30) == 0b10 {
        return decode_sop2(bytes, off, w0, tbl);
    }

    // --- 4. VOP1 (bits [31:25] == 0b0111111 = 0x3F) ---
    if (w0 >> 25) == 0x3F {
        return decode_vop1(bytes, off, w0, tbl);
    }

    // --- 5. VOPC (bits [31:25] == 0b0111110 = 0x3E) ---
    if (w0 >> 25) == 0x3E {
        return decode_vopc(bytes, off, w0, tbl);
    }

    // --- 6. VOP2 (bit [31] == 0, excluding VOP1/VOPC above) ---
    if (w0 >> 31) == 0 {
        return decode_vop2(bytes, off, w0, tbl);
    }

    // --- 7. 64-bit / 128-bit encodings (bits [31:30] == 0b11) ---
    // Check 9-bit VOP3P / VOP3P_MFMA / VOP3PX2 prefix first: bits [31:23] == 0b110100111 = 0x1A7.
    if (w0 >> 23) == 0x1A7 {
        if target == Target::Gfx950 {
            if let Some(decoded) = try_decode_vop3px2(bytes, off, w0, tbl)? {
                return Ok(decoded);
            }
        }
        return decode_vop3p(bytes, off, w0, tbl);
    }

    match w0 >> 26 {
        0x30 => decode_smem(bytes, off, w0, tbl),
        0x34 => decode_vop3(bytes, off, w0, tbl),
        0x36 => decode_ds(bytes, off, w0, tbl),
        0x37 => decode_flat_global_scratch(bytes, off, w0, tbl),
        0x38 => decode_mubuf(bytes, off, w0, tbl),
        0x3A => decode_mtbuf(bytes, off, w0, tbl),
        _ => Err(CodecError::new(
            Some(off),
            format!("unrecognized CDNA instruction encoding word {w0:#010x}"),
        )),
    }
}

fn decode_sopp(off: usize, w0: u32, tbl: &TargetTable) -> Result<(usize, String), CodecError> {
    let op = ((w0 >> 16) & 0x7F) as u16;
    let simm = (w0 & 0xFFFF) as u16;
    let Some(entry) = tbl.get(Family::Sopp, op) else {
        return Err(CodecError::new(
            Some(off),
            format!("unknown SOPP opcode {op:#x} (word {w0:#010x})"),
        ));
    };
    if entry.mnem == "s_waitcnt" {
        return Ok((4, format_waitcnt(simm)));
    }
    if entry.ops.is_empty() {
        return Ok((4, entry.mnem.clone()));
    }
    let kind = entry.ops[0].kind.as_str();
    let arg = match kind {
        "OPR_LABEL" => {
            let target = (off as i64) + 4 + (i64::from(simm as i16) * 4);
            format!(".L{target:x}")
        }
        "OPR_SENDMSG" => format!("sendmsg({simm:#x})"),
        _ => {
            if entry.mnem == "s_nop" {
                format!("{simm}")
            } else {
                format!("{simm:#x}")
            }
        }
    };
    Ok((4, format!("{} {arg}", entry.mnem)))
}

fn decode_sop1(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let op = ((w0 >> 8) & 0xFF) as u16;
    let ssrc0 = (w0 & 0xFF) as u8;
    let entry = tbl
        .get(Family::Sop1, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown SOP1 opcode {op:#x}")))?;

    let mut size = 4usize;
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "sdst" => parts.push(fmt_sdst(sdst, o.dwords)),
            "ssrc0" => {
                let (ns, txt) = decode_ssrc_maybe_lit(bytes, off, ssrc0, o.dwords, size)?;
                size = ns;
                parts.push(txt);
            }
            _ => {}
        }
    }
    Ok((size, join_mnem(&entry.mnem, &parts)))
}

fn decode_sopc(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let op = ((w0 >> 16) & 0x7F) as u16;
    let ssrc1 = ((w0 >> 8) & 0xFF) as u8;
    let ssrc0 = (w0 & 0xFF) as u8;
    let entry = tbl
        .get(Family::Sopc, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown SOPC opcode {op:#x}")))?;

    let mut size = 4usize;
    let mut lit_consumed = false;
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "ssrc0" => {
                let (ns, txt, used) = decode_ssrc_once(bytes, off, ssrc0, o.dwords, size, false)?;
                size = ns;
                lit_consumed |= used;
                parts.push(txt);
            }
            "ssrc1" => {
                if o.kind == "OPR_SIMM4" {
                    parts.push(format!("{ssrc1}"));
                } else {
                    let (ns, txt, used) =
                        decode_ssrc_once(bytes, off, ssrc1, o.dwords, size, lit_consumed)?;
                    size = ns;
                    lit_consumed |= used;
                    parts.push(txt);
                }
            }
            _ => {}
        }
    }
    Ok((size, join_mnem(&entry.mnem, &parts)))
}

fn decode_sopk(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let op = ((w0 >> 23) & 0x1F) as u16;
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let simm = (w0 & 0xFFFF) as u16;
    let entry = tbl
        .get(Family::Sopk, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown SOPK opcode {op:#x}")))?;

    let mut size = 4usize;
    let mut parts = Vec::with_capacity(entry.ops.len() + 1);
    for o in &entry.ops {
        match o.field.as_str() {
            "sdst" => parts.push(fmt_sdst(sdst, o.dwords)),
            "simm16" => {
                if o.kind == "OPR_LABEL" {
                    let target = (off as i64) + 4 + (i64::from(simm as i16) * 4);
                    parts.push(format!(".L{target:x}"));
                } else if o.kind == "OPR_HWREG" {
                    parts.push(format!("hwreg({simm:#x})"));
                } else {
                    parts.push(format!("{}", simm as i16));
                }
            }
            _ => {}
        }
    }
    if entry.lit {
        let lit = read_u32(bytes, off + size)?;
        size += 4;
        parts.push(format!("{lit:#x}"));
    }
    Ok((size, join_mnem(&entry.mnem, &parts)))
}

fn decode_sop2(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let op = ((w0 >> 23) & 0x7F) as u16;
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let ssrc1 = ((w0 >> 8) & 0xFF) as u8;
    let ssrc0 = (w0 & 0xFF) as u8;
    let entry = tbl
        .get(Family::Sop2, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown SOP2 opcode {op:#x}")))?;

    let mut size = 4usize;
    let mut lit_consumed = false;
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "sdst" => parts.push(fmt_sdst(sdst, o.dwords)),
            "ssrc0" => {
                let (ns, txt, used) = decode_ssrc_once(bytes, off, ssrc0, o.dwords, size, false)?;
                size = ns;
                lit_consumed |= used;
                parts.push(txt);
            }
            "ssrc1" => {
                if o.kind == "OPR_SIMM4" {
                    parts.push(format!("{ssrc1}"));
                } else {
                    let (ns, txt, used) =
                        decode_ssrc_once(bytes, off, ssrc1, o.dwords, size, lit_consumed)?;
                    size = ns;
                    lit_consumed |= used;
                    parts.push(txt);
                }
            }
            _ => {}
        }
    }
    Ok((size, join_mnem(&entry.mnem, &parts)))
}

fn decode_smem(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let w1 = read_u32(bytes, off + 4)?;
    let op = ((w0 >> 18) & 0xFF) as u16;
    let imm = ((w0 >> 17) & 1) != 0;
    let glc = ((w0 >> 16) & 1) != 0;
    let soffset_en = ((w0 >> 14) & 1) != 0;
    let sdata = ((w0 >> 6) & 0x7F) as u8;
    let sbase = (w0 & 0x3F) * 2;
    let offset21 = w1 & 0x001F_FFFF;
    let soffset = ((w1 >> 25) & 0x7F) as u8;

    let entry = tbl
        .get(Family::Smem, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown SMEM opcode {op:#x}")))?;

    let is_buf_smem = entry.mnem.starts_with("s_buffer_") || entry.mnem.contains("_buffer");
    let fmt_smem_off = |raw: u32| -> String {
        if is_buf_smem {
            format!("{raw:#x}")
        } else {
            let signed = ((raw as i32) << 11) >> 11;
            if signed < 0 {
                format!("-{:#x}", signed.unsigned_abs())
            } else {
                format!("{signed:#x}")
            }
        }
    };
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "sdata" => {
                if o.kind == "OPR_SIMM8" {
                    parts.push(format!("{sdata}"));
                } else {
                    parts.push(fmt_sdst(sdata, o.dwords));
                }
            }
            "sbase" => parts.push(fmt_reg('s', sbase, o.dwords)),
            "soffset" => {
                if imm && !soffset_en {
                    parts.push(fmt_smem_off(offset21));
                } else if !imm {
                    parts.push(fmt_sdst((offset21 & 0x7F) as u8, 1));
                } else {
                    parts.push(fmt_sdst(soffset, 1));
                }
            }
            _ => {}
        }
    }
    let mut text = join_mnem(&entry.mnem, &parts);
    if imm && soffset_en && offset21 != 0 {
        text.push_str(&format!(" offset:{}", fmt_smem_off(offset21)));
    }
    if glc {
        text.push_str(" glc");
    }
    Ok((8, text))
}

fn decode_vop1(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let vdst = (w0 >> 17) & 0xFF;
    let op = ((w0 >> 9) & 0xFF) as u16;
    let src0 = (w0 & 0x1FF) as u16;
    let entry = tbl
        .get(Family::Vop1, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown VOP1 opcode {op:#x}")))?;

    let mut mnem = entry.mnem.clone();
    let mut size = 4usize;
    let mut suffix_mods = String::new();
    let mut parts = Vec::with_capacity(entry.ops.len());

    for o in &entry.ops {
        match o.field.as_str() {
            "vdst" => {
                if o.kind == "OPR_SREG_NOVCC" {
                    parts.push(fmt_sdst(vdst as u8, o.dwords));
                } else if o.kind == "OPR_ACCVGPR" {
                    parts.push(fmt_reg('a', vdst, o.dwords));
                } else {
                    parts.push(fmt_reg('v', vdst, o.dwords));
                }
            }
            "src0" => {
                if src0 == 250 {
                    let dpp = read_u32(bytes, off + size)?;
                    size += 4;
                    mnem.push_str("_dpp");
                    let vsrc0 = dpp & 0xFF;
                    let src0_neg = ((dpp >> 20) & 1) != 0;
                    let src0_abs = ((dpp >> 21) & 1) != 0;
                    parts.push(fmt_mod_operand(
                        fmt_reg('v', vsrc0, o.dwords),
                        src0_neg,
                        src0_abs,
                        false,
                    ));
                    suffix_mods = fmt_dpp_mods(dpp);
                } else if src0 == 249 {
                    let sdwa = read_u32(bytes, off + size)?;
                    size += 4;
                    mnem.push_str("_sdwa");
                    let vsrc0 = sdwa & 0xFF;
                    let s0 = ((sdwa >> 23) & 1) != 0;
                    let s0_sext = ((sdwa >> 19) & 1) != 0;
                    let s0_neg = ((sdwa >> 20) & 1) != 0;
                    let s0_abs = ((sdwa >> 21) & 1) != 0;
                    let base = if s0 {
                        fmt_inline_ssrc(vsrc0 as u8, o.dwords)
                    } else {
                        fmt_reg('v', vsrc0, o.dwords)
                    };
                    parts.push(fmt_mod_operand(base, s0_neg, s0_abs, s0_sext));
                    suffix_mods = fmt_sdwa_mods(sdwa, false);
                } else {
                    let is_acc = o.kind == "OPR_SRC_ACCVGPR";
                    let (ns, txt) = decode_vsrc9(bytes, off, src0, o.dwords, is_acc, size)?;
                    size = ns;
                    parts.push(txt);
                }
            }
            _ => {}
        }
    }
    Ok((size, format!("{}{}", join_mnem(&mnem, &parts), suffix_mods)))
}

fn decode_vopc(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let op = ((w0 >> 17) & 0xFF) as u16;
    let vsrc1 = (w0 >> 9) & 0xFF;
    let src0 = (w0 & 0x1FF) as u16;
    let entry = tbl
        .get(Family::Vopc, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown VOPC opcode {op:#x}")))?;

    let mut mnem = entry.mnem.clone();
    let mut size = 4usize;
    let mut suffix_mods = String::new();
    let mut parts = Vec::with_capacity(entry.ops.len() + 1);
    let sdwa_word = if src0 == 249 {
        let w = read_u32(bytes, off + size)?;
        size += 4;
        mnem.push_str("_sdwa");
        Some(w)
    } else {
        None
    };
    if let Some(sdwa) = sdwa_word {
        // SDWAB stores sdst in bits [14:8] (bit 15 selects sdst vs vcc).
        if ((sdwa >> 15) & 1) != 0 {
            parts.push(fmt_sdst(((sdwa >> 8) & 0x7F) as u8, 2));
        } else {
            parts.push("vcc".to_owned());
        }
    } else {
        // Standard AMDGCN syntax includes explicit `vcc` destination on VOPC compares.
        parts.push("vcc".to_owned());
    }

    for o in &entry.ops {
        match o.field.as_str() {
            "src0" => {
                if let Some(sdwa) = sdwa_word {
                    let vsrc0 = sdwa & 0xFF;
                    let s0 = ((sdwa >> 23) & 1) != 0;
                    let s0_sext = ((sdwa >> 19) & 1) != 0;
                    let s0_neg = ((sdwa >> 20) & 1) != 0;
                    let s0_abs = ((sdwa >> 21) & 1) != 0;
                    let base = if s0 {
                        fmt_inline_ssrc(vsrc0 as u8, o.dwords)
                    } else {
                        fmt_reg('v', vsrc0, o.dwords)
                    };
                    parts.push(fmt_mod_operand(base, s0_neg, s0_abs, s0_sext));
                    suffix_mods = fmt_sdwa_mods(sdwa, true);
                } else {
                    let (ns, txt) = decode_vsrc9(bytes, off, src0, o.dwords, false, size)?;
                    size = ns;
                    parts.push(txt);
                }
            }
            "vsrc1" => {
                if let Some(sdwa) = sdwa_word {
                    let s1 = ((sdwa >> 31) & 1) != 0;
                    let s1_sext = ((sdwa >> 27) & 1) != 0;
                    let s1_neg = ((sdwa >> 28) & 1) != 0;
                    let s1_abs = ((sdwa >> 29) & 1) != 0;
                    let base = if s1 {
                        fmt_inline_ssrc(vsrc1 as u8, o.dwords)
                    } else {
                        fmt_reg('v', vsrc1, o.dwords)
                    };
                    parts.push(fmt_mod_operand(base, s1_neg, s1_abs, s1_sext));
                } else {
                    parts.push(fmt_reg('v', vsrc1, o.dwords));
                }
            }
            _ => {}
        }
    }
    Ok((size, format!("{}{}", join_mnem(&mnem, &parts), suffix_mods)))
}

fn decode_vop2(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let op = ((w0 >> 25) & 0x3F) as u16;
    let vdst = (w0 >> 17) & 0xFF;
    let vsrc1 = (w0 >> 9) & 0xFF;
    let src0 = (w0 & 0x1FF) as u16;
    let entry = tbl
        .get(Family::Vop2, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown VOP2 opcode {op:#x}")))?;

    let mut mnem = entry.mnem.clone();
    let mut size = 4usize;
    let mut suffix_mods = String::new();
    let mut parts = Vec::with_capacity(entry.ops.len());
    let mut saved_lit: Option<u32> = None;

    let mut dpp_word = None;
    let mut sdwa_word = None;
    if src0 == 250 {
        dpp_word = Some(read_u32(bytes, off + size)?);
        size += 4;
        mnem.push_str("_dpp");
    } else if src0 == 249 {
        sdwa_word = Some(read_u32(bytes, off + size)?);
        size += 4;
        mnem.push_str("_sdwa");
    }

    for o in &entry.ops {
        match o.field.as_str() {
            "vdst" => parts.push(fmt_reg('v', vdst, o.dwords)),
            "vsrc1" => {
                if let Some(dpp) = dpp_word {
                    let s1_neg = ((dpp >> 22) & 1) != 0;
                    let s1_abs = ((dpp >> 23) & 1) != 0;
                    parts.push(fmt_mod_operand(
                        fmt_reg('v', vsrc1, o.dwords),
                        s1_neg,
                        s1_abs,
                        false,
                    ));
                } else if let Some(sdwa) = sdwa_word {
                    let s1 = ((sdwa >> 31) & 1) != 0;
                    let s1_sext = ((sdwa >> 27) & 1) != 0;
                    let s1_neg = ((sdwa >> 28) & 1) != 0;
                    let s1_abs = ((sdwa >> 29) & 1) != 0;
                    let base = if s1 {
                        fmt_inline_ssrc(vsrc1 as u8, o.dwords)
                    } else {
                        fmt_reg('v', vsrc1, o.dwords)
                    };
                    parts.push(fmt_mod_operand(base, s1_neg, s1_abs, s1_sext));
                } else {
                    parts.push(fmt_reg('v', vsrc1, o.dwords));
                }
            }
            "src0" => {
                if let Some(dpp) = dpp_word {
                    let vsrc0 = dpp & 0xFF;
                    let s0_neg = ((dpp >> 20) & 1) != 0;
                    let s0_abs = ((dpp >> 21) & 1) != 0;
                    parts.push(fmt_mod_operand(
                        fmt_reg('v', vsrc0, o.dwords),
                        s0_neg,
                        s0_abs,
                        false,
                    ));
                    suffix_mods = fmt_dpp_mods(dpp);
                } else if let Some(sdwa) = sdwa_word {
                    let vsrc0 = sdwa & 0xFF;
                    let s0 = ((sdwa >> 23) & 1) != 0;
                    let s0_sext = ((sdwa >> 19) & 1) != 0;
                    let s0_neg = ((sdwa >> 20) & 1) != 0;
                    let s0_abs = ((sdwa >> 21) & 1) != 0;
                    let base = if s0 {
                        fmt_inline_ssrc(vsrc0 as u8, o.dwords)
                    } else {
                        fmt_reg('v', vsrc0, o.dwords)
                    };
                    parts.push(fmt_mod_operand(base, s0_neg, s0_abs, s0_sext));
                    suffix_mods = fmt_sdwa_mods(sdwa, false);
                } else {
                    if src0 == 255 {
                        saved_lit = Some(read_u32(bytes, off + size)?);
                    }
                    let (ns, txt) = decode_vsrc9(bytes, off, src0, o.dwords, false, size)?;
                    size = ns;
                    parts.push(txt);
                }
            }
            "simm32" => {
                let lit = if let Some(prev) = saved_lit {
                    prev
                } else {
                    let v = read_u32(bytes, off + size)?;
                    size += 4;
                    saved_lit = Some(v);
                    v
                };
                parts.push(format!("{lit:#x}"));
            }
            _ => {}
        }
    }
    if entry.lit && !entry.ops.iter().any(|o| o.field == "simm32") {
        let lit = if let Some(prev) = saved_lit {
            prev
        } else {
            let v = read_u32(bytes, off + size)?;
            size += 4;
            v
        };
        parts.push(format!("{lit:#x}"));
    }
    if entry.mnem == "v_cndmask_b32" {
        parts.push("vcc".to_owned());
    }
    Ok((size, format!("{}{}", join_mnem(&mnem, &parts), suffix_mods)))
}

fn decode_vop3(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let w1 = read_u32(bytes, off + 4)?;
    let op = ((w0 >> 16) & 0x3FF) as u16;
    let vdst = w0 & 0xFF;
    let sdst = ((w0 >> 8) & 0x7F) as u8;
    let clamp = ((w0 >> 15) & 1) != 0;
    let src0 = (w1 & 0x1FF) as u16;
    let src1 = ((w1 >> 9) & 0x1FF) as u16;
    let src2 = ((w1 >> 18) & 0x1FF) as u16;

    let (entry, is_sd) = if let Some(e) = tbl.get(Family::Vop3, op) {
        (e, false)
    } else if let Some(e) = tbl.get(Family::Vop3Sd, op) {
        (e, true)
    } else {
        return Err(CodecError::new(
            Some(off),
            format!("unknown VOP3/VOP3SD opcode {op:#x} (w0={w0:#010x})"),
        ));
    };

    let abs_bits = (w0 >> 8) & 0x7;
    let op_sel = (w0 >> 11) & 0xF;
    let omod = (w1 >> 27) & 0x3;
    let neg_bits = (w1 >> 29) & 0x7;
    let is_bitop3 = matches!(entry.mnem.as_str(), "v_bitop3_b16" | "v_bitop3_b32");
    let is_permlane_swap = matches!(
        entry.mnem.as_str(),
        "v_permlane16_swap_b32" | "v_permlane32_swap_b32"
    );

    let mut mnem = entry.mnem.clone();
    if tbl.e32_mnems.contains(&entry.mnem) {
        mnem.push_str("_e64");
    }

    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "vdst" => {
                if o.kind == "OPR_SDST" || o.kind == "OPR_SREG" || o.kind == "OPR_SREG_NOVCC" {
                    parts.push(fmt_sdst(vdst as u8, o.dwords));
                } else if o.kind == "OPR_ACCVGPR" {
                    parts.push(fmt_reg('a', vdst, o.dwords));
                } else {
                    parts.push(fmt_reg('v', vdst, o.dwords));
                }
            }
            "sdst" if is_sd => parts.push(fmt_sdst(sdst, o.dwords)),
            "src0" | "src1" | "src2" => {
                let (idx, code) = match o.field.as_str() {
                    "src0" => (0, src0),
                    "src1" => (1, src1),
                    _ => (2, src2),
                };
                let base = fmt_vop3_src(code, o.dwords, o.kind == "OPR_SRC_ACCVGPR");
                if is_sd || is_bitop3 {
                    parts.push(base);
                } else {
                    parts.push(fmt_mod_operand(
                        base,
                        (neg_bits & (1 << idx)) != 0,
                        (abs_bits & (1 << idx)) != 0,
                        false,
                    ));
                }
            }
            _ => {}
        }
    }
    let mut text = join_mnem(&mnem, &parts);
    if is_bitop3 {
        let imm8 = (neg_bits & 7) | ((abs_bits & 7) << 3) | ((omod & 3) << 6);
        text.push_str(&format!(" bitop3:{imm8:#x}"));
    } else if is_permlane_swap {
        if (op_sel & 2) != 0 {
            text.push_str(" bound_ctrl:1");
        }
        let rest = op_sel & !2;
        if rest != 0 {
            text.push_str(&format!(
                " op_sel:[{},{},{}]",
                rest & 1,
                (rest >> 1) & 1,
                (rest >> 3) & 1
            ));
        }
    } else if !is_sd && op_sel != 0 {
        if entry.mnem == "v_cvt_scalef32_pk_bf16_fp8"
            || matches!(entry.mnem.as_str(), "v_cvt_pk_fp8_f32" | "v_cvt_pk_bf8_f32")
        {
            text.push_str(&format!(
                " op_sel:[{},{},{}]",
                op_sel & 1,
                (op_sel >> 1) & 1,
                (op_sel >> 3) & 1
            ));
        } else {
            text.push_str(&format!(
                " op_sel:[{},{},{},{}]",
                op_sel & 1,
                (op_sel >> 1) & 1,
                (op_sel >> 2) & 1,
                (op_sel >> 3) & 1
            ));
        }
    }
    if clamp {
        text.push_str(" clamp");
    }
    if !is_sd && !is_bitop3 {
        match omod {
            1 => text.push_str(" mul:2"),
            2 => text.push_str(" mul:4"),
            3 => text.push_str(" div:2"),
            _ => {}
        }
    }
    Ok((8, text))
}

fn try_decode_vop3px2(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<Option<(usize, String)>, CodecError> {
    let hi16 = (w0 >> 16) as u16;
    if !matches!(hi16, 0xD3AC..=0xD3AE) {
        return Ok(None);
    }
    if off + 16 > bytes.len() {
        return Ok(None);
    }
    let w2 = read_u32(bytes, off + 8)?;
    let w2_hi16 = (w2 >> 16) as u16;
    let is_x2 = if hi16 == 0xD3AC {
        matches!(w2_hi16, 0xD3AD | 0xD3AE)
    } else {
        w2_hi16 == hi16 && (w0 & 0xFF) == 0
    };
    if !is_x2 {
        return Ok(None);
    }

    let w1 = read_u32(bytes, off + 4)?;
    let w3 = read_u32(bytes, off + 12)?;
    let op = ((w2 >> 16) & 0x7F) as u16;
    let Some(entry) = tbl.get(Family::Vop3Px2, op) else {
        return Ok(None);
    };

    let vdst = w2 & 0xFF;
    let acc_cd = ((w2 >> 15) & 1) != 0;
    let cbsz = (w2 >> 8) & 0x7;
    let src0 = (w3 & 0x1FF) as u16;
    let src1 = ((w3 >> 9) & 0x1FF) as u16;
    let src2 = ((w3 >> 18) & 0x1FF) as u16;
    let acc_ab = (w3 >> 27) & 0x3;
    let blgp = (w3 >> 29) & 0x7;
    let scale_src0 = (w1 & 0x1FF) as u16;
    let scale_src1 = ((w1 >> 9) & 0x1FF) as u16;
    let op_sel = (w0 >> 11) & 0x7;
    let op_sel_hi = ((w1 >> 27) & 0x3) | (((w0 >> 14) & 1) << 2);

    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "vdst" => parts.push(fmt_reg(if acc_cd { 'a' } else { 'v' }, vdst, o.dwords)),
            "src0" => parts.push(fmt_vop3_src(
                src0,
                super::mx_width(cbsz, o.dwords),
                (acc_ab & 1) != 0,
            )),
            "src1" => parts.push(fmt_vop3_src(
                src1,
                super::mx_width(blgp, o.dwords),
                (acc_ab & 2) != 0,
            )),
            "src2" => parts.push(fmt_vop3_src(src2, o.dwords, acc_cd)),
            "scale_src0" => parts.push(fmt_vop3_src(scale_src0, o.dwords, false)),
            "scale_src1" => parts.push(fmt_vop3_src(scale_src1, o.dwords, false)),
            _ => {}
        }
    }
    let mut text = join_mnem(&entry.mnem, &parts);
    if op_sel != 0 {
        text.push_str(&format!(
            " op_sel:[{},{},{}]",
            op_sel & 1,
            (op_sel >> 1) & 1,
            (op_sel >> 2) & 1
        ));
    }
    if op_sel_hi != 0 {
        text.push_str(&format!(
            " op_sel_hi:[{},{},{}]",
            op_sel_hi & 1,
            (op_sel_hi >> 1) & 1,
            (op_sel_hi >> 2) & 1
        ));
    }
    if cbsz != 0 {
        text.push_str(&format!(" cbsz:{cbsz}"));
    }
    if blgp != 0 {
        text.push_str(&format!(" blgp:{blgp}"));
    }
    Ok(Some((16, text)))
}

fn decode_vop3p(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let w1 = read_u32(bytes, off + 4)?;
    let op = ((w0 >> 16) & 0x7F) as u16;
    let vdst = w0 & 0xFF;
    let acc_cd = ((w0 >> 15) & 1) != 0;
    let src0 = (w1 & 0x1FF) as u16;
    let src1 = ((w1 >> 9) & 0x1FF) as u16;
    let src2 = ((w1 >> 18) & 0x1FF) as u16;
    let acc_ab = (w1 >> 27) & 0x3;

    let (entry, is_mfma) = if let Some(e) = tbl.get(Family::Vop3PMfma, op) {
        (e, true)
    } else if let Some(e) = tbl.get(Family::Vop3P, op) {
        (e, false)
    } else {
        return Err(CodecError::new(
            Some(off),
            format!("unknown VOP3P/MFMA opcode {op:#x} (w0={w0:#010x})"),
        ));
    };

    let mut parts = Vec::with_capacity(entry.ops.len());
    let width = |fmt, default| {
        if entry.mnem.ends_with("_f8f6f4") {
            super::mx_width(fmt, default)
        } else {
            default
        }
    };
    for o in &entry.ops {
        match o.field.as_str() {
            "vdst" => {
                let file = if o.kind == "OPR_ACCVGPR" || (is_mfma && acc_cd) {
                    'a'
                } else {
                    'v'
                };
                parts.push(fmt_reg(file, vdst, o.dwords));
            }
            "src0" => {
                let is_acc = o.kind == "OPR_SRC_ACCVGPR" || (is_mfma && (acc_ab & 1) != 0);
                parts.push(fmt_vop3_src(src0, width((w0 >> 8) & 7, o.dwords), is_acc));
            }
            "src1" => {
                let is_acc = o.kind == "OPR_SRC_ACCVGPR" || (is_mfma && (acc_ab & 2) != 0);
                parts.push(fmt_vop3_src(src1, width(w1 >> 29, o.dwords), is_acc));
            }
            "src2" => {
                let is_smfmac = entry.mnem.starts_with("v_smfmac_");
                let is_acc = !is_smfmac && (o.kind == "OPR_SRC_ACCVGPR" || (is_mfma && acc_cd));
                parts.push(fmt_vop3_src(src2, o.dwords, is_acc));
            }
            _ => {}
        }
    }
    let mut text = join_mnem(&entry.mnem, &parts);
    if is_mfma {
        let cbsz = (w0 >> 8) & 0x7;
        let abid = (w0 >> 11) & 0xF;
        let blgp = (w1 >> 29) & 0x7;
        if cbsz != 0 {
            text.push_str(&format!(" cbsz:{cbsz}"));
        }
        if abid != 0 {
            text.push_str(&format!(" abid:{abid}"));
        }
        if blgp != 0 {
            text.push_str(&format!(" blgp:{blgp}"));
        }
    } else {
        let neg_hi = (w0 >> 8) & 0x7;
        let op_sel = (w0 >> 11) & 0x7;
        let op_sel_hi = ((w1 >> 27) & 0x3) | (((w0 >> 14) & 1) << 2);
        let neg_lo = (w1 >> 29) & 0x7;
        if op_sel != 0 {
            text.push_str(&format!(
                " op_sel:[{},{},{}]",
                op_sel & 1,
                (op_sel >> 1) & 1,
                (op_sel >> 2) & 1
            ));
        }
        if op_sel_hi != 7 {
            text.push_str(&format!(
                " op_sel_hi:[{},{},{}]",
                op_sel_hi & 1,
                (op_sel_hi >> 1) & 1,
                (op_sel_hi >> 2) & 1
            ));
        }
        if neg_lo != 0 {
            text.push_str(&format!(
                " neg_lo:[{},{},{}]",
                neg_lo & 1,
                (neg_lo >> 1) & 1,
                (neg_lo >> 2) & 1
            ));
        }
        if neg_hi != 0 {
            text.push_str(&format!(
                " neg_hi:[{},{},{}]",
                neg_hi & 1,
                (neg_hi >> 1) & 1,
                (neg_hi >> 2) & 1
            ));
        }
    }
    Ok((8, text))
}

fn decode_ds(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let w1 = read_u32(bytes, off + 4)?;
    let offset0 = w0 & 0xFF;
    let offset1 = (w0 >> 8) & 0xFF;
    let gds = ((w0 >> 16) & 1) != 0;
    let op = ((w0 >> 17) & 0xFF) as u16;
    let acc = ((w0 >> 25) & 1) != 0;
    let addr = w1 & 0xFF;
    let data0 = (w1 >> 8) & 0xFF;
    let data1 = (w1 >> 16) & 0xFF;
    let vdst = (w1 >> 24) & 0xFF;

    let entry = tbl
        .get(Family::Ds, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown DS opcode {op:#x}")))?;

    let data_file = if acc { 'a' } else { 'v' };
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "vdst" => parts.push(fmt_reg(data_file, vdst, o.dwords)),
            "addr" => parts.push(fmt_reg('v', addr, o.dwords)),
            "data0" => parts.push(fmt_reg(data_file, data0, o.dwords)),
            "data1" => parts.push(fmt_reg(data_file, data1, o.dwords)),
            _ => {}
        }
    }
    let mut text = join_mnem(&entry.mnem, &parts);
    let is_two_offset = entry.mnem.contains("read2")
        || entry.mnem.contains("write2")
        || entry.mnem.contains("wrxchg2");
    if is_two_offset {
        if offset0 != 0 {
            text.push_str(&format!(" offset0:{offset0}"));
        }
        if offset1 != 0 {
            text.push_str(&format!(" offset1:{offset1}"));
        }
    } else {
        let offset16 = offset0 | (offset1 << 8);
        if offset16 != 0 {
            text.push_str(&format!(" offset:{offset16}"));
        }
    }
    if gds {
        text.push_str(" gds");
    }
    Ok((8, text))
}

fn decode_mubuf(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let w1 = read_u32(bytes, off + 4)?;
    let offset = w0 & 0x0FFF;
    let offen = ((w0 >> 12) & 1) != 0;
    let idxen = ((w0 >> 13) & 1) != 0;
    let sc0 = ((w0 >> 14) & 1) != 0;
    let sc1 = ((w0 >> 15) & 1) != 0;
    let lds = ((w0 >> 16) & 1) != 0;
    let nt = ((w0 >> 17) & 1) != 0;
    let op = ((w0 >> 18) & 0x7F) as u16;
    let vaddr = w1 & 0xFF;
    let vdata = (w1 >> 8) & 0xFF;
    let srsrc = ((w1 >> 16) & 0x1F) * 4;
    let acc = ((w1 >> 23) & 1) != 0;
    let soffset = ((w1 >> 24) & 0xFF) as u8;

    let entry = tbl
        .get(Family::Mubuf, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown MUBUF opcode {op:#x}")))?;

    let data_file = if acc { 'a' } else { 'v' };
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "vdata" => {
                if !lds {
                    parts.push(fmt_reg(data_file, vdata, o.dwords));
                }
            }
            "vaddr" => {
                if offen || idxen {
                    let vaddr_dw = if offen && idxen { 2 } else { 1 };
                    parts.push(fmt_reg('v', vaddr, vaddr_dw));
                } else {
                    parts.push("off".to_owned());
                }
            }
            "srsrc" => parts.push(fmt_reg('s', srsrc, 4)),
            "soffset" => parts.push(fmt_inline_ssrc(soffset, 1)),
            _ => {}
        }
    }
    let mut text = join_mnem(&entry.mnem, &parts);
    if idxen {
        text.push_str(" idxen");
    }
    if offen {
        text.push_str(" offen");
    }
    if offset != 0 {
        text.push_str(&format!(" offset:{offset}"));
    }
    if sc0 {
        text.push_str(" sc0");
    }
    if sc1 {
        text.push_str(" sc1");
    }
    if nt {
        text.push_str(" nt");
    }
    if lds {
        text.push_str(" lds");
    }
    Ok((8, text))
}

fn decode_mtbuf(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let w1 = read_u32(bytes, off + 4)?;
    let offset = w0 & 0x0FFF;
    let offen = ((w0 >> 12) & 1) != 0;
    let idxen = ((w0 >> 13) & 1) != 0;
    let sc0 = ((w0 >> 14) & 1) != 0;
    let op = ((w0 >> 15) & 0xF) as u16;
    let dfmt = (w0 >> 19) & 0xF;
    let nfmt = (w0 >> 23) & 0x7;
    let vaddr = w1 & 0xFF;
    let vdata = (w1 >> 8) & 0xFF;
    let srsrc = ((w1 >> 16) & 0x1F) * 4;
    let sc1 = ((w1 >> 21) & 1) != 0;
    let nt = ((w1 >> 22) & 1) != 0;
    let acc = ((w1 >> 23) & 1) != 0;
    let soffset = ((w1 >> 24) & 0xFF) as u8;

    let entry = tbl
        .get(Family::Mtbuf, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown MTBUF opcode {op:#x}")))?;

    let data_file = if acc { 'a' } else { 'v' };
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "vdata" => parts.push(fmt_reg(data_file, vdata, o.dwords)),
            "vaddr" => {
                if offen || idxen {
                    parts.push(fmt_reg('v', vaddr, if offen && idxen { 2 } else { 1 }));
                } else {
                    parts.push("off".to_owned());
                }
            }
            "srsrc" => parts.push(fmt_reg('s', srsrc, 4)),
            "soffset" => parts.push(fmt_inline_ssrc(soffset, 1)),
            _ => {}
        }
    }
    let mut text = join_mnem(&entry.mnem, &parts);
    if dfmt != 0 || nfmt != 0 {
        text.push_str(&format!(" format:[{dfmt},{nfmt}]"));
    }
    if idxen {
        text.push_str(" idxen");
    }
    if offen {
        text.push_str(" offen");
    }
    if offset != 0 {
        text.push_str(&format!(" offset:{offset}"));
    }
    if sc0 {
        text.push_str(" sc0");
    }
    if sc1 {
        text.push_str(" sc1");
    }
    if nt {
        text.push_str(" nt");
    }
    Ok((8, text))
}

fn decode_flat_global_scratch(
    bytes: &[u8],
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    let w1 = read_u32(bytes, off + 4)?;
    let seg = (w0 >> 14) & 0x3;
    let sc0 = ((w0 >> 16) & 1) != 0;
    let nt = ((w0 >> 17) & 1) != 0;
    let op = ((w0 >> 18) & 0x7F) as u16;
    let sc1 = ((w0 >> 25) & 1) != 0;
    let addr = w1 & 0xFF;
    let data = (w1 >> 8) & 0xFF;
    let saddr = ((w1 >> 16) & 0x7F) as u8;
    let acc = ((w1 >> 23) & 1) != 0;
    let vdst = (w1 >> 24) & 0xFF;

    let sve = ((w0 >> 13) & 1) != 0;
    let (fam, offset_signed): (Family, i32) = match seg {
        0 => (Family::Flat, (w0 & 0x0FFF) as i32),
        1 => (Family::Scratch, sign_extend_13(w0 & 0x1FFF)),
        2 => (Family::Global, sign_extend_13(w0 & 0x1FFF)),
        _ => {
            return Err(CodecError::new(
                Some(off),
                format!("reserved FLAT segment {seg} (w0={w0:#010x})"),
            ))
        }
    };

    let entry = tbl
        .get(fam, op)
        .ok_or_else(|| CodecError::new(Some(off), format!("unknown {fam:?} opcode {op:#x}")))?;

    let data_file = if acc { 'a' } else { 'v' };
    let saddr_is_off = saddr == 0x7F;
    let is_atomic = entry.mnem.contains("_atomic_");
    let is_lds_dma = entry.mnem.contains("_load_lds_");
    let mut parts = Vec::with_capacity(entry.ops.len());
    for o in &entry.ops {
        match o.field.as_str() {
            "vdst" => {
                if (is_atomic && !sc0) || is_lds_dma {
                    continue;
                }
                parts.push(fmt_reg(data_file, vdst, o.dwords));
            }
            "data" => parts.push(fmt_reg(data_file, data, o.dwords)),
            "addr" => {
                if fam == Family::Scratch && !sve {
                    parts.push("off".to_owned());
                    continue;
                }
                // Global with saddr=off uses 64-bit vaddr pair; with saddr!=off uses 32-bit vaddr.
                let dw = match fam {
                    Family::Global => {
                        if saddr_is_off {
                            2
                        } else {
                            1
                        }
                    }
                    Family::Flat => 2,
                    Family::Scratch => 1,
                    _ => o.dwords,
                };
                parts.push(fmt_reg('v', addr, dw));
            }
            "saddr" => {
                if saddr_is_off {
                    parts.push("off".to_owned());
                } else {
                    let dw = if fam == Family::Global { 2 } else { 1 };
                    parts.push(fmt_sdst(saddr, dw));
                }
            }
            _ => {}
        }
    }
    let mut text = join_mnem(&entry.mnem, &parts);
    if offset_signed != 0 {
        text.push_str(&format!(" offset:{offset_signed}"));
    }
    if sc0 {
        text.push_str(" sc0");
    }
    if sc1 {
        text.push_str(" sc1");
    }
    if nt {
        text.push_str(" nt");
    }
    Ok((8, text))
}

fn sign_extend_13(v: u32) -> i32 {
    if (v & 0x1000) != 0 {
        (v | !0x1FFF) as i32
    } else {
        v as i32
    }
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, CodecError> {
    bytes
        .get(off..off + 4)
        .map(|s| u32::from_le_bytes(s.try_into().expect("4 bytes")))
        .ok_or_else(|| CodecError::new(Some(off), "truncated instruction stream"))
}

fn fmt_mod_operand(base: String, neg: bool, abs: bool, sext: bool) -> String {
    let mut s = base;
    if abs {
        s = format!("|{s}|");
    }
    if sext {
        s = format!("sext({s})");
    }
    if neg {
        s = format!("-{s}");
    }
    s
}

fn fmt_dpp_mods(dpp: u32) -> String {
    let ctrl = (dpp >> 8) & 0x1FF;
    let row_mask = (dpp >> 28) & 0xF;
    let bank_mask = (dpp >> 24) & 0xF;
    let bound_ctrl = ((dpp >> 19) & 1) != 0;
    let fi = ((dpp >> 18) & 1) != 0;
    let mut s = format!(" dpp_ctrl:{ctrl:#x} row_mask:{row_mask:#x} bank_mask:{bank_mask:#x}");
    if bound_ctrl {
        s.push_str(" bound_ctrl:1");
    }
    if fi {
        s.push_str(" fi:1");
    }
    s
}

fn sdwa_sel_name(code: u32) -> &'static str {
    match code & 7 {
        0 => "BYTE_0",
        1 => "BYTE_1",
        2 => "BYTE_2",
        3 => "BYTE_3",
        4 => "WORD_0",
        5 => "WORD_1",
        6 => "DWORD",
        _ => "SEL_7",
    }
}

fn sdwa_unused_name(code: u32) -> &'static str {
    match code & 3 {
        0 => "UNUSED_PAD",
        1 => "UNUSED_SEXT",
        2 => "UNUSED_PRESERVE",
        _ => "UNUSED_3",
    }
}

fn fmt_sdwa_mods(sdwa: u32, is_vopc: bool) -> String {
    let mut s = String::new();
    if !is_vopc {
        let clamp = ((sdwa >> 13) & 1) != 0;
        let omod = (sdwa >> 14) & 3;
        if clamp {
            s.push_str(" clamp");
        }
        match omod {
            1 => s.push_str(" mul:2"),
            2 => s.push_str(" mul:4"),
            3 => s.push_str(" div:2"),
            _ => {}
        }
        s.push_str(&format!(
            " dst_sel:{} dst_unused:{}",
            sdwa_sel_name((sdwa >> 8) & 7),
            sdwa_unused_name((sdwa >> 11) & 3)
        ));
    }
    s.push_str(&format!(
        " src0_sel:{} src1_sel:{}",
        sdwa_sel_name((sdwa >> 16) & 7),
        sdwa_sel_name((sdwa >> 24) & 7)
    ));
    s
}

fn join_mnem(mnem: &str, operands: &[String]) -> String {
    if operands.is_empty() {
        mnem.to_owned()
    } else {
        format!("{mnem} {}", operands.join(", "))
    }
}

fn fmt_reg(file: char, start: u32, count: u32) -> String {
    if count <= 1 {
        format!("{file}{start}")
    } else {
        format!("{file}[{start}:{}]", start + count - 1)
    }
}

fn fmt_sdst(code: u8, dwords: u32) -> String {
    match code {
        0..=101 => fmt_reg('s', u32::from(code), dwords),
        102 => {
            if dwords >= 2 {
                "flat_scratch".to_owned()
            } else {
                "flat_scratch_lo".to_owned()
            }
        }
        103 => "flat_scratch_hi".to_owned(),
        104 => {
            if dwords >= 2 {
                "xnack_mask".to_owned()
            } else {
                "xnack_mask_lo".to_owned()
            }
        }
        105 => "xnack_mask_hi".to_owned(),
        106 => {
            if dwords >= 2 {
                "vcc".to_owned()
            } else {
                "vcc_lo".to_owned()
            }
        }
        107 => "vcc_hi".to_owned(),
        108..=123 => fmt_reg('s', u32::from(code), dwords),
        124 => "m0".to_owned(),
        125 => "null".to_owned(),
        126 => {
            if dwords >= 2 {
                "exec".to_owned()
            } else {
                "exec_lo".to_owned()
            }
        }
        127 => "exec_hi".to_owned(),
        _ => format!("s{code}"),
    }
}

fn fmt_inline_ssrc(code: u8, dwords: u32) -> String {
    match code {
        0..=127 => fmt_sdst(code, dwords),
        128..=192 => format!("{}", i32::from(code) - 128),
        193..=208 => format!("{}", -(i32::from(code) - 192)),
        240 => "0.5".to_owned(),
        241 => "-0.5".to_owned(),
        242 => "1.0".to_owned(),
        243 => "-1.0".to_owned(),
        244 => "2.0".to_owned(),
        245 => "-2.0".to_owned(),
        246 => "4.0".to_owned(),
        247 => "-4.0".to_owned(),
        248 => "0.15915494".to_owned(),
        235 => "shared_base".to_owned(),
        237 => "private_base".to_owned(),
        251 => "vccz".to_owned(),
        252 => "execz".to_owned(),
        253 => "scc".to_owned(),
        254 => "lds_direct".to_owned(),
        _ => format!("{code:#x}"),
    }
}

fn decode_ssrc_maybe_lit(
    bytes: &[u8],
    off: usize,
    code: u8,
    dwords: u32,
    cur_size: usize,
) -> Result<(usize, String), CodecError> {
    if code == 255 {
        let lit = read_u32(bytes, off + cur_size)?;
        Ok((cur_size + 4, format!("{lit:#x}")))
    } else {
        Ok((cur_size, fmt_inline_ssrc(code, dwords)))
    }
}

fn decode_ssrc_once(
    bytes: &[u8],
    off: usize,
    code: u8,
    dwords: u32,
    cur_size: usize,
    lit_consumed: bool,
) -> Result<(usize, String, bool), CodecError> {
    if code == 255 {
        if lit_consumed {
            // Both operands share the single 32-bit literal word per AMDGCN encoding rules.
            let lit = read_u32(bytes, off + cur_size - 4)?;
            Ok((cur_size, format!("{lit:#x}"), true))
        } else {
            let lit = read_u32(bytes, off + cur_size)?;
            Ok((cur_size + 4, format!("{lit:#x}"), true))
        }
    } else {
        Ok((cur_size, fmt_inline_ssrc(code, dwords), false))
    }
}

fn decode_vsrc9(
    bytes: &[u8],
    off: usize,
    code: u16,
    dwords: u32,
    is_acc: bool,
    cur_size: usize,
) -> Result<(usize, String), CodecError> {
    if code >= 256 {
        let file = if is_acc { 'a' } else { 'v' };
        Ok((cur_size, fmt_reg(file, u32::from(code - 256), dwords)))
    } else {
        decode_ssrc_maybe_lit(bytes, off, code as u8, dwords, cur_size)
    }
}

fn fmt_vop3_src(code: u16, dwords: u32, is_acc: bool) -> String {
    if code >= 256 {
        let file = if is_acc { 'a' } else { 'v' };
        fmt_reg(file, u32::from(code - 256), dwords)
    } else {
        fmt_inline_ssrc(code as u8, dwords)
    }
}

fn format_waitcnt(simm: u16) -> String {
    let (vm, exp, lgkm) = decode_waitcnt_simm16(simm);
    let mut parts = Vec::new();
    if let Some(v) = vm {
        parts.push(format!("vmcnt({v})"));
    }
    if let Some(e) = exp {
        parts.push(format!("expcnt({e})"));
    }
    if let Some(l) = lgkm {
        parts.push(format!("lgkmcnt({l})"));
    }
    if parts.is_empty() {
        format!("s_waitcnt {simm:#x}")
    } else {
        format!("s_waitcnt {}", parts.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_tables_load_for_both_targets() {
        assert!(table_for(Target::Gfx942).by_key.len() > 1400);
        assert!(table_for(Target::Gfx950).by_key.len() > 1500);
        assert!(is_known_isa_mnemonic("v_mfma_f32_16x16x16_bf16"));
        assert!(is_gfx950_only_mnemonic("ds_read_b64_tr_b8"));
        assert!(!is_gfx950_only_mnemonic("ds_read_b128"));
    }

    #[test]
    fn decodes_cdna4_transpose_read_and_mfma() {
        // Real CDNA4 `v_mfma_f32_32x32x64_f8f6f4` (0xd3ae0034, 0x02020914) +
        // `ds_read_b128` (0xd9fe0200, 0x240000da).
        let words: [u32; 4] = [0xD3AE_0034, 0x0202_0914, 0xD9FE_0200, 0x2400_00DA];
        let mut bytes = Vec::new();
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let decoded = decode_stream_for_target(&bytes, Target::Gfx950).unwrap();
        assert_eq!(decoded.len(), 2);
        assert!(decoded[0].text.starts_with("v_mfma_f32_32x32x64_f8f6f4 "));
        assert!(decoded[1].text.starts_with("ds_read_b128 "));
    }
}
