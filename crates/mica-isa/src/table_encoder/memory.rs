//! Memory (`DS`, `MUBUF`, `MTBUF`, `FLAT`, `GLOBAL`, `SCRATCH`) encoders.

use super::operands::*;
use crate::asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile};
use crate::encoding::CodecError;
use crate::table::RawOpEntry;
use crate::target::Target;

pub(super) fn encode_ds(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let is_two_offset = entry.mnem.contains("read2")
        || entry.mnem.contains("write2")
        || entry.mnem.contains("wrxchg2");
    for m in &ins.mods {
        match m {
            ParsedMod::KeyValue { key, .. }
                if (!is_two_offset && key == "offset")
                    || (is_two_offset && (key == "offset0" || key == "offset1")) => {}
            _ => return Err(CodecError::new(None, "unsupported DS modifier")),
        }
    }
    let gds = false;
    let (offset0, offset1) = if is_two_offset {
        (
            checked_offset_key(ins, "offset0", 0, 255)? as u32,
            checked_offset_key(ins, "offset1", 0, 255)? as u32,
        )
    } else {
        let off16 = checked_offset_key(ins, "offset", 0, 65535)? as u32;
        (off16 & 0xff, (off16 >> 8) & 0xff)
    };
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid DS operand count"));
    }

    let mut addr = 0u8;
    let mut data0 = 0u8;
    let mut data1 = 0u8;
    let mut vdst = 0u8;
    let mut acc: Option<bool> = None;

    let mut take_data = |op: &ParsedOperand, dw: u32| -> Result<u8, CodecError> {
        match op {
            ParsedOperand::Reg {
                file: RegFile::A,
                start,
                count,
            } if u32::from(*count) == dw && vec_tuple_aligned(*start, dw) => {
                if acc == Some(false) {
                    return Err(CodecError::new(None, "cannot mix VGPR and AGPR in DS"));
                }
                acc = Some(true);
                Ok(*start as u8)
            }
            ParsedOperand::Reg {
                file: RegFile::V,
                start,
                count,
            } if u32::from(*count) == dw && vec_tuple_aligned(*start, dw) => {
                if acc == Some(true) {
                    return Err(CodecError::new(None, "cannot mix VGPR and AGPR in DS"));
                }
                acc = Some(false);
                Ok(*start as u8)
            }
            _ => Err(CodecError::new(
                None,
                "expected aligned matching VGPR/AGPR data operand",
            )),
        }
    };

    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "addr" => addr = encode_vgpr_dw(Some(op), o.dwords)?,
            "data0" => data0 = take_data(op, o.dwords)?,
            "data1" => data1 = take_data(op, o.dwords)?,
            "vdst" => vdst = take_data(op, o.dwords)?,
            _ => {}
        }
    }

    let acc_bit = u32::from(acc.unwrap_or(false));
    let w0: u32 = (0x36 << 26)
        | (acc_bit << 25)
        | (u32::from(entry.op) << 17)
        | (u32::from(gds) << 16)
        | (offset1 << 8)
        | offset0;
    let w1: u32 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_mubuf(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
    target: Target,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let mut lds = false;
    let mut offen = false;
    let mut idxen = false;
    let mut sc0 = false;
    let mut sc1 = false;
    let mut nt = false;
    for m in &ins.mods {
        match m {
            ParsedMod::KeyValue { key, .. } if key == "offset" => {}
            ParsedMod::Flag(f) => match f.as_str() {
                "offen" => offen = true,
                "idxen" => idxen = true,
                "lds" => lds = true,
                "glc" | "sc0" => sc0 = true,
                "sc1" => sc1 = true,
                "slc" | "nt" => nt = true,
                _ => return Err(CodecError::new(None, "unsupported MUBUF modifier")),
            },
            _ => return Err(CodecError::new(None, "unsupported MUBUF modifier")),
        }
    }
    if lds {
        let ok = match entry.mnem.as_str() {
            "buffer_load_ubyte"
            | "buffer_load_sbyte"
            | "buffer_load_ushort"
            | "buffer_load_sshort"
            | "buffer_load_dword"
            | "buffer_load_format_x" => true,
            "buffer_load_dwordx3" | "buffer_load_dwordx4" => target == Target::Gfx950,
            _ => false,
        };
        if !ok {
            return Err(CodecError::new(
                None,
                format!(
                    "lds modifier not supported on '{}' for {}",
                    entry.mnem,
                    target.name()
                ),
            ));
        }
    }
    let offset = checked_offset_key(ins, "offset", 0, 0x0FFF)? as u32;
    let expected = entry
        .ops
        .iter()
        .filter(|o| !(lds && o.field == "vdata"))
        .count();
    if ins.operands.len() != expected {
        return Err(CodecError::new(None, "invalid MUBUF operand count"));
    }

    let mut vdata = 0u8;
    let mut acc = 0u32;
    let mut vaddr = 0u8;
    let mut srsrc = 0u8;
    let mut soff = 0u8;

    let mut op_iter = ins.operands.iter();
    for o in &entry.ops {
        if lds && o.field == "vdata" {
            continue;
        }
        let op = op_iter
            .next()
            .ok_or_else(|| CodecError::new(None, "missing MUBUF operand"))?;
        match o.field.as_str() {
            "vdata" => match op {
                ParsedOperand::Reg {
                    file: RegFile::A,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdata = *start as u8;
                    acc = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdata = *start as u8;
                    acc = 0;
                }
                _ => return Err(CodecError::new(None, "invalid MUBUF vdata")),
            },
            "vaddr" => {
                if offen || idxen {
                    let dw = if offen && idxen { 2 } else { 1 };
                    vaddr = encode_vgpr_dw(Some(op), dw)?;
                } else if !matches!(op, ParsedOperand::Named(n) if n == "off") {
                    return Err(CodecError::new(None, "expected 'off' for MUBUF vaddr"));
                }
            }
            "srsrc" => match op {
                ParsedOperand::Reg {
                    file: RegFile::S,
                    start,
                    count: 4,
                } if *start % 4 == 0 && u32::from(*start) + 4 <= 102 => srsrc = (*start / 4) as u8,
                _ => {
                    return Err(CodecError::new(
                        None,
                        "MUBUF srsrc must be a 4-aligned 4-SGPR descriptor s[4k:4k+3]",
                    ))
                }
            },
            "soffset" => {
                let (s, lit) = encode_ssrc_dw(Some(op), 1)?;
                if lit.is_some() {
                    return Err(CodecError::new(None, "MUBUF soffset cannot be a literal"));
                }
                soff = s;
            }
            _ => {}
        }
    }

    let w0: u32 = (0x38 << 26)
        | (u32::from(entry.op) << 18)
        | (u32::from(nt) << 17)
        | (u32::from(lds) << 16)
        | (u32::from(sc1) << 15)
        | (u32::from(sc0) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | offset;
    let w1: u32 = (u32::from(soff) << 24)
        | (acc << 23)
        | (u32::from(srsrc) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

fn parse_mtbuf_dfmt(s: &str) -> Option<u32> {
    match s {
        "BUF_DATA_FORMAT_INVALID" => Some(0),
        "BUF_DATA_FORMAT_8" => Some(1),
        "BUF_DATA_FORMAT_16" => Some(2),
        "BUF_DATA_FORMAT_8_8" => Some(3),
        "BUF_DATA_FORMAT_32" => Some(4),
        "BUF_DATA_FORMAT_16_16" => Some(5),
        "BUF_DATA_FORMAT_10_11_11" => Some(6),
        "BUF_DATA_FORMAT_11_11_10" => Some(7),
        "BUF_DATA_FORMAT_10_10_10_2" => Some(8),
        "BUF_DATA_FORMAT_2_10_10_10" => Some(9),
        "BUF_DATA_FORMAT_8_8_8_8" => Some(10),
        "BUF_DATA_FORMAT_32_32" => Some(11),
        "BUF_DATA_FORMAT_16_16_16_16" => Some(12),
        "BUF_DATA_FORMAT_32_32_32" => Some(13),
        "BUF_DATA_FORMAT_32_32_32_32" => Some(14),
        _ => parse_int_str(s)
            .filter(|n| (0..=15).contains(n))
            .map(|n| n as u32),
    }
}

fn parse_mtbuf_nfmt(s: &str) -> Option<u32> {
    match s {
        "BUF_NUM_FORMAT_UNORM" => Some(0),
        "BUF_NUM_FORMAT_SNORM" => Some(1),
        "BUF_NUM_FORMAT_USCALED" => Some(2),
        "BUF_NUM_FORMAT_SSCALED" => Some(3),
        "BUF_NUM_FORMAT_UINT" => Some(4),
        "BUF_NUM_FORMAT_SINT" => Some(5),
        "BUF_NUM_FORMAT_SNORM_OGL" => Some(6),
        "BUF_NUM_FORMAT_FLOAT" => Some(7),
        _ => parse_int_str(s)
            .filter(|n| (0..=7).contains(n))
            .map(|n| n as u32),
    }
}

pub(super) fn encode_mtbuf(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let offen = has_flag(ins, "offen");
    let idxen = has_flag(ins, "idxen");
    let sc0 = has_flag(ins, "glc") || has_flag(ins, "sc0");
    let sc1 = has_flag(ins, "sc1");
    let nt = has_flag(ins, "slc") || has_flag(ins, "nt");
    // LLVM defaults omitted format: to [BUF_DATA_FORMAT_8, BUF_NUM_FORMAT_UNORM] (1, 0).
    let mut dfmt = 1u32;
    let mut nfmt = 0u32;
    for m in &ins.mods {
        match m {
            ParsedMod::KeyValue { key, value } if key == "offset" => {}
            ParsedMod::KeyValue { key, value } if key == "format" => {
                let inner = value.trim_start_matches('[').trim_end_matches(']');
                let mut parts = inner.split(',').map(str::trim);
                if let Some(d) = parts.next() {
                    dfmt = parse_mtbuf_dfmt(d)
                        .ok_or_else(|| CodecError::new(None, "invalid MTBUF dfmt"))?;
                }
                if let Some(n) = parts.next() {
                    nfmt = parse_mtbuf_nfmt(n)
                        .ok_or_else(|| CodecError::new(None, "invalid MTBUF nfmt"))?;
                }
            }
            ParsedMod::Flag(f)
                if matches!(
                    f.as_str(),
                    "offen" | "idxen" | "glc" | "sc0" | "sc1" | "slc" | "nt"
                ) => {}
            _ => return Err(CodecError::new(None, "unsupported MTBUF modifier")),
        }
    }
    let offset = checked_offset_key(ins, "offset", 0, 0x0FFF)? as u32;
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid MTBUF operand count"));
    }
    let mut vdata = 0u8;
    let mut acc = 0u32;
    let mut vaddr = 0u8;
    let mut srsrc = 0u8;
    let mut soff = 0u8;
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "vdata" => match op {
                ParsedOperand::Reg {
                    file: RegFile::A,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdata = *start as u8;
                    acc = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdata = *start as u8;
                    acc = 0;
                }
                _ => return Err(CodecError::new(None, "invalid MTBUF vdata")),
            },
            "vaddr" => {
                if offen || idxen {
                    let dw = if offen && idxen { 2 } else { 1 };
                    vaddr = encode_vgpr_dw(Some(op), dw)?;
                } else if !matches!(op, ParsedOperand::Named(n) if n == "off") {
                    return Err(CodecError::new(None, "expected 'off' for MTBUF vaddr"));
                }
            }
            "srsrc" => match op {
                ParsedOperand::Reg {
                    file: RegFile::S,
                    start,
                    count: 4,
                } if *start % 4 == 0 && u32::from(*start) + 4 <= 102 => srsrc = (*start / 4) as u8,
                _ => {
                    return Err(CodecError::new(
                        None,
                        "MTBUF srsrc must be a 4-aligned 4-SGPR descriptor",
                    ))
                }
            },
            "soffset" => {
                let (s, lit) = encode_ssrc_dw(Some(op), 1)?;
                if lit.is_some() {
                    return Err(CodecError::new(None, "MTBUF soffset cannot be a literal"));
                }
                soff = s;
            }
            _ => {}
        }
    }
    let w0: u32 = (0x3A << 26)
        | (nfmt << 23)
        | (dfmt << 19)
        | (u32::from(entry.op) << 15)
        | (u32::from(sc0) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | offset;
    let w1: u32 = (u32::from(soff) << 24)
        | (acc << 23)
        | (u32::from(nt) << 22)
        | (u32::from(sc1) << 21)
        | (u32::from(srsrc) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_flat_global_scratch(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
    seg: u32,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let sc0 = has_flag(ins, "glc") || has_flag(ins, "sc0");
    let sc1 = has_flag(ins, "sc1");
    let nt = has_flag(ins, "slc") || has_flag(ins, "nt");
    for m in &ins.mods {
        match m {
            ParsedMod::KeyValue { key, .. } if key == "offset" => {}
            ParsedMod::Flag(f) if matches!(f.as_str(), "glc" | "sc0" | "sc1" | "slc" | "nt") => {}
            _ => {
                return Err(CodecError::new(
                    None,
                    "unsupported FLAT/GLOBAL/SCRATCH modifier",
                ))
            }
        }
    }
    let off_bits: u32 = if seg == 0 {
        checked_offset_key(ins, "offset", 0, 0x0FFF)? as u32
    } else {
        (checked_offset_key(ins, "offset", -4096, 4095)? as i32 as u32) & 0x1FFF
    };
    let is_atomic = entry.mnem.contains("_atomic_");
    let is_lds_dma = entry.mnem.contains("_load_lds_");
    let skip_vdst =
        (is_lds_dma || (is_atomic && !sc0)) && ins.operands.len() + 1 == entry.ops.len();
    let active_ops: Vec<_> = entry
        .ops
        .iter()
        .filter(|o| !(skip_vdst && o.field == "vdst"))
        .collect();
    if ins.operands.len() != active_ops.len() {
        return Err(CodecError::new(
            None,
            "invalid FLAT/GLOBAL/SCRATCH operand count",
        ));
    }

    let mut addr = 0u8;
    let mut data = 0u8;
    let mut vdst = 0u8;
    let mut sve = false;
    let mut saddr = if seg == 0 { 0x00u8 } else { 0x7Fu8 };
    let mut acc: Option<bool> = None;

    // Pre-scan saddr to know whether global vaddr is 1 or 2 dwords.
    let saddr_is_off = active_ops
        .iter()
        .zip(&ins.operands)
        .find(|(o, _)| o.field == "saddr")
        .is_none_or(|(_, op)| matches!(op, ParsedOperand::Named(n) if n == "off"));

    let mut take_data = |op: &ParsedOperand, dw: u32| -> Result<u8, CodecError> {
        match op {
            ParsedOperand::Reg {
                file: RegFile::A,
                start,
                count,
            } if u32::from(*count) == dw && vec_tuple_aligned(*start, dw) => {
                if acc == Some(false) {
                    return Err(CodecError::new(None, "cannot mix VGPR and AGPR"));
                }
                acc = Some(true);
                Ok(*start as u8)
            }
            ParsedOperand::Reg {
                file: RegFile::V,
                start,
                count,
            } if u32::from(*count) == dw && vec_tuple_aligned(*start, dw) => {
                if acc == Some(true) {
                    return Err(CodecError::new(None, "cannot mix VGPR and AGPR"));
                }
                acc = Some(false);
                Ok(*start as u8)
            }
            _ => Err(CodecError::new(
                None,
                "invalid FLAT/GLOBAL/SCRATCH data operand",
            )),
        }
    };

    for (o, op) in active_ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "vdst" => vdst = take_data(op, o.dwords)?,
            "data" => data = take_data(op, o.dwords)?,
            "addr" => {
                if seg == 1 && matches!(op, ParsedOperand::Named(n) if n == "off") {
                    sve = false;
                    addr = 0;
                    continue;
                }
                if seg == 1 {
                    sve = true;
                }
                let dw = match seg {
                    2 if saddr_is_off => 2,
                    2 => 1,
                    0 => 2,
                    _ => 1,
                };
                addr = encode_vgpr_dw(Some(op), dw)?;
            }
            "saddr" => {
                if matches!(op, ParsedOperand::Named(n) if n == "off") {
                    saddr = 0x7F;
                } else {
                    let dw = if seg == 2 { 2 } else { 1 };
                    saddr = encode_sdst_dw(Some(op), dw)?;
                }
            }
            _ => {}
        }
    }

    let acc_bit = u32::from(acc.unwrap_or(false));
    let w0: u32 = (0x37 << 26)
        | (u32::from(sc1) << 25)
        | (u32::from(entry.op) << 18)
        | (u32::from(nt) << 17)
        | (u32::from(sc0) << 16)
        | (seg << 14)
        | (u32::from(seg == 1 && sve) << 13)
        | off_bits;
    let w1: u32 = (u32::from(vdst) << 24)
        | (acc_bit << 23)
        | (u32::from(saddr) << 16)
        | (u32::from(data) << 8)
        | u32::from(addr);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}
