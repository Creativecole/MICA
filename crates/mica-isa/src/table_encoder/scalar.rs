//! Scalar (`SOPP`, `SOP1`, `SOPC`, `SOPK`, `SOP2`) and `SMEM` encoders.

use super::operands::*;
use crate::asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile};
use crate::encoding::CodecError;
use crate::table::RawOpEntry;

pub(super) fn encode_sopp(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
    rel_dwords: Option<i16>,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if !ins.mods.is_empty() {
        return Err(CodecError::new(None, "unsupported SOPP modifier"));
    }
    if entry.ops.is_empty() {
        if !ins.operands.is_empty() {
            return Err(CodecError::new(None, "SOPP instruction takes no operands"));
        }
        return Ok(sopp(u32::from(entry.op), 0));
    }
    let kind = entry.ops[0].kind.as_str();
    let simm: u16 = match kind {
        "OPR_LABEL" => match (rel_dwords, ins.operands.as_slice()) {
            (Some(rel), [_]) => rel as u16,
            (None, [ParsedOperand::Int(v)]) => i16::try_from(*v)
                .map_err(|_| CodecError::new(None, "branch offset out of range"))?
                as u16,
            (None, [ParsedOperand::Symbol(_)]) => {
                return Err(CodecError::new(None, "unresolved SOPP branch label"))
            }
            _ => return Err(CodecError::new(None, "expected branch target")),
        },
        "OPR_SENDMSG" => match ins.operands.as_slice() {
            [ParsedOperand::Symbol(s)] => parse_wrapped_int(s, "sendmsg(")
                .ok_or_else(|| CodecError::new(None, "invalid sendmsg operand"))?,
            [ParsedOperand::Int(v)] => {
                u16::try_from(*v).map_err(|_| CodecError::new(None, "invalid sendmsg value"))?
            }
            _ => return Err(CodecError::new(None, "invalid sendmsg operand")),
        },
        _ => match ins.operands.as_slice() {
            [ParsedOperand::Int(v)] => u16::try_from(*v)
                .or_else(|_| i16::try_from(*v).map(|x| x as u16))
                .map_err(|_| CodecError::new(None, "SOPP immediate out of range"))?,
            _ => return Err(CodecError::new(None, "expected SOPP immediate")),
        },
    };
    Ok(sopp(u32::from(entry.op), simm))
}

pub(super) fn encode_sop1(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if !ins.mods.is_empty() || ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid SOP1 operands or modifiers"));
    }
    let mut sdst = 0u8;
    let mut ssrc0 = 0u8;
    let mut lit = None;
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "sdst" => sdst = encode_sdst_dw(Some(op), o.dwords)?,
            "ssrc0" => {
                let (s, l) = encode_ssrc_dw(Some(op), o.dwords)?;
                ssrc0 = s;
                lit = l;
            }
            _ => {}
        }
    }
    let w: u32 =
        (0x17D << 23) | (u32::from(sdst) << 16) | (u32::from(entry.op) << 8) | u32::from(ssrc0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn encode_sopc(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if !ins.mods.is_empty() || ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid SOPC operands or modifiers"));
    }
    let mut ssrc0 = 0u8;
    let mut ssrc1 = 0u8;
    let mut lit: Option<u32> = None;
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "ssrc0" => {
                let (s, l) = encode_ssrc_dw(Some(op), o.dwords)?;
                ssrc0 = s;
                if let Some(v) = l {
                    if lit.is_some_and(|prev| prev != v) {
                        return Err(CodecError::new(None, "two distinct SOPC literals"));
                    }
                    lit = Some(v);
                }
            }
            "ssrc1" => {
                if o.kind == "OPR_SIMM4" {
                    let ParsedOperand::Int(v) = op else {
                        return Err(CodecError::new(None, "expected SIMM4 immediate"));
                    };
                    if !(0..=15).contains(v) {
                        return Err(CodecError::new(None, "SIMM4 out of range"));
                    }
                    ssrc1 = *v as u8;
                } else {
                    let (s, l) = encode_ssrc_dw(Some(op), o.dwords)?;
                    ssrc1 = s;
                    if let Some(v) = l {
                        if lit.is_some_and(|prev| prev != v) {
                            return Err(CodecError::new(None, "two distinct SOPC literals"));
                        }
                        lit = Some(v);
                    }
                }
            }
            _ => {}
        }
    }
    let w: u32 =
        (0x17E << 23) | (u32::from(entry.op) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn encode_sopk(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
    rel_dwords: Option<i16>,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let expected_ops = entry.ops.len() + usize::from(entry.lit);
    if !ins.mods.is_empty() || ins.operands.len() != expected_ops {
        return Err(CodecError::new(None, "invalid SOPK operands or modifiers"));
    }
    let mut sdst = 0u8;
    let mut simm = 0u16;
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "sdst" => sdst = encode_sdst_dw(Some(op), o.dwords)?,
            "simm16" => {
                simm = if o.kind == "OPR_LABEL" {
                    match (rel_dwords, op) {
                        (Some(rel), _) => rel as u16,
                        (None, ParsedOperand::Int(v)) => i16::try_from(*v)
                            .map_err(|_| CodecError::new(None, "SOPK label out of range"))?
                            as u16,
                        _ => {
                            return Err(CodecError::new(None, "unresolved SOPK branch/call label"))
                        }
                    }
                } else if o.kind == "OPR_HWREG" {
                    match op {
                        ParsedOperand::Symbol(s) => parse_wrapped_int(s, "hwreg(")
                            .ok_or_else(|| CodecError::new(None, "invalid hwreg operand"))?,
                        ParsedOperand::Int(v) => u16::try_from(*v)
                            .map_err(|_| CodecError::new(None, "hwreg out of range"))?,
                        _ => return Err(CodecError::new(None, "invalid hwreg operand")),
                    }
                } else {
                    match op {
                        ParsedOperand::Int(v) => i16::try_from(*v)
                            .map(|x| x as u16)
                            .or_else(|_| u16::try_from(*v))
                            .map_err(|_| CodecError::new(None, "SOPK immediate out of range"))?,
                        _ => return Err(CodecError::new(None, "expected SOPK immediate")),
                    }
                };
            }
            _ => {}
        }
    }
    let w: u32 =
        (0xB << 28) | (u32::from(entry.op) << 23) | (u32::from(sdst) << 16) | u32::from(simm);
    let mut out = w.to_le_bytes().to_vec();
    if entry.lit {
        let Some(ParsedOperand::Int(v)) = ins.operands.get(entry.ops.len()) else {
            return Err(CodecError::new(None, "missing SOPK literal"));
        };
        if !(i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(v) {
            return Err(CodecError::new(None, "SOPK literal out of range"));
        }
        out.extend_from_slice(&(*v as u32).to_le_bytes());
    }
    Ok(out)
}

pub(super) fn encode_sop2(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if !ins.mods.is_empty() || ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid SOP2 operands or modifiers"));
    }
    let mut sdst = 0u8;
    let mut ssrc0 = 0u8;
    let mut ssrc1 = 0u8;
    let mut lit: Option<u32> = None;
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "sdst" => sdst = encode_sdst_dw(Some(op), o.dwords)?,
            "ssrc0" => {
                let (s, l) = encode_ssrc_dw(Some(op), o.dwords)?;
                ssrc0 = s;
                if let Some(v) = l {
                    if lit.is_some_and(|prev| prev != v) {
                        return Err(CodecError::new(None, "two distinct SOP2 literals"));
                    }
                    lit = Some(v);
                }
            }
            "ssrc1" => {
                let (s, l) = encode_ssrc_dw(Some(op), o.dwords)?;
                ssrc1 = s;
                if let Some(v) = l {
                    if lit.is_some_and(|prev| prev != v) {
                        return Err(CodecError::new(None, "two distinct SOP2 literals"));
                    }
                    lit = Some(v);
                }
            }
            _ => {}
        }
    }
    let w: u32 = (0b10 << 30)
        | (u32::from(entry.op) << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn encode_smem(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let is_buf_smem = entry.mnem.starts_with("s_buffer_") || entry.mnem.contains("_buffer");
    let valid_smem_off = |n: i64| -> bool {
        if is_buf_smem {
            (0..=0x000F_FFFF).contains(&n)
        } else {
            (-0x0010_0000..=0x000F_FFFF).contains(&n)
        }
    };
    let mut glc = false;
    let mut offset_mod: Option<u32> = None;
    for m in &ins.mods {
        match m {
            ParsedMod::Flag(f) if f == "glc" && !glc => glc = true,
            ParsedMod::KeyValue { key, value } if key == "offset" && offset_mod.is_none() => {
                let v = parse_int_str(value)
                    .filter(|n| valid_smem_off(*n))
                    .ok_or_else(|| CodecError::new(None, "SMEM offset out of range"))?;
                offset_mod = Some((v as u32) & 0x001F_FFFF);
            }
            _ => return Err(CodecError::new(None, "unsupported SMEM modifier")),
        }
    }
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid SMEM operand count"));
    }
    let mut sdata = 0u8;
    let mut sbase = 0u32;
    let mut imm = false;
    let mut soffset_en = false;
    let mut w1 = 0u32;
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "sdata" => {
                if o.kind == "OPR_SIMM8" {
                    let ParsedOperand::Int(v) = op else {
                        return Err(CodecError::new(None, "expected SIMM8"));
                    };
                    if !(0..=127).contains(v) {
                        return Err(CodecError::new(None, "SIMM8 out of range"));
                    }
                    sdata = *v as u8;
                } else {
                    sdata = encode_sdst_dw(Some(op), o.dwords)?;
                }
            }
            "sbase" => match op {
                ParsedOperand::Reg {
                    file: RegFile::S,
                    start,
                    count,
                } if u32::from(*count) == o.dwords
                    && *start % 2 == 0
                    && u32::from(*start) + u32::from(*count) <= 102 =>
                {
                    sbase = u32::from(*start / 2);
                }
                _ => {
                    return Err(CodecError::new(
                        None,
                        format!("SMEM sbase must be a 2-aligned {}-SGPR range", o.dwords),
                    ))
                }
            },
            "soffset" => match op {
                ParsedOperand::Int(v) if valid_smem_off(*v) => {
                    if offset_mod.is_some() {
                        return Err(CodecError::new(None, "unexpected SMEM offset modifier"));
                    }
                    imm = true;
                    w1 = (*v as u32) & 0x001F_FFFF;
                }
                ParsedOperand::Reg { .. } | ParsedOperand::Named(_) => {
                    let reg_code = encode_sdst_dw(Some(op), 1)?;
                    if let Some(off) = offset_mod {
                        imm = true;
                        soffset_en = true;
                        w1 = off | (u32::from(reg_code) << 25);
                    } else {
                        imm = false;
                        w1 = u32::from(reg_code);
                    }
                }
                _ => {
                    return Err(CodecError::new(
                        None,
                        "SMEM offset must be an unsigned 21-bit immediate or SGPR",
                    ))
                }
            },
            _ => {}
        }
    }
    let w0: u32 = (0x30 << 26)
        | (u32::from(entry.op) << 18)
        | (u32::from(imm) << 17)
        | (u32::from(glc) << 16)
        | (u32::from(soffset_en) << 14)
        | (u32::from(sdata) << 6)
        | (sbase & 0x3F);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}
