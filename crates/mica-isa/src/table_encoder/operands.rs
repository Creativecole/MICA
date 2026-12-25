//! Shared operand, register, immediate, and modifier encoders.

use crate::asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile};
use crate::encoding::CodecError;

pub(super) fn sopp(op: u32, simm16: u16) -> Vec<u8> {
    let w: u32 = (0x17F << 23) | ((op & 0x7F) << 16) | u32::from(simm16);
    w.to_le_bytes().to_vec()
}

pub(super) fn parse_int_str(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i64::from_str_radix(hex, 16).ok().map(|v| -v)
    } else {
        s.parse::<i64>().ok()
    }
}

pub(super) fn parse_wrapped_int(s: &str, prefix: &str) -> Option<u16> {
    let inner = s.strip_prefix(prefix)?.strip_suffix(')')?;
    let val = parse_int_str(inner)?;
    u16::try_from(val).ok()
}

pub(super) fn parse_bit_list(value: &str, expected: usize) -> Option<u32> {
    let inner = value.strip_prefix('[')?.strip_suffix(']')?;
    let mut out = 0u32;
    let mut count = 0usize;
    for part in inner.split(',') {
        let bit = parse_int_str(part.trim())?;
        if bit != 0 && bit != 1 {
            return None;
        }
        if count >= expected {
            return None;
        }
        out |= (bit as u32) << count;
        count += 1;
    }
    (count == expected).then_some(out)
}

pub(super) fn has_flag(ins: &ParsedInstruction, name: &str) -> bool {
    ins.mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == name))
}

pub(super) fn checked_offset_key(
    ins: &ParsedInstruction,
    key: &str,
    min: i64,
    max: i64,
) -> Result<i64, CodecError> {
    let mut matches = ins.mods.iter().filter_map(|m| match m {
        ParsedMod::KeyValue { key: k, value } if k == key => Some(value.as_str()),
        _ => None,
    });
    let Some(raw) = matches.next() else {
        return Ok(0);
    };
    if matches.next().is_some() {
        return Err(CodecError::new(None, format!("duplicate {key} modifier")));
    }
    match parse_int_str(raw) {
        Some(n) if (min..=max).contains(&n) => Ok(n),
        _ => Err(CodecError::new(
            None,
            format!("expected {key} in [{min}, {max}]"),
        )),
    }
}

pub(super) fn check_no_operand_mods(ins: &ParsedInstruction) -> Result<(), CodecError> {
    if ins.op_neg != 0 || ins.op_abs != 0 || ins.op_sext != 0 {
        return Err(CodecError::new(
            None,
            "operand modifiers (-, |...|, sext) not valid for this encoding",
        ));
    }
    Ok(())
}

pub(super) fn encode_inline_float(s: &str) -> Option<u8> {
    match s {
        "0.5" => Some(240),
        "-0.5" => Some(241),
        "1.0" => Some(242),
        "-1.0" => Some(243),
        "2.0" => Some(244),
        "-2.0" => Some(245),
        "4.0" => Some(246),
        "-4.0" => Some(247),
        "0.15915494" => Some(248),
        _ => None,
    }
}

pub(super) fn encode_named_reg(name: &str, dwords: u32) -> Option<u8> {
    match (name, dwords) {
        ("flat_scratch_lo", 1) => Some(102),
        ("flat_scratch_hi", 1) => Some(103),
        ("flat_scratch", 2) => Some(102),
        ("xnack_mask_lo", 1) => Some(104),
        ("xnack_mask_hi", 1) => Some(105),
        ("xnack_mask", 2) => Some(104),
        ("vcc_lo", 1) => Some(106),
        ("vcc_hi", 1) => Some(107),
        ("vcc", 2) => Some(106),
        ("m0", 1) => Some(124),
        ("null", _) => Some(125),
        ("exec_lo", 1) => Some(126),
        ("exec_hi", 1) => Some(127),
        ("exec", 2) => Some(126),
        _ => None,
    }
}

pub(super) fn sgpr_align(dwords: u32) -> u16 {
    match dwords {
        0 | 1 => 1,
        2 => 2,
        _ => 4,
    }
}

pub(super) fn encode_sdst_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::S,
            start,
            count,
        }) if u32::from(*count) == dwords
            && *start < 102
            && u32::from(*start) + u32::from(*count) <= 102
            && *start % sgpr_align(dwords) == 0 =>
        {
            Ok(*start as u8)
        }
        Some(ParsedOperand::Named(n)) => encode_named_reg(n, dwords).ok_or_else(|| {
            CodecError::new(
                None,
                format!("invalid scalar destination '{n}' for {dwords} dwords"),
            )
        }),
        _ => Err(CodecError::new(
            None,
            format!("invalid scalar destination operand (expected {dwords} dwords)"),
        )),
    }
}

pub(super) fn encode_ssrc_dw(
    op: Option<&ParsedOperand>,
    dwords: u32,
) -> Result<(u8, Option<u32>), CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::S,
            start,
            count,
        }) if u32::from(*count) == dwords
            && *start < 102
            && u32::from(*start) + u32::from(*count) <= 102
            && *start % sgpr_align(dwords) == 0 =>
        {
            Ok((*start as u8, None))
        }
        Some(ParsedOperand::Named(n)) => {
            if let Some(code) = encode_named_reg(n, dwords) {
                return Ok((code, None));
            }
            match n.as_str() {
                "vccz" => Ok((251, None)),
                "execz" => Ok((252, None)),
                "scc" => Ok((253, None)),
                "lds_direct" => Ok((254, None)),
                "shared_base" | "src_shared_base" => Ok((235, None)),
                "private_base" | "src_private_base" => Ok((237, None)),
                _ => Err(CodecError::new(
                    None,
                    format!("invalid scalar source '{n}'"),
                )),
            }
        }
        Some(ParsedOperand::Float(f)) => {
            if let Some(code) = encode_inline_float(f) {
                Ok((code, None))
            } else {
                Err(CodecError::new(
                    None,
                    format!("unsupported float inline constant '{f}'"),
                ))
            }
        }
        Some(ParsedOperand::Int(v)) if (0..=64).contains(v) => Ok(((128 + *v) as u8, None)),
        Some(ParsedOperand::Int(v)) if (-16..=-1).contains(v) => Ok(((192 - *v) as u8, None)),
        Some(ParsedOperand::Int(v)) if (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(v) => {
            Ok((255, Some(*v as u32)))
        }
        _ => Err(CodecError::new(None, "invalid scalar source operand")),
    }
}

pub(super) fn encode_vgpr_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::V,
            start,
            count,
        }) if u32::from(*count) == dwords && u32::from(*start) + u32::from(*count) <= 256 => {
            Ok(*start as u8)
        }
        _ => Err(CodecError::new(
            None,
            format!("expected {dwords}-dword VGPR operand"),
        )),
    }
}

pub(super) fn encode_agpr_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::A,
            start,
            count,
        }) if u32::from(*count) == dwords && u32::from(*start) + u32::from(*count) <= 256 => {
            Ok(*start as u8)
        }
        _ => Err(CodecError::new(
            None,
            format!("expected {dwords}-dword AGPR operand"),
        )),
    }
}

pub(super) fn encode_vsrc9_dw(
    op: Option<&ParsedOperand>,
    dwords: u32,
    is_acc: bool,
) -> Result<(u16, Option<u32>), CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::V,
            start,
            count,
        }) if !is_acc
            && u32::from(*count) == dwords
            && u32::from(*start) + u32::from(*count) <= 256 =>
        {
            Ok((256 + *start, None))
        }
        Some(ParsedOperand::Reg {
            file: RegFile::A,
            start,
            count,
        }) if is_acc
            && u32::from(*count) == dwords
            && u32::from(*start) + u32::from(*count) <= 256 =>
        {
            Ok((256 + *start, None))
        }
        other => {
            let (s, lit) = encode_ssrc_dw(other, dwords)?;
            Ok((u16::from(s), lit))
        }
    }
}
