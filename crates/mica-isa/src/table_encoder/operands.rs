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
        i64::from_str_radix(hex, 16)
            .ok()
            .or_else(|| u64::from_str_radix(hex, 16).ok().map(|v| v as i64))
    } else if let Some(hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i64::from_str_radix(hex, 16).ok().map(|v| -v)
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2).ok()
    } else if s.len() > 1 && s.starts_with('0') && s.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
        i64::from_str_radix(&s[1..], 8).ok()
    } else {
        s.parse::<i64>().ok()
    }
}

pub(super) fn parse_wrapped_int(s: &str, prefix: &str) -> Option<u16> {
    let inner = s.strip_prefix(prefix)?.strip_suffix(')')?;
    let val = parse_int_str(inner)?;
    u16::try_from(val).ok()
}

pub(super) fn parse_bit_list_range(
    value: &str,
    min_len: usize,
    max_len: usize,
) -> Option<(u32, usize)> {
    let inner = value.strip_prefix('[')?.strip_suffix(']')?;
    let mut out = 0u32;
    let mut count = 0usize;
    for part in inner.split(',') {
        let bit = parse_int_str(part.trim())?;
        if bit != 0 && bit != 1 {
            return None;
        }
        if count >= max_len {
            return None;
        }
        out |= (bit as u32) << count;
        count += 1;
    }
    (count >= min_len && count <= max_len).then_some((out, count))
}

pub(super) fn parse_bit_list(value: &str, expected: usize) -> Option<u32> {
    parse_bit_list_range(value, expected, expected).map(|(bits, _)| bits)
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

pub(super) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign
            | 0x7C00
            | if mant != 0 {
                0x0200 | ((mant >> 13) as u16)
            } else {
                0
            };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - unbiased);
        let round = (m & 1) as u16;
        return sign | ((m >> 1) as u16).wrapping_add(round);
    }
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
    sign | (((unbiased as u16) << 10) | half_mant).wrapping_add(u16::from(round_up))
}

pub(super) fn encode_inline_float(s: &str) -> Option<u8> {
    match s {
        "0.0" => return Some(128),
        "0.5" => return Some(240),
        "-0.5" => return Some(241),
        "1.0" => return Some(242),
        "-1.0" => return Some(243),
        "2.0" => return Some(244),
        "-2.0" => return Some(245),
        "4.0" => return Some(246),
        "-4.0" => return Some(247),
        "0.15915494" | "0.15915494309189532" | "0.15915494309189535" => return Some(248),
        _ => {}
    }
    let v = s.parse::<f64>().ok()?;
    if v == 0.0 && !v.is_sign_negative() {
        Some(128)
    } else if v == 0.5 {
        Some(240)
    } else if v == -0.5 {
        Some(241)
    } else if v == 1.0 {
        Some(242)
    } else if v == -1.0 {
        Some(243)
    } else if v == 2.0 {
        Some(244)
    } else if v == -2.0 {
        Some(245)
    } else if v == 4.0 {
        Some(246)
    } else if v == -4.0 {
        Some(247)
    } else {
        None
    }
}

fn encode_ttmp(name: &str, dwords: u32) -> Option<u8> {
    let rest = name.strip_prefix("ttmp")?;
    if let Some(inner) = rest.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let (lo_s, hi_s) = inner.split_once(':')?;
        let lo: u32 = lo_s.trim().parse().ok()?;
        let hi: u32 = hi_s.trim().parse().ok()?;
        if hi < lo || hi - lo + 1 != dwords || hi >= 16 || lo % u32::from(sgpr_align(dwords)) != 0 {
            return None;
        }
        return Some((108 + lo) as u8);
    }
    let idx: u32 = rest.parse().ok()?;
    if dwords == 1 && idx < 16 {
        Some((108 + idx) as u8)
    } else {
        None
    }
}

fn encode_named_reg(name: &str, dwords: u32) -> Option<u8> {
    if let Some(code) = encode_ttmp(name, dwords) {
        return Some(code);
    }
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
        ("exec_lo", 1) => Some(126),
        ("exec_hi", 1) => Some(127),
        ("exec", 2) => Some(126),
        _ => None,
    }
}

fn sgpr_align(dwords: u32) -> u16 {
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
                "vccz" | "src_vccz" => Ok((251, None)),
                "execz" | "src_execz" => Ok((252, None)),
                "scc" | "src_scc" => Ok((253, None)),
                "shared_base" | "src_shared_base" => Ok((235, None)),
                "shared_limit" | "src_shared_limit" => Ok((236, None)),
                "private_base" | "src_private_base" => Ok((237, None)),
                "private_limit" | "src_private_limit" => Ok((238, None)),
                "pops_exiting_wave_id" | "src_pops_exiting_wave_id" => Ok((239, None)),
                _ => Err(CodecError::new(
                    None,
                    format!("invalid scalar source '{n}'"),
                )),
            }
        }
        Some(ParsedOperand::Float(f)) => {
            if let Some(code) = encode_inline_float(f) {
                Ok((code, None))
            } else if let Ok(v) = f.parse::<f32>() {
                Ok((255, Some(v.to_bits())))
            } else {
                Err(CodecError::new(
                    None,
                    format!("unsupported float constant '{f}'"),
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

#[inline]
pub(super) fn vec_tuple_aligned(start: u16, dwords: u32) -> bool {
    dwords <= 1 || start % 2 == 0
}

pub(super) fn encode_vgpr_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::V,
            start,
            count,
        }) if u32::from(*count) == dwords
            && u32::from(*start) + u32::from(*count) <= 256
            && vec_tuple_aligned(*start, dwords) =>
        {
            Ok(*start as u8)
        }
        _ => Err(CodecError::new(
            None,
            format!("expected aligned {dwords}-dword VGPR operand"),
        )),
    }
}

pub(super) fn encode_agpr_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::A,
            start,
            count,
        }) if u32::from(*count) == dwords
            && u32::from(*start) + u32::from(*count) <= 256
            && vec_tuple_aligned(*start, dwords) =>
        {
            Ok(*start as u8)
        }
        _ => Err(CodecError::new(
            None,
            format!("expected aligned {dwords}-dword AGPR operand"),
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
            && u32::from(*start) + u32::from(*count) <= 256
            && vec_tuple_aligned(*start, dwords) =>
        {
            Ok((256 + *start, None))
        }
        Some(ParsedOperand::Reg {
            file: RegFile::A,
            start,
            count,
        }) if is_acc
            && u32::from(*count) == dwords
            && u32::from(*start) + u32::from(*count) <= 256
            && vec_tuple_aligned(*start, dwords) =>
        {
            Ok((256 + *start, None))
        }
        other => {
            let (s, lit) = encode_ssrc_dw(other, dwords)?;
            Ok((u16::from(s), lit))
        }
    }
}
