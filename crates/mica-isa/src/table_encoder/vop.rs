//! `VOP1`, `VOPC`, `VOP2`, `DPP16`, and `SDWA` encoders.

use super::operands::*;
use crate::asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile};
use crate::encoding::CodecError;
use crate::table::RawOpEntry;

fn encode_dpp_word(
    ins: &ParsedInstruction,
    src0_vgpr: u8,
    s0_idx: usize,
    s1_idx: Option<usize>,
) -> Result<u32, CodecError> {
    let dpp = ins
        .dpp_control()
        .ok_or_else(|| CodecError::new(None, "unsupported DPP control"))?;
    let s0_neg = u32::from((ins.op_neg & (1 << s0_idx)) != 0);
    let s0_abs = u32::from((ins.op_abs & (1 << s0_idx)) != 0);
    let (s1_neg, s1_abs) = match s1_idx {
        Some(idx) => (
            u32::from((ins.op_neg & (1 << idx)) != 0),
            u32::from((ins.op_abs & (1 << idx)) != 0),
        ),
        None => (0, 0),
    };
    if ins.op_sext != 0 {
        return Err(CodecError::new(None, "sext not valid on DPP"));
    }
    Ok(u32::from(src0_vgpr)
        | (dpp.ctrl << 8)
        | (u32::from(dpp.fi) << 18)
        | (u32::from(dpp.bound_ctrl) << 19)
        | (s0_neg << 20)
        | (s0_abs << 21)
        | (s1_neg << 22)
        | (s1_abs << 23)
        | (dpp.bank_mask << 24)
        | (dpp.row_mask << 28))
}

fn parse_sdwa_sel(name: &str) -> Option<u32> {
    match name {
        "BYTE_0" => Some(0),
        "BYTE_1" => Some(1),
        "BYTE_2" => Some(2),
        "BYTE_3" => Some(3),
        "WORD_0" => Some(4),
        "WORD_1" => Some(5),
        "DWORD" => Some(6),
        _ => None,
    }
}

fn parse_sdwa_unused(name: &str) -> Option<u32> {
    match name {
        "UNUSED_PAD" => Some(0),
        "UNUSED_SEXT" => Some(1),
        "UNUSED_PRESERVE" => Some(2),
        _ => None,
    }
}

fn encode_sdwa_word(
    ins: &ParsedInstruction,
    src0_op: &ParsedOperand,
    src0_dw: u32,
    s0_idx: usize,
    s1_idx: Option<usize>,
    vopc_sdst: Option<u8>,
) -> Result<u32, CodecError> {
    let mut dst_sel = 6u32;
    let mut dst_unused = 2u32;
    let mut src0_sel = 6u32;
    let mut src1_sel = if s1_idx.is_some() { 6u32 } else { 0u32 };
    let mut clamp = 0u32;
    let mut omod = 0u32;

    for m in &ins.mods {
        match m {
            ParsedMod::Flag(f) if f == "clamp" => clamp = 1,
            ParsedMod::KeyValue { key, value } => match key.as_str() {
                "dst_sel" => {
                    dst_sel = parse_sdwa_sel(value).ok_or_else(|| {
                        CodecError::new(None, format!("invalid dst_sel '{value}'"))
                    })?
                }
                "dst_unused" => {
                    dst_unused = parse_sdwa_unused(value).ok_or_else(|| {
                        CodecError::new(None, format!("invalid dst_unused '{value}'"))
                    })?
                }
                "src0_sel" => {
                    src0_sel = parse_sdwa_sel(value).ok_or_else(|| {
                        CodecError::new(None, format!("invalid src0_sel '{value}'"))
                    })?
                }
                "src1_sel" => {
                    src1_sel = parse_sdwa_sel(value).ok_or_else(|| {
                        CodecError::new(None, format!("invalid src1_sel '{value}'"))
                    })?
                }
                "mul" if value == "2" => omod = 1,
                "mul" if value == "4" => omod = 2,
                "div" if value == "2" => omod = 3,
                _ => {
                    return Err(CodecError::new(
                        None,
                        format!("unsupported SDWA modifier '{key}'"),
                    ))
                }
            },
            _ => return Err(CodecError::new(None, "unsupported SDWA modifier")),
        }
    }

    let (src0_code, s0_flag) = match src0_op {
        ParsedOperand::Reg {
            file: RegFile::V,
            start,
            count,
        } if u32::from(*count) == src0_dw && vec_tuple_aligned(*start, src0_dw) => {
            (*start as u8, 0u32)
        }
        other => {
            let (code, lit) = encode_ssrc_dw(Some(other), src0_dw)?;
            if lit.is_some() {
                return Err(CodecError::new(None, "SDWA literal not supported"));
            }
            (code, 1u32)
        }
    };
    let s0_sext = u32::from((ins.op_sext & (1 << s0_idx)) != 0);
    let s0_neg = u32::from((ins.op_neg & (1 << s0_idx)) != 0);
    let s0_abs = u32::from((ins.op_abs & (1 << s0_idx)) != 0);
    let (s1_sext, s1_neg, s1_abs, s1_flag) = match s1_idx {
        Some(idx) => {
            let s1_flag = match ins.operands.get(idx) {
                Some(ParsedOperand::Reg {
                    file: RegFile::V, ..
                }) => 0u32,
                _ => 1u32,
            };
            // SDWA cannot read two distinct scalar/const-bus sources simultaneously.
            if s0_flag == 1 && s1_flag == 1 {
                let is_bus = |c: u8| {
                    c <= 124
                        || c == 126
                        || c == 127
                        || (235..=239).contains(&c)
                        || (251..=253).contains(&c)
                };
                let s1_code = encode_ssrc_dw(ins.operands.get(idx), 1)?.0;
                if is_bus(src0_code) && is_bus(s1_code) && src0_code != s1_code {
                    return Err(CodecError::new(
                        None,
                        "invalid operand (violates constant bus restrictions)",
                    ));
                }
            }
            (
                u32::from((ins.op_sext & (1 << idx)) != 0),
                u32::from((ins.op_neg & (1 << idx)) != 0),
                u32::from((ins.op_abs & (1 << idx)) != 0),
                s1_flag,
            )
        }
        None => (0, 0, 0, 0),
    };

    let mid = if let Some(sdst) = vopc_sdst {
        if sdst == 106 {
            0
        } else {
            (1u32 << 15) | (u32::from(sdst) << 8)
        }
    } else {
        (dst_sel << 8) | (dst_unused << 11) | (clamp << 13) | (omod << 14)
    };
    Ok(u32::from(src0_code)
        | mid
        | (src0_sel << 16)
        | (s0_sext << 19)
        | (s0_neg << 20)
        | (s0_abs << 21)
        | (s0_flag << 23)
        | (src1_sel << 24)
        | (s1_sext << 27)
        | (s1_neg << 28)
        | (s1_abs << 29)
        | (s1_flag << 31))
}

fn parse_vop_float_lit(mnem: &str, f: &str) -> Result<u32, CodecError> {
    if mnem.ends_with("_f64") {
        let v = f
            .parse::<f64>()
            .map_err(|_| CodecError::new(None, "invalid VOP f64 float literal"))?;
        // CDNA 32-bit literal for 64-bit FP operands populates the high 32 bits (low 32 bits = 0).
        return Ok((v.to_bits() >> 32) as u32);
    }
    let v = f
        .parse::<f32>()
        .map_err(|_| CodecError::new(None, "invalid VOP float literal"))?;
    if mnem.ends_with("_f16") {
        Ok(u32::from(f32_to_f16_bits(v)))
    } else {
        Ok(v.to_bits())
    }
}

fn encode_vop_src0(
    mnem: &str,
    op: &ParsedOperand,
    dwords: u32,
    is_acc: bool,
) -> Result<(u16, Option<u32>), CodecError> {
    if !is_acc {
        if let ParsedOperand::Float(f) = op {
            if let Some(code) = encode_inline_float(f) {
                return Ok((u16::from(code), None));
            }
            return Ok((255u16, Some(parse_vop_float_lit(mnem, f)?)));
        }
    }
    encode_vsrc9_dw(Some(op), dwords, is_acc)
}

pub(super) fn encode_vop1(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if !ins.mods.is_empty() || ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP1 operands or modifiers"));
    }
    let mut vdst = 0u8;
    let mut src0 = 0u16;
    let mut lit = None;
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "vdst" => {
                vdst = if o.kind == "OPR_SREG_NOVCC" {
                    encode_sdst_dw(Some(op), o.dwords)?
                } else if o.kind == "OPR_ACCVGPR" {
                    encode_agpr_dw(Some(op), o.dwords)?
                } else {
                    encode_vgpr_dw(Some(op), o.dwords)?
                };
            }
            "src0" => {
                let is_acc = o.kind == "OPR_SRC_ACCVGPR";
                let (s, l) = encode_vop_src0(&entry.mnem, op, o.dwords, is_acc)?;
                src0 = s;
                lit = l;
            }
            _ => {}
        }
    }
    let w: u32 =
        (0x3F << 25) | (u32::from(vdst) << 17) | (u32::from(entry.op) << 9) | u32::from(src0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn encode_vop1_dpp(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP1 DPP operand count"));
    }
    let mut vdst = 0u8;
    let mut src0_vgpr = 0u8;
    let mut s0_idx = 0usize;
    for (idx, (o, op)) in entry.ops.iter().zip(&ins.operands).enumerate() {
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "src0" => {
                src0_vgpr = encode_vgpr_dw(Some(op), o.dwords)?;
                s0_idx = idx;
            }
            _ => {}
        }
    }
    let w0: u32 = (0x3F << 25) | (u32::from(vdst) << 17) | (u32::from(entry.op) << 9) | 250;
    let w1 = encode_dpp_word(ins, src0_vgpr, s0_idx, None)?;
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_vop1_sdwa(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP1 SDWA operand count"));
    }
    let mut vdst = 0u8;
    let mut src0_info = None;
    for (idx, (o, op)) in entry.ops.iter().zip(&ins.operands).enumerate() {
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "src0" => src0_info = Some((op, o.dwords, idx)),
            _ => {}
        }
    }
    let (src0_op, src0_dw, s0_idx) =
        src0_info.ok_or_else(|| CodecError::new(None, "missing SDWA src0"))?;
    let w0: u32 = (0x3F << 25) | (u32::from(vdst) << 17) | (u32::from(entry.op) << 9) | 249;
    let w1 = encode_sdwa_word(ins, src0_op, src0_dw, s0_idx, None, None)?;
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_vopc(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if !ins.mods.is_empty() || ins.operands.len() != entry.ops.len() + 1 {
        return Err(CodecError::new(None, "invalid VOPC operands or modifiers"));
    }
    if !matches!(&ins.operands[0], ParsedOperand::Named(n) if n == "vcc") {
        return Err(CodecError::new(
            None,
            "VOPC encoding requires vcc destination",
        ));
    }
    let mut src0 = 0u16;
    let mut vsrc1 = 0u8;
    let mut lit = None;
    for (o, op) in entry.ops.iter().zip(&ins.operands[1..]) {
        match o.field.as_str() {
            "src0" => {
                let (s, l) = encode_vop_src0(&entry.mnem, op, o.dwords, false)?;
                src0 = s;
                lit = l;
            }
            "vsrc1" => vsrc1 = encode_vgpr_dw(Some(op), o.dwords)?,
            _ => {}
        }
    }
    let w: u32 =
        (0x3E << 25) | (u32::from(entry.op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn encode_vopc_sdwa(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    if ins.operands.len() != entry.ops.len() + 1 {
        return Err(CodecError::new(None, "invalid VOPC SDWA operand count"));
    }
    let sdst = encode_sdst_dw(Some(&ins.operands[0]), 2)?;
    let mut src0_info = None;
    let mut vsrc1_code = 0u8;
    let mut s1_idx = None;
    for (i, (o, op)) in entry.ops.iter().zip(&ins.operands[1..]).enumerate() {
        let idx = i + 1;
        match o.field.as_str() {
            "src0" => src0_info = Some((op, o.dwords, idx)),
            "vsrc1" => {
                vsrc1_code = match op {
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        start,
                        count,
                    } if u32::from(*count) == o.dwords => *start as u8,
                    other => {
                        let (s, lit) = encode_ssrc_dw(Some(other), o.dwords)?;
                        if lit.is_some() {
                            return Err(CodecError::new(None, "SDWA literal not supported"));
                        }
                        s
                    }
                };
                s1_idx = Some(idx);
            }
            _ => {}
        }
    }
    let (src0_op, src0_dw, s0_idx) =
        src0_info.ok_or_else(|| CodecError::new(None, "missing SDWA src0"))?;
    let w0: u32 = (0x3E << 25) | (u32::from(entry.op) << 17) | (u32::from(vsrc1_code) << 9) | 249;
    let w1 = encode_sdwa_word(ins, src0_op, src0_dw, s0_idx, s1_idx, Some(sdst))?;
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

fn strip_vop2_implicit_vcc<'a>(
    mnem: &str,
    operands: &'a [ParsedOperand],
    expected_base: usize,
) -> Option<Vec<&'a ParsedOperand>> {
    let is_vcc = |op: &ParsedOperand| matches!(op, ParsedOperand::Named(n) if n == "vcc");
    if mnem == "v_cndmask_b32"
        && operands.len() == expected_base + 1
        && is_vcc(&operands[expected_base])
    {
        return Some(operands[..expected_base].iter().collect());
    }
    if crate::facts::is_vop_carry_out(mnem)
        && operands.len() == expected_base + 1
        && operands.len() == 4
        && is_vcc(&operands[1])
    {
        return Some(vec![&operands[0], &operands[2], &operands[3]]);
    }
    if crate::facts::is_vop_carry_in_out(mnem)
        && operands.len() == expected_base + 2
        && operands.len() == 5
        && is_vcc(&operands[1])
        && is_vcc(&operands[4])
    {
        return Some(vec![&operands[0], &operands[2], &operands[3]]);
    }
    if operands.len() == expected_base {
        return Some(operands.iter().collect());
    }
    None
}

pub(super) fn encode_vop2(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let has_simm32_op = entry.ops.iter().any(|o| o.field == "simm32");
    let needs_extra_lit = entry.lit && !has_simm32_op;
    let expected = entry.ops.len() + usize::from(needs_extra_lit);
    let Some(ops) = strip_vop2_implicit_vcc(&entry.mnem, &ins.operands, expected) else {
        return Err(CodecError::new(None, "invalid VOP2 operands or modifiers"));
    };
    if !ins.mods.is_empty() {
        return Err(CodecError::new(None, "invalid VOP2 operands or modifiers"));
    }
    let mk_swapped = needs_extra_lit
        && matches!(entry.mnem.as_str(), "v_fmamk_f32" | "v_madmk_f16")
        && matches!(
            ops.get(2),
            Some(ParsedOperand::Int(_) | ParsedOperand::Float(_))
        )
        && matches!(
            ops.get(3),
            Some(ParsedOperand::Reg {
                file: RegFile::V,
                ..
            })
        );
    let mut vdst = 0u8;
    let mut vsrc1 = 0u8;
    let mut src0 = 0u16;
    let mut lit: Option<u32> = None;
    for (idx, o) in entry.ops.iter().enumerate() {
        let op = if mk_swapped && idx == 2 {
            ops[3]
        } else {
            ops[idx]
        };
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "vsrc1" => vsrc1 = encode_vgpr_dw(Some(op), o.dwords)?,
            "src0" => {
                let (s, l) = encode_vop_src0(&entry.mnem, op, o.dwords, false)?;
                src0 = s;
                if let Some(v) = l {
                    if lit.is_some_and(|prev| prev != v) {
                        return Err(CodecError::new(None, "conflicting VOP2 literals"));
                    }
                    lit = Some(v);
                }
            }
            "simm32" => {
                let v = match op {
                    ParsedOperand::Int(n)
                        if (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(n) =>
                    {
                        *n as u32
                    }
                    ParsedOperand::Float(f) => parse_vop_float_lit(&entry.mnem, f)?,
                    _ => return Err(CodecError::new(None, "expected simm32 literal")),
                };
                if lit.is_some_and(|prev| prev != v) {
                    return Err(CodecError::new(None, "conflicting VOP2 literals"));
                }
                lit = Some(v);
            }
            _ => {}
        }
    }
    if needs_extra_lit {
        let lit_op = if mk_swapped {
            ops.get(2).copied()
        } else {
            ops.get(entry.ops.len()).copied()
        };
        let v = match lit_op {
            Some(ParsedOperand::Int(n))
                if (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(n) =>
            {
                *n as u32
            }
            Some(ParsedOperand::Float(f)) => parse_vop_float_lit(&entry.mnem, f)?,
            _ => return Err(CodecError::new(None, "missing VOP2 literal")),
        };
        if lit.is_some_and(|prev| prev != v) {
            return Err(CodecError::new(None, "conflicting VOP2 literals"));
        }
        lit = Some(v);
    }
    let w: u32 = (u32::from(entry.op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn encode_vop2_dpp(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    let Some(ops) = strip_vop2_implicit_vcc(&entry.mnem, &ins.operands, entry.ops.len()) else {
        return Err(CodecError::new(None, "invalid VOP2 DPP operand count"));
    };
    let carry_shift = usize::from(
        crate::facts::is_vop_carry_out(&entry.mnem)
            || crate::facts::is_vop_carry_in_out(&entry.mnem),
    ) * usize::from(ins.operands.len() > entry.ops.len());
    let mut vdst = 0u8;
    let mut vsrc1 = 0u8;
    let mut src0_vgpr = 0u8;
    let mut s0_idx = 0usize;
    let mut s1_idx = None;
    for (idx, (o, op)) in entry.ops.iter().zip(ops).enumerate() {
        let orig_idx = if idx >= 1 { idx + carry_shift } else { idx };
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "vsrc1" => {
                vsrc1 = encode_vgpr_dw(Some(op), o.dwords)?;
                s1_idx = Some(orig_idx);
            }
            "src0" => {
                src0_vgpr = encode_vgpr_dw(Some(op), o.dwords)?;
                s0_idx = orig_idx;
            }
            _ => {}
        }
    }
    let w0: u32 =
        (u32::from(entry.op) << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | 250;
    let w1 = encode_dpp_word(ins, src0_vgpr, s0_idx, s1_idx)?;
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_vop2_sdwa(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    let Some(ops) = strip_vop2_implicit_vcc(&entry.mnem, &ins.operands, entry.ops.len()) else {
        return Err(CodecError::new(None, "invalid VOP2 SDWA operand count"));
    };
    let carry_shift = usize::from(
        crate::facts::is_vop_carry_out(&entry.mnem)
            || crate::facts::is_vop_carry_in_out(&entry.mnem),
    ) * usize::from(ins.operands.len() > entry.ops.len());
    let mut vdst = 0u8;
    let mut vsrc1 = 0u8;
    let mut s1_idx = None;
    let mut src0_info = None;
    for (idx, (o, op)) in entry.ops.iter().zip(ops).enumerate() {
        let orig_idx = if idx >= 1 { idx + carry_shift } else { idx };
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "vsrc1" => {
                vsrc1 = match op {
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        start,
                        count,
                    } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                        *start as u8
                    }
                    other => {
                        let (s, lit) = encode_ssrc_dw(Some(other), o.dwords)?;
                        if lit.is_some() {
                            return Err(CodecError::new(None, "SDWA literal not supported"));
                        }
                        s
                    }
                };
                s1_idx = Some(orig_idx);
            }
            "src0" => src0_info = Some((op, o.dwords, orig_idx)),
            _ => {}
        }
    }
    let (src0_op, src0_dw, s0_idx) =
        src0_info.ok_or_else(|| CodecError::new(None, "missing SDWA src0"))?;
    let w0: u32 =
        (u32::from(entry.op) << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | 249;
    let w1 = encode_sdwa_word(ins, src0_op, src0_dw, s0_idx, s1_idx, None)?;
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}
