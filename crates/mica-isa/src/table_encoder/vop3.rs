//! `VOP3`, `VOP3SD`, `VOP3P`, `VOP3P_MFMA`, and `VOP3PX2` encoders.

use super::operands::*;
use crate::asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile};
use crate::encoding::CodecError;
use crate::mx_width;
use crate::table::RawOpEntry;

fn const_bus_source(word: u16, dwords: u32) -> Option<(u16, u32)> {
    // Scalar registers (s0..s101), special scalar regs (flat_scratch/xnack/vcc/ttmp/m0/exec),
    // hardware base/limit/status srcs, and literals share the CDNA scalar constant bus.
    if word <= 124
        || word == 126
        || word == 127
        || (235..=239).contains(&word)
        || (251..=253).contains(&word)
        || word == 255
    {
        Some((word, dwords))
    } else {
        None
    }
}

fn is_two_bit_dst_opsel3(mnem: &str) -> bool {
    matches!(
        mnem,
        "v_cvt_sr_fp8_f32"
            | "v_cvt_sr_bf8_f32"
            | "v_cvt_scalef32_sr_fp8_f32"
            | "v_cvt_scalef32_sr_bf8_f32"
            | "v_cvt_scalef32_pk_fp4_bf16"
            | "v_cvt_scalef32_pk_fp4_f16"
    )
}

fn check_const_bus_vop3(sources: &[(u16, u32); 3], present: &[bool; 3]) -> Result<(), CodecError> {
    let mut seen: Option<(u16, u32)> = None;
    for (idx, &(word, dw)) in sources.iter().enumerate() {
        if !present[idx] {
            continue;
        }
        if let Some(bus) = const_bus_source(word, dw) {
            if let Some(prev) = seen {
                if prev != bus {
                    return Err(CodecError::new(
                        None,
                        "invalid operand (violates constant bus restrictions)",
                    ));
                }
            } else {
                seen = Some(bus);
            }
        }
    }
    Ok(())
}

pub(super) fn encode_vop3(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
    is_sd: bool,
) -> Result<Vec<u8>, CodecError> {
    if ins.op_sext != 0 || ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP3 operand count or sext"));
    }
    let is_bitop3 = matches!(entry.mnem.as_str(), "v_bitop3_b16" | "v_bitop3_b32");
    let is_permlane_swap = matches!(
        entry.mnem.as_str(),
        "v_permlane16_swap_b32" | "v_permlane32_swap_b32"
    );

    let mut vdst = 0u8;
    let mut sdst = 0u8;
    let mut abs_bits = 0u32;
    let mut neg_bits = 0u32;
    let mut src_words = [0u16; 3];
    let mut src_bus = [(0u16, 1u32); 3];
    let mut src_present = [false; 3];

    for (idx, (o, op)) in entry.ops.iter().zip(&ins.operands).enumerate() {
        match o.field.as_str() {
            "vdst" => {
                vdst = if o.kind == "OPR_SDST" || o.kind == "OPR_SREG" || o.kind == "OPR_SREG_NOVCC"
                {
                    encode_sdst_dw(Some(op), o.dwords)?
                } else if o.kind == "OPR_ACCVGPR" {
                    encode_agpr_dw(Some(op), o.dwords)?
                } else {
                    encode_vgpr_dw(Some(op), o.dwords)?
                };
            }
            "sdst" if is_sd => {
                sdst = encode_sdst_dw(Some(op), o.dwords)?;
            }
            "src0" | "src1" | "src2" => {
                let slot = match o.field.as_str() {
                    "src0" => 0,
                    "src1" => 1,
                    _ => 2,
                };
                let (v, lit) = encode_vsrc9_dw(Some(op), o.dwords, o.kind == "OPR_SRC_ACCVGPR")?;
                if lit.is_some() {
                    return Err(CodecError::new(None, "VOP3 literal not supported"));
                }
                src_words[slot] = v;
                src_bus[slot] = (v, o.dwords);
                src_present[slot] = true;
                if (ins.op_abs & (1 << idx)) != 0 {
                    abs_bits |= 1 << slot;
                }
                if (ins.op_neg & (1 << idx)) != 0 {
                    neg_bits |= 1 << slot;
                }
            }
            _ => {}
        }
    }
    // LLVM accepts a scalar value plus M0 as the lane selector on both CDNA
    // targets. M0 in the value slot still counts against the constant bus.
    if entry.mnem == "v_writelane_b32" && src_words[1] == 124 {
        src_present[1] = false;
    }
    check_const_bus_vop3(&src_bus, &src_present)?;
    let is_div_scale = matches!(entry.mnem.as_str(), "v_div_scale_f32" | "v_div_scale_f64");
    if is_bitop3 && (abs_bits != 0 || neg_bits != 0) {
        return Err(CodecError::new(None, "abs/neg invalid on bitop3"));
    }
    if is_sd && (abs_bits != 0 || (!is_div_scale && neg_bits != 0)) {
        return Err(CodecError::new(None, "abs/neg invalid on VOP3SD"));
    }

    let mut op_sel = 0u32;
    let mut clamp = 0u32;
    let mut omod = 0u32;
    let mut bitop3_val: Option<u32> = None;

    for m in &ins.mods {
        match m {
            ParsedMod::Flag(f) if f == "clamp" => clamp = 1,
            ParsedMod::KeyValue { key, value } => match key.as_str() {
                "bitop3" if is_bitop3 => {
                    let v = parse_int_str(value)
                        .filter(|n| (0..=255).contains(n))
                        .ok_or_else(|| CodecError::new(None, "invalid bitop3 value"))?;
                    bitop3_val = Some(v as u32);
                }
                "bound_ctrl" if is_permlane_swap => {
                    let _ = parse_int_str(value)
                        .filter(|n| *n == 0 || *n == 1)
                        .ok_or_else(|| CodecError::new(None, "invalid bound_ctrl"))?;
                    // Both bound_ctrl:0 and bound_ctrl:1 set bit 12 (op_sel bit 1).
                    op_sel |= 2;
                }
                "fi" if is_permlane_swap => {
                    let v = parse_int_str(value)
                        .filter(|n| *n == 0 || *n == 1)
                        .ok_or_else(|| CodecError::new(None, "invalid fi"))?;
                    if v == 1 {
                        op_sel |= 1;
                    }
                }
                "op_sel" if !is_sd && !is_bitop3 => {
                    if let Some(bits) = parse_bit_list(value, 4) {
                        op_sel |= bits & 0xf;
                    } else if let Some(bits) = parse_bit_list(value, 3) {
                        if is_two_bit_dst_opsel3(&entry.mnem) {
                            op_sel |= bits & 0x7;
                        } else {
                            op_sel |=
                                (bits & 1) | (((bits >> 1) & 1) << 1) | (((bits >> 2) & 1) << 3);
                        }
                    } else {
                        return Err(CodecError::new(None, "invalid VOP3 op_sel"));
                    }
                }
                "mul" if (!is_sd || is_div_scale) && value == "2" => omod = 1,
                "mul" if (!is_sd || is_div_scale) && value == "4" => omod = 2,
                "div" if (!is_sd || is_div_scale) && value == "2" => omod = 3,
                _ => {
                    return Err(CodecError::new(
                        None,
                        format!("unsupported VOP3 modifier '{key}'"),
                    ))
                }
            },
            _ => return Err(CodecError::new(None, "unsupported VOP3 modifier")),
        }
    }

    let (w0_mid, w1_hi) = if is_sd {
        (
            u32::from(sdst) << 8,
            if is_div_scale {
                (omod << 27) | (neg_bits << 29)
            } else {
                0u32
            },
        )
    } else if is_bitop3 {
        let imm8 = bitop3_val.unwrap_or(0);
        let lo3 = imm8 & 7;
        let mid3 = (imm8 >> 3) & 7;
        let hi2 = (imm8 >> 6) & 3;
        ((mid3 << 8) | (op_sel << 11), (hi2 << 27) | (lo3 << 29))
    } else {
        (
            (abs_bits << 8) | (op_sel << 11),
            (omod << 27) | (neg_bits << 29),
        )
    };
    let w0: u32 =
        0xD000_0000 | (u32::from(entry.op) << 16) | (clamp << 15) | w0_mid | u32::from(vdst);
    let w1: u32 = w1_hi
        | u32::from(src_words[0])
        | (u32::from(src_words[1]) << 9)
        | (u32::from(src_words[2]) << 18);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_vop3p(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP3P operand count"));
    }
    let mut op_sel = 0u32;
    let mut op_sel_hi = 7u32;
    let mut neg_lo = 0u32;
    let mut neg_hi = 0u32;
    let mut clamp = 0u32;
    for m in &ins.mods {
        match m {
            ParsedMod::Flag(f) if f == "clamp" => clamp = 1,
            ParsedMod::KeyValue { key, value } => match key.as_str() {
                "op_sel" => {
                    op_sel = parse_bit_list_range(value, 2, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P op_sel"))?
                        .0
                }
                "op_sel_hi" => {
                    let (bits, len) = parse_bit_list_range(value, 2, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P op_sel_hi"))?;
                    op_sel_hi = if len == 2 { bits | 4 } else { bits };
                }
                "neg_lo" => {
                    neg_lo = parse_bit_list_range(value, 2, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P neg_lo"))?
                        .0
                }
                "neg_hi" => {
                    neg_hi = parse_bit_list_range(value, 2, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P neg_hi"))?
                        .0
                }
                _ => {
                    return Err(CodecError::new(
                        None,
                        format!("unsupported VOP3P modifier '{key}'"),
                    ))
                }
            },
            _ => return Err(CodecError::new(None, "unsupported VOP3P modifier")),
        }
    }

    let mut vdst = 0u8;
    let mut src_words = [0u16; 3];
    let mut src_bus = [(0u16, 1u32); 3];
    let mut src_present = [false; 3];
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "vdst" => {
                vdst = if o.kind == "OPR_ACCVGPR" {
                    encode_agpr_dw(Some(op), o.dwords)?
                } else {
                    encode_vgpr_dw(Some(op), o.dwords)?
                };
            }
            "src0" | "src1" | "src2" => {
                let slot = match o.field.as_str() {
                    "src0" => 0,
                    "src1" => 1,
                    _ => 2,
                };
                let (v, lit) = encode_vsrc9_dw(Some(op), o.dwords, o.kind == "OPR_SRC_ACCVGPR")?;
                if lit.is_some() {
                    return Err(CodecError::new(None, "VOP3P literal not supported"));
                }
                src_words[slot] = v;
                src_bus[slot] = (v, o.dwords);
                src_present[slot] = true;
            }
            _ => {}
        }
    }
    check_const_bus_vop3(&src_bus, &src_present)?;
    let w0: u32 = (0x1A7 << 23)
        | (u32::from(entry.op) << 16)
        | (clamp << 15)
        | (((op_sel_hi >> 2) & 1) << 14)
        | ((op_sel & 7) << 11)
        | ((neg_hi & 7) << 8)
        | u32::from(vdst);
    let w1: u32 = ((neg_lo & 7) << 29)
        | ((op_sel_hi & 3) << 27)
        | (u32::from(src_words[2]) << 18)
        | (u32::from(src_words[1]) << 9)
        | u32::from(src_words[0]);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_vop3p_mfma(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid MFMA operand count"));
    }
    let mut cbsz = 0u32;
    let mut abid = 0u32;
    let mut blgp = 0u32;
    for m in &ins.mods {
        match m {
            ParsedMod::KeyValue { key, value } => {
                let v = parse_int_str(value)
                    .ok_or_else(|| CodecError::new(None, format!("invalid {key} value")))?;
                match key.as_str() {
                    "cbsz" if (0..=7).contains(&v) => cbsz = v as u32,
                    "abid" if (0..=15).contains(&v) => abid = v as u32,
                    "blgp" if (0..=7).contains(&v) => blgp = v as u32,
                    _ => {
                        return Err(CodecError::new(
                            None,
                            format!("unsupported MFMA modifier '{key}'"),
                        ))
                    }
                }
            }
            _ => return Err(CodecError::new(None, "unsupported MFMA modifier")),
        }
    }

    let mut vdst = 0u8;
    let mut vdst_file: Option<RegFile> = None;
    let mut src2_file: Option<RegFile> = None;
    let mut acc_cd = 0u32;
    let mut acc_ab = 0u32;
    let mut src_words = [0u16; 3];
    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "vdst" => match op {
                ParsedOperand::Reg {
                    file: RegFile::A,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::A);
                    acc_cd = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::V);
                    acc_cd = 0;
                }
                _ => {
                    return Err(CodecError::new(
                        None,
                        "MFMA dst must be aligned AGPR or VGPR",
                    ))
                }
            },
            "src0" | "src1" => {
                let slot = if o.field == "src0" { 0 } else { 1 };
                let expected = if entry.mnem.ends_with("_f8f6f4") {
                    mx_width(if slot == 0 { cbsz } else { blgp }, o.dwords)
                } else {
                    o.dwords
                };
                match op {
                    ParsedOperand::Reg {
                        file: RegFile::A,
                        start,
                        count,
                    } if u32::from(*count) == expected && vec_tuple_aligned(*start, expected) => {
                        src_words[slot] = 256 + *start;
                        acc_ab |= 1 << slot;
                    }
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        start,
                        count,
                    } if u32::from(*count) == expected && vec_tuple_aligned(*start, expected) => {
                        src_words[slot] = 256 + *start;
                    }
                    _ => {
                        return Err(CodecError::new(
                            None,
                            "MFMA src0/src1 must be aligned matching AGPR or VGPR range",
                        ))
                    }
                }
            }
            "src2" => match op {
                ParsedOperand::Reg {
                    file: f @ (RegFile::A | RegFile::V),
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    if entry.mnem.starts_with("v_smfmac_") && *f != RegFile::V {
                        return Err(CodecError::new(
                            None,
                            "v_smfmac src2 index operand must be a VGPR",
                        ));
                    }
                    src2_file = Some(*f);
                    src_words[2] = 256 + *start;
                }
                ParsedOperand::Int(v) if (0..=64).contains(v) => src_words[2] = (128 + *v) as u16,
                ParsedOperand::Int(v) if (-16..=-1).contains(v) => src_words[2] = (192 - *v) as u16,
                ParsedOperand::Float(f) => {
                    let code = encode_inline_float(f)
                        .ok_or_else(|| CodecError::new(None, "unsupported MFMA src2 float"))?;
                    src_words[2] = u16::from(code);
                }
                _ => {
                    return Err(CodecError::new(
                        None,
                        "MFMA src2 must be aligned register or inline constant",
                    ))
                }
            },
            _ => {}
        }
    }
    if !entry.mnem.starts_with("v_smfmac_") {
        if let (Some(df), Some(sf)) = (vdst_file, src2_file) {
            if df != sf {
                return Err(CodecError::new(
                    None,
                    "MFMA src2 must match dst register file (VGPR or AGPR)",
                ));
            }
        }
    }
    let w0: u32 = (0x1A7 << 23)
        | (u32::from(entry.op) << 16)
        | (acc_cd << 15)
        | (abid << 11)
        | (cbsz << 8)
        | u32::from(vdst);
    let w1: u32 = (blgp << 29)
        | (acc_ab << 27)
        | (u32::from(src_words[2]) << 18)
        | (u32::from(src_words[1]) << 9)
        | u32::from(src_words[0]);
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

pub(super) fn encode_vop3px2(
    entry: &RawOpEntry,
    ins: &ParsedInstruction,
) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    if ins.operands.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP3PX2 operand count"));
    }
    let mut cbsz = 0u32;
    let mut blgp = 0u32;
    let mut op_sel = 0u32;
    let mut op_sel_hi = 0u32;
    for m in &ins.mods {
        match m {
            ParsedMod::KeyValue { key, value } => match key.as_str() {
                "cbsz" => {
                    let v = parse_int_str(value)
                        .filter(|n| (0..=7).contains(n))
                        .ok_or_else(|| CodecError::new(None, "invalid cbsz"))?;
                    cbsz = v as u32;
                }
                "blgp" => {
                    let v = parse_int_str(value)
                        .filter(|n| (0..=7).contains(n))
                        .ok_or_else(|| CodecError::new(None, "invalid blgp"))?;
                    blgp = v as u32;
                }
                "op_sel" => {
                    op_sel = parse_bit_list(value, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3PX2 op_sel"))?
                }
                "op_sel_hi" => {
                    op_sel_hi = parse_bit_list(value, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3PX2 op_sel_hi"))?
                }
                _ => {
                    return Err(CodecError::new(
                        None,
                        format!("unsupported VOP3PX2 modifier '{key}'"),
                    ))
                }
            },
            _ => return Err(CodecError::new(None, "unsupported VOP3PX2 modifier")),
        }
    }

    let mut vdst = 0u8;
    let mut vdst_file: Option<RegFile> = None;
    let mut src2_file: Option<RegFile> = None;
    let mut acc_cd = 0u32;
    let mut acc_ab = 0u32;
    let mut src0 = 0u16;
    let mut src1 = 0u16;
    let mut src2 = 0u16;
    let mut scale_src0 = 0u16;
    let mut scale_src1 = 0u16;

    for (o, op) in entry.ops.iter().zip(&ins.operands) {
        match o.field.as_str() {
            "vdst" => match op {
                ParsedOperand::Reg {
                    file: RegFile::A,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::A);
                    acc_cd = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::V);
                    acc_cd = 0;
                }
                _ => {
                    return Err(CodecError::new(
                        None,
                        "VOP3PX2 dst must be aligned AGPR or VGPR",
                    ))
                }
            },
            "src0" | "src1" => {
                let is_s0 = o.field == "src0";
                let need = mx_width(if is_s0 { cbsz } else { blgp }, o.dwords);
                let code = match op {
                    ParsedOperand::Reg {
                        file: RegFile::A,
                        start,
                        count,
                    } if u32::from(*count) == need && vec_tuple_aligned(*start, need) => {
                        acc_ab |= if is_s0 { 1 } else { 2 };
                        256 + *start
                    }
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        start,
                        count,
                    } if u32::from(*count) == need && vec_tuple_aligned(*start, need) => {
                        256 + *start
                    }
                    _ => {
                        return Err(CodecError::new(
                            None,
                            "VOP3PX2 src width/alignment mismatch",
                        ))
                    }
                };
                if is_s0 {
                    src0 = code;
                } else {
                    src1 = code;
                }
            }
            "src2" => {
                src2 = match op {
                    ParsedOperand::Reg {
                        file: f @ (RegFile::A | RegFile::V),
                        start,
                        count,
                    } if u32::from(*count) == o.dwords && vec_tuple_aligned(*start, o.dwords) => {
                        src2_file = Some(*f);
                        256 + *start
                    }
                    ParsedOperand::Int(v) if (0..=64).contains(v) => (128 + *v) as u16,
                    ParsedOperand::Int(v) if (-16..=-1).contains(v) => (192 - *v) as u16,
                    ParsedOperand::Float(f) => u16::from(
                        encode_inline_float(f)
                            .ok_or_else(|| CodecError::new(None, "invalid VOP3PX2 src2 float"))?,
                    ),
                    _ => return Err(CodecError::new(None, "invalid VOP3PX2 src2")),
                };
            }
            "scale_src0" | "scale_src1" => {
                let v = 256u16 + u16::from(encode_vgpr_dw(Some(op), o.dwords)?);
                if o.field == "scale_src0" {
                    scale_src0 = v;
                } else {
                    scale_src1 = v;
                }
            }
            _ => {}
        }
    }
    if let (Some(df), Some(sf)) = (vdst_file, src2_file) {
        if df != sf {
            return Err(CodecError::new(
                None,
                "VOP3PX2 src2 must match dst register file (VGPR or AGPR)",
            ));
        }
    }

    let w0: u32 = 0xD3AC_0000 | (((op_sel_hi >> 2) & 1) << 14) | ((op_sel & 7) << 11);
    let w1: u32 = ((op_sel_hi & 3) << 27) | (u32::from(scale_src1) << 9) | u32::from(scale_src0);
    let w2: u32 = (0x1A7 << 23)
        | (u32::from(entry.op) << 16)
        | (acc_cd << 15)
        | (1 << 11)
        | (cbsz << 8)
        | u32::from(vdst);
    let w3: u32 = (blgp << 29)
        | (acc_ab << 27)
        | (u32::from(src2) << 18)
        | (u32::from(src1) << 9)
        | u32::from(src0);
    Ok([
        w0.to_le_bytes(),
        w1.to_le_bytes(),
        w2.to_le_bytes(),
        w3.to_le_bytes(),
    ]
    .concat())
}
