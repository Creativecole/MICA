//! Vector (`VOP1`, `VOPC`, `VOP2`, `VOP3`, `VOP3P`, `VOP3PX2`) decoders.

use super::format::*;
use crate::encoding::CodecError;
use crate::mx_width;
use crate::table::{Family, TargetTable};

pub(super) fn decode_vop1(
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
                    suffix_mods = fmt_sdwa_mods(sdwa, false, true);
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

pub(super) fn decode_vopc(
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
                    suffix_mods = fmt_sdwa_mods(sdwa, true, false);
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

pub(super) fn decode_vop2(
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
                    suffix_mods = fmt_sdwa_mods(sdwa, false, false);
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
        if matches!(entry.mnem.as_str(), "v_fmamk_f32" | "v_madmk_f16") && parts.len() == 3 {
            // Canonical AMDGCN order: `vdst, src0, K, vsrc1`.
            parts.insert(2, format!("{lit:#x}"));
        } else {
            parts.push(format!("{lit:#x}"));
        }
    }
    if entry.mnem == "v_cndmask_b32" {
        parts.push("vcc".to_owned());
    }
    Ok((size, format!("{}{}", join_mnem(&mnem, &parts), suffix_mods)))
}

pub(super) fn decode_vop3(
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
                let is_div_scale =
                    matches!(entry.mnem.as_str(), "v_div_scale_f32" | "v_div_scale_f64");
                if is_bitop3 || (is_sd && !is_div_scale) {
                    parts.push(base);
                } else {
                    parts.push(fmt_mod_operand(
                        base,
                        (neg_bits & (1 << idx)) != 0,
                        !is_sd && (abs_bits & (1 << idx)) != 0,
                        false,
                    ));
                }
            }
            _ => {}
        }
    }
    let is_div_scale = matches!(entry.mnem.as_str(), "v_div_scale_f32" | "v_div_scale_f64");
    let mut text = join_mnem(&mnem, &parts);
    if is_bitop3 {
        let imm8 = (neg_bits & 7) | ((abs_bits & 7) << 3) | ((omod & 3) << 6);
        text.push_str(&format!(" bitop3:{imm8:#x}"));
    } else if is_permlane_swap {
        if (op_sel & 2) != 0 {
            text.push_str(" bound_ctrl:1");
        }
        if (op_sel & 1) != 0 {
            text.push_str(" fi:1");
        }
        let rest = op_sel & !3;
        if rest != 0 {
            text.push_str(&format!(
                " op_sel:[0,0,{},{}]",
                (rest >> 2) & 1,
                (rest >> 3) & 1
            ));
        }
    } else if !is_sd && op_sel != 0 {
        if matches!(
            entry.mnem.as_str(),
            "v_cvt_scalef32_pk_bf16_fp8"
                | "v_cvt_scalef32_pk_fp8_f16"
                | "v_cvt_scalef32_pk_fp8_bf16"
                | "v_cvt_scalef32_pk_bf8_f16"
                | "v_cvt_scalef32_pk_bf8_bf16"
                | "v_cvt_pk_fp8_f32"
                | "v_cvt_pk_bf8_f32"
        ) {
            text.push_str(&format!(
                " op_sel:[{},{},{}]",
                op_sel & 1,
                (op_sel >> 1) & 1,
                (op_sel >> 3) & 1
            ));
        } else if matches!(
            entry.mnem.as_str(),
            "v_cvt_sr_fp8_f32"
                | "v_cvt_sr_bf8_f32"
                | "v_cvt_scalef32_sr_fp8_f32"
                | "v_cvt_scalef32_sr_bf8_f32"
                | "v_cvt_scalef32_pk_fp4_bf16"
                | "v_cvt_scalef32_pk_fp4_f16"
        ) && (op_sel & 8) == 0
        {
            text.push_str(&format!(
                " op_sel:[{},{},{}]",
                op_sel & 1,
                (op_sel >> 1) & 1,
                (op_sel >> 2) & 1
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
    if (!is_sd || is_div_scale) && !is_bitop3 {
        match omod {
            1 => text.push_str(" mul:2"),
            2 => text.push_str(" mul:4"),
            3 => text.push_str(" div:2"),
            _ => {}
        }
    }
    Ok((8, text))
}

pub(super) fn try_decode_vop3px2(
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
                mx_width(cbsz, o.dwords),
                (acc_ab & 1) != 0,
            )),
            "src1" => parts.push(fmt_vop3_src(
                src1,
                mx_width(blgp, o.dwords),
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

pub(super) fn decode_vop3p(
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
            mx_width(fmt, default)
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
        if acc_cd {
            text.push_str(" clamp");
        }
    }
    Ok((8, text))
}
