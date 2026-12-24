//! Table-driven reversible CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) machine-code encoder.
//!
//! Dispatches through AMD's official XML-derived ISA tables embedded in `table_decoder`
//! across all CDNA encoding families (`SOPP`, `SOP1`, `SOPC`, `SOPK`, `SOP2`, `SMEM`, `VOP1`,
//! `VOPC`, `VOP2`, `DPP16`, `SDWA`, `VOP3`, `VOP3SD`, `VOP3P`, `VOP3P_MFMA`, `VOP3PX2`,
//! `DS`, `MUBUF`, `FLAT`, `GLOBAL`, `SCRATCH`).

use crate::asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile};
use crate::encoding::{encode_waitcnt_simm16, CodecError};
use crate::table_decoder::{self, Family, RawOpEntry};
use crate::target::Target;

/// Encodes one parsed instruction for the specified CDNA target using its ISA table.
pub fn encode_instruction_for_target(
    ins: &ParsedInstruction,
    rel_dwords: Option<i16>,
    target: Target,
) -> Result<Vec<u8>, CodecError> {
    for operand in &ins.operands {
        if let ParsedOperand::Reg { file, start, count } = operand {
            let limit = if *file == RegFile::S { 106 } else { 256 };
            if *count == 0 || u32::from(*start) + u32::from(*count) > limit {
                return Err(CodecError::new(None, "register range out of bounds"));
            }
        }
    }

    // Explicit special-case SOPP encodings with strict validation.
    match ins.mnemonic.as_str() {
        "s_nop" => {
            let n = match ins.operands.first() {
                Some(ParsedOperand::Int(v)) if (0..=15).contains(v) => *v as u16,
                None => 0,
                _ => return Err(CodecError::new(None, "s_nop expects immediate in [0, 15]")),
            };
            return Ok(sopp(0x00, n));
        }
        "s_endpgm" => return Ok(sopp(0x01, 0)),
        "s_code_end" => return Ok(sopp(0x1f, 0)),
        "s_waitcnt" => {
            let (vm, lgkm, exp) = ins.wait_counts();
            if let [ParsedOperand::Int(v)] = ins.operands.as_slice() {
                if ins.mods.is_empty() {
                    return Ok(sopp(
                        0x0C,
                        u16::try_from(*v)
                            .map_err(|_| CodecError::new(None, "invalid wait immediate"))?,
                    ));
                }
            }
            if !ins.operands.is_empty()
                || ins.mods.is_empty()
                || vm > Some(63)
                || exp > Some(7)
                || lgkm > Some(15)
            {
                return Err(CodecError::new(None, "invalid s_waitcnt counters"));
            }
            let simm = encode_waitcnt_simm16(vm, exp, lgkm);
            return Ok(sopp(0x0C, simm));
        }
        "ds_bpermute_b32" => {
            if ins.operands.len() != 3
                || !ins.operands.iter().all(|v| {
                    matches!(
                        v,
                        ParsedOperand::Reg {
                            file: RegFile::V,
                            count: 1,
                            ..
                        }
                    )
                })
            {
                return Err(CodecError::new(
                    None,
                    "ds_bpermute_b32 requires three single VGPRs",
                ));
            }
        }
        "v_readfirstlane_b32"
            if !matches!(
                ins.operands.as_slice(),
                [
                    ParsedOperand::Reg {
                        file: RegFile::S,
                        count: 1,
                        ..
                    },
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        count: 1,
                        ..
                    }
                ]
            ) =>
        {
            return Err(CodecError::new(
                None,
                "v_readfirstlane_b32 requires one SGPR and one VGPR",
            ));
        }
        _ => {}
    }

    // Parse optional encoding suffix (`_e32`, `_e64`, `_dpp`, `_sdwa`).
    let raw_mnem = ins.mnemonic.as_str();
    let (base_raw, mode) = if let Some(b) = raw_mnem.strip_suffix("_dpp") {
        (b, Mode::Dpp)
    } else if let Some(b) = raw_mnem.strip_suffix("_sdwa") {
        (b, Mode::Sdwa)
    } else if let Some(b) = raw_mnem.strip_suffix("_e64") {
        (b, Mode::E64)
    } else if let Some(b) = raw_mnem.strip_suffix("_e32") {
        (b, Mode::E32)
    } else {
        (raw_mnem, Mode::Auto)
    };

    // Preserve historical aliases for ACCVGPR read/write.
    let base = match base_raw {
        "v_accvgpr_write_b32" => "v_accvgpr_write",
        "v_accvgpr_read_b32" => "v_accvgpr_read",
        other => other,
    };

    let entries = table_decoder::lookup_entries(target, base);
    if entries.is_empty() {
        return Err(CodecError::new(
            None,
            format!(
                "native encoder does not support mnemonic '{raw_mnem}' on {}",
                target.name()
            ),
        ));
    }

    // Try candidate families in preference order based on explicit suffix.
    let mut last_err: Option<CodecError> = None;
    let try_order = |fam: Family| -> Option<u8> {
        match mode {
            Mode::E32 => matches!(fam, Family::Vop1 | Family::Vop2 | Family::Vopc).then_some(0),
            Mode::E64 => matches!(fam, Family::Vop3 | Family::Vop3Sd).then_some(0),
            Mode::Dpp => matches!(fam, Family::Vop1 | Family::Vop2).then_some(0),
            Mode::Sdwa => matches!(fam, Family::Vop1 | Family::Vop2 | Family::Vopc).then_some(0),
            Mode::Auto => match fam {
                Family::Sopp
                | Family::Sop1
                | Family::Sopc
                | Family::Sopk
                | Family::Sop2
                | Family::Smem
                | Family::Ds
                | Family::Mubuf
                | Family::Mtbuf
                | Family::Flat
                | Family::Global
                | Family::Scratch
                | Family::Vop3P
                | Family::Vop3PMfma
                | Family::Vop3Px2 => Some(0),
                Family::Vop1 | Family::Vop2 | Family::Vopc => Some(0),
                Family::Vop3 | Family::Vop3Sd => Some(1),
            },
        }
    };

    let mut ordered: Vec<(u8, &RawOpEntry)> = entries
        .iter()
        .filter_map(|e| {
            let fam = Family::from_str_tag(&e.fam)?;
            Some((try_order(fam)?, e))
        })
        .collect();
    ordered.sort_by_key(|(prio, _)| *prio);

    if ordered.is_empty() {
        return Err(CodecError::new(
            None,
            format!(
                "no compatible encoding form for '{raw_mnem}' on {}",
                target.name()
            ),
        ));
    }

    for (_, entry) in ordered {
        let fam = Family::from_str_tag(&entry.fam).unwrap();
        let res = match fam {
            Family::Sopp => encode_sopp(entry, ins, rel_dwords),
            Family::Sop1 => encode_sop1(entry, ins),
            Family::Sopc => encode_sopc(entry, ins),
            Family::Sopk => encode_sopk(entry, ins, rel_dwords),
            Family::Sop2 => encode_sop2(entry, ins),
            Family::Smem => encode_smem(entry, ins),
            Family::Vop1 => match mode {
                Mode::Dpp => encode_vop1_dpp(entry, ins),
                Mode::Sdwa => encode_vop1_sdwa(entry, ins),
                _ => encode_vop1(entry, ins),
            },
            Family::Vopc => match mode {
                Mode::Sdwa => encode_vopc_sdwa(entry, ins),
                _ => encode_vopc(entry, ins),
            },
            Family::Vop2 => match mode {
                Mode::Dpp => encode_vop2_dpp(entry, ins),
                Mode::Sdwa => encode_vop2_sdwa(entry, ins),
                _ => encode_vop2(entry, ins),
            },
            Family::Vop3 => encode_vop3(entry, ins, false),
            Family::Vop3Sd => encode_vop3(entry, ins, true),
            Family::Vop3P => encode_vop3p(entry, ins),
            Family::Vop3PMfma => encode_vop3p_mfma(entry, ins),
            Family::Vop3Px2 => encode_vop3px2(entry, ins),
            Family::Ds => encode_ds(entry, ins),
            Family::Mubuf => encode_mubuf(entry, ins),
            Family::Flat => encode_flat_global_scratch(entry, ins, 0),
            Family::Scratch => encode_flat_global_scratch(entry, ins, 1),
            Family::Global => encode_flat_global_scratch(entry, ins, 2),
            Family::Mtbuf => encode_mtbuf(entry, ins),
        };
        match res {
            Ok(bytes) => return Ok(bytes),
            Err(e) => last_err = Some(e),
        }
    }

    Err(last_err.unwrap_or_else(|| CodecError::new(None, format!("cannot encode '{raw_mnem}'"))))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Auto,
    E32,
    E64,
    Dpp,
    Sdwa,
}

fn sopp(op: u32, simm16: u16) -> Vec<u8> {
    let w: u32 = (0x17F << 23) | ((op & 0x7F) << 16) | u32::from(simm16);
    w.to_le_bytes().to_vec()
}

fn parse_int_str(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i64::from_str_radix(hex, 16).ok().map(|v| -v)
    } else {
        s.parse::<i64>().ok()
    }
}

fn parse_wrapped_int(s: &str, prefix: &str) -> Option<u16> {
    let inner = s.strip_prefix(prefix)?.strip_suffix(')')?;
    let val = parse_int_str(inner)?;
    u16::try_from(val).ok()
}

fn parse_bit_list(value: &str, expected: usize) -> Option<u32> {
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

fn has_flag(ins: &ParsedInstruction, name: &str) -> bool {
    ins.mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == name))
}

fn checked_offset_key(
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

fn check_no_operand_mods(ins: &ParsedInstruction) -> Result<(), CodecError> {
    if ins.op_neg != 0 || ins.op_abs != 0 || ins.op_sext != 0 {
        return Err(CodecError::new(
            None,
            "operand modifiers (-, |...|, sext) not valid for this encoding",
        ));
    }
    Ok(())
}

fn encode_inline_float(s: &str) -> Option<u8> {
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

fn encode_named_reg(name: &str, dwords: u32) -> Option<u8> {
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

fn sgpr_align(dwords: u32) -> u16 {
    match dwords {
        0 | 1 => 1,
        2 => 2,
        _ => 4,
    }
}

fn encode_sdst_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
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

fn encode_ssrc_dw(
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

fn encode_vgpr_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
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

fn encode_agpr_dw(op: Option<&ParsedOperand>, dwords: u32) -> Result<u8, CodecError> {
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

fn encode_vsrc9_dw(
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

fn encode_sopp(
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
            (None, [_]) => 0,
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

fn encode_sop1(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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

fn encode_sopc(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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

fn encode_sopk(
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
                        _ => 0,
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

fn encode_sop2(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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

fn encode_smem(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let is_buf_smem = entry.mnem.starts_with("s_buffer_") || entry.mnem.contains("_buffer");
    let valid_smem_off = |n: i64| -> bool {
        if is_buf_smem {
            (0..=0x001F_FFFF).contains(&n)
        } else {
            (-0x0010_0000..=0x001F_FFFF).contains(&n)
        }
    };
    let mut glc = false;
    let mut offset_mod: Option<u32> = None;
    for m in &ins.mods {
        match m {
            ParsedMod::Flag(f) if (f == "glc" || f == "sc0") && !glc => glc = true,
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
                    && u32::from(*start) + u32::from(*count) <= 106 =>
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
    let mut dst_unused = 0u32;
    let mut src0_sel = 6u32;
    let mut src1_sel = 6u32;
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
        } if u32::from(*count) == src0_dw => (*start as u8, 0u32),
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

fn encode_vop1(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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
                let (s, l) = encode_vsrc9_dw(Some(op), o.dwords, is_acc)?;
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

fn encode_vop1_dpp(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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

fn encode_vop1_sdwa(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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

fn encode_vopc(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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
                let (s, l) = encode_vsrc9_dw(Some(op), o.dwords, false)?;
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

fn encode_vopc_sdwa(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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

fn encode_vop2(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    // VOP2 `v_cndmask_b32` may spell its implicit `vcc` mask as a trailing 4th operand.
    let vcc_suffix = entry.mnem == "v_cndmask_b32"
        && ins.operands.len() == entry.ops.len() + 1
        && matches!(ins.operands.last(), Some(ParsedOperand::Named(n)) if n == "vcc");
    let ops = if vcc_suffix {
        &ins.operands[..entry.ops.len()]
    } else {
        ins.operands.as_slice()
    };
    let has_simm32_op = entry.ops.iter().any(|o| o.field == "simm32");
    let needs_extra_lit = entry.lit && !has_simm32_op;
    let expected = entry.ops.len() + usize::from(needs_extra_lit);
    if !ins.mods.is_empty() || ops.len() != expected {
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
            &ops[3]
        } else {
            &ops[idx]
        };
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "vsrc1" => vsrc1 = encode_vgpr_dw(Some(op), o.dwords)?,
            "src0" => {
                let (s, l) = encode_vsrc9_dw(Some(op), o.dwords, false)?;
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
                    ParsedOperand::Float(f) => f
                        .parse::<f32>()
                        .map_err(|_| CodecError::new(None, "invalid VOP2 float literal"))?
                        .to_bits(),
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
            ops.get(2)
        } else {
            ops.get(entry.ops.len())
        };
        let v = match lit_op {
            Some(ParsedOperand::Int(n))
                if (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(n) =>
            {
                *n as u32
            }
            Some(ParsedOperand::Float(f)) => f
                .parse::<f32>()
                .map_err(|_| CodecError::new(None, "invalid VOP2 float literal"))?
                .to_bits(),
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

fn const_bus_source(word: u16, dwords: u32) -> Option<(u16, u32)> {
    // Scalar registers (s0..s101), special scalar regs (flat_scratch/xnack/vcc/m0/exec),
    // and literal constants share the CDNA scalar constant bus. Inline constants and VGPRs do not.
    if word <= 107 || word == 124 || word == 126 || word == 127 || word == 255 {
        Some((word, dwords))
    } else {
        None
    }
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

fn encode_vop2_dpp(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let vcc_suffix = entry.mnem == "v_cndmask_b32"
        && ins.operands.len() == entry.ops.len() + 1
        && matches!(ins.operands.last(), Some(ParsedOperand::Named(n)) if n == "vcc");
    let ops = if vcc_suffix {
        &ins.operands[..entry.ops.len()]
    } else {
        ins.operands.as_slice()
    };
    if ops.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP2 DPP operand count"));
    }
    let mut vdst = 0u8;
    let mut vsrc1 = 0u8;
    let mut src0_vgpr = 0u8;
    let mut s0_idx = 0usize;
    let mut s1_idx = None;
    for (idx, (o, op)) in entry.ops.iter().zip(ops).enumerate() {
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "vsrc1" => {
                vsrc1 = encode_vgpr_dw(Some(op), o.dwords)?;
                s1_idx = Some(idx);
            }
            "src0" => {
                src0_vgpr = encode_vgpr_dw(Some(op), o.dwords)?;
                s0_idx = idx;
            }
            _ => {}
        }
    }
    let w0: u32 =
        (u32::from(entry.op) << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | 250;
    let w1 = encode_dpp_word(ins, src0_vgpr, s0_idx, s1_idx)?;
    Ok([w0.to_le_bytes(), w1.to_le_bytes()].concat())
}

fn encode_vop2_sdwa(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let vcc_suffix = entry.mnem == "v_cndmask_b32"
        && ins.operands.len() == entry.ops.len() + 1
        && matches!(ins.operands.last(), Some(ParsedOperand::Named(n)) if n == "vcc");
    let ops = if vcc_suffix {
        &ins.operands[..entry.ops.len()]
    } else {
        ins.operands.as_slice()
    };
    if ops.len() != entry.ops.len() {
        return Err(CodecError::new(None, "invalid VOP2 SDWA operand count"));
    }
    let mut vdst = 0u8;
    let mut vsrc1 = 0u8;
    let mut s1_idx = None;
    let mut src0_info = None;
    for (idx, (o, op)) in entry.ops.iter().zip(ops).enumerate() {
        match o.field.as_str() {
            "vdst" => vdst = encode_vgpr_dw(Some(op), o.dwords)?,
            "vsrc1" => {
                vsrc1 = match op {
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
            "src0" => src0_info = Some((op, o.dwords, idx)),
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

fn encode_vop3(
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
    check_const_bus_vop3(&src_bus, &src_present)?;
    if (is_sd || is_bitop3) && (abs_bits != 0 || neg_bits != 0) {
        return Err(CodecError::new(None, "abs/neg invalid on VOP3SD/bitop3"));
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
                    let v = parse_int_str(value)
                        .filter(|n| *n == 0 || *n == 1)
                        .ok_or_else(|| CodecError::new(None, "invalid bound_ctrl"))?;
                    if v == 1 {
                        op_sel |= 2;
                    }
                }
                "op_sel" if !is_sd => {
                    if let Some(bits) = parse_bit_list(value, 4) {
                        op_sel |= bits & 0xf;
                    } else if let Some(bits) = parse_bit_list(value, 3) {
                        op_sel |= (bits & 1) | (((bits >> 1) & 1) << 1) | (((bits >> 2) & 1) << 3);
                    } else {
                        return Err(CodecError::new(None, "invalid VOP3 op_sel"));
                    }
                }
                "mul" if !is_sd && value == "2" => omod = 1,
                "mul" if !is_sd && value == "4" => omod = 2,
                "div" if !is_sd && value == "2" => omod = 3,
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
        (u32::from(sdst) << 8, 0u32)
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

fn encode_vop3p(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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
                    op_sel = parse_bit_list(value, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P op_sel"))?
                }
                "op_sel_hi" => {
                    op_sel_hi = parse_bit_list(value, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P op_sel_hi"))?
                }
                "neg_lo" => {
                    neg_lo = parse_bit_list(value, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P neg_lo"))?
                }
                "neg_hi" => {
                    neg_hi = parse_bit_list(value, 3)
                        .ok_or_else(|| CodecError::new(None, "invalid VOP3P neg_hi"))?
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

fn encode_vop3p_mfma(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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
                } if u32::from(*count) == o.dwords => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::A);
                    acc_cd = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::V);
                    acc_cd = 0;
                }
                _ => return Err(CodecError::new(None, "MFMA dst must be AGPR or VGPR")),
            },
            "src0" | "src1" => {
                let slot = if o.field == "src0" { 0 } else { 1 };
                let expected = if entry.mnem.ends_with("_f8f6f4") {
                    super::mx_width(if slot == 0 { cbsz } else { blgp }, o.dwords)
                } else {
                    o.dwords
                };
                match op {
                    ParsedOperand::Reg {
                        file: RegFile::A,
                        start,
                        count,
                    } if u32::from(*count) == expected => {
                        src_words[slot] = 256 + *start;
                        acc_ab |= 1 << slot;
                    }
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        start,
                        count,
                    } if u32::from(*count) == expected => {
                        src_words[slot] = 256 + *start;
                    }
                    _ => {
                        return Err(CodecError::new(
                            None,
                            "MFMA src0/src1 must be matching AGPR or VGPR range",
                        ))
                    }
                }
            }
            "src2" => match op {
                ParsedOperand::Reg {
                    file: f @ (RegFile::A | RegFile::V),
                    start,
                    count,
                } if u32::from(*count) == o.dwords => {
                    if entry.mnem.starts_with("v_smfmac_") && *f != RegFile::V {
                        return Err(CodecError::new(
                            None,
                            "v_smfmac src2 index operand must be a VGPR",
                        ));
                    }
                    src2_file = Some(*f);
                    src_words[2] = 256 + *start;
                }
                ParsedOperand::Int(0) => src_words[2] = 128,
                _ => return Err(CodecError::new(None, "MFMA src2 must be register or 0")),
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

fn encode_vop3px2(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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
                } if u32::from(*count) == o.dwords => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::A);
                    acc_cd = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords => {
                    vdst = *start as u8;
                    vdst_file = Some(RegFile::V);
                    acc_cd = 0;
                }
                _ => return Err(CodecError::new(None, "VOP3PX2 dst must be AGPR or VGPR")),
            },
            "src0" | "src1" => {
                let is_s0 = o.field == "src0";
                let need = super::mx_width(if is_s0 { cbsz } else { blgp }, o.dwords);
                let code = match op {
                    ParsedOperand::Reg {
                        file: RegFile::A,
                        start,
                        count,
                    } if u32::from(*count) == need => {
                        acc_ab |= if is_s0 { 1 } else { 2 };
                        256 + *start
                    }
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        start,
                        count,
                    } if u32::from(*count) == need => 256 + *start,
                    _ => return Err(CodecError::new(None, "VOP3PX2 src width mismatch")),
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
                    } if u32::from(*count) == o.dwords => {
                        src2_file = Some(*f);
                        256 + *start
                    }
                    ParsedOperand::Int(0) => 128,
                    _ => return Err(CodecError::new(None, "invalid VOP3PX2 src2")),
                };
            }
            "scale_src0" | "scale_src1" => {
                let (v, lit) = encode_vsrc9_dw(Some(op), o.dwords, false)?;
                if lit.is_some() {
                    return Err(CodecError::new(None, "VOP3PX2 scale literal not supported"));
                }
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

fn encode_ds(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let is_two_offset = entry.mnem.contains("read2")
        || entry.mnem.contains("write2")
        || entry.mnem.contains("wrxchg2");
    let gds = has_flag(ins, "gds");
    for m in &ins.mods {
        match m {
            ParsedMod::Flag(f) if f == "gds" => {}
            ParsedMod::KeyValue { key, .. }
                if (!is_two_offset && key == "offset")
                    || (is_two_offset && (key == "offset0" || key == "offset1")) => {}
            _ => return Err(CodecError::new(None, "unsupported DS modifier")),
        }
    }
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
            } if u32::from(*count) == dw => {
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
            } if u32::from(*count) == dw => {
                if acc == Some(true) {
                    return Err(CodecError::new(None, "cannot mix VGPR and AGPR in DS"));
                }
                acc = Some(false);
                Ok(*start as u8)
            }
            _ => Err(CodecError::new(
                None,
                "expected matching VGPR/AGPR data operand",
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

fn encode_mubuf(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    check_no_operand_mods(ins)?;
    let lds = ins.has_lds_mod();
    let offen = has_flag(ins, "offen");
    let idxen = has_flag(ins, "idxen");
    let sc0 = has_flag(ins, "glc") || has_flag(ins, "sc0");
    let sc1 = has_flag(ins, "sc1");
    let nt = has_flag(ins, "slc") || has_flag(ins, "nt");
    for m in &ins.mods {
        match m {
            ParsedMod::KeyValue { key, .. } if key == "offset" => {}
            ParsedMod::Flag(f)
                if matches!(
                    f.as_str(),
                    "offen" | "idxen" | "lds" | "glc" | "sc0" | "sc1" | "slc" | "nt"
                ) => {}
            _ => return Err(CodecError::new(None, "unsupported MUBUF modifier")),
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
                } if u32::from(*count) == o.dwords => {
                    vdata = *start as u8;
                    acc = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords => {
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
                } if *start % 4 == 0 => srsrc = (*start / 4) as u8,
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

fn encode_mtbuf(entry: &RawOpEntry, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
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
                } if u32::from(*count) == o.dwords => {
                    vdata = *start as u8;
                    acc = 1;
                }
                ParsedOperand::Reg {
                    file: RegFile::V,
                    start,
                    count,
                } if u32::from(*count) == o.dwords => {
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
                } if *start % 4 == 0 => srsrc = (*start / 4) as u8,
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

fn encode_flat_global_scratch(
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
            } if u32::from(*count) == dw => {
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
            } if u32::from(*count) == dw => {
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
