//! Scalar (`SOPP`, `SOP1`, `SOPC`, `SOPK`, `SOP2`) and `SMEM` decoders.

use super::format::*;
use crate::encoding::CodecError;
use crate::table::{Family, TargetTable};

pub(super) fn decode_sopp(
    off: usize,
    w0: u32,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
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

pub(super) fn decode_sop1(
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

pub(super) fn decode_sopc(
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

pub(super) fn decode_sopk(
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
                } else if entry.mnem.starts_with("s_cmpk_") && entry.mnem.ends_with("_u32") {
                    parts.push(format!("{simm:#x}"));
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

pub(super) fn decode_sop2(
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

pub(super) fn decode_smem(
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
    if imm && soffset_en {
        text.push_str(&format!(" offset:{}", fmt_smem_off(offset21)));
    }
    if glc {
        text.push_str(" glc");
    }
    Ok((8, text))
}
