//! Memory (`DS`, `MUBUF`, `MTBUF`, `FLAT`, `GLOBAL`, `SCRATCH`) decoders.

use super::format::*;
use crate::encoding::CodecError;
use crate::table::{Family, TargetTable};

pub(super) fn decode_ds(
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

pub(super) fn decode_mubuf(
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

pub(super) fn decode_mtbuf(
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
    if dfmt != 1 || nfmt != 0 {
        let dfmt_name = match dfmt {
            0 => "BUF_DATA_FORMAT_INVALID",
            1 => "BUF_DATA_FORMAT_8",
            2 => "BUF_DATA_FORMAT_16",
            3 => "BUF_DATA_FORMAT_8_8",
            4 => "BUF_DATA_FORMAT_32",
            5 => "BUF_DATA_FORMAT_16_16",
            6 => "BUF_DATA_FORMAT_10_11_11",
            7 => "BUF_DATA_FORMAT_11_11_10",
            8 => "BUF_DATA_FORMAT_10_10_10_2",
            9 => "BUF_DATA_FORMAT_2_10_10_10",
            10 => "BUF_DATA_FORMAT_8_8_8_8",
            11 => "BUF_DATA_FORMAT_32_32",
            12 => "BUF_DATA_FORMAT_16_16_16_16",
            13 => "BUF_DATA_FORMAT_32_32_32",
            14 => "BUF_DATA_FORMAT_32_32_32_32",
            _ => "",
        };
        let nfmt_name = match nfmt {
            0 => "BUF_NUM_FORMAT_UNORM",
            1 => "BUF_NUM_FORMAT_SNORM",
            2 => "BUF_NUM_FORMAT_USCALED",
            3 => "BUF_NUM_FORMAT_SSCALED",
            4 => "BUF_NUM_FORMAT_UINT",
            5 => "BUF_NUM_FORMAT_SINT",
            6 => "BUF_NUM_FORMAT_SNORM_OGL",
            7 => "BUF_NUM_FORMAT_FLOAT",
            _ => "",
        };
        if !dfmt_name.is_empty() && !nfmt_name.is_empty() {
            text.push_str(&format!(" format:[{dfmt_name},{nfmt_name}]"));
        } else {
            text.push_str(&format!(" format:[{dfmt},{nfmt}]"));
        }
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

pub(super) fn decode_flat_global_scratch(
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
