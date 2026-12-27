//! Operand, modifier, and waitcnt formatting helpers for the table decoder.

use crate::encoding::{decode_waitcnt_simm16, CodecError};

pub(super) fn sign_extend_13(v: u32) -> i32 {
    if (v & 0x1000) != 0 {
        (v | !0x1FFF) as i32
    } else {
        v as i32
    }
}

pub(super) fn read_u32(bytes: &[u8], off: usize) -> Result<u32, CodecError> {
    bytes
        .get(off..off + 4)
        .map(|s| u32::from_le_bytes(s.try_into().expect("4 bytes")))
        .ok_or_else(|| CodecError::new(Some(off), "truncated instruction stream"))
}

pub(super) fn fmt_mod_operand(base: String, neg: bool, abs: bool, sext: bool) -> String {
    let mut s = base;
    if abs {
        s = format!("|{s}|");
    }
    if sext {
        s = format!("sext({s})");
    }
    if neg {
        s = format!("-{s}");
    }
    s
}

pub(super) fn fmt_dpp_mods(dpp: u32) -> String {
    let ctrl = (dpp >> 8) & 0x1FF;
    let row_mask = (dpp >> 28) & 0xF;
    let bank_mask = (dpp >> 24) & 0xF;
    let bound_ctrl = ((dpp >> 19) & 1) != 0;
    let fi = ((dpp >> 18) & 1) != 0;
    let mut s = format!(" dpp_ctrl:{ctrl:#x} row_mask:{row_mask:#x} bank_mask:{bank_mask:#x}");
    if bound_ctrl {
        s.push_str(" bound_ctrl:1");
    }
    if fi {
        s.push_str(" fi:1");
    }
    s
}

fn sdwa_sel_name(code: u32) -> &'static str {
    match code & 7 {
        0 => "BYTE_0",
        1 => "BYTE_1",
        2 => "BYTE_2",
        3 => "BYTE_3",
        4 => "WORD_0",
        5 => "WORD_1",
        6 => "DWORD",
        _ => "SEL_7",
    }
}

fn sdwa_unused_name(code: u32) -> &'static str {
    match code & 3 {
        0 => "UNUSED_PAD",
        1 => "UNUSED_SEXT",
        2 => "UNUSED_PRESERVE",
        _ => "UNUSED_3",
    }
}

pub(super) fn fmt_sdwa_mods(sdwa: u32, is_vopc: bool, is_vop1: bool) -> String {
    let mut s = String::new();
    if !is_vopc {
        let clamp = ((sdwa >> 13) & 1) != 0;
        let omod = (sdwa >> 14) & 3;
        if clamp {
            s.push_str(" clamp");
        }
        match omod {
            1 => s.push_str(" mul:2"),
            2 => s.push_str(" mul:4"),
            3 => s.push_str(" div:2"),
            _ => {}
        }
        s.push_str(&format!(
            " dst_sel:{} dst_unused:{}",
            sdwa_sel_name((sdwa >> 8) & 7),
            sdwa_unused_name((sdwa >> 11) & 3)
        ));
    }
    if is_vop1 {
        s.push_str(&format!(" src0_sel:{}", sdwa_sel_name((sdwa >> 16) & 7)));
    } else {
        s.push_str(&format!(
            " src0_sel:{} src1_sel:{}",
            sdwa_sel_name((sdwa >> 16) & 7),
            sdwa_sel_name((sdwa >> 24) & 7)
        ));
    }
    s
}

pub(super) fn join_mnem(mnem: &str, operands: &[String]) -> String {
    if operands.is_empty() {
        mnem.to_owned()
    } else {
        format!("{mnem} {}", operands.join(", "))
    }
}

pub(super) fn fmt_reg(file: impl std::fmt::Display, start: u32, count: u32) -> String {
    if count <= 1 {
        format!("{file}{start}")
    } else {
        format!("{file}[{start}:{}]", start + count - 1)
    }
}

pub(super) fn fmt_sdst(code: u8, dwords: u32) -> String {
    match code {
        0..=101 => fmt_reg('s', u32::from(code), dwords),
        102 => {
            if dwords >= 2 {
                "flat_scratch".to_owned()
            } else {
                "flat_scratch_lo".to_owned()
            }
        }
        103 => "flat_scratch_hi".to_owned(),
        104 => {
            if dwords >= 2 {
                "xnack_mask".to_owned()
            } else {
                "xnack_mask_lo".to_owned()
            }
        }
        105 => "xnack_mask_hi".to_owned(),
        106 => {
            if dwords >= 2 {
                "vcc".to_owned()
            } else {
                "vcc_lo".to_owned()
            }
        }
        107 => "vcc_hi".to_owned(),
        108..=123 => fmt_reg("ttmp", u32::from(code - 108), dwords),
        124 => "m0".to_owned(),
        125 => "null".to_owned(),
        126 => {
            if dwords >= 2 {
                "exec".to_owned()
            } else {
                "exec_lo".to_owned()
            }
        }
        127 => "exec_hi".to_owned(),
        _ => format!("s{code}"),
    }
}

pub(super) fn fmt_inline_ssrc(code: u8, dwords: u32) -> String {
    match code {
        0..=127 => fmt_sdst(code, dwords),
        128..=192 => format!("{}", i32::from(code) - 128),
        193..=208 => format!("{}", -(i32::from(code) - 192)),
        240 => "0.5".to_owned(),
        241 => "-0.5".to_owned(),
        242 => "1.0".to_owned(),
        243 => "-1.0".to_owned(),
        244 => "2.0".to_owned(),
        245 => "-2.0".to_owned(),
        246 => "4.0".to_owned(),
        247 => "-4.0".to_owned(),
        248 => "0.15915494".to_owned(),
        235 => "shared_base".to_owned(),
        236 => "src_shared_limit".to_owned(),
        237 => "private_base".to_owned(),
        238 => "src_private_limit".to_owned(),
        239 => "src_pops_exiting_wave_id".to_owned(),
        251 => "vccz".to_owned(),
        252 => "execz".to_owned(),
        253 => "scc".to_owned(),
        254 => "lds_direct".to_owned(),
        _ => format!("{code:#x}"),
    }
}

pub(super) fn decode_ssrc_maybe_lit(
    bytes: &[u8],
    off: usize,
    code: u8,
    dwords: u32,
    cur_size: usize,
) -> Result<(usize, String), CodecError> {
    if code == 255 {
        let lit = read_u32(bytes, off + cur_size)?;
        Ok((cur_size + 4, format!("{lit:#x}")))
    } else {
        Ok((cur_size, fmt_inline_ssrc(code, dwords)))
    }
}

pub(super) fn decode_ssrc_once(
    bytes: &[u8],
    off: usize,
    code: u8,
    dwords: u32,
    cur_size: usize,
    lit_consumed: bool,
) -> Result<(usize, String, bool), CodecError> {
    if code == 255 {
        if lit_consumed {
            // Both operands share the single 32-bit literal word per AMDGCN encoding rules.
            let lit = read_u32(bytes, off + cur_size - 4)?;
            Ok((cur_size, format!("{lit:#x}"), true))
        } else {
            let lit = read_u32(bytes, off + cur_size)?;
            Ok((cur_size + 4, format!("{lit:#x}"), true))
        }
    } else {
        Ok((cur_size, fmt_inline_ssrc(code, dwords), false))
    }
}

pub(super) fn decode_vsrc9(
    bytes: &[u8],
    off: usize,
    code: u16,
    dwords: u32,
    is_acc: bool,
    cur_size: usize,
) -> Result<(usize, String), CodecError> {
    if code >= 256 {
        let file = if is_acc { 'a' } else { 'v' };
        Ok((cur_size, fmt_reg(file, u32::from(code - 256), dwords)))
    } else {
        decode_ssrc_maybe_lit(bytes, off, code as u8, dwords, cur_size)
    }
}

pub(super) fn fmt_vop3_src(code: u16, dwords: u32, is_acc: bool) -> String {
    if code >= 256 {
        let file = if is_acc { 'a' } else { 'v' };
        fmt_reg(file, u32::from(code - 256), dwords)
    } else {
        fmt_inline_ssrc(code as u8, dwords)
    }
}

pub(super) fn format_waitcnt(simm: u16) -> String {
    let (vm, exp, lgkm) = decode_waitcnt_simm16(simm);
    let mut parts = Vec::new();
    if let Some(v) = vm {
        parts.push(format!("vmcnt({v})"));
    }
    if let Some(e) = exp {
        parts.push(format!("expcnt({e})"));
    }
    if let Some(l) = lgkm {
        parts.push(format!("lgkmcnt({l})"));
    }
    if parts.is_empty() {
        format!("s_waitcnt {simm:#x}")
    } else {
        format!("s_waitcnt {}", parts.join(" "))
    }
}
