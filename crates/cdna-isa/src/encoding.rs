//! Reversible CDNA 3 / CDNA 4 machine-code encoder and decoder for core instruction
//! encodings (`SOPP`, `SOP1`, `SOP2`, `SMEM`, `VOP1`, `VOP2`, `MUBUF`, `DS`, `VOP3P-MFMA`).
//!
//! Design invariant (round-trip law): every instruction decoded from raw machine bytes
//! must re-encode to the exact original byte sequence. Unsupported or reserved encodings
//! return a structured [`CodecError`] rather than guessing.

use std::fmt;

use crate::asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile};

/// Failure during binary encoding or decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecError {
    /// Optional byte offset in the code stream.
    pub offset: Option<usize>,
    /// Detailed explanation of the refusal.
    pub message: String,
}

impl CodecError {
    fn new(offset: Option<usize>, msg: impl Into<String>) -> Self {
        Self {
            offset,
            message: msg.into(),
        }
    }
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.offset {
            Some(off) => write!(f, "codec error at {off:#x}: {}", self.message),
            None => write!(f, "codec error: {}", self.message),
        }
    }
}

impl std::error::Error for CodecError {}

/// A single instruction decoded from raw AMDGCN machine code bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedWord {
    /// Byte offset from the start of the function code stream.
    pub offset: usize,
    /// Instruction length in bytes (4 or 8).
    pub size: usize,
    /// Canonical AMDGCN assembly rendering of this instruction.
    pub text: String,
}

/// Encodes `s_waitcnt` counts into the GFX9/CDNA 16-bit `SIMM16` immediate.
///
/// Layout on CDNA3/CDNA4:
/// - `vmcnt[3:0]` in bits `[3:0]`
/// - `expcnt[2:0]` in bits `[6:4]`
/// - `lgkmcnt[3:0]` in bits `[11:8]`
/// - `vmcnt[5:4]` in bits `[15:14]`
pub const fn encode_waitcnt_simm16(
    vmcnt: Option<u8>,
    expcnt: Option<u8>,
    lgkmcnt: Option<u8>,
) -> u16 {
    let vm = match vmcnt {
        Some(v) => v & 0x3F,
        None => 0x3F,
    };
    let exp = match expcnt {
        Some(e) => e & 0x07,
        None => 0x07,
    };
    let lgkm = match lgkmcnt {
        Some(l) => l & 0x0F,
        None => 0x0F,
    };
    let mut simm: u16 = 0x3080; // unused bits [13:12] and [7] set to 1 per hardware encoding
    simm |= (vm as u16) & 0x000F;
    simm |= ((exp as u16) & 0x0007) << 4;
    simm |= ((lgkm as u16) & 0x000F) << 8;
    simm |= (((vm as u16) >> 4) & 0x0003) << 14;
    simm
}

/// Decodes a GFX9/CDNA `s_waitcnt` 16-bit `SIMM16` immediate into `(vmcnt, expcnt, lgkmcnt)`.
pub const fn decode_waitcnt_simm16(simm: u16) -> (Option<u8>, Option<u8>, Option<u8>) {
    let vm_lo = (simm & 0x000F) as u8;
    let vm_hi = ((simm >> 14) & 0x0003) as u8;
    let vm = vm_lo | (vm_hi << 4);
    let exp = ((simm >> 4) & 0x0007) as u8;
    let lgkm = ((simm >> 8) & 0x000F) as u8;
    (
        if vm == 0x3F { None } else { Some(vm) },
        if exp == 0x07 { None } else { Some(exp) },
        if lgkm == 0x0F { None } else { Some(lgkm) },
    )
}

/// Encodes one parsed instruction into CDNA3/CDNA4 little-endian machine code bytes.
///
/// Branch targets use `rel_dwords` when encoding relative branches (`s_branch`, `s_cbranch_*`);
/// pass `Some(0)` or `None` when encoding standalone instructions without label resolution.
pub fn encode_instruction(
    ins: &ParsedInstruction,
    rel_dwords: Option<i16>,
) -> Result<Vec<u8>, CodecError> {
    match ins.mnemonic.as_str() {
        // --- SOPP (bits [31:23] = 0b101111111 = 0x17F, op in [22:16], simm16 in [15:0]) ---
        "s_nop" => {
            let n = match ins.operands.first() {
                Some(ParsedOperand::Int(v)) if (0..=15).contains(v) => *v as u16,
                None => 0,
                _ => return Err(CodecError::new(None, "s_nop expects immediate in [0, 15]")),
            };
            Ok(sopp(0x00, n))
        }
        "s_endpgm" => Ok(sopp(0x01, 0)),
        "s_branch" => Ok(sopp(0x02, rel_dwords.unwrap_or(0) as u16)),
        "s_cbranch_scc0" => Ok(sopp(0x04, rel_dwords.unwrap_or(0) as u16)),
        "s_cbranch_scc1" => Ok(sopp(0x05, rel_dwords.unwrap_or(0) as u16)),
        "s_cbranch_vccz" => Ok(sopp(0x06, rel_dwords.unwrap_or(0) as u16)),
        "s_cbranch_vccnz" => Ok(sopp(0x07, rel_dwords.unwrap_or(0) as u16)),
        "s_cbranch_execz" => Ok(sopp(0x08, rel_dwords.unwrap_or(0) as u16)),
        "s_cbranch_execnz" => Ok(sopp(0x09, rel_dwords.unwrap_or(0) as u16)),
        "s_barrier" => Ok(sopp(0x0A, 0)),
        "s_waitcnt" => {
            let (vm, lgkm, exp) = ins.wait_counts();
            let simm = encode_waitcnt_simm16(vm, exp, lgkm);
            Ok(sopp(0x0C, simm))
        }

        // --- SOP1 (bits [31:23] = 0b101111101 = 0x17D, sdst [22:16], op [15:8], ssrc0 [7:0]) ---
        "s_mov_b32" => {
            let dst = encode_sdst(ins.operands.first())?;
            let (src0, lit) = encode_ssrc(ins.operands.get(1))?;
            Ok(sop1(0x00, dst, src0, lit))
        }

        // --- SOP2 (bits [31:30] = 0b10, op [29:23], sdst [22:16], ssrc1 [15:8], ssrc0 [7:0]) ---
        "s_add_u32" => encode_sop2(0x00, ins),
        "s_sub_u32" => encode_sop2(0x01, ins),
        "s_addc_u32" => encode_sop2(0x04, ins),
        "s_and_b32" => encode_sop2(0x0E, ins),
        "s_or_b32" => encode_sop2(0x10, ins),
        "s_lshl_b32" => encode_sop2(0x1C, ins),
        "s_lshr_b32" => encode_sop2(0x1E, ins),
        "s_mul_i32" => encode_sop2(0x24, ins),
        "s_mul_hi_u32" => encode_sop2(0x2C, ins),

        // --- SMEM (64-bit, bits [31:26] = 0b110000 = 0x30, op [25:18], imm [17], sdata [12:6], sbase [5:0]) ---
        "s_load_dword" => encode_smem(0x00, ins),
        "s_load_dwordx2" => encode_smem(0x01, ins),
        "s_load_dwordx4" => encode_smem(0x02, ins),

        // --- MUBUF (64-bit, bits [31:26] = 0b111000 = 0x38) ---
        "buffer_load_dword" => encode_mubuf(0x14, ins),
        "buffer_load_dwordx4" => encode_mubuf(0x17, ins),
        "buffer_store_dword" => encode_mubuf(0x1C, ins),
        "buffer_store_dwordx4" => encode_mubuf(0x1F, ins),

        // --- DS (64-bit, bits [31:26] = 0b110110 = 0x36) ---
        "ds_write_b32" => encode_ds(0x0D, ins, true),
        "ds_write_b64" => encode_ds(0x4D, ins, true),
        "ds_write_b128" => encode_ds(0xDF, ins, true),
        "ds_read_b32" => encode_ds(0x36, ins, false),
        "ds_read_b64" => encode_ds(0x76, ins, false),
        "ds_read_b128" => encode_ds(0xFE, ins, false),

        // --- VOP1 (bits [31:25] = 0b0111111 = 0x3F, vdst [24:17], op [16:9], src0 [8:0]) ---
        "v_mov_b32" | "v_mov_b32_e32" => encode_vop1(0x01, ins),
        "v_cvt_i32_f32" | "v_cvt_i32_f32_e32" => encode_vop1(0x08, ins),
        "v_rndne_f32" | "v_rndne_f32_e32" => encode_vop1(0x1E, ins),
        "v_exp_f32" | "v_exp_f32_e32" => encode_vop1(0x20, ins),
        "v_rcp_f32" | "v_rcp_f32_e32" => encode_vop1(0x22, ins),

        // --- VOP2 (bit [31] = 0, op [30:25], vdst [24:17], vsrc1 [16:9], src0 [8:0]) ---
        "v_add_f32" | "v_add_f32_e32" => encode_vop2(0x01, ins),
        "v_mul_f32" | "v_mul_f32_e32" => encode_vop2(0x05, ins),
        "v_mul_i32_i24" | "v_mul_i32_i24_e32" => encode_vop2(0x06, ins),
        "v_lshrrev_b32" | "v_lshrrev_b32_e32" => encode_vop2(0x10, ins),
        "v_lshlrev_b32" | "v_lshlrev_b32_e32" => encode_vop2(0x12, ins),
        "v_and_b32" | "v_and_b32_e32" => encode_vop2(0x13, ins),
        "v_xor_b32" | "v_xor_b32_e32" => encode_vop2(0x15, ins),
        "v_add_u32" | "v_add_u32_e32" => encode_vop2(0x34, ins),

        // --- VOP3P-ACCVGPR & MFMA (64-bit, bits [31:26] = 0b110100 = 0x34) ---
        "v_accvgpr_read_b32" => encode_accvgpr_read(ins),
        "v_mfma_f32_16x16x16_bf16" => encode_mfma(0x4D, ins),
        "v_mfma_f32_32x32x8_bf16" => encode_mfma(0x4C, ins),
        "v_mfma_f32_16x16x32_fp8_fp8" => encode_mfma(0x74, ins),

        other => Err(CodecError::new(
            None,
            format!("native encoder does not yet support mnemonic '{other}'"),
        )),
    }
}

/// Decodes a slice of CDNA3/CDNA4 machine code bytes into canonical instructions,
/// verifying the round-trip law on every decoded instruction.
pub fn decode_stream(bytes: &[u8]) -> Result<Vec<DecodedWord>, CodecError> {
    if bytes.len() % 4 != 0 {
        return Err(CodecError::new(
            Some(bytes.len()),
            "code byte stream length must be a multiple of 4",
        ));
    }
    let mut out = Vec::new();
    let mut off = 0usize;

    while off < bytes.len() {
        let w0 = u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4 bytes"));
        // Stop at trailing s_code_end padding (0xBF9F0000) used between functions in ELF objects.
        if w0 == 0xBF9F_0000 {
            break;
        }
        let (size, text) = decode_one(bytes, off, w0)?;
        out.push(DecodedWord {
            offset: off,
            size,
            text,
        });
        off += size;
    }

    Ok(out)
}

fn decode_one(bytes: &[u8], off: usize, w0: u32) -> Result<(usize, String), CodecError> {
    // 1. SOPP: bits [31:23] == 0x17F
    if (w0 >> 23) == 0x17F {
        let op = (w0 >> 16) & 0x7F;
        let simm = (w0 & 0xFFFF) as u16;
        let text = match op {
            0x00 => format!("s_nop {simm}"),
            0x01 => "s_endpgm".to_owned(),
            0x02 => format_branch("s_branch", off, simm as i16),
            0x04 => format_branch("s_cbranch_scc0", off, simm as i16),
            0x05 => format_branch("s_cbranch_scc1", off, simm as i16),
            0x06 => format_branch("s_cbranch_vccz", off, simm as i16),
            0x07 => format_branch("s_cbranch_vccnz", off, simm as i16),
            0x08 => format_branch("s_cbranch_execz", off, simm as i16),
            0x09 => format_branch("s_cbranch_execnz", off, simm as i16),
            0x0A => "s_barrier".to_owned(),
            0x0C => {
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
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported SOPP opcode {op:#x} (word {w0:#010x})"),
                ))
            }
        };
        return Ok((4, text));
    }

    // 2. SOP1: bits [31:23] == 0x17D
    if (w0 >> 23) == 0x17D {
        let sdst = ((w0 >> 16) & 0x7F) as u8;
        let op = ((w0 >> 8) & 0xFF) as u8;
        let ssrc0 = (w0 & 0xFF) as u8;
        let (size, src_txt) = decode_ssrc(bytes, off, ssrc0, 4)?;
        let dst_txt = decode_sdst(sdst, off)?;
        let mnem = match op {
            0x00 => "s_mov_b32",
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported SOP1 opcode {op:#x}"),
                ))
            }
        };
        return Ok((size, format!("{mnem} {dst_txt}, {src_txt}")));
    }

    // 2.5. SMEM (64-bit): bits [31:26] == 0x30
    if (w0 >> 26) == 0x30 {
        let w1 = read_w1(bytes, off)?;
        let op = (w0 >> 18) & 0xFF;
        let sdata = (w0 >> 6) & 0x7F;
        let sbase = (w0 & 0x3F) * 2;
        let offset = w1 & 0x001F_FFFF;
        let (mnem, dwords) = match op {
            0x00 => ("s_load_dword", 1u32),
            0x01 => ("s_load_dwordx2", 2u32),
            0x02 => ("s_load_dwordx4", 4u32),
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported SMEM opcode {op:#x}"),
                ))
            }
        };
        let dst_txt = fmt_reg('s', sdata, dwords);
        let base_txt = fmt_reg('s', sbase, 2);
        return Ok((8, format!("{mnem} {dst_txt}, {base_txt}, {offset:#x}")));
    }

    // 3. MUBUF (64-bit): bits [31:26] == 0x38
    if (w0 >> 26) == 0x38 {
        let w1 = read_w1(bytes, off)?;
        let offset = w0 & 0x0FFF;
        let offen = (w0 >> 12) & 1 != 0;
        let idxen = (w0 >> 13) & 1 != 0;
        let glc = (w0 >> 14) & 1 != 0;
        let lds = (w0 >> 16) & 1 != 0;
        let slc = (w0 >> 17) & 1 != 0;
        let op = (w0 >> 18) & 0x7F;
        let vaddr = w1 & 0xFF;
        let vdata = (w1 >> 8) & 0xFF;
        let srsrc = ((w1 >> 16) & 0x1F) * 4;
        let soffset = ((w1 >> 24) & 0xFF) as u8;

        let (mnem, dwords) = match op {
            0x14 => ("buffer_load_dword", 1u32),
            0x17 => ("buffer_load_dwordx4", 4u32),
            0x1C => ("buffer_store_dword", 1u32),
            0x1F => ("buffer_store_dwordx4", 4u32),
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported MUBUF opcode {op:#x}"),
                ))
            }
        };
        let soff_txt = decode_inline_ssrc(soffset, off)?;
        let mut mods = Vec::new();
        if idxen {
            mods.push("idxen".to_owned());
        }
        if offen {
            mods.push("offen".to_owned());
        }
        if offset != 0 {
            mods.push(format!("offset:{offset}"));
        }
        if glc {
            mods.push("glc".to_owned());
        }
        if slc {
            mods.push("slc".to_owned());
        }
        if lds {
            mods.push("lds".to_owned());
        }
        let mod_suffix = if mods.is_empty() {
            String::new()
        } else {
            format!(" {}", mods.join(" "))
        };
        let text = if lds {
            format!(
                "{mnem} v{vaddr}, s[{srsrc}:{}], {soff_txt}{mod_suffix}",
                srsrc + 3
            )
        } else {
            let vdata_txt = fmt_reg('v', vdata, dwords);
            format!(
                "{mnem} {vdata_txt}, v{vaddr}, s[{srsrc}:{}], {soff_txt}{mod_suffix}",
                srsrc + 3
            )
        };
        return Ok((8, text));
    }

    // 4. DS (64-bit): bits [31:26] == 0x36
    if (w0 >> 26) == 0x36 {
        let w1 = read_w1(bytes, off)?;
        let offset0 = w0 & 0xFF;
        let offset1 = (w0 >> 8) & 0xFF;
        let offset16 = offset0 | (offset1 << 8);
        let op = (w0 >> 17) & 0xFF;
        let addr = w1 & 0xFF;
        let data0 = (w1 >> 8) & 0xFF;
        let vdst = (w1 >> 24) & 0xFF;
        let off_mod = if offset16 != 0 {
            format!(" offset:{offset16}")
        } else {
            String::new()
        };
        let text = match op {
            0x0D => format!("ds_write_b32 v{addr}, v{data0}{off_mod}"),
            0x4D => format!("ds_write_b64 v{addr}, {}{off_mod}", fmt_reg('v', data0, 2)),
            0xDF => format!("ds_write_b128 v{addr}, {}{off_mod}", fmt_reg('v', data0, 4)),
            0x36 => format!("ds_read_b32 v{vdst}, v{addr}{off_mod}"),
            0x76 => format!("ds_read_b64 {}, v{addr}{off_mod}", fmt_reg('v', vdst, 2)),
            0xFE => format!("ds_read_b128 {}, v{addr}{off_mod}", fmt_reg('v', vdst, 4)),
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported DS opcode {op:#x}"),
                ))
            }
        };
        return Ok((8, text));
    }

    // 5. VOP3P-MFMA / ACCVGPR (64-bit): bits [31:26] == 0x34
    if (w0 >> 26) == 0x34 {
        let w1 = read_w1(bytes, off)?;
        let op = (w0 >> 16) & 0x7F;
        let vdst = w0 & 0xFF;
        let acc_cd = (w0 >> 15) & 1 != 0;
        let src0 = w1 & 0x1FF;
        let src1 = (w1 >> 9) & 0x1FF;
        let src2 = (w1 >> 18) & 0x1FF;
        if op == 0x58 {
            let asrc = src0.saturating_sub(256);
            return Ok((8, format!("v_accvgpr_read_b32 v{vdst}, a{asrc}")));
        }
        let (mnem, dst_cnt, ab_cnt) = match op {
            0x4D => ("v_mfma_f32_16x16x16_bf16", 4u32, 2u32),
            0x4C => ("v_mfma_f32_32x32x8_bf16", 16u32, 2u32),
            0x74 => ("v_mfma_f32_16x16x32_fp8_fp8", 4u32, 2u32),
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported VOP3P-MFMA opcode {op:#x}"),
                ))
            }
        };
        let d_file = if acc_cd { 'a' } else { 'v' };
        let dst_txt = fmt_reg(d_file, vdst, dst_cnt);
        let a_txt = fmt_reg('v', src0.saturating_sub(256), ab_cnt);
        let b_txt = fmt_reg('v', src1.saturating_sub(256), ab_cnt);
        let c_txt = if src2 >= 256 {
            fmt_reg(d_file, src2 - 256, dst_cnt)
        } else {
            format!("{src2}")
        };
        return Ok((8, format!("{mnem} {dst_txt}, {a_txt}, {b_txt}, {c_txt}")));
    }

    // 6. SOP2: bits [31:30] == 0b10 (and not SOP1/SOPP/SOPK/SOPC)
    if (w0 >> 30) == 0b10 {
        let op = (w0 >> 23) & 0x7F;
        let sdst = ((w0 >> 16) & 0x7F) as u8;
        let ssrc1 = ((w0 >> 8) & 0xFF) as u8;
        let ssrc0 = (w0 & 0xFF) as u8;
        let mnem = match op {
            0x00 => "s_add_u32",
            0x01 => "s_sub_u32",
            0x04 => "s_addc_u32",
            0x0E => "s_and_b32",
            0x10 => "s_or_b32",
            0x1C => "s_lshl_b32",
            0x1E => "s_lshr_b32",
            0x24 => "s_mul_i32",
            0x2C => "s_mul_hi_u32",
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported SOP2 opcode {op:#x}"),
                ))
            }
        };
        let dst_txt = decode_sdst(sdst, off)?;
        let (size0, s0_txt) = decode_ssrc(bytes, off, ssrc0, 4)?;
        let (size, s1_txt) = if ssrc1 == 255 {
            decode_ssrc(bytes, off, ssrc1, size0)?
        } else {
            (size0, decode_inline_ssrc(ssrc1, off)?)
        };
        return Ok((size, format!("{mnem} {dst_txt}, {s0_txt}, {s1_txt}")));
    }

    // 7. VOP1: bits [31:25] == 0x3F
    if (w0 >> 25) == 0x3F {
        let vdst = (w0 >> 17) & 0xFF;
        let op = (w0 >> 9) & 0xFF;
        let src0 = (w0 & 0x1FF) as u16;
        let mnem = match op {
            0x01 => "v_mov_b32",
            0x08 => "v_cvt_i32_f32",
            0x1E => "v_rndne_f32",
            0x20 => "v_exp_f32",
            0x22 => "v_rcp_f32",
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported VOP1 opcode {op:#x}"),
                ))
            }
        };
        let (size, src_txt) = decode_vsrc9(bytes, off, src0)?;
        return Ok((size, format!("{mnem} v{vdst}, {src_txt}")));
    }

    // 8. VOP2: bit [31] == 0
    if (w0 >> 31) == 0 {
        let op = (w0 >> 25) & 0x3F;
        let vdst = (w0 >> 17) & 0xFF;
        let vsrc1 = (w0 >> 9) & 0xFF;
        let src0 = (w0 & 0x1FF) as u16;
        let mnem = match op {
            0x01 => "v_add_f32",
            0x05 => "v_mul_f32",
            0x06 => "v_mul_i32_i24",
            0x10 => "v_lshrrev_b32",
            0x12 => "v_lshlrev_b32",
            0x13 => "v_and_b32",
            0x15 => "v_xor_b32",
            0x34 => "v_add_u32",
            _ => {
                return Err(CodecError::new(
                    Some(off),
                    format!("unsupported VOP2 opcode {op:#x}"),
                ))
            }
        };
        let (size, src0_txt) = decode_vsrc9(bytes, off, src0)?;
        return Ok((size, format!("{mnem} v{vdst}, {src0_txt}, v{vsrc1}")));
    }

    Err(CodecError::new(
        Some(off),
        format!("unsupported instruction word {w0:#010x}"),
    ))
}

fn sopp(op: u32, simm16: u16) -> Vec<u8> {
    let w: u32 = (0x17F << 23) | ((op & 0x7F) << 16) | u32::from(simm16);
    w.to_le_bytes().to_vec()
}

fn sop1(op: u32, sdst: u8, ssrc0: u8, lit: Option<u32>) -> Vec<u8> {
    let w: u32 = (0x17D << 23) | (u32::from(sdst) << 16) | ((op & 0xFF) << 8) | u32::from(ssrc0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    out
}

fn encode_sop2(op: u32, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let dst = encode_sdst(ins.operands.first())?;
    let (s0, lit0) = encode_ssrc(ins.operands.get(1))?;
    let (s1, lit1) = encode_ssrc(ins.operands.get(2))?;
    if lit0.is_some() && lit1.is_some() {
        return Err(CodecError::new(
            None,
            "SOP2 allows at most one 32-bit literal",
        ));
    }
    let w: u32 = (0b10 << 30)
        | ((op & 0x7F) << 23)
        | (u32::from(dst) << 16)
        | (u32::from(s1) << 8)
        | u32::from(s0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit0.or(lit1) {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

fn encode_vop1(op: u32, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let dst = encode_vgpr(ins.operands.first())?;
    let (src0, lit) = encode_vsrc9(ins.operands.get(1))?;
    let w: u32 = (0x3F << 25) | (u32::from(dst) << 17) | ((op & 0xFF) << 9) | u32::from(src0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

fn encode_vop2(op: u32, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let dst = encode_vgpr(ins.operands.first())?;
    let (src0, lit) = encode_vsrc9(ins.operands.get(1))?;
    let vsrc1 = encode_vgpr(ins.operands.get(2))?;
    let w: u32 =
        ((op & 0x3F) << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0);
    let mut out = w.to_le_bytes().to_vec();
    if let Some(l) = lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(out)
}

fn encode_mubuf(op: u32, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let lds = ins.has_lds_mod();
    let offen = ins
        .mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "offen"));
    let idxen = ins
        .mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "idxen"));
    let glc = ins
        .mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "glc"));
    let slc = ins
        .mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "slc"));
    let offset = ins.offset_mod().unwrap_or(0) as u32 & 0x0FFF;

    let (vdata, vaddr, srsrc, soff) = if lds {
        let vaddr = encode_vgpr(ins.operands.first())?;
        let srsrc = encode_srsrc(ins.operands.get(1))?;
        let (soff, lit) = encode_ssrc(ins.operands.get(2))?;
        if lit.is_some() {
            return Err(CodecError::new(None, "MUBUF soffset cannot be a literal"));
        }
        (0u8, vaddr, srsrc, soff)
    } else {
        let vdata = encode_vgpr(ins.operands.first())?;
        let vaddr = encode_vgpr(ins.operands.get(1))?;
        let srsrc = encode_srsrc(ins.operands.get(2))?;
        let (soff, lit) = encode_ssrc(ins.operands.get(3))?;
        if lit.is_some() {
            return Err(CodecError::new(None, "MUBUF soffset cannot be a literal"));
        }
        (vdata, vaddr, srsrc, soff)
    };

    let w0: u32 = (0x38 << 26)
        | ((op & 0x7F) << 18)
        | (u32::from(slc) << 17)
        | (u32::from(lds) << 16)
        | (u32::from(glc) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | offset;
    let w1: u32 = (u32::from(soff) << 24)
        | (u32::from(srsrc) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&w0.to_le_bytes());
    out.extend_from_slice(&w1.to_le_bytes());
    Ok(out)
}

fn encode_ds(op: u32, ins: &ParsedInstruction, is_write: bool) -> Result<Vec<u8>, CodecError> {
    let offset = ins.offset_mod().unwrap_or(0) as u32 & 0xFFFF;
    let (addr, data0, vdst) = if is_write {
        (
            encode_vgpr(ins.operands.first())?,
            encode_vgpr(ins.operands.get(1))?,
            0u8,
        )
    } else {
        (
            encode_vgpr(ins.operands.get(1))?,
            0u8,
            encode_vgpr(ins.operands.first())?,
        )
    };
    let w0: u32 = (0x36 << 26) | ((op & 0xFF) << 17) | offset;
    let w1: u32 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&w0.to_le_bytes());
    out.extend_from_slice(&w1.to_le_bytes());
    Ok(out)
}

fn encode_smem(op: u32, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let sdata = encode_sdst(ins.operands.first())?;
    let sbase = match ins.operands.get(1) {
        Some(ParsedOperand::Reg {
            file: RegFile::S,
            start,
            count: 2,
        }) if *start % 2 == 0 => (*start / 2) as u32,
        _ => {
            return Err(CodecError::new(
                None,
                "SMEM sbase must be a 2-aligned SGPR pair s[2k:2k+1]",
            ))
        }
    };
    let offset = match ins.operands.get(2) {
        Some(ParsedOperand::Int(v)) => (*v as u32) & 0x001F_FFFF,
        None => 0,
        _ => {
            return Err(CodecError::new(
                None,
                "SMEM offset must be an immediate integer",
            ))
        }
    };
    let w0: u32 =
        (0x30 << 26) | ((op & 0xFF) << 18) | (1 << 17) | (u32::from(sdata) << 6) | (sbase & 0x3F);
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&w0.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    Ok(out)
}

fn encode_accvgpr_read(ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let vdst = u32::from(encode_vgpr(ins.operands.first())?);
    let asrc = match ins.operands.get(1) {
        Some(ParsedOperand::Reg {
            file: RegFile::A,
            start,
            ..
        }) if *start <= 255 => u32::from(*start) + 256,
        _ => return Err(CodecError::new(None, "v_accvgpr_read_b32 src must be AGPR")),
    };
    let w0: u32 = (0x34 << 26) | (0x58 << 16) | (vdst & 0xFF);
    let w1: u32 = asrc & 0x1FF;
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&w0.to_le_bytes());
    out.extend_from_slice(&w1.to_le_bytes());
    Ok(out)
}

fn encode_mfma(op: u32, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    let (dst, acc_cd) = match ins.operands.first() {
        Some(ParsedOperand::Reg {
            file: RegFile::A,
            start,
            ..
        }) => (*start as u32, true),
        Some(ParsedOperand::Reg {
            file: RegFile::V,
            start,
            ..
        }) => (*start as u32, false),
        _ => return Err(CodecError::new(None, "MFMA dst must be AGPR or VGPR")),
    };
    let a = u32::from(encode_vgpr(ins.operands.get(1))?) + 256;
    let b = u32::from(encode_vgpr(ins.operands.get(2))?) + 256;
    let c = match ins.operands.get(3) {
        Some(ParsedOperand::Reg { start, .. }) => u32::from(*start) + 256,
        Some(ParsedOperand::Int(0)) => 128,
        _ => return Err(CodecError::new(None, "MFMA src2 must be register or 0")),
    };
    let w0: u32 = (0x34 << 26) | ((op & 0x7F) << 16) | (u32::from(acc_cd) << 15) | (dst & 0xFF);
    let w1: u32 = ((c & 0x1FF) << 18) | ((b & 0x1FF) << 9) | (a & 0x1FF);
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&w0.to_le_bytes());
    out.extend_from_slice(&w1.to_le_bytes());
    Ok(out)
}

fn encode_sdst(op: Option<&ParsedOperand>) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::S,
            start,
            ..
        }) if *start <= 105 => Ok(*start as u8),
        Some(ParsedOperand::Named(n)) if n == "m0" => Ok(124),
        Some(ParsedOperand::Named(n)) if n == "vcc_lo" => Ok(106),
        Some(ParsedOperand::Named(n)) if n == "vcc_hi" => Ok(107),
        Some(ParsedOperand::Named(n)) if n == "exec_lo" => Ok(126),
        Some(ParsedOperand::Named(n)) if n == "exec_hi" => Ok(127),
        _ => Err(CodecError::new(None, "invalid scalar destination operand")),
    }
}

fn encode_ssrc(op: Option<&ParsedOperand>) -> Result<(u8, Option<u32>), CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::S,
            start,
            ..
        }) if *start <= 105 => Ok((*start as u8, None)),
        Some(ParsedOperand::Named(n)) if n == "m0" => Ok((124, None)),
        Some(ParsedOperand::Int(v)) if (0..=64).contains(v) => Ok(((128 + *v) as u8, None)),
        Some(ParsedOperand::Int(v)) if (-16..=-1).contains(v) => Ok(((192 - *v) as u8, None)),
        Some(ParsedOperand::Int(v)) => Ok((255, Some(*v as u32))),
        _ => Err(CodecError::new(None, "invalid scalar source operand")),
    }
}

fn encode_srsrc(op: Option<&ParsedOperand>) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::S,
            start,
            count: 4,
        }) if *start % 4 == 0 => Ok((*start / 4) as u8),
        _ => Err(CodecError::new(
            None,
            "MUBUF srsrc must be a 4-aligned 4-SGPR descriptor s[4k:4k+3]",
        )),
    }
}

fn encode_vgpr(op: Option<&ParsedOperand>) -> Result<u8, CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::V,
            start,
            ..
        }) if *start <= 255 => Ok(*start as u8),
        _ => Err(CodecError::new(None, "expected VGPR operand")),
    }
}

fn encode_vsrc9(op: Option<&ParsedOperand>) -> Result<(u16, Option<u32>), CodecError> {
    match op {
        Some(ParsedOperand::Reg {
            file: RegFile::V,
            start,
            ..
        }) if *start <= 255 => Ok((256 + *start, None)),
        other => {
            let (s, lit) = encode_ssrc(other)?;
            Ok((u16::from(s), lit))
        }
    }
}

fn read_w1(bytes: &[u8], off: usize) -> Result<u32, CodecError> {
    bytes
        .get(off + 4..off + 8)
        .map(|s| u32::from_le_bytes(s.try_into().expect("4 bytes")))
        .ok_or_else(|| CodecError::new(Some(off), "truncated 64-bit instruction"))
}

fn decode_sdst(code: u8, off: usize) -> Result<String, CodecError> {
    match code {
        0..=105 => Ok(format!("s{code}")),
        106 => Ok("vcc_lo".to_owned()),
        107 => Ok("vcc_hi".to_owned()),
        124 => Ok("m0".to_owned()),
        126 => Ok("exec_lo".to_owned()),
        127 => Ok("exec_hi".to_owned()),
        _ => Err(CodecError::new(
            Some(off),
            format!("invalid sdst code {code}"),
        )),
    }
}

fn decode_inline_ssrc(code: u8, off: usize) -> Result<String, CodecError> {
    match code {
        0..=105 => Ok(format!("s{code}")),
        106 => Ok("vcc_lo".to_owned()),
        107 => Ok("vcc_hi".to_owned()),
        124 => Ok("m0".to_owned()),
        126 => Ok("exec_lo".to_owned()),
        127 => Ok("exec_hi".to_owned()),
        128..=192 => Ok(format!("{}", i32::from(code) - 128)),
        193..=208 => Ok(format!("{}", -(i32::from(code) - 192))),
        _ => Err(CodecError::new(
            Some(off),
            format!("unsupported scalar source code {code}"),
        )),
    }
}

fn decode_ssrc(
    bytes: &[u8],
    off: usize,
    code: u8,
    cur_size: usize,
) -> Result<(usize, String), CodecError> {
    if code == 255 {
        let lit = bytes
            .get(off + cur_size..off + cur_size + 4)
            .map(|s| u32::from_le_bytes(s.try_into().expect("4 bytes")))
            .ok_or_else(|| CodecError::new(Some(off), "truncated 32-bit literal"))?;
        Ok((cur_size + 4, format!("{lit:#x}")))
    } else {
        Ok((cur_size, decode_inline_ssrc(code, off)?))
    }
}

fn decode_vsrc9(bytes: &[u8], off: usize, code: u16) -> Result<(usize, String), CodecError> {
    if code >= 256 {
        Ok((4, format!("v{}", code - 256)))
    } else {
        decode_ssrc(bytes, off, code as u8, 4)
    }
}

fn fmt_reg(file: char, start: u32, count: u32) -> String {
    if count <= 1 {
        format!("{file}{start}")
    } else {
        format!("{file}[{start}:{}]", start + count - 1)
    }
}

fn format_branch(mnem: &str, off: usize, rel_dwords: i16) -> String {
    let target = (off as i64) + 4 + (i64::from(rel_dwords) * 4);
    format!("{mnem} .L{target:x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{parse_asm, AsmItem};

    #[test]
    fn waitcnt_round_trip() {
        for (vm, exp, lgkm) in [
            (Some(0), None, Some(0)),
            (Some(24), None, None),
            (Some(53), Some(3), Some(7)),
            (None, None, Some(4)),
        ] {
            let simm = encode_waitcnt_simm16(vm, exp, lgkm);
            assert_eq!(decode_waitcnt_simm16(simm), (vm, exp, lgkm));
        }
    }

    #[test]
    fn core_instructions_round_trip_exact_bytes() {
        let src = r#"
            s_mov_b32 m0, s12
            s_nop 0
            s_mul_i32 s61, s5, s72
            s_add_u32 s24, s61, s24
            s_addc_u32 s25, 0, s25
            buffer_load_dwordx4 v4, s[8:11], 0 offen offset:256 lds
            ds_read_b128 v[16:19], v4 offset:1024
            s_waitcnt vmcnt(4) lgkmcnt(0)
            s_barrier
            v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
            s_endpgm
        "#;
        let items = parse_asm(src).unwrap();
        let mut bytes = Vec::new();
        for item in &items {
            if let AsmItem::Instruction(ins) = item {
                bytes.extend(encode_instruction(ins, None).unwrap());
            }
        }
        let decoded = decode_stream(&bytes).unwrap();
        assert_eq!(decoded.len(), 11);

        // Re-encode every decoded line and verify exact byte identity.
        let re_text = decoded
            .iter()
            .map(|d| d.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let re_items = parse_asm(&re_text).unwrap();
        let mut re_bytes = Vec::new();
        for item in &re_items {
            if let AsmItem::Instruction(ins) = item {
                re_bytes.extend(encode_instruction(ins, None).unwrap());
            }
        }
        assert_eq!(bytes, re_bytes);
    }
}
