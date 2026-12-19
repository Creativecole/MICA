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
    pub(crate) fn new(offset: Option<usize>, msg: impl Into<String>) -> Self {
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
    let mut simm: u16 = 0; // LLVM leaves the reserved bits clear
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
    for operand in &ins.operands {
        if let ParsedOperand::Reg { file, start, count } = operand {
            let limit = if *file == RegFile::S { 106 } else { 256 };
            if *count == 0 || u32::from(*start) + u32::from(*count) > limit {
                return Err(CodecError::new(None, "register range out of bounds"));
            }
        }
    }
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
        "s_code_end" => Ok(sopp(0x1f, 0)),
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
            Ok(sopp(0x0C, simm))
        }

        // --- SOP1 (bits [31:23] = 0b101111101 = 0x17D, sdst [22:16], op [15:8], ssrc0 [7:0]) ---
        "s_mov_b32" => {
            let dst = encode_sdst(ins.operands.first())?;
            let (src0, lit) = encode_ssrc(ins.operands.get(1))?;
            Ok(sop1(0x00, dst, src0, lit))
        }

        // --- SOP2 (bits [31:30] = 0b10, op [29:23], sdst [22:16], ssrc1 [15:8], ssrc0 [7:0]) ---
        "s_lshl1_add_u32" => encode_sop2(0x2e, ins),
        "s_lshl3_add_u32" => encode_sop2(0x30, ins),
        "s_lshl4_add_u32" => encode_sop2(0x31, ins),
        "s_cmp_lt_u32" => {
            let [a, b] = ins.operands.as_slice() else {
                return Err(CodecError::new(None, "expected two scalar sources"));
            };
            let (x, lx) = encode_ssrc(Some(a))?;
            let (y, ly) = encode_ssrc(Some(b))?;
            if lx.is_some() && ly.is_some() {
                return Err(CodecError::new(None, "two SOPC literals"));
            }
            let mut bytes = (0xbf0a0000u32 | u32::from(x) | (u32::from(y) << 8))
                .to_le_bytes()
                .to_vec();
            if let Some(l) = lx.or(ly) {
                bytes.extend(l.to_le_bytes());
            }
            Ok(bytes)
        }
        "s_mov_b64" => {
            let [ParsedOperand::Named(dst), src] = ins.operands.as_slice() else {
                return Err(CodecError::new(None, "expected EXEC destination"));
            };
            if dst != "exec" {
                return Err(CodecError::new(None, "expected EXEC destination"));
            }
            let value = match src {
                ParsedOperand::Named(n) if n == "vcc" => 106,
                ParsedOperand::Int(n) if (-16..=64).contains(n) => encode_ssrc(Some(src))?.0,
                _ => return Err(CodecError::new(None, "expected VCC or inline integer")),
            };
            Ok(sop1(1, 126, value, None))
        }
        "s_add_u32" => encode_sop2(0x00, ins),
        "s_sub_u32" => encode_sop2(0x01, ins),
        "s_addc_u32" => encode_sop2(0x04, ins),
        "s_and_b32" => encode_sop2(0x0C, ins),
        "s_or_b32" => encode_sop2(0x0E, ins),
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
        "buffer_store_short" => encode_mubuf(0x1a, ins),
        "buffer_store_dword" => encode_mubuf(0x1C, ins),
        "buffer_store_dwordx4" => encode_mubuf(0x1F, ins),

        // --- DS (64-bit, bits [31:26] = 0b110110 = 0x36) ---
        "ds_write_b32" => encode_ds(0x0D, ins, true),
        "ds_write_b64" => encode_ds(0x4D, ins, true),
        "ds_write_b128" => encode_ds(0xDF, ins, true),
        "ds_bpermute_b32" => encode_ds(0x3F, ins, false),
        "ds_read_b32" => encode_ds(0x36, ins, false),
        "ds_read_b64_tr_b16" => encode_ds(0xe3, ins, false),
        "ds_read_b64" => encode_ds(0x76, ins, false),
        "ds_read_b128" => encode_ds(0xFF, ins, false),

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

        "v_lshl_add_u32" => encode_vop3(0x1fd, 3, ins),
        "v_perm_b32" => encode_vop3(0x1ed, 3, ins),
        "v_bfe_u32" => encode_vop3(0x1c8, 3, ins),
        "v_add3_u32" => encode_vop3(0x1ff, 3, ins),
        "v_cvt_pk_bf16_f32" => encode_vop3(0x268, 2, ins),
        "v_cmp_gt_u32" | "v_cmp_gt_u32_e32" => {
            let [ParsedOperand::Named(dst), a, b] = ins.operands.as_slice() else {
                return Err(CodecError::new(None, "expected vcc and two sources"));
            };
            let (x, lit) = encode_vsrc9(Some(a))?;
            if dst != "vcc" || lit.is_some() {
                return Err(CodecError::new(None, "expected vcc and nonliteral source"));
            }
            let y = encode_vgpr(Some(b))?;
            Ok((0x7d980000u32 | u32::from(x) | (u32::from(y) << 9))
                .to_le_bytes()
                .to_vec())
        }
        "global_load_dword" | "global_store_dword" => {
            let load = ins.mnemonic == "global_load_dword";
            let [a, b, ParsedOperand::Reg {
                file: RegFile::S,
                start,
                count: 2,
            }] = ins.operands.as_slice()
            else {
                return Err(CodecError::new(None, "expected two VGPRs and an SGPR pair"));
            };
            if start % 2 != 0
                || !ins.mods.is_empty()
                || ![a, b].iter().all(|op| {
                    matches!(
                        op,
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
                    "unsupported GLOBAL operands or modifiers",
                ));
            }
            let (addr, data) = if load { (b, a) } else { (a, b) };
            let lo: u32 = if load { 0xdc508000 } else { 0xdc708000 };
            let hi = u32::from(encode_vgpr(Some(addr))?)
                | (u32::from(*start) << 16)
                | (u32::from(encode_vgpr(Some(data))?) << if load { 24 } else { 8 });
            Ok([lo.to_le_bytes(), hi.to_le_bytes()].concat())
        }
        // VOP1 with a scalar destination.
        "v_readfirstlane_b32" => {
            let [ParsedOperand::Reg {
                file: RegFile::S,
                start: dst @ 0..=105,
                count: 1,
            }, ParsedOperand::Reg {
                file: RegFile::V,
                start: src @ 0..=255,
                count: 1,
            }] = ins.operands.as_slice()
            else {
                return Err(CodecError::new(None, "expected one SGPR and one VGPR"));
            };
            let word = 0x7e00_0500 | (u32::from(*dst) << 17) | u32::from(*src);
            Ok(word.to_le_bytes().to_vec())
        }
        // --- VOP3P-ACCVGPR & MFMA (64-bit, bits [31:23] = 0b110100111 = 0x1A7) ---
        "v_accvgpr_write" | "v_accvgpr_write_b32" => {
            let [ParsedOperand::Reg {
                file: RegFile::A,
                start: dst @ 0..=255,
                count: 1,
            }, src] = ins.operands.as_slice()
            else {
                return Err(CodecError::new(
                    None,
                    "expected one AGPR destination and a source",
                ));
            };
            if matches!(src, ParsedOperand::Reg { count, .. } if *count != 1) {
                return Err(CodecError::new(None, "expected a single source register"));
            }
            let (value, literal) = encode_vsrc9(Some(src))?;
            if literal.is_some() || value < 128 {
                return Err(CodecError::new(None, "expected VGPR or inline constant"));
            }
            let lo = 0xd3d9_4000 | u32::from(*dst);
            let hi = 0x1800_0000 | u32::from(value);
            Ok([lo.to_le_bytes(), hi.to_le_bytes()].concat())
        }
        "v_accvgpr_read" | "v_accvgpr_read_b32" => encode_accvgpr_read(ins),
        "v_mfma_f32_32x32x8_bf16" => encode_mfma(0x60, ins),
        "v_mfma_f32_16x16x32_bf16" => encode_mfma(0x35, ins),
        "v_mfma_f32_16x16x16_bf16" => encode_mfma(0x61, ins),
        "v_mfma_f32_16x16x32_fp8_fp8" => encode_mfma(0x73, ins),

        other => Err(CodecError::new(
            None,
            format!("native encoder does not yet support mnemonic '{other}'"),
        )),
    }
}

/// Decodes a slice of CDNA 3 (`gfx942`) machine-code bytes via the XML table decoder.
///
/// For explicit CDNA 4 (`gfx950`) decoding, call [`crate::decode_stream_for_target`].
pub fn decode_stream(bytes: &[u8]) -> Result<Vec<DecodedWord>, CodecError> {
    crate::table_decoder::decode_stream_for_target(bytes, crate::target::Target::Gfx942)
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

fn encode_vop3(op: u32, arity: usize, ins: &ParsedInstruction) -> Result<Vec<u8>, CodecError> {
    if ins.operands.len() != arity + 1
        || !ins.mods.is_empty()
        || ins
            .operands
            .iter()
            .any(|v| matches!(v,ParsedOperand::Reg{count,..} if *count!=1))
    {
        return Err(CodecError::new(
            None,
            "unsupported VOP3 operands or modifiers",
        ));
    }
    let lo = 0xd0000000 | (op << 16) | u32::from(encode_vgpr(ins.operands.first())?);
    let mut hi = 0u32;
    for (i, arg) in ins.operands[1..].iter().enumerate() {
        let (v, lit) = encode_vsrc9(Some(arg))?;
        if lit.is_some() {
            return Err(CodecError::new(None, "VOP3 literal not supported"));
        }
        hi |= u32::from(v) << (9 * i);
    }
    Ok([lo.to_le_bytes(), hi.to_le_bytes()].concat())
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

fn checked_offset(ins: &ParsedInstruction, max: i64) -> Result<u32, CodecError> {
    let mut offsets = ins
        .mods
        .iter()
        .filter(|m| matches!(m, ParsedMod::KeyValue { key, .. } if key == "offset"));
    if offsets.next().is_none() {
        return Ok(0);
    }
    match ins.offset_mod() {
        Some(n) if (0..=max).contains(&n) && offsets.next().is_none() => Ok(n as u32),
        _ => Err(CodecError::new(
            None,
            format!("expected one offset in [0, {max}]"),
        )),
    }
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
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "glc" || f == "sc0"));
    let slc = ins
        .mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "slc" || f == "nt"));
    let sc1 = ins
        .mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "sc1"));
    let offset = checked_offset(ins, 0x0FFF)?;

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
        | (u32::from(sc1) << 15)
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
    let offset = checked_offset(ins, 0xFFFF)?;
    let (addr, data0, vdst) = if op == 0x3F {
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
        (
            encode_vgpr(ins.operands.get(1))?,
            encode_vgpr(ins.operands.get(2))?,
            encode_vgpr(ins.operands.first())?,
        )
    } else if is_write {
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
        Some(ParsedOperand::Int(v)) if (0..=0x001F_FFFF).contains(v) => *v as u32,
        None => 0,
        _ => {
            return Err(CodecError::new(
                None,
                "SMEM offset must be an unsigned 21-bit immediate",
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
    let w0: u32 = (0x1A7 << 23) | (0x58 << 16) | (1 << 14) | vdst;
    let w1: u32 = (3 << 27) | asrc;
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
    let w0: u32 = (0x1A7 << 23) | ((op & 0x7F) << 16) | (u32::from(acc_cd) << 15) | (dst & 0xFF);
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
        Some(ParsedOperand::Int(v)) if (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(v) => {
            Ok((255, Some(*v as u32)))
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{parse_asm, AsmItem};

    fn encode_line(line: &str) -> Result<Vec<u8>, CodecError> {
        let items = parse_asm(line).unwrap();
        let AsmItem::Instruction(ins) = &items[0] else {
            panic!("expected instruction")
        };
        encode_instruction(ins, None)
    }

    #[test]
    fn wave_gather_encoding() {
        assert_eq!(
            encode_line("ds_bpermute_b32 v1, v2, v3").unwrap(),
            [0, 0, 126, 216, 2, 3, 0, 1]
        );
        for line in [
            "ds_bpermute_b32 v0, v1",
            "ds_bpermute_b32 v0, s1, v2",
            "ds_bpermute_b32 v0, v1, v[2:3]",
            "ds_bpermute_b32 v0, v1, v2 offset:65536",
        ] {
            assert!(encode_line(line).is_err(), "{line}");
        }
    }

    #[test]
    fn wave_and_accumulator_operands() {
        assert_eq!(
            encode_line("v_readfirstlane_b32 s6, v2").unwrap(),
            [2, 5, 12, 126]
        );
        assert_eq!(
            encode_line("v_accvgpr_write_b32 a1, 0").unwrap(),
            [1, 64, 217, 211, 128, 0, 0, 24]
        );
        assert_eq!(
            encode_line("v_accvgpr_write_b32 a3, v12").unwrap(),
            [3, 64, 217, 211, 12, 1, 0, 24]
        );
        for line in [
            "v_accvgpr_write_b32 a3, v[0:1]",
            "v_readfirstlane_b32 v6, v2",
            "v_readfirstlane_b32 s6, s2",
            "v_accvgpr_write_b32 v1, 0",
            "v_accvgpr_write_b32 a1, 123456",
        ] {
            assert!(encode_line(line).is_err(), "{line}");
        }
    }

    #[test]
    fn rejects_truncating_operands() {
        for line in [
            "buffer_load_dword v1, v0, s[4:7], 0 offen offset:4096",
            "buffer_load_dword v1, v0, s[4:7], 0 offen offset:-1",
            "buffer_load_dword v1, v0, s[4:7], 0 offen offset:bad",
            "buffer_load_dword v1, v0, s[104:107], 0 offen",
            "ds_read_b32 v1, v0 offset:65536",
            "s_load_dword s0, s[0:1], 0x200000",
            "s_load_dword s0, s[106:107], 0",
            "s_mov_b32 s0, 0x100000000",
            "v_mov_b32 v256, 0",
            "s_waitcnt vmcnt(64)",
            "s_waitcnt lgkmcnt(16)",
            "s_waitcnt expcnt(8)",
            "s_waitcnt 65536",
        ] {
            assert!(encode_line(line).is_err(), "{line}");
        }
        for line in [
            "buffer_load_dword v1, v0, s[4:7], 0 offen offset:4095",
            "ds_read_b32 v1, v0 offset:65535",
            "s_load_dword s0, s[0:1], 0x1fffff",
            "s_mov_b32 s0, 0xffffffff",
        ] {
            assert!(encode_line(line).is_ok(), "{line}");
        }
    }

    #[test]
    fn llvm_reference_encodings() {
        assert_eq!(
            encode_line("s_waitcnt vmcnt(0)").unwrap(),
            0xbf8c0f70u32.to_le_bytes()
        );
        assert_eq!(
            encode_line("s_waitcnt lgkmcnt(0)").unwrap(),
            0xbf8cc07fu32.to_le_bytes()
        );
        assert_eq!(
            encode_line("v_accvgpr_read_b32 v4, a0").unwrap(),
            [4, 64, 216, 211, 0, 1, 0, 24]
        );
    }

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
