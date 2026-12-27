//! Reversible CDNA 3 / CDNA 4 machine-code encoder and decoder for core instruction
//! encodings (`SOPP`, `SOP1`, `SOP2`, `SMEM`, `VOP1`, `VOP2`, `MUBUF`, `DS`, `VOP3P-MFMA`).
//!
//! Design invariant (round-trip law): every instruction decoded from raw machine bytes
//! must re-encode to the exact original byte sequence. Unsupported or reserved encodings
//! return a structured [`CodecError`] rather than guessing.

use std::fmt;

use crate::asm::ParsedInstruction;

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

pub use crate::table_encoder::encode_instruction_for_target;

/// Encodes one parsed instruction into CDNA3/CDNA4 little-endian machine code bytes.
///
/// Branch targets use `rel_dwords` when encoding relative branches (`s_branch`, `s_cbranch_*`);
/// pass `Some(0)` or `None` when encoding standalone instructions without label resolution.
pub fn encode_instruction(
    ins: &ParsedInstruction,
    rel_dwords: Option<i16>,
) -> Result<Vec<u8>, CodecError> {
    encode_instruction_for_target(ins, rel_dwords, crate::target::Target::Gfx950)
}

/// Decodes a slice of CDNA 3 (`gfx942`) machine-code bytes via the XML table decoder.
///
/// For explicit CDNA 4 (`gfx950`) decoding, call [`crate::decode_stream_for_target`].
pub fn decode_stream(bytes: &[u8]) -> Result<Vec<DecodedWord>, CodecError> {
    crate::table_decoder::decode_stream_for_target(bytes, crate::target::Target::Gfx942)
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
            "ds_read_b128 v[1:4], v0",
            "s_load_dword s0, s[0:1], 0x100000",
            "s_load_dword s0, s[0:1], 0x200000",
            "s_load_dword s0, s[102:103], 0",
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
            "s_load_dword s0, s[0:1], 0x0fffff",
            "s_load_dword s0, s[0:1], -0x100000",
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

    #[test]
    fn table_driven_cdna_families_round_trip() {
        use crate::{decode_stream_for_target, Target};
        let cases: &[(Target, &str)] = &[
            (Target::Gfx942, "s_mov_b64 s[26:27], shared_base"),
            (Target::Gfx942, "s_mov_b32 s4, private_base"),
            (Target::Gfx942, "scratch_load_dword v0, off, s0 offset:16"),
            (Target::Gfx942, "scratch_load_dword v0, v1, off offset:-16"),
            (Target::Gfx942, "scratch_store_dword off, v0, s0 offset:16"),
            (Target::Gfx942, "flat_atomic_add v0, v[2:3], v4 sc0"),
            (Target::Gfx942, "flat_atomic_add v[2:3], v4"),
            (Target::Gfx942, "global_atomic_add v0, v[2:3], v4, off sc0"),
            (Target::Gfx942, "global_atomic_add v[2:3], v4, off"),
            (Target::Gfx942, "tbuffer_load_format_x v0, v1, s[4:7], 0 format:[4,7] offen"),
            (Target::Gfx942, "tbuffer_load_format_x v0, v1, s[8:11], 0 format:[4,7] offen sc0 sc1 nt"),
            (Target::Gfx942, "ds_wrxchg2_rtn_b32 v[0:1], v2, v3, v4 offset0:3 offset1:7"),
            (Target::Gfx942, "s_load_dword s4, s[0:1], -0x4"),
            (Target::Gfx942, "v_fmamk_f32 v0, 0x3fc00000, 0x3fc00000, v2"),
            (Target::Gfx950, "v_fmamk_f32 v0, 0x3fc00000, 0x3fc00000, v2"),
            (Target::Gfx942, "buffer_load_format_x v0, v1, s[4:7], 0 offen"),
            (Target::Gfx942, "buffer_inv"),
            (Target::Gfx942, "buffer_wbl2"),
            (Target::Gfx942, "global_load_lds_dword v1, s[4:5] offset:16"),
            (Target::Gfx942, "scratch_load_lds_dword v1, s4 offset:16"),
            (Target::Gfx942, "s_atomic_add s4, s[6:7], 0x0 glc"),
            (Target::Gfx942, "s_getreg_b32 s4, hwreg(0x801)"),
            (Target::Gfx942, "s_setreg_b32 hwreg(0x801), s4"),
            (Target::Gfx950, "v_bitop3_b32 v0, v1, v2, v3 bitop3:0x96"),
            (Target::Gfx950, "v_fmamk_f32 v0, v1, v2, 0x3f800000"),
            (Target::Gfx950, "v_fmaak_f32 v0, v1, v2, 0x3f800000"),
            (Target::Gfx950, "v_permlane16_swap_b32_e32 v0, v1"),
            (Target::Gfx950, "v_mfma_f64_16x16x4_f64 v[0:7], v[0:1], v[2:3], v[0:7]"),
            (Target::Gfx950, "v_smfmac_f32_16x16x32_bf16 a[0:3], v[0:1], v[2:5], v6"),
            (Target::Gfx942, "s_set_gpr_idx_on s32, 8"),
            (Target::Gfx942, "s_set_gpr_idx_off"),
            (Target::Gfx942, "v_readlane_b32 s42, v8, 24"),
            (Target::Gfx942, "v_writelane_b32 v11, 0, s22"),
            (
                Target::Gfx942,
                "v_lshlrev_b32_sdwa v13, v8, v13 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0",
            ),
            (
                Target::Gfx942,
                "v_mov_b32_dpp v9, v9 dpp_ctrl:0x108 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            ),
            (
                Target::Gfx942,
                "v_add_f32_dpp v15, v16, v16 dpp_ctrl:0x128 row_mask:0xf bank_mask:0xf",
            ),
            (
                Target::Gfx942,
                "v_max_f32_dpp v14, v11, v11 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf",
            ),
            (Target::Gfx942, "flat_load_dword v13, v[12:13] sc0 sc1"),
            (
                Target::Gfx942,
                "global_load_dwordx4 v[4:7], v1, s[4:5] offset:16 nt",
            ),
            (
                Target::Gfx950,
                "v_cvt_scalef32_pk_bf16_fp8 v53, v16, 1.0 op_sel:[1,0,0]",
            ),
            (
                Target::Gfx950,
                "v_cvt_scalef32_pk_fp4_bf16 v60, v61, v33 op_sel:[0,0,1,0]",
            ),
            (
                Target::Gfx950,
                "v_mfma_scale_f32_32x32x64_f8f6f4 a[16:31], v[8:11], v[46:51], a[16:31], v88, v92 op_sel_hi:[0,1,0] cbsz:4 blgp:2",
            ),
            (
                Target::Gfx950,
                "v_pk_fma_f32 v[128:129], v[128:129], v[150:151], v[174:175] op_sel_hi:[1,1,0] neg_lo:[0,0,1] neg_hi:[0,0,1]",
            ),
            (
                Target::Gfx950,
                "buffer_load_short_d16 v11, v8, s[12:15], 0 offen",
            ),
            (
                Target::Gfx950,
                "v_fma_f32 v4, -v2, |v3|, v4",
            ),
            (Target::Gfx942, "s_setprio 0x1"),
            (Target::Gfx942, "s_sleep 0x1"),
            (Target::Gfx942, "v_cndmask_b32 v2, v0, v1, vcc"),
            (Target::Gfx942, "v_cndmask_b32_e64 v2, v0, v1, vcc"),
            (Target::Gfx942, "v_cmp_lt_u32_e64 vcc, v1, s4"),
            (Target::Gfx942, "s_and_saveexec_b64 s[4:5], vcc"),
            (Target::Gfx942, "v_subrev_f32 v2, v0, v1"),
            (Target::Gfx942, "v_ashrrev_i32 v2, 4, v1"),
            (
                Target::Gfx942,
                "ds_write2_b64 v0, v[4:5], v[6:7] offset0:1 offset1:3",
            ),
            (
                Target::Gfx942,
                "ds_read2_b64 v[8:11], v0 offset0:1 offset1:3",
            ),
            (
                Target::Gfx950,
                "ds_read2_b32 v[4:5], v0 offset0:2 offset1:5",
            ),
        ];
        for &(target, text) in cases {
            let mut items = parse_asm(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            let Some(AsmItem::Instruction(ins)) = items.pop() else {
                panic!("expected instruction for {text}");
            };
            let bytes = encode_instruction_for_target(&ins, None, target)
                .unwrap_or_else(|e| panic!("encode {text}: {e}"));
            let decoded = decode_stream_for_target(&bytes, target)
                .unwrap_or_else(|e| panic!("decode {text}: {e}"));
            assert_eq!(decoded.len(), 1, "{text}");
            let mut re_items = parse_asm(&decoded[0].text).unwrap();
            let Some(AsmItem::Instruction(re_ins)) = re_items.pop() else {
                panic!("re-parse {}", decoded[0].text);
            };
            let re_bytes = encode_instruction_for_target(&re_ins, None, target).unwrap();
            assert_eq!(bytes, re_bytes, "{text} -> {}", decoded[0].text);
        }
    }

    #[test]
    fn native_backend_audit_isa_corner_cases_round_trip_and_reject_invalid() {
        use crate::{decode_stream_for_target, Target};
        let roundtrip_cases: &[(Target, &str)] = &[
            (
                Target::Gfx942,
                "v_mov_b32_dpp v0, v1 quad_perm:[1,2,3,0] bound_ctrl:0",
            ),
            (
                Target::Gfx942,
                "v_mov_b32_sdwa v0, v1 dst_sel:DWORD src0_sel:WORD_0",
            ),
            (Target::Gfx942, "v_madmk_f16 v0, v1, 0.5, v2"),
            (Target::Gfx942, "v_madak_f16 v0, v1, v2, 1.5"),
            (Target::Gfx942, "v_add_co_u32_e32 v0, vcc, v1, v2"),
            (Target::Gfx942, "v_addc_co_u32_e32 v0, vcc, v1, v2, vcc"),
            (Target::Gfx942, "v_pk_add_f16 v0, v1, v2 clamp"),
            (
                Target::Gfx942,
                "v_div_scale_f32 v0, s[4:5], -v1, v2, v3 mul:2",
            ),
            (
                Target::Gfx942,
                "v_cvt_sr_fp8_f32 v0, v1, v2 op_sel:[0,0,1]",
            ),
            (
                Target::Gfx950,
                "v_permlane16_swap_b32 v0, v1 bound_ctrl:0 fi:1",
            ),
            (
                Target::Gfx942,
                "s_load_dword s4, s[0:1], s2 offset:0",
            ),
            (
                Target::Gfx942,
                "tbuffer_load_format_x v0, v1, s[4:7], 0 format:[BUF_DATA_FORMAT_INVALID,BUF_NUM_FORMAT_UNORM] offen",
            ),
            (Target::Gfx942, "s_mov_b32 ttmp0, src_shared_limit"),
            (Target::Gfx942, "s_cmpk_eq_u32 s4, 0x8000"),
            (Target::Gfx942, "s_mov_b32 s4, 010"),
        ];
        for &(target, text) in roundtrip_cases {
            let mut items = parse_asm(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            let Some(AsmItem::Instruction(ins)) = items.pop() else {
                panic!("expected instruction for {text}");
            };
            let bytes = encode_instruction_for_target(&ins, None, target)
                .unwrap_or_else(|e| panic!("encode {text}: {e}"));
            let decoded = decode_stream_for_target(&bytes, target)
                .unwrap_or_else(|e| panic!("decode {text}: {e}"));
            assert_eq!(decoded.len(), 1, "{text}");
            let mut re_items = parse_asm(&decoded[0].text).unwrap();
            let Some(AsmItem::Instruction(re_ins)) = re_items.pop() else {
                panic!("re-parse {}", decoded[0].text);
            };
            let re_bytes = encode_instruction_for_target(&re_ins, None, target).unwrap();
            assert_eq!(bytes, re_bytes, "{text} -> {}", decoded[0].text);
        }

        // Verify octal 010 == 8, s_endpgm 1 encodes imm=1, and VOP1 SDWA sets src1_sel=0.
        let oct = encode_line("s_mov_b32 s4, 010").unwrap();
        assert_eq!(oct, encode_line("s_mov_b32 s4, 8").unwrap());
        assert_eq!(
            encode_line("s_endpgm 1").unwrap(),
            0xbf81_0001u32.to_le_bytes()
        );
        let sdwa = encode_line("v_mov_b32_sdwa v0, v1 dst_sel:DWORD src0_sel:WORD_0").unwrap();
        let sdwa_w1 = u32::from_le_bytes(sdwa[4..8].try_into().unwrap());
        assert_eq!((sdwa_w1 >> 24) & 0x7, 0, "VOP1 SDWA src1_sel must be 0");

        // Invalid encodings that must be rejected rather than silently emitting wrong bytes.
        for &(target, bad) in &[
            (Target::Gfx942, "ds_read_b64 v[1:2], v0"),
            (
                Target::Gfx942,
                "v_mfma_f32_16x16x16_f16 a[1:4], v[0:1], v[2:3], a[0:3]",
            ),
            (
                Target::Gfx942,
                "buffer_load_dwordx2 v[0:1], v0, s[4:7], 0 offen lds",
            ),
            (
                Target::Gfx942,
                "buffer_load_dwordx4 v0, v0, s[4:7], 0 offen lds",
            ),
            (Target::Gfx942, "ds_read_b32 v0, v1 gds"),
            (Target::Gfx942, "s_nop 16"),
            (Target::Gfx942, "s_load_dword s4, s[0:1], 0x100000"),
            (Target::Gfx942, "s_mov_b32 s102, 0"),
        ] {
            let parsed = parse_asm(bad);
            if let Ok(mut items) = parsed {
                if let Some(AsmItem::Instruction(ins)) = items.pop() {
                    assert!(
                        encode_instruction_for_target(&ins, None, target).is_err(),
                        "expected {bad} on {} to fail encoding",
                        target.name()
                    );
                }
            }
        }
    }
}
