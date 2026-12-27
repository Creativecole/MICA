//! Table-driven reversible CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) machine-code encoder.
//!
//! Dispatches through AMD's official XML-derived ISA tables in `crate::table`
//! across all CDNA encoding families (`SOPP`, `SOP1`, `SOPC`, `SOPK`, `SOP2`, `SMEM`, `VOP1`,
//! `VOPC`, `VOP2`, `DPP16`, `SDWA`, `VOP3`, `VOP3SD`, `VOP3P`, `VOP3P_MFMA`, `VOP3PX2`,
//! `DS`, `MUBUF`, `MTBUF`, `FLAT`, `GLOBAL`, `SCRATCH`).

mod memory;
mod operands;
mod scalar;
mod vop;
mod vop3;

use crate::asm::{ParsedInstruction, ParsedOperand, RegFile};
use crate::encoding::{encode_waitcnt_simm16, CodecError};
use crate::table::{self, Family, RawOpEntry};
use crate::target::Target;

use memory::{encode_ds, encode_flat_global_scratch, encode_mtbuf, encode_mubuf};
use operands::sopp;
use scalar::{encode_smem, encode_sop1, encode_sop2, encode_sopc, encode_sopk, encode_sopp};
use vop::{
    encode_vop1, encode_vop1_dpp, encode_vop1_sdwa, encode_vop2, encode_vop2_dpp, encode_vop2_sdwa,
    encode_vopc, encode_vopc_sdwa,
};
use vop3::{encode_vop3, encode_vop3p, encode_vop3p_mfma, encode_vop3px2};

/// Encodes one parsed instruction for the specified CDNA target using its ISA table.
pub fn encode_instruction_for_target(
    ins: &ParsedInstruction,
    rel_dwords: Option<i16>,
    target: Target,
) -> Result<Vec<u8>, CodecError> {
    for operand in &ins.operands {
        if let ParsedOperand::Reg { file, start, count } = operand {
            let limit = if *file == RegFile::S { 102 } else { 256 };
            if *count == 0 || u32::from(*start) + u32::from(*count) > limit {
                return Err(CodecError::new(None, "register range out of bounds"));
            }
        }
    }

    // Explicit special-case SOPP encodings with strict validation.
    match ins.mnemonic.as_str() {
        "s_nop" => {
            if !ins.mods.is_empty() || ins.operands.len() > 1 {
                return Err(CodecError::new(None, "invalid s_nop operands or modifiers"));
            }
            let n = match ins.operands.first() {
                Some(ParsedOperand::Int(v)) if (0..=15).contains(v) => *v as u16,
                None => 0,
                _ => return Err(CodecError::new(None, "s_nop immediate must be 0..=15")),
            };
            return Ok(sopp(0x00, n));
        }
        "s_endpgm" => {
            if !ins.mods.is_empty() || ins.operands.len() > 1 {
                return Err(CodecError::new(
                    None,
                    "invalid s_endpgm operands or modifiers",
                ));
            }
            let imm = match ins.operands.first() {
                Some(ParsedOperand::Int(v)) => u16::try_from(*v)
                    .map_err(|_| CodecError::new(None, "s_endpgm immediate out of range"))?,
                None => 0,
                _ => return Err(CodecError::new(None, "s_endpgm expects integer immediate")),
            };
            return Ok(sopp(0x01, imm));
        }
        "s_code_end" => {
            if !ins.mods.is_empty() || !ins.operands.is_empty() {
                return Err(CodecError::new(
                    None,
                    "s_code_end takes no operands or modifiers",
                ));
            }
            return Ok(sopp(0x1f, 0));
        }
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
            if ins.operands.len() != 2
                || !matches!(
                    &ins.operands[1],
                    ParsedOperand::Reg {
                        file: RegFile::V,
                        count: 1,
                        ..
                    }
                ) =>
        {
            return Err(CodecError::new(
                None,
                "v_readfirstlane_b32 requires one scalar destination and one VGPR",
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

    let entries = table::lookup_entries(target, base);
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
            Family::Mubuf => encode_mubuf(entry, ins, target),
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
