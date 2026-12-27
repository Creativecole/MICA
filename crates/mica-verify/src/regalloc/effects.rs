//! Operand effects for translation validation. The XML flags describe encoded
//! fields. Conditional updates, lane inserts and returned data need ISA rules.

use mica_ir::{Instr, InstrMod, Operand};
use mica_isa::{lookup_isa_operand_dirs, op::normalize_mnemonic, OpClass, Target};

fn glc(ins: &Instr) -> bool {
    ins.mods.iter().any(|m| {
        matches!(
            m,
            InstrMod::Flag(f)
                if f.eq_ignore_ascii_case("glc") || f.eq_ignore_ascii_case("sc0")
        )
    })
}

fn data_inout(m: &str) -> bool {
    m.starts_with("buffer_atomic_")
        || m.starts_with("s_atomic_")
        || m.starts_with("s_buffer_atomic_")
}

pub(super) fn async_result(ins: &Instr, class: OpClass) -> bool {
    match class {
        OpClass::VmemLoad
        | OpClass::DsRead
        | OpClass::Smem
        | OpClass::ScratchLoad
        | OpClass::Clock => true,
        OpClass::DsWrite => {
            let m = ins.mnemonic.trim().to_ascii_lowercase();
            m.contains("_rtn")
                || matches!(m.as_str(), "ds_append" | "ds_consume" | "ds_ordered_count")
        }
        OpClass::VmemStore | OpClass::ScratchStore => {
            glc(ins) && ins.mnemonic.to_ascii_lowercase().contains("_atomic_")
        }
        _ => false,
    }
}

pub(super) fn writes(ins: &Instr, target: Target) -> impl Iterator<Item = &Operand> {
    let lower = ins.mnemonic.trim().to_ascii_lowercase();
    // XML marks both fields of SWAP as outputs. Carry-out instructions
    // instead spell their scalar destination in the destination list.
    let extra = if ins.dsts.len() == 1 && lower.contains("swap") {
        lookup_isa_operand_dirs(target, &lower, 1 + ins.srcs.len())
            .is_some_and(|dirs| dirs.get(1).is_some_and(|d| d.output))
            || matches!(
                normalize_mnemonic(&lower),
                "v_swap_b32" | "v_permlane16_swap_b32" | "v_permlane32_swap_b32"
            )
    } else {
        ins.dsts.is_empty() && glc(ins) && data_inout(&lower)
    };
    ins.dsts.iter().chain(ins.srcs.first().filter(|_| extra))
}

pub(super) fn reads_dst(ins: &Instr) -> bool {
    let lower = ins.mnemonic.trim().to_ascii_lowercase();
    let norm = normalize_mnemonic(&lower);
    matches!(
        norm,
        "s_cmovk_i32"
            | "v_writelane_b32"
            | "v_cvt_pkaccum_u8_f32"
            | "v_swap_b32"
            | "v_permlane16_swap_b32"
            | "v_permlane32_swap_b32"
    ) || [
        "s_addk_",
        "s_mulk_",
        "s_bitset0_",
        "s_bitset1_",
        "s_cmov_",
        "v_smfmac_",
        "v_fmac_",
        "v_mac_",
        "v_pk_fmac_",
        "v_dot",
        "v_cvt_pk_fp8_",
        "v_cvt_pk_bf8_",
        "v_cvt_sr_fp8_",
        "v_cvt_sr_bf8_",
        "v_cvt_scalef32_sr_",
    ]
    .iter()
    .any(|prefix| norm.starts_with(prefix))
        || norm.contains("_d16")
        || lower.ends_with("_dpp")
        || lower.ends_with("_sdwa")
        || (data_inout(norm) && glc(ins))
        || ins.mods.iter().any(|m| {
            matches!(m, InstrMod::KeyVal{key,value}
            if matches!(key.as_str(), "row_mask" | "bank_mask" | "bound_ctrl")
            || (key == "dst_unused" && value.eq_ignore_ascii_case("unused_preserve")))
        })
}
