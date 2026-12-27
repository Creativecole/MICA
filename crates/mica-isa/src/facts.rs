//! Pure AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) architectural instruction facts.
//!
//! Centralizes mnemonic-level hardware properties (memory fences, SMEM writes,
//! implicit `SCC`/`VCC`/`EXEC` accesses, lane swaps, RMW destinations, and
//! GPR-index mode toggles) so compiler passes do not drift on hand-copied string
//! lists. Independent equivalence checkers derive their own safety conditions and
//! are cross-checked against these facts in tests.

use crate::op::normalize_mnemonic;

/// Returns true for scalar cache-maintenance and address-translation probe ops.
pub fn is_cache_maint(mnem: &str) -> bool {
    mnem.starts_with("s_dcache_") || mnem.starts_with("s_atc_probe")
}

/// Returns true for instructions acting as global, cache, or GWS memory fences.
pub fn is_mem_fence(mnem: &str) -> bool {
    matches!(mnem, "buffer_inv" | "buffer_wbl2" | "s_icache_inv")
        || is_cache_maint(mnem)
        || mnem.starts_with("ds_gws_")
}

/// Returns true for SMEM stores and scalar atomics (excludes loads and cache ops).
pub fn is_smem_store_or_atomic(mnem: &str) -> bool {
    mnem.starts_with("s_store_")
        || mnem.starts_with("s_buffer_store_")
        || mnem.starts_with("s_scratch_store_")
        || mnem.starts_with("s_atomic_")
        || mnem.starts_with("s_buffer_atomic_")
}

/// Returns true for SMEM operations that do not load data into an SGPR destination.
pub fn is_smem_non_load(mnem: &str) -> bool {
    is_smem_store_or_atomic(mnem) || is_cache_maint(mnem)
}

/// Returns true for SALU save-and-update-EXEC mask instructions (`s_*_saveexec_*`).
pub fn is_saveexec(mnem: &str) -> bool {
    mnem.contains("_saveexec_")
}

/// Returns true for SALU direct write-EXEC instructions (`s_*_wrexec_*`).
pub fn is_wrexec(mnem: &str) -> bool {
    mnem.contains("_wrexec_")
}

/// Returns true for instructions that implicitly read and write `EXEC`.
pub fn writes_implicit_exec(mnem: &str) -> bool {
    mnem.starts_with("v_cmpx_") || is_saveexec(mnem) || is_wrexec(mnem)
}

/// Returns true for instructions that enable or alter dynamic VGPR indexing mode.
pub fn is_gpr_idx_enable(mnem: &str) -> bool {
    matches!(mnem, "s_set_gpr_idx_on" | "s_set_gpr_idx_mode")
}

/// Returns true for vector lane-swap ops that read and write both operand 0 and operand 1.
pub fn is_lane_swap(mnem: &str) -> bool {
    matches!(
        normalize_mnemonic(mnem),
        "v_swap_b32" | "v_permlane16_swap_b32" | "v_permlane32_swap_b32"
    )
}

/// Returns true for ALU instructions whose destination operand is also read (RMW).
pub fn is_rmw_dst(mnem: &str) -> bool {
    let base = normalize_mnemonic(mnem);
    mnem.starts_with("s_addk_")
        || mnem.starts_with("s_mulk_")
        || mnem.starts_with("s_bitset0_")
        || mnem.starts_with("s_bitset1_")
        || mnem.starts_with("s_cmov_")
        || mnem == "s_cmovk_i32"
        || mnem.starts_with("v_fmac_")
        || base == "v_cvt_pkaccum_u8_f32"
        || mnem.starts_with("v_smfmac_")
        || mnem.starts_with("v_cvt_sr_fp8_")
        || mnem.starts_with("v_cvt_sr_bf8_")
        || mnem.starts_with("v_cvt_scalef32_sr_")
        || mnem.ends_with("_dpp")
        || mnem.ends_with("_sdwa")
        || mnem.starts_with("v_mac_")
        || mnem.starts_with("v_pk_fmac_")
        || mnem.starts_with("v_dot")
        || mnem.starts_with("v_cvt_pk_fp8_")
        || mnem.starts_with("v_cvt_pk_bf8_")
        || base == "v_writelane_b32"
        || mnem.contains("_d16")
}

/// Returns true for VOP carry-out integer add/sub opcodes (`v_add_co`, `v_sub_co`, `v_subrev_co`).
pub fn is_vop_carry_out(mnem: &str) -> bool {
    matches!(
        normalize_mnemonic(mnem),
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32"
    )
}

/// Returns true for VOP carry-in/carry-out integer opcodes (`v_addc_co`, `v_subb_co`, `v_subbrev_co`).
pub fn is_vop_carry_in_out(mnem: &str) -> bool {
    matches!(
        normalize_mnemonic(mnem),
        "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32"
    )
}

/// Returns true when a VOP carry/borrow instruction spells its carry-out destination in operand 1.
pub fn has_vop_carry_sdst(mnem: &str, operand_count: usize) -> bool {
    (is_vop_carry_out(mnem) && operand_count == 4)
        || (is_vop_carry_in_out(mnem) && operand_count == 5)
}

/// Returns true when an instruction implicitly writes `VCC` without spelling it as an operand.
pub fn writes_implicit_vcc(mnem: &str, operand_count: usize) -> bool {
    (mnem.starts_with("v_cmp_") && operand_count == 2)
        || ((is_vop_carry_out(mnem) || is_vop_carry_in_out(mnem)) && operand_count == 3)
}

/// Returns true when an instruction implicitly reads `VCC` without spelling it as an operand.
pub fn reads_implicit_vcc(mnem: &str, operand_count: usize) -> bool {
    (is_vop_carry_in_out(mnem) && operand_count == 3)
        || (normalize_mnemonic(mnem) == "v_cndmask_b32" && operand_count == 3)
        || mnem.starts_with("s_cbranch_vcc")
}

/// Returns true for SALU instructions that implicitly write `SCC`.
pub fn writes_implicit_scc(mnem: &str) -> bool {
    mnem.starts_with("s_cmp_")
        || mnem.starts_with("s_cmpk_")
        || mnem.starts_with("s_bitcmp")
        || is_saveexec(mnem)
        || is_wrexec(mnem)
        || matches!(
            mnem,
            "s_add_u32"
                | "s_add_i32"
                | "s_addk_i32"
                | "s_addc_u32"
                | "s_sub_u32"
                | "s_sub_i32"
                | "s_subb_u32"
                | "s_and_b32"
                | "s_and_b64"
                | "s_andn2_b32"
                | "s_andn2_b64"
                | "s_or_b32"
                | "s_or_b64"
                | "s_orn2_b32"
                | "s_orn2_b64"
                | "s_xor_b32"
                | "s_xor_b64"
                | "s_lshl_b32"
                | "s_lshl_b64"
                | "s_lshr_b32"
                | "s_lshr_b64"
                | "s_ashr_i32"
                | "s_ashr_i64"
                | "s_min_i32"
                | "s_min_u32"
                | "s_max_i32"
                | "s_max_u32"
                | "s_lshl1_add_u32"
                | "s_lshl2_add_u32"
                | "s_lshl3_add_u32"
                | "s_lshl4_add_u32"
                | "s_abs_i32"
                | "s_absdiff_i32"
                | "s_bfe_u32"
                | "s_bfe_i32"
                | "s_bfe_u64"
                | "s_bfe_i64"
                | "s_not_b32"
                | "s_not_b64"
                | "s_wqm_b32"
                | "s_wqm_b64"
                | "s_quadmask_b32"
                | "s_quadmask_b64"
                | "s_bcnt0_i32_b32"
                | "s_bcnt0_i32_b64"
                | "s_bcnt1_i32_b32"
                | "s_bcnt1_i32_b64"
                | "s_bitreplicate_b64_b32"
                | "s_nand_b32"
                | "s_nand_b64"
                | "s_nor_b32"
                | "s_nor_b64"
                | "s_xnor_b32"
                | "s_xnor_b64"
        )
}

/// Returns true for SALU/branch instructions that implicitly read `SCC`.
pub fn reads_implicit_scc(mnem: &str) -> bool {
    mnem.starts_with("s_addc_")
        || mnem.starts_with("s_subb_")
        || mnem.starts_with("s_cselect_")
        || mnem.starts_with("s_cmov_")
        || mnem == "s_cmovk_i32"
        || mnem.starts_with("s_cbranch_scc")
}

/// Returns true for VMEM/DS/scratch store-class atomics or queue ops that write operand 0.
pub fn is_returning_mem_atomic(mnem: &str, has_glc_or_sc0: bool) -> bool {
    mnem.contains("_rtn")
        || matches!(mnem, "ds_append" | "ds_consume" | "ds_ordered_count")
        || (mnem.contains("_atomic_") && has_glc_or_sc0)
}

/// Buffer and scalar atomics use VDATA or SDATA for both input and result.
/// Global and flat atomics have a separate return destination.
pub fn atomic_data_inout(mnem: &str) -> bool {
    mnem.starts_with("buffer_atomic_")
        || mnem.starts_with("s_atomic_")
        || mnem.starts_with("s_buffer_atomic_")
}

/// Returns true for SALU/SOPP instructions whose explicit operands are all read-only.
pub fn is_read_only_salu(mnem: &str) -> bool {
    mnem.starts_with("s_cmp_")
        || mnem.starts_with("s_cmpk_")
        || mnem.starts_with("s_bitcmp")
        || mnem.starts_with("s_rfe")
        || mnem.starts_with("s_set_gpr_idx")
        || mnem.starts_with("s_setreg_")
        || matches!(
            mnem,
            "s_decperflevel" | "s_incperflevel" | "s_set_valu_coexec_mode" | "s_setvskip"
        )
        || mnem.starts_with("s_sendmsg")
        || matches!(
            mnem,
            "s_setprio" | "s_clause" | "s_sleep" | "s_trap" | "s_sethalt" | "s_setkill"
        )
}

/// Returns true for non-branch/wait/barrier/nop/endpgm instructions that act as scheduling fences.
pub fn is_sys_or_mem_fence(mnem: &str) -> bool {
    let base = normalize_mnemonic(mnem);
    is_mem_fence(mnem)
        || mnem.starts_with("s_set_gpr_idx")
        || mnem.starts_with("s_setreg_")
        || matches!(
            mnem,
            "s_decperflevel" | "s_incperflevel" | "s_set_valu_coexec_mode" | "s_setvskip"
        )
        || mnem.starts_with("s_sendmsg")
        || matches!(
            mnem,
            "s_code_end"
                | "s_clause"
                | "s_setprio"
                | "s_sleep"
                | "s_trap"
                | "s_sethalt"
                | "s_setkill"
        )
        || base == "v_readlane_b32"
        || base == "v_writelane_b32"
        || mnem.starts_with("s_getpc_")
        || mnem.starts_with("s_setpc_")
        || mnem.starts_with("s_swappc_")
        || mnem.starts_with("s_call")
        || mnem.starts_with("s_rfe")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saveexec_and_wrexec_cover_all_variants() {
        for op in [
            "s_and_saveexec_b64",
            "s_andn2_saveexec_b64",
            "s_or_saveexec_b64",
            "s_orn2_saveexec_b64",
            "s_xor_saveexec_b64",
            "s_nand_saveexec_b64",
            "s_nor_saveexec_b64",
            "s_xnor_saveexec_b64",
        ] {
            assert!(is_saveexec(op), "{op}");
            assert!(writes_implicit_exec(op), "{op}");
            assert!(writes_implicit_scc(op), "{op}");
        }
        for op in ["s_andn1_wrexec_b64", "s_andn2_wrexec_b64"] {
            assert!(is_wrexec(op), "{op}");
            assert!(writes_implicit_exec(op), "{op}");
            assert!(writes_implicit_scc(op), "{op}");
        }
    }

    #[test]
    fn carry_forms_cover_reverse_sub_and_explicit_sdst() {
        for op in ["v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32"] {
            assert!(writes_implicit_vcc(op, 3), "{op}");
            assert!(!reads_implicit_vcc(op, 3), "{op}");
            assert!(has_vop_carry_sdst(&format!("{op}_e64"), 4), "{op}_e64");
            assert!(has_vop_carry_sdst(&format!("{op}_e32"), 4), "{op}_e32");
        }
        for op in ["v_addc_co_u32", "v_subb_co_u32", "v_subbrev_co_u32"] {
            assert!(writes_implicit_vcc(op, 3), "{op}");
            assert!(reads_implicit_vcc(op, 3), "{op}");
            assert!(has_vop_carry_sdst(&format!("{op}_e64"), 5), "{op}_e64");
            assert!(has_vop_carry_sdst(&format!("{op}_e32"), 5), "{op}_e32");
        }
    }
}
