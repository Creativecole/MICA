use mica_ir::DiagKind;
use mica_isa::{lookup_op, Target};

use crate::{
    flow,
    hazards::{asm_reg_sets, audit_asm_hazards, audit_asm_hazards_for_target, DynamicHazards},
    waitcnt::verify_asm_waits,
};

#[test]
fn catches_missing_nop_after_m0_write_before_lds_dma() {
    let bad = r#"
        s_mov_b32 m0, s12
        buffer_load_dwordx4 v4, s[8:11], 0 offen lds
        s_endpgm
    "#;
    let diags = audit_asm_hazards(bad);
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].kind, DiagKind::Hazard);
    assert!(diags[0].message.contains("SALU_WRITE_M0_TO_LDS_DMA"));

    let good = r#"
        s_mov_b32 m0, s12
        s_nop 0
        buffer_load_dwordx4 v4, s[8:11], 0 offen lds
        s_endpgm
    "#;
    assert!(audit_asm_hazards(good).is_empty());
}

#[test]
fn catches_dpp_two_wait_state_hazard() {
    let bad = r#"
        v_add_u32 v10, v1, v2
        v_mov_b32_dpp v11, v10 row_newbcast:0
        s_endpgm
    "#;
    let diags = audit_asm_hazards(bad);
    assert_eq!(diags.len(), 1);
    assert!(diags[0].message.contains("VALU_WRITE_VGPR_TO_DPP"));
    let mut dynamic = DynamicHazards::default();
    let path = flow::flow(bad).unwrap();
    assert_eq!(dynamic.issue(Target::Gfx942, &path.instrs[0]), None);
    assert_eq!(
        dynamic.issue(Target::Gfx942, &path.instrs[1]),
        Some(("VALU_WRITE_VGPR_TO_DPP", 2))
    );
    assert!(flow::flow("s_setpc_b64 vcc").is_err());
}

#[test]
fn catches_valu_to_mfma_two_wait_state_hazard() {
    for (gap, expected_need) in [("", Some(2)), ("s_nop 0\n", Some(1)), ("s_nop 1\n", None)] {
        let asm = format!(
            "v_mov_b32 v1, v0\n{gap}v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0\ns_endpgm"
        );
        let diags = audit_asm_hazards_for_target(&asm, Target::Gfx942);
        let path = flow::flow(&asm).unwrap();
        let mut dynamic = DynamicHazards::default();
        let mut dyn_hit = None;
        for ins in &path.instrs {
            if let Some(hit) = dynamic.issue(Target::Gfx942, ins) {
                dyn_hit = Some(hit);
            }
        }
        match expected_need {
            Some(need) => {
                assert_eq!(diags.len(), 1, "{asm}");
                assert!(diags[0].message.contains("VALU_WRITE_VGPR_TO_MFMA"));
                assert_eq!(dyn_hit, Some(("VALU_WRITE_VGPR_TO_MFMA", need)));
            }
            None => {
                assert!(diags.is_empty(), "{diags:?}");
                assert_eq!(dyn_hit, None);
            }
        }
    }
}

#[test]
fn enforces_cdna3_and_cdna4_mfma_raw_wait_states() {
    for (target, valu4, ab4, c4, valu8) in [
        (Target::Gfx942, 7u32, 7u32, 5u32, 11u32),
        (Target::Gfx950, 8u32, 8u32, 6u32, 12u32),
    ] {
        let cases = [
            (
                "v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0",
                "v_accvgpr_read v2, a0",
                valu4,
                "MFMA_RAW_TO_VALU",
            ),
            (
                "v_mfma_f32_16x16x16_bf16 v[4:7], v[0:1], v[0:1], 0",
                "v_mfma_f32_16x16x16_bf16 a[0:3], v[4:5], v[0:1], 0",
                ab4,
                "MFMA_RAW_TO_MFMA_AB",
            ),
            (
                "v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0",
                "v_mfma_f32_32x32x8_bf16 a[0:15], v[0:1], v[0:1], a[0:15]",
                c4,
                "MFMA_RAW_TO_MFMA_C",
            ),
            (
                "v_mfma_f32_32x32x8_bf16 a[0:15], v[0:1], v[0:1], 0",
                "v_accvgpr_read v2, a0",
                valu8,
                "MFMA_RAW_TO_VALU",
            ),
        ];
        for (prod, cons, req, rule) in cases {
            let tight = format!("{prod}\ns_nop {}\n{cons}\ns_endpgm", req - 2);
            let diags = audit_asm_hazards_for_target(&tight, target);
            assert_eq!(diags.len(), 1, "{target:?} {rule}: {diags:?}");
            assert!(
                diags[0].message.contains(rule) && diags[0].message.contains("needs 1 more"),
                "{target:?} {rule}: {}",
                diags[0].message
            );
            let clean = format!("{prod}\ns_nop {}\n{cons}\ns_endpgm", req - 1);
            assert!(
                audit_asm_hazards_for_target(&clean, target).is_empty(),
                "{target:?} {rule} should be clean with {req} states"
            );
        }
    }
}

#[test]
fn hazard_rw_tracks_returning_atomics_smem_stores_and_scmp() {
    let f = flow::flow(
        "ds_append v2\n\
         ds_add_rtn_u32 v3, v0, v1\n\
         s_store_dword s4, s[8:9], 0x0\n\
         s_cmp_eq_u32 s5, 0\n\
         s_atomic_add s6, s[8:9], 0x0 glc\n\
         s_endpgm",
    )
    .unwrap();
    let rw = |i: usize| {
        let ins = &f.instrs[i];
        asm_reg_sets(ins, lookup_op(&ins.mnemonic, ins.has_lds_mod()))
    };
    let (r0, w0, _, _) = rw(0);
    // The XML fields distinguish the return-only VDST from address and data.
    assert!(w0.intersects(&w0) && !w0.intersects(&r0));
    let (r1, w1, _, _) = rw(1);
    assert!(w1.intersects(&w1) && r1.intersects(&r1) && !w1.intersects(&r1));
    let (r2, w2, _, _) = rw(2);
    assert!(!r2.intersects(&w2), "s_store_dword must not write s4");
    assert!(!w2.intersects(&w2), "s_store_dword writes zero registers");
    let (r3, w3, _, _) = rw(3);
    assert!(!w3.intersects(&w3), "s_cmp_eq_u32 writes zero registers");
    assert!(r3.intersects(&r3), "s_cmp_eq_u32 reads s5");
    let (_, w4, _, _) = rw(4);
    assert!(w4.intersects(&w4), "glc s_atomic_add must write s6");
}

#[test]
fn barrier_advice_covers_all_writers_across_a_join() {
    let asm = "
        buffer_load_dword v0, s[4:7], 0 offen lds
        ds_write_b32 v1, v2
        s_cbranch_scc0 .Ljoin
        buffer_load_dword v3, s[4:7], 0 offen lds
        ds_write_b32 v4, v5
        .Ljoin:
        s_barrier
        s_endpgm";
    for target in [Target::Gfx942, Target::Gfx950] {
        let errors = verify_asm_waits(asm, target);
        assert_eq!(errors.len(), 2);
        assert!(errors[0].message.contains("vmcnt(0)"));
        assert!(errors[1].message.contains("lgkmcnt(0)"));
        let fixed = asm.replace("s_barrier", "s_waitcnt vmcnt(0) lgkmcnt(0)\ns_barrier");
        assert!(verify_asm_waits(&fixed, target).is_empty());
    }
}

#[test]
fn independent_verifier_catches_off_by_one_lgkmcnt() {
    let buggy = r#"
        ds_read_b64 v[36:37], v219 offset:0
        ds_read_b64 v[38:39], v219 offset:64
        ds_read_b64 v[40:41], v219 offset:128
        ds_read_b64 v[42:43], v219 offset:192
        ds_read_b64 v[44:45], v219 offset:256
        ds_read_b64 v[46:47], v219 offset:320
        ds_read_b64 v[48:49], v219 offset:384
        ds_read_b64 v[50:51], v219 offset:448
        s_waitcnt lgkmcnt(8)
        v_mfma_f32_16x16x16_bf16 a[0:3], v[36:37], v[20:21], a[0:3]
        s_endpgm
    "#;
    let diags = verify_asm_waits(buggy, Target::Gfx942);
    assert!(!diags.is_empty(), "must flag uncovered lgkmcnt(8)");
    assert_eq!(diags[0].kind, DiagKind::WaitCount);

    let fixed = buggy.replace("lgkmcnt(8)", "lgkmcnt(4)");
    let diags_ok = verify_asm_waits(&fixed, Target::Gfx942);
    assert!(
        diags_ok.is_empty(),
        "lgkmcnt(4) covers first 4 reads: {diags_ok:?}"
    );
}

#[test]
fn independent_verifier_catches_unwaited_waw_and_lds_dma_before_barrier() {
    let buggy_waw = r#"
        buffer_load_dword v44, v11, s[32:35], 0 offen
        v_lshrrev_b32 v44, 4, v0
        s_endpgm
    "#;
    let diags = verify_asm_waits(buggy_waw, Target::Gfx942);
    assert!(diags.iter().any(|d| d.message.contains("WAW")));

    let buggy_dma = r#"
        buffer_load_dwordx4 v4, s[8:11], 0 offen lds
        buffer_load_dwordx4 v5, s[8:11], 0 offen lds
        s_waitcnt vmcnt(1)
        s_barrier
        s_endpgm
    "#;
    let dma_diags = verify_asm_waits(buggy_dma, Target::Gfx942);
    assert!(dma_diags.iter().any(|d| d.message.contains("LDS DMA")));
}

#[test]
fn cdna3_4_vcc_exec_branch_interlock_and_vccz_valu_hazard() {
    let branch_ok = r#"
        v_cmp_eq_u32 vcc, 0, v0
        s_cbranch_vccz .Lskip
        v_cmpx_eq_u32 vcc, 0, v1
        s_cbranch_execz .Lskip
        .Lskip:
        s_endpgm
    "#;
    for target in [Target::Gfx942, Target::Gfx950] {
        assert!(
            audit_asm_hazards_for_target(branch_ok, target).is_empty(),
            "s_cbranch_vccz/execz is hardware-interlocked on {target:?}"
        );
    }

    let vccz_bad = r#"
        v_cmp_eq_u32 vcc, 0, v0
        v_mov_b32 v2, vccz
        s_endpgm
    "#;
    let execz_bad = r#"
        v_cmpx_eq_u32 vcc, 0, v0
        v_mov_b32 v2, execz
        s_endpgm
    "#;
    let div_fmas_bad = r#"
        v_cmp_eq_u32 vcc, 0, v0
        v_div_fmas_f32 v2, v3, v4, v5
        s_endpgm
    "#;
    for target in [Target::Gfx942, Target::Gfx950] {
        let d1 = audit_asm_hazards_for_target(vccz_bad, target);
        assert!(d1
            .iter()
            .any(|d| d.message.contains("VALU_WRITE_VCC_TO_VCCZ")
                && d.message.contains("5 more wait state")));
        let d2 = audit_asm_hazards_for_target(execz_bad, target);
        assert!(d2
            .iter()
            .any(|d| d.message.contains("VALU_WRITE_EXEC_TO_EXECZ")
                && d.message.contains("5 more wait state")));
        let d3 = audit_asm_hazards_for_target(div_fmas_bad, target);
        assert!(d3
            .iter()
            .any(|d| d.message.contains("VALU_WRITE_VCC_TO_VCCZ")));
    }
}

#[test]
fn smfmac_chains_same_accumulator_and_flags_sparse_index_raw() {
    let chain_ok = r#"
        v_smfmac_f32_16x16x64_bf16 v[20:23], v[28:31], v[32:39], v17
        v_smfmac_f32_16x16x64_bf16 v[20:23], v[28:31], v[40:47], v17
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(chain_ok, Target::Gfx950).is_empty(),
        "same-accumulator v_smfmac chaining needs 0 wait states"
    );

    let idx_raw_bad = r#"
        v_smfmac_f32_16x16x64_bf16 v[20:23], v[28:31], v[32:39], v17
        v_smfmac_f32_16x16x64_bf16 v[24:27], v[28:31], v[40:47], v20
        s_endpgm
    "#;
    let diags = audit_asm_hazards_for_target(idx_raw_bad, Target::Gfx950);
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("MFMA_RAW_TO_MFMA_AB")),
        "reading previous v_smfmac dst as sparse index must trigger MFMA_RAW_TO_MFMA_AB: {diags:?}"
    );
}

#[test]
fn flat_load_tracks_both_vmcnt_and_lgkmcnt() {
    let only_vm = r#"
        flat_load_dword v4, v[0:1]
        s_waitcnt vmcnt(0)
        v_add_u32 v5, v4, 1
        s_endpgm
    "#;
    let d_vm = verify_asm_waits(only_vm, Target::Gfx942);
    assert!(
        d_vm.iter().any(|d| d.message.contains("lgkmcnt")),
        "flat_load_dword without lgkmcnt must fail wait verification: {d_vm:?}"
    );
    let both = only_vm.replace("vmcnt(0)", "vmcnt(0) lgkmcnt(0)");
    assert!(verify_asm_waits(&both, Target::Gfx942).is_empty());

    // Rewrite must preserve lgkmcnt(0) after flat_load before a subsequent ds_write.
    let flat_then_ds = r#"
        flat_load_dword v4, v[0:1]
        s_waitcnt vmcnt(0) lgkmcnt(0)
        ds_write_b32 v2, v4
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let rw = crate::rewrite::optimize_asm_waits(flat_then_ds, Target::Gfx942).unwrap();
    crate::rewrite::equiv::verify_asm_equivalence(flat_then_ds, &rw.assembly, Target::Gfx942)
        .expect("flat_load rewrite must preserve lgkmcnt(0) and verify");
}
