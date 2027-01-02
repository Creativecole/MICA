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
fn packed_leaf_waits_follow_the_callers_own_return() {
    let asm = "s_cbranch_scc0 second
        global_load_dword v9, v1, s[4:5]
        s_getpc_b64 vcc
        s_add_i32 vcc_lo, vcc_lo, 8
        s_branch leaf
        s_waitcnt vmcnt(0)
        s_branch exit
    second:
        s_getpc_b64 vcc
        s_add_i32 vcc_lo, vcc_lo, 8
        s_branch tail
        v_mov_b32 v1, v9
        s_branch exit
    leaf:
        v_pk_mul_f32 v[2:3], v[2:3], v[2:3]
    tail:
        v_pk_mul_f32 v[4:5], v[4:5], v[4:5]
        s_setpc_b64 vcc
    exit:
        v_mov_b32 v0, v9
        s_endpgm";
    let physical = flow::flow(asm).unwrap();
    assert_eq!(physical.succs[14], [5, 10]);
    let queues = flow::wait_flow(asm).unwrap();
    assert_eq!(queues.preds[5], [4]);
    assert_eq!(queues.preds[10], [9]);
    assert!(queues.reachable.iter().all(|v| *v));
    for target in [Target::Gfx942, Target::Gfx950] {
        assert!(verify_asm_waits(asm, target).is_empty());
        for (bad, site) in [
            (asm.replace("s_waitcnt vmcnt(0)", "s_nop 0"), 15),
            (
                asm.replace("global_load_dword v9", "global_load_dword v2"),
                12,
            ),
            (
                asm.replace("global_load_dword v9", "global_load_dword v4"),
                13,
            ),
        ] {
            let errors = verify_asm_waits(&bad, target);
            assert!(
                errors
                    .iter()
                    .any(|d| d.kind == DiagKind::WaitCount && d.instr_index == Some(site)),
                "{errors:?}"
            );
        }
    }
}

#[test]
fn reject_branches_bypassing_the_saved_pc() {
    let asm = "s_cbranch_scc0 exit
        s_getpc_b64 vcc
        s_add_i32 vcc_lo, vcc_lo, 8
        s_branch leaf
        s_branch exit
    leaf:
        v_pk_mul_f32 v[2:3], v[2:3], v[2:3]
        s_setpc_b64 vcc
    exit:
        s_endpgm";
    assert!(flow::wait_flow(asm).is_ok());
    for invalid in [
        asm.replace("lo, 8", "lo, 4"),
        asm.replace("scc0 exit", "scc0 1"),
        asm.replace("scc0 exit", "scc0 2"),
        asm.replace("scc0 exit", "scc0 4"),
        asm.replace("scc0 exit", "scc0 leaf"),
        asm.replace("v_pk_mul_f32", "v_mul_f32"),
    ] {
        assert!(flow::flow(&invalid).is_err(), "{invalid}");
        assert_eq!(
            verify_asm_waits(&invalid, Target::Gfx950)[0].kind,
            DiagKind::DataflowError
        );
    }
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

#[test]
fn sc0_returning_atomic_and_flat_out_of_order_waits_are_enforced() {
    // `sc0` is the gfx942/gfx950 returning atomic modifier; reading v4 without vmcnt(0) must fail.
    let atomic_sc0 = r#"
        buffer_atomic_add v4, v0, s[4:7], 0 offen sc0
        v_add_u32 v5, v4, 1
        s_endpgm
    "#;
    assert!(
        !verify_asm_waits(atomic_sc0, Target::Gfx942).is_empty(),
        "buffer_atomic_add with sc0 must require vmcnt wait before reading returned data"
    );

    // Mixed flat_load + global_load on vmcnt: global_load does NOT order flat_load, so vmcnt(1) is unsafe.
    let mixed_flat = r#"
        flat_load_dword v4, v[0:1]
        global_load_dword v6, v[2:3], off
        s_waitcnt vmcnt(1) lgkmcnt(0)
        v_add_u32 v5, v4, 1
        s_endpgm
    "#;
    assert!(
        !verify_asm_waits(mixed_flat, Target::Gfx942).is_empty(),
        "global_load must not increment flat_load younger count"
    );

    // Unwaited flat_store before s_barrier must be flagged on lgkmcnt.
    let flat_store_bar = r#"
        flat_store_dword v[0:1], v2
        s_waitcnt vmcnt(0)
        s_barrier
        s_endpgm
    "#;
    assert!(
        verify_asm_waits(flat_store_bar, Target::Gfx942)
            .iter()
            .any(|d| d.message.contains("lgkmcnt")),
        "unwaited flat_store before s_barrier must require lgkmcnt(0)"
    );
}

#[test]
fn cdna_hazards_cover_agpr_write_mfma_waw_valu_sgpr_and_non_mfma_step() {
    // 1. v_accvgpr_write -> MFMA reading AGPR needs 2 wait states.
    let agpr_write = r#"
        v_accvgpr_write_b32 a0, v0
        v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(agpr_write, Target::Gfx942)
            .iter()
            .any(|d| d.message.contains("VALU_WRITE_AGPR_TO_MFMA")),
        "v_accvgpr_write -> MFMA must flag VALU_WRITE_AGPR_TO_MFMA"
    );

    // 2. MFMA -> non-MFMA overwriting same dest is a WAW hazard.
    let mfma_waw = r#"
        v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
        v_accvgpr_write_b32 a0, 0
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(mfma_waw, Target::Gfx942)
            .iter()
            .any(|d| d.message.contains("MFMA_WAW_TO_VALU")),
        "MFMA -> overwriting VALU must flag MFMA_WAW_TO_VALU"
    );

    // 3. VALU writes SGPR -> VMEM reads SGPR requires 5 wait states.
    let valu_sgpr_vmem = r#"
        v_readfirstlane_b32 s4, v0
        buffer_load_dword v1, v0, s[4:7], 0 offen
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(valu_sgpr_vmem, Target::Gfx942)
            .iter()
            .any(|d| d.message.contains("VALU_WRITE_SGPR_TO_VMEM")),
        "VALU writing SGPR read by VMEM must flag VALU_WRITE_SGPR_TO_VMEM"
    );

    // 4. VALU writes SGPR -> v_readlane lane_select (op 2) flags, whereas v_writelane ssrc0 (op 1) does not.
    let valu_sgpr_lane = r#"
        v_readlane_b32 s20, v17, 0
        v_writelane_b32 v14, 0, s20
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(valu_sgpr_lane, Target::Gfx942)
            .iter()
            .any(|d| d.message.contains("VALU_WRITE_SGPR_TO_READLANE")),
        "VALU writing SGPR used as lane_select must flag VALU_WRITE_SGPR_TO_READLANE"
    );
    let valu_sgpr_data = r#"
        v_readlane_b32 s20, v17, 0
        v_writelane_b32 v14, s20, 0
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(valu_sgpr_data, Target::Gfx942).is_empty(),
        "v_writelane_b32 reading VALU-written SGPR as ssrc0 (not lane_select) must not false-positive"
    );

    // 5. Intervening single v_mfma provides only 1 wait state (not 4) for non-MFMA VALU->DPP hazard.
    let valu_mfma_dpp = r#"
        v_add_u32 v0, v1, v2
        v_mfma_f32_16x16x16_f16 a[0:3], v[4:5], v[6:7], a[0:3]
        v_mov_b32_dpp v3, v0 quad_perm:[1,2,3,0]
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(valu_mfma_dpp, Target::Gfx942)
            .iter()
            .any(|d| d.message.contains("VALU_WRITE_VGPR_TO_DPP")),
        "single intervening v_mfma must provide only 1 wait state for VALU->DPP (still needs 1)"
    );
}

#[test]
fn mfma_scale_inputs_and_exec_ifelse_regalloc_are_sound() {
    use mica_ir::{Instr, Operand, Program, RegFile, Snapshot, ValId, ValueDef};

    // v_mfma_scale_f32_16x16x128_f8f6f4 destination must not alias scaleA (src 3) or scaleB (src 4).
    let prog = Program {
        name: "mfma_scale_alloc".into(),
        target: Target::Gfx950,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "a".into(),
                file: RegFile::V,
                dwords: 8,
                align: 2,
                pinned: None,
                entry_live: true,
            },
            ValueDef {
                id: ValId(1),
                name: "b".into(),
                file: RegFile::V,
                dwords: 8,
                align: 2,
                pinned: None,
                entry_live: true,
            },
            ValueDef {
                id: ValId(2),
                name: "sa".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: true,
            },
            ValueDef {
                id: ValId(3),
                name: "sb".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: true,
            },
            ValueDef {
                id: ValId(4),
                name: "dst".into(),
                file: RegFile::V,
                dwords: 4,
                align: 2,
                pinned: None,
                entry_live: false,
            },
        ],
        instrs: vec![
            Instr::op(
                "v_mfma_scale_f32_16x16x128_f8f6f4",
                vec![Operand::Virt(ValId(4))],
                vec![
                    Operand::Virt(ValId(0)),
                    Operand::Virt(ValId(1)),
                    Operand::Int(0),
                    Operand::Virt(ValId(2)),
                    Operand::Virt(ValId(3)),
                ],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let (_placed, rep) = crate::allocate_registers(&snap).unwrap();
    let dst = rep.assignments[&4];
    let sa = rep.assignments[&2];
    let sb = rep.assignments[&3];
    assert_eq!(dst % 2, 0, "4-dword VGPR must be even-aligned");
    assert!(
        !(sa >= dst && sa < dst + 4) && !(sb >= dst && sb < dst + 4),
        "scaleA ({sa}) and scaleB ({sb}) must not overlap dst v[{dst}:+4]"
    );

    // Self-aliasing a non-accumulator matrix input (dst == A) must fail with MATRIX_INPUT_OVERLAP.
    let bad_alias = Program {
        name: "mfma_self_alias".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "ab".into(),
                file: RegFile::V,
                dwords: 4,
                align: 2,
                pinned: None,
                entry_live: true,
            },
            ValueDef {
                id: ValId(1),
                name: "b".into(),
                file: RegFile::V,
                dwords: 2,
                align: 2,
                pinned: None,
                entry_live: true,
            },
        ],
        instrs: vec![
            Instr::op(
                "v_mfma_f32_16x16x16_f16",
                vec![Operand::Virt(ValId(0))],
                vec![
                    Operand::VirtSlice {
                        id: ValId(0),
                        offset: 0,
                        dwords: 2,
                    },
                    Operand::Virt(ValId(1)),
                    Operand::Int(0),
                ],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let bad_snap = Snapshot::build(bad_alias).unwrap();
    let err = crate::allocate_registers(&bad_snap).unwrap_err();
    assert!(err.message.contains("MATRIX_INPUT_OVERLAP"), "{err:?}");
}

#[test]
fn review_fixes_waitcnt_flat_store_sendmsg_and_hazards() {
    // 1. Two FLAT loads on different apertures can return out of order: vmcnt(1) is unsafe.
    let flat_pair = r#"
        flat_load_dword v4, v[0:1]
        flat_load_dword v6, v[2:3]
        s_waitcnt vmcnt(1) lgkmcnt(1)
        v_add_u32 v5, v4, 1
        s_endpgm
    "#;
    assert!(
        !verify_asm_waits(flat_pair, Target::Gfx942).is_empty(),
        "two flat_loads must not order each other on vmcnt(1)/lgkmcnt(1)"
    );

    // 2. Returning atomic + non-returning store: store must not order behind returning atomic.
    let atomic_store = r#"
        buffer_atomic_add v4, v0, s[4:7], 0 offen glc
        buffer_store_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(1)
        v_add_u32 v5, v4, 1
        s_endpgm
    "#;
    assert!(
        !verify_asm_waits(atomic_store, Target::Gfx942).is_empty(),
        "non-returning buffer_store must not increment younger count of returning atomic"
    );

    // 3. s_sendmsg is unordered on LGKM: ds_read after s_sendmsg cannot drain s_sendmsg via lgkmcnt(1)
    // and s_sendmsg after ds_read cannot drain ds_read via lgkmcnt(1).
    let ds_sendmsg = r#"
        ds_read_b32 v4, v0
        s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
        s_waitcnt lgkmcnt(1)
        v_add_u32 v5, v4, 1
        s_endpgm
    "#;
    assert!(
        !verify_asm_waits(ds_sendmsg, Target::Gfx942).is_empty(),
        "s_sendmsg must not order ds_read on lgkmcnt"
    );

    // 4. Exact MFMA XDL stall timing: MFMA_4(a0); MFMA_8(a4); v_accvgpr_read(a0) has elapsed=4 (deficit=3),
    // NOT 8 (which would falsely pass)! Same for MFMA_4(a0); 3x v_mov; MFMA_4(a4); v_accvgpr_read(a0).
    let mfma_4_8 = r#"
        v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
        v_mfma_f32_32x32x8_f16 a[16:31], v[0:1], v[2:3], a[16:31]
        v_accvgpr_read_b32 v8, a0
        s_endpgm
    "#;
    let d48 = audit_asm_hazards_for_target(mfma_4_8, Target::Gfx942);
    assert!(
        d48.iter()
            .any(|d| d.message.contains("MFMA_RAW_TO_VALU") && d.message.contains("3 more wait")),
        "MFMA_4 -> MFMA_8 -> read must need 3 more wait states, got: {d48:?}"
    );
    let mfma_gap = r#"
        v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mfma_f32_16x16x16_f16 a[4:7], v[0:1], v[2:3], a[4:7]
        v_accvgpr_read_b32 v8, a0
        s_endpgm
    "#;
    let dgap = audit_asm_hazards_for_target(mfma_gap, Target::Gfx942);
    assert!(
        dgap.iter()
            .any(|d| d.message.contains("MFMA_RAW_TO_VALU") && d.message.contains("3 more wait")),
        "MFMA_4 + 3x v_mov + MFMA_4 -> read must need 3 more wait states, got: {dgap:?}"
    );
    // DynamicHazards must match static audit on the same sequence.
    let parsed = mica_isa::parse_asm(mfma_4_8).unwrap();
    let mut dyn_h = crate::hazards::DynamicHazards::default();
    let mut dyn_hits = Vec::new();
    for item in parsed {
        if let mica_isa::AsmItem::Instruction(ins) = item {
            if let Some(hit) = dyn_h.issue(Target::Gfx942, &ins) {
                dyn_hits.push(hit);
            }
        }
    }
    assert_eq!(dyn_hits, vec![("MFMA_RAW_TO_VALU", 3)]);

    // 5. v_mfma_f32 -> v_smfmac on same accumulator is NOT a valid C-chain; partial-overlap MFMA WAW is flagged;
    // s_barrier does NOT clear pending MFMA pipeline hazards.
    let cross_chain = r#"
        v_mfma_f32_16x16x16_bf16 v[20:23], v[0:1], v[2:3], v[20:23]
        v_smfmac_f32_16x16x64_bf16 v[20:23], v[4:7], v[8:15], v17
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(cross_chain, Target::Gfx950)
            .iter()
            .any(|d| d.message.contains("MFMA_RAW_TO_MFMA_C")
                || d.message.contains("MFMA_WAW_TO_MFMA")),
        "v_mfma -> v_smfmac must not bypass C-chain/WAW check"
    );
    let bar_mfma = r#"
        v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
        s_barrier
        v_accvgpr_read_b32 v8, a0
        s_endpgm
    "#;
    assert!(
        audit_asm_hazards_for_target(bar_mfma, Target::Gfx942)
            .iter()
            .any(|d| d.message.contains("MFMA_RAW_TO_VALU")),
        "s_barrier must not clear in-flight MFMA pipeline hazard"
    );

    // 6. CDNA2+ unified VGPR/AGPR: v_accvgpr_write -> v_accvgpr_read needs 0 wait states (MFMA still needs 2).
    // s_setreg MODE(fp_round) -> VALU needs 0 wait states; same-hwreg s_setreg/s_getreg & MODE.vskip -> VALU need 2.
    let agpr_read = "v_accvgpr_write_b32 a0, v0\nv_accvgpr_read_b32 v1, a0\ns_endpgm\n";
    assert!(
        audit_asm_hazards_for_target(agpr_read, Target::Gfx942).is_empty(),
        "v_accvgpr_write -> v_accvgpr_read needs 0 wait states on CDNA2+"
    );
    let setreg_pair =
        "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 0\ns_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 1\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(setreg_pair, Target::Gfx942)
        .iter()
        .any(|d| d.message.contains("SETREG_TO_USE")));
    let setreg_mode_valu =
        "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 0\nv_fma_f32 v0, v1, v2, v3\ns_endpgm\n";
    assert!(
        audit_asm_hazards_for_target(setreg_mode_valu, Target::Gfx942).is_empty(),
        "s_setreg MODE fp_round -> VALU needs 0 wait states on CDNA3/4"
    );
    let setreg_diff =
        "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 0\ns_getreg_b32 s4, hwreg(HW_REG_STATUS, 0, 2)\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(setreg_diff, Target::Gfx942).is_empty());
    let setreg_vskip =
        "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 20, 1), 1\nv_add_f32 v0, v1, v2\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(setreg_vskip, Target::Gfx942)
        .iter()
        .any(|d| d.message.contains("SETREG_TO_USE")));
    let setvskip_pred = "s_setvskip s20, 0\ns_setvskip 0, 0\ns_setvskip s20, 0\ns_endpgm\n";
    assert!(
        audit_asm_hazards_for_target(setvskip_pred, Target::Gfx942).is_empty(),
        "dedicated s_setvskip predication needs 0 wait states"
    );

    // 7. CDNA3/4 VALU transcendental forwarding, wide-store WAR, and v_cmpx EXEC hazards.
    let trans_bad = "v_rcp_f32 v1, v0\nv_mul_f32 v2, v1, v0\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(trans_bad, Target::Gfx942)
        .iter()
        .any(|d| d.message.contains("VALU_TRANS_TO_VALU")));
    let trans_ok = "v_rcp_f32 v1, v0\ns_mov_b32 s4, 1\nv_mul_f32 v2, v1, v0\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(trans_ok, Target::Gfx942).is_empty());
    let trans_to_trans = "v_rcp_f32 v1, v0\nv_rsq_f32 v2, v1\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(trans_to_trans, Target::Gfx942).is_empty());
    let wide_imm_war =
        "buffer_store_dwordx4 v[4:7], v0, s[0:3], 0 offen\nv_mov_b32 v4, 0\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(wide_imm_war, Target::Gfx942)
        .iter()
        .any(|d| d.message.contains("VMEM_WIDE_STORE_WAR") && d.message.contains("2 more wait")));
    let wide_sgpr_ok =
        "buffer_store_dwordx4 v[4:7], v0, s[0:3], s4 offen\nv_mov_b32 v4, 0\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(wide_sgpr_ok, Target::Gfx942).is_empty());
    let global_wide_war = "global_store_dwordx4 v[0:1], v[4:7], off\nv_mov_b32 v6, 0\ns_endpgm\n";
    assert!(
        audit_asm_hazards_for_target(global_wide_war, Target::Gfx950)
            .iter()
            .any(|d| d.message.contains("VMEM_WIDE_STORE_WAR"))
    );
    let cmpx_lane = "v_cmpx_eq_u32 vcc, v0, v1\nv_readlane_b32 s4, v2, 0\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(cmpx_lane, Target::Gfx942)
        .iter()
        .any(|d| d.message.contains("VALU_WRITE_EXEC_TO_LANE")));
    let cmpx_exec = "v_cmpx_eq_u32 vcc, v0, v1\nv_add_u32 v2, exec_lo, v0\ns_endpgm\n";
    assert!(audit_asm_hazards_for_target(cmpx_exec, Target::Gfx942)
        .iter()
        .any(|d| d.message.contains("VALU_WRITE_EXEC_TO_VALU")));

    // 8. checks.rs paired() accepts s_mul_hi_u32 preceding s_mul_i32.
    let hi_before_lo = r#"
        s_mul_hi_u32 s62, s5, s72
        s_mul_i32 s61, s5, s72
        s_add_u32 s24, s61, s24
        s_addc_u32 s25, s62, s25
        s_endpgm
    "#;
    assert!(
        crate::checks::audit_asm_static(
            hi_before_lo,
            Target::Gfx942,
            crate::StaticAuditOptions::default()
        )
        .is_empty(),
        "s_mul_hi_u32 before s_mul_i32 must be recognized as a valid 64-bit product pair"
    );
}
