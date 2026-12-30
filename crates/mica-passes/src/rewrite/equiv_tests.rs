use mica_isa::Target;

use super::equiv::verify_asm_equivalence;

#[test]
fn preserves_original_double_buffer_overlap_but_rejects_dropped_drain() {
    let double_buf = r#"
        buffer_load_dwordx4 v4, s[8:11], 0 offen lds
        s_waitcnt vmcnt(0)
        s_barrier
        .Lloop:
        buffer_load_dwordx4 v5, s[8:11], 0 offen lds
        ds_read_b32 v2, v0
        s_waitcnt vmcnt(0) lgkmcnt(0)
        s_barrier
        s_sub_u32 s12, s12, 1
        s_cmp_lg_u32 s12, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    let rep = verify_asm_equivalence(double_buf, double_buf, Target::Gfx942)
        .expect("double-buffered overlap already in original should be accepted");
    assert!(rep.verified);

    let drained_dma = r#"
        buffer_load_dwordx4 v4, s[8:11], 0 offen lds
        s_waitcnt vmcnt(0)
        ds_read_b32 v2, v0
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let dropped_dma = r#"
        buffer_load_dwordx4 v4, s[8:11], 0 offen lds
        ds_read_b32 v2, v0
        s_waitcnt vmcnt(0) lgkmcnt(0)
        s_endpgm
    "#;
    let err = verify_asm_equivalence(drained_dma, dropped_dma, Target::Gfx942)
        .expect_err("dropping vmcnt(0) before ds_read must fail");
    assert!(err.contains("VMEM-to-LDS DMA"), "unexpected error: {err}");

    let drained_ds = r#"
        ds_write_b32 v0, v1
        s_waitcnt lgkmcnt(0)
        ds_read_b32 v2, v0
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let dropped_ds = r#"
        ds_write_b32 v0, v1
        ds_read_b32 v2, v0
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let err2 = verify_asm_equivalence(drained_ds, dropped_ds, Target::Gfx942)
        .expect_err("dropping lgkmcnt(0) before ds_read must fail");
    assert!(err2.contains("ds_write"), "unexpected error: {err2}");
}

#[test]
fn rejects_dropped_vmem_store_drain_before_load_or_barrier() {
    let drained_store = r#"
        buffer_store_dword v1, v0, s[8:11], 0 offen
        s_waitcnt vmcnt(0)
        buffer_load_dword v2, v0, s[8:11], 0 offen
        s_waitcnt vmcnt(0)
        s_endpgm
    "#;
    let dropped_store = r#"
        buffer_store_dword v1, v0, s[8:11], 0 offen
        buffer_load_dword v2, v0, s[8:11], 0 offen
        s_waitcnt vmcnt(0)
        s_endpgm
    "#;
    let err = verify_asm_equivalence(drained_store, dropped_store, Target::Gfx942)
        .expect_err("dropping vmcnt(0) between store and load must fail");
    assert!(err.contains("store"), "unexpected error: {err}");
}

#[test]
fn rejects_dropped_war_and_cross_queue_lds_waw_drains() {
    let lds_war_orig = r#"
        ds_read_b32 v2, v0
        s_waitcnt lgkmcnt(0)
        ds_write_b32 v0, v1
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let lds_war_bad = r#"
        ds_read_b32 v2, v0
        ds_write_b32 v0, v1
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let err = verify_asm_equivalence(lds_war_orig, lds_war_bad, Target::Gfx942)
        .expect_err("dropping lgkmcnt(0) between ds_read and ds_write must fail");
    assert!(err.contains("ds_read"), "unexpected error: {err}");

    let vm_war_orig = r#"
        buffer_load_dword v2, v0, s[8:11], 0 offen
        s_waitcnt vmcnt(0)
        .Lnext:
        buffer_store_dword v1, v0, s[8:11], 0 offen
        s_waitcnt vmcnt(0)
        s_endpgm
    "#;
    let vm_war_bad = r#"
        buffer_load_dword v2, v0, s[8:11], 0 offen
        .Lnext:
        buffer_store_dword v1, v0, s[8:11], 0 offen
        s_waitcnt vmcnt(0)
        s_endpgm
    "#;
    let err2 = verify_asm_equivalence(vm_war_orig, vm_war_bad, Target::Gfx942)
        .expect_err("dropping vmcnt(0) between buffer_load and buffer_store must fail");
    assert!(err2.contains("prior load"), "unexpected error: {err2}");

    let lds_waw_orig = r#"
        ds_write_b32 v0, v1
        s_waitcnt lgkmcnt(0)
        buffer_load_dword v4, s[8:11], 0 offen lds
        s_waitcnt vmcnt(0)
        s_endpgm
    "#;
    let lds_waw_bad = r#"
        ds_write_b32 v0, v1
        buffer_load_dword v4, s[8:11], 0 offen lds
        s_waitcnt vmcnt(0) lgkmcnt(0)
        s_endpgm
    "#;
    let err3 = verify_asm_equivalence(lds_waw_orig, lds_waw_bad, Target::Gfx942)
        .expect_err("dropping lgkmcnt(0) between ds_write and LDS DMA must fail");
    assert!(err3.contains("ds_write"), "unexpected error: {err3}");
}

#[test]
fn wait_only_label_block_does_not_leak_drain_to_other_predecessors() {
    let orig = r#"
        ds_write_b32 v0, v1
        s_waitcnt lgkmcnt(0)
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Ljoin
        .Ldrain:
        s_waitcnt lgkmcnt(0)
        .Ljoin:
        ds_read_b32 v2, v0
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let leaked_bad = r#"
        ds_write_b32 v0, v1
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Ljoin
        .Ldrain:
        s_waitcnt lgkmcnt(0)
        .Ljoin:
        ds_read_b32 v2, v0
        s_waitcnt lgkmcnt(0)
        s_endpgm
    "#;
    let err = verify_asm_equivalence(orig, leaked_bad, Target::Gfx942)
        .expect_err("wait-only block must not mask undrained branch arm");
    assert!(err.contains("ds_write"), "unexpected error: {err}");
}

#[test]
fn validates_sunk_wait_after_conditional_branch() {
    let before_branch = r#"
        buffer_load_dword v2, v0, s[8:11], 0 offen
        s_cmp_eq_u32 s4, 0
        s_waitcnt vmcnt(0)
        s_cbranch_scc1 .Lskip
        v_add_f32 v3, v2, v1
        s_branch .Ldone
        .Lskip:
        v_mov_b32 v3, v1
        .Ldone:
        s_endpgm
    "#;
    let sunk_valid = r#"
        buffer_load_dword v2, v0, s[8:11], 0 offen
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Lskip
        s_waitcnt vmcnt(0)
        v_add_f32 v3, v2, v1
        s_branch .Ldone
        .Lskip:
        v_mov_b32 v3, v1
        .Ldone:
        s_endpgm
    "#;
    let sunk_invalid = r#"
        buffer_load_dword v2, v0, s[8:11], 0 offen
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Lskip
        v_add_f32 v3, v2, v1
        s_branch .Ldone
        .Lskip:
        s_waitcnt vmcnt(0)
        v_mov_b32 v3, v1
        .Ldone:
        s_endpgm
    "#;
    let rep = verify_asm_equivalence(before_branch, sunk_valid, Target::Gfx942)
        .expect("moving wait into the sole consuming branch arm must verify");
    assert!(rep.verified);
    assert!(
        verify_asm_equivalence(before_branch, sunk_invalid, Target::Gfx942).is_err(),
        "moving wait into the non-consuming arm must fail wait verification"
    );
}

#[test]
fn cross_block_licm_superblock_and_branch_sink_roundtrip() {
    let licm_orig = r#"
        s_mov_b32 s8, 4
        s_mov_b32 s9, 100
        .Lloop:
        v_lshlrev_b32 v5, 2, v0
        v_add_u32 v6, s9, v5
        buffer_load_dword v7, v6, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    let opt = crate::rewrite::optimize_binary_asm(licm_orig, Target::Gfx942).unwrap();
    assert!(
        opt.stats.licm_ops_hoisted >= 2,
        "expected chained LICM hoist, got {:?}",
        opt.stats
    );
    let rep = verify_asm_equivalence(licm_orig, &opt.assembly, Target::Gfx942)
        .expect("chained LICM rewrite must verify independently");
    assert!(rep.cross_block_moves >= 2);
    assert_eq!(rep.scope, "cfg+dependency-dag+cross-block+audit");

    let superblock_orig = r#"
        v_add_u32 v1, v0, 1
        .Lfall:
        buffer_load_dword v2, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        v_add_u32 v3, v2, v1
        s_endpgm
    "#;
    let sb_opt = crate::rewrite::optimize_binary_asm(superblock_orig, Target::Gfx942).unwrap();
    verify_asm_equivalence(superblock_orig, &sb_opt.assembly, Target::Gfx942)
        .expect("linear superblock schedule across fallthrough label must verify");

    let sink_orig = r#"
        v_add_u32 v3, v0, 7
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Lcold
        v_add_u32 v4, v3, 1
        s_branch .Ldone
        .Lcold:
        v_mov_b32 v4, v0
        .Ldone:
        s_endpgm
    "#;
    let sink_opt = crate::rewrite::optimize_binary_asm(sink_orig, Target::Gfx942).unwrap();
    assert!(sink_opt.stats.cross_block_ops_moved >= 1);
    let srep = verify_asm_equivalence(sink_orig, &sink_opt.assembly, Target::Gfx942)
        .expect("branch sink into sole consuming arm must verify");
    assert!(srep.cross_block_moves >= 1);
}

#[test]
fn cross_block_verifier_rejects_illegal_moves() {
    // 1. Hoisting a loop-variant op (reads s8 modified inside loop).
    let loop_var_orig = r#"
        s_mov_b32 s8, 4
        .Lloop:
        v_add_u32 v5, s8, v0
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    let loop_var_bad = r#"
        s_mov_b32 s8, 4
        v_add_u32 v5, s8, v0
        .Lloop:
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(loop_var_orig, loop_var_bad, Target::Gfx942).is_err());

    // 2. Hoisting a memory load out of a loop.
    let mem_orig = r#"
        s_mov_b32 s8, 4
        .Lloop:
        buffer_load_dword v5, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    let mem_bad = r#"
        s_mov_b32 s8, 4
        buffer_load_dword v5, v0, s[4:7], 0 offen
        .Lloop:
        s_waitcnt vmcnt(0)
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(mem_orig, mem_bad, Target::Gfx942).is_err());

    // 3. Hoisting an op whose dst is live-in / read before def in the loop.
    let livein_orig = r#"
        s_mov_b32 s8, 4
        v_mov_b32 v5, 1
        .Lloop:
        v_add_u32 v6, v5, v0
        v_mov_b32 v5, 2
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    let livein_bad = r#"
        s_mov_b32 s8, 4
        v_mov_b32 v5, 1
        v_mov_b32 v5, 2
        .Lloop:
        v_add_u32 v6, v5, v0
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(livein_orig, livein_bad, Target::Gfx942).is_err());

    // 4. Sinking an op whose dst IS live on the sibling arm.
    let sink_orig = r#"
        v_add_u32 v3, v0, 7
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Lcold
        v_add_u32 v4, v3, 1
        s_branch .Ldone
        .Lcold:
        v_add_u32 v4, v3, 2
        .Ldone:
        s_endpgm
    "#;
    let sink_bad = r#"
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Lcold
        v_add_u32 v3, v0, 7
        v_add_u32 v4, v3, 1
        s_branch .Ldone
        .Lcold:
        v_add_u32 v4, v3, 2
        .Ldone:
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(sink_orig, sink_bad, Target::Gfx942).is_err());

    // 5. Moving an op across a barrier.
    let bar_orig = r#"
        v_add_u32 v3, v0, 7
        s_barrier
        v_add_u32 v4, v3, 1
        s_endpgm
    "#;
    let bar_bad = r#"
        s_barrier
        v_add_u32 v3, v0, 7
        v_add_u32 v4, v3, 1
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(bar_orig, bar_bad, Target::Gfx942).is_err());

    // 6. Hoisting across an opaque s_waitcnt expcnt(0) fence.
    let fence_orig = r#"
        s_mov_b32 s8, 4
        .Lloop:
        s_waitcnt expcnt(0)
        v_add_u32 v5, v0, 3
        v_add_u32 v6, v5, 1
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    let fence_bad = r#"
        s_mov_b32 s8, 4
        v_add_u32 v5, v0, 3
        .Lloop:
        s_waitcnt expcnt(0)
        v_add_u32 v6, v5, 1
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(fence_orig, fence_bad, Target::Gfx942).is_err());

    // 7. Hoisting into a barrier-ending preheader.
    let bar_pre_orig = r#"
        s_mov_b32 s8, 4
        s_barrier
        .Lloop:
        v_add_u32 v5, v0, 3
        v_add_u32 v6, v5, 1
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    let bar_pre_bad = r#"
        s_mov_b32 s8, 4
        v_add_u32 v5, v0, 3
        s_barrier
        .Lloop:
        v_add_u32 v6, v5, 1
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .Lloop
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(bar_pre_orig, bar_pre_bad, Target::Gfx942).is_err());
}

#[test]
fn cross_block_verifier_tracks_sink_and_move_in_same_block() {
    // `.Larm` receives sunk `v3` at index 0 and sinks its own pure op `v9` into `.Ldeep`,
    // exercising `adj_orig` insertion and removal across the same block.
    let orig = r#"
        v_add_u32 v3, v0, 7
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Lskip
        .Larm:
        v_add_u32 v9, v1, 2
        v_add_u32 v4, v3, 1
        s_cmp_eq_u32 s5, 0
        s_cbranch_scc1 .Ldeep
        s_branch .Ldone
        .Ldeep:
        v_add_u32 v10, v9, 4
        s_branch .Ldone
        .Lskip:
        v_mov_b32 v4, 0
        .Ldone:
        s_endpgm
    "#;
    let cand = r#"
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Lskip
        .Larm:
        v_add_u32 v3, v0, 7
        v_add_u32 v4, v3, 1
        s_cmp_eq_u32 s5, 0
        s_cbranch_scc1 .Ldeep
        s_branch .Ldone
        .Ldeep:
        v_add_u32 v9, v1, 2
        v_add_u32 v10, v9, 4
        s_branch .Ldone
        .Lskip:
        v_mov_b32 v4, 0
        .Ldone:
        s_endpgm
    "#;
    let rep = verify_asm_equivalence(orig, cand, Target::Gfx942).expect("sink+sink in same block");
    assert!(rep.verified);
    assert_eq!(rep.cross_block_moves, 2);
    assert_eq!(rep.scope, "cfg+dependency-dag+cross-block+audit");
}

#[test]
fn cross_block_verifier_handles_multi_hop_branch_sink() {
    let orig = r#"
        v_mul_f32 v3, v0, s4
        s_cmp_eq_u32 s5, 0
        s_cbranch_scc1 .Lexit
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc1 .Lexit
        v_add_f32 v7, v3, v1
        s_branch .Ldone
        .Lexit:
        v_mov_b32 v7, 0
        .Ldone:
        s_endpgm
    "#;
    let cand_ok = r#"
        s_cmp_eq_u32 s5, 0
        s_cbranch_scc1 .Lexit
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc1 .Lexit
        v_mul_f32 v3, v0, s4
        v_add_f32 v7, v3, v1
        s_branch .Ldone
        .Lexit:
        v_mov_b32 v7, 0
        .Ldone:
        s_endpgm
    "#;
    let rep = verify_asm_equivalence(orig, cand_ok, Target::Gfx942).expect("2-hop sink");
    assert!(rep.verified);
    assert_eq!(rep.cross_block_moves, 1);

    // Negative: v3 is live on the intermediate branch's sibling exit.
    let orig_live = r#"
        v_mul_f32 v3, v0, s4
        s_cmp_eq_u32 s5, 0
        s_cbranch_scc1 .Lexit1
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc1 .Lexit2
        v_add_f32 v7, v3, v1
        s_branch .Ldone
        .Lexit1:
        v_mov_b32 v7, 0
        s_branch .Ldone
        .Lexit2:
        v_mov_b32 v7, v3
        .Ldone:
        s_endpgm
    "#;
    let cand_bad = r#"
        s_cmp_eq_u32 s5, 0
        s_cbranch_scc1 .Lexit1
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc1 .Lexit2
        v_mul_f32 v3, v0, s4
        v_add_f32 v7, v3, v1
        s_branch .Ldone
        .Lexit1:
        v_mov_b32 v7, 0
        s_branch .Ldone
        .Lexit2:
        v_mov_b32 v7, v3
        .Ldone:
        s_endpgm
    "#;
    assert!(verify_asm_equivalence(orig_live, cand_bad, Target::Gfx942).is_err());
}

#[test]
fn sink_needs_an_overwrite_of_all_original_lanes_on_every_path() {
    for target in [Target::Gfx942, Target::Gfx950] {
        for other in [
            "s_mov_b32 exec_lo, 1\nv_mov_b32 v2, 9\ns_mov_b64 exec, -1",
            "s_and_saveexec_b64 s[8:9], 1\nv_mov_b32 v2, 9\ns_mov_b64 exec, s[8:9]",
            "s_mov_b64 exec, 1\ns_branch .Lwrite\n.Lwrite:\nv_mov_b32 v2, 9\ns_mov_b64 exec, -1",
            "s_cbranch_scc0 .Lwrite\ns_mov_b64 exec, 1\n.Lwrite:\nv_mov_b32 v2, 9\ns_mov_b64 exec, -1",
            ".Lagain:\ns_mov_b64 exec, 1\nv_mov_b32 v2, 9\ns_cbranch_scc0 .Lagain\ns_mov_b64 exec, -1",
            "v_writelane_b32 v2, 9, 1",
        ] {
            let asm = format!(
                "s_cmp_eq_u32 s4, 0\nv_mov_b32 v2, 7\ns_cbranch_scc1 .Lother\n\
                 v_add_u32 v2, 1, v2\ns_branch .Ljoin\n.Lother:\n{other}\n\
                 .Ljoin:\nv_add_u32 v3, 1, v2\ns_endpgm"
            );
            let bad = asm.replace(
                "v_mov_b32 v2, 7\ns_cbranch_scc1 .Lother",
                "s_cbranch_scc1 .Lother\nv_mov_b32 v2, 7",
            );
            let opt = crate::rewrite::optimize_binary_asm(&asm, target).unwrap();
            assert_eq!(opt.stats.cross_block_ops_moved, 0, "{other}");
            let err = verify_asm_equivalence(&asm, &bad, target).unwrap_err();
            assert!(err.contains("illegal cross-block move"), "{other}: {err}");
        }
    }
}

#[test]
fn sink_requires_a_reviewed_operation_and_a_numbered_destination() {
    for (producer, consumer) in [
        ("v_readfirstlane_b32 s6, v0", "s_mov_b32 s7, s6"),
        ("s_mov_b32 s6, exec_lo", "s_mov_b32 s7, s6"),
        ("v_exp_f32 v2, v0", "v_mov_b32 v3, v2"),
        ("v_writelane_b32 v2, 7, 0", "v_mov_b32 v3, v2"),
    ] {
        let orig = format!("{producer}\ns_cbranch_scc1 .Lend\n{consumer}\n.Lend:\ns_endpgm");
        let bad = format!("s_cbranch_scc1 .Lend\n{producer}\n{consumer}\n.Lend:\ns_endpgm");
        let opt = crate::rewrite::optimize_binary_asm(&orig, Target::Gfx942).unwrap();
        assert_eq!(opt.stats.cross_block_ops_moved, 0, "{producer}");
        assert!(verify_asm_equivalence(&orig, &bad, Target::Gfx942).is_err());
    }
}

#[test]
fn dep_and_independent_verifier_agree_across_cdna_isa_tables() {
    use mica_isa::{
        asm::{ParsedInstruction, ParsedOperand, RegFile},
        known_isa_mnemonics, lookup_isa_operand_dirs, parse_asm, AsmItem,
    };

    // 1. Concrete parsed forms covering implicit/explicit SCC, VCC, EXEC, M0, carry, swap, and fences.
    let samples = [
        "s_abs_i32 s4, s5",
        "s_bfe_u32 s4, s5, s6",
        "s_bcnt1_i32_b32 s4, s5",
        "s_not_b32 s4, s5",
        "s_orn2_saveexec_b64 s[8:9], s[10:11]",
        "s_nand_saveexec_b64 s[8:9], s[10:11]",
        "s_nor_saveexec_b64 s[8:9], s[10:11]",
        "s_xnor_saveexec_b64 s[8:9], s[10:11]",
        "s_andn1_wrexec_b64 s[8:9], s[10:11]",
        "s_andn2_wrexec_b64 s[8:9], s[10:11]",
        "v_add_co_u32 v2, v0, v1",
        "v_sub_co_u32 v2, v0, v1",
        "v_subrev_co_u32 v2, v0, v1",
        "v_addc_co_u32 v2, v0, v1",
        "v_subb_co_u32 v2, v0, v1",
        "v_subbrev_co_u32 v2, v0, v1",
        "v_add_co_u32_e64 v2, s[4:5], v0, v1",
        "v_subrev_co_u32_e64 v2, s[4:5], v0, v1",
        "v_addc_co_u32_e64 v2, s[4:5], v0, v1, s[6:7]",
        "v_subbrev_co_u32_e64 v2, s[4:5], v0, v1, s[6:7]",
        "v_add_co_u32_e32 v2, vcc, v0, v1",
        "v_subrev_co_u32_e32 v2, vcc, v0, v1",
        "v_addc_co_u32_e32 v2, vcc, v0, v1, vcc",
        "v_subbrev_co_u32_e32 v2, vcc, v0, v1, vcc",
        "v_cndmask_b32 v2, v0, v1",
        "v_cndmask_b32_e32 v2, v0, v1, vcc",
        "v_swap_b32 v2, v3",
        "buffer_inv",
        "buffer_wbl2",
        "s_dcache_wb",
        "s_atc_probe 0, s[4:5], 0",
        "ds_gws_barrier v0 offset:0",
    ];
    for target in [Target::Gfx942, Target::Gfx950] {
        for line in samples {
            let items = parse_asm(line).unwrap();
            let AsmItem::Instruction(ins) = &items[0] else {
                unreachable!();
            };
            let opt_rw = crate::rewrite::dep::full_rw(ins);
            let ind_rw = crate::rewrite::equiv_indep::indep_rw(ins, target);
            assert_eq!(
                (opt_rw.spec_reads, opt_rw.spec_writes, opt_rw.is_fence),
                (ind_rw.spec_reads, ind_rw.spec_writes, ind_rw.is_fence),
                "{target:?} {line}: opt={opt_rw:?} vs ind={ind_rw:?}"
            );
            for r in &opt_rw.reads {
                assert!(
                    ind_rw.reads.has(r.file, r.idx),
                    "{target:?} {line}: opt read {r:?} missing from indep"
                );
            }
            for w in &opt_rw.writes {
                assert!(
                    ind_rw.writes.has(w.file, w.idx),
                    "{target:?} {line}: opt write {w:?} missing from indep"
                );
            }
        }

        // Exercise all XML encodings, including instructions where a modifier changes operand roles.
        use mica_isa::asm::ParsedMod;
        let mut checked = 0usize;
        let mut mismatches = Vec::new();
        for mnem in known_isa_mnemonics(target) {
            for op_count in (0..=8).filter(|&c| lookup_isa_operand_dirs(target, mnem, c).is_some())
            {
                let file = if mnem.starts_with("s_") {
                    RegFile::S
                } else {
                    RegFile::V
                };
                let mut ins = ParsedInstruction {
                    mnemonic: mnem.to_owned(),
                    operands: (0..op_count)
                        .map(|i| ParsedOperand::Reg {
                            file,
                            start: i as u16 * 4,
                            count: 1,
                        })
                        .collect(),
                    mods: vec![],
                    op_neg: 0,
                    op_abs: 0,
                    op_sext: 0,
                    byte_offset: None,
                    text: mnem.to_owned(),
                    line: 1,
                };
                // SOPK SETREG writes the HWREG field, which is not a GPR.
                if mnem.starts_with("s_setreg_") {
                    ins.operands[0] = ParsedOperand::Named("hwreg".into());
                }
                let mut variants = vec![""];
                if mnem.contains("_atomic_") {
                    variants.push("glc");
                }
                if mnem.starts_with("buffer_load_") || mnem.starts_with("global_load_") {
                    variants.push("lds");
                }
                for modifier in variants {
                    ins.mods.clear();
                    if !modifier.is_empty() {
                        ins.mods.push(ParsedMod::Flag(modifier.into()));
                    }
                    let opt = crate::rewrite::dep::full_rw(&ins);
                    let ind = crate::rewrite::equiv_indep::indep_rw(&ins, target);
                    assert_eq!(
                        (opt.spec_reads, opt.spec_writes, opt.is_fence),
                        (ind.spec_reads, ind.spec_writes, ind.is_fence),
                        "{target:?} {mnem}/{op_count} {modifier}"
                    );
                    for i in 0..op_count {
                        let idx = i as u16 * 4;
                        let got = (
                            opt.reads.iter().any(|r| r.idx == idx),
                            opt.writes.iter().any(|r| r.idx == idx),
                        );
                        let want = (ind.reads.has(file, idx), ind.writes.has(file, idx));
                        if got != want {
                            mismatches.push(format!(
                                "{mnem}/{op_count} {modifier} op{i}: {got:?}/{want:?}"
                            ));
                        }
                    }
                    checked += 1;
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "{target:?}: {} discrepancies\n{}",
            mismatches.len(),
            mismatches.join("\n")
        );
        assert!(
            checked > 1000,
            "expected >1000 XML mnemonics, got {checked}"
        );
    }
}

#[test]
fn repeated_instructions_keep_occurrence_order_and_dependency_checks() {
    let original = "v_mov_b32 v1, 1\nv_mov_b32 v2, 2\nv_mov_b32 v1, 1\ns_endpgm";
    let reordered = "v_mov_b32 v2, 2\nv_mov_b32 v1, 1\nv_mov_b32 v1, 1\ns_endpgm";
    let report = verify_asm_equivalence(original, reordered, Target::Gfx942).unwrap();
    assert_eq!(report.reordered_ops, 2);
    let same = verify_asm_equivalence(original, original, Target::Gfx942).unwrap();
    assert_eq!(same.dep_edges_checked, report.dep_edges_checked);
    assert!(same.dep_edges_checked > 0);
    let wrong = reordered.replacen("v2, 2", "v1, 1", 1);
    assert!(verify_asm_equivalence(original, &wrong, Target::Gfx942).is_err());
}

#[test]
fn large_pair_checks_both_sides_and_reports_original_errors_first() {
    let padding = "s_nop 0\n".repeat(8192);
    let load = "ds_read_b32 v1, v0";
    let use_value = "v_add_f32 v2, v1, v1\ns_endpgm";
    let good = format!("{padding}{load}\ns_waitcnt lgkmcnt(0)\n{use_value}");
    let bad = format!("{padding}{load}\n{use_value}");
    let verify = |a: &str, b: &str| verify_asm_equivalence(a, b, Target::Gfx950);
    assert_eq!(verify(&good, &good).unwrap().nops_after, 8192);
    assert!(verify(&good, &bad)
        .unwrap_err()
        .starts_with("candidate wait"));
    assert!(verify(&bad, &bad).unwrap_err().starts_with("original wait"));
}

#[test]
fn verification_retains_consecutive_labels_and_wait_only_arms_after_audit() {
    let original = "s_cbranch_scc0 join\nfirst:\nsecond:\ns_waitcnt vmcnt(0)\njoin:\ns_endpgm";
    for prefix in [String::new(), "s_nop 0\n".repeat(8192)] {
        let body = format!("{prefix}{original}");
        let report = verify_asm_equivalence(&body, &body, Target::Gfx942).unwrap();
        assert_eq!(report.blocks_checked, 4);
        assert_eq!(report.waits_before, 1);
        let missing = body.replace("second:\n", "");
        assert!(verify_asm_equivalence(&body, &missing, Target::Gfx942)
            .unwrap_err()
            .contains("block count mismatch"));
        let redirected = body.replace("s_cbranch_scc0 join", "s_cbranch_scc0 first");
        assert!(verify_asm_equivalence(&body, &redirected, Target::Gfx942)
            .unwrap_err()
            .contains("CFG successors mismatch"));
    }
}

#[test]
fn sinking_repeated_address_updates_preserves_each_store_operand() {
    let input = r#"
        s_mul_i32 s31, s30, 4
        s_cmp_lt_i32 s33, s55
        s_cbranch_scc0 .Lexit
        global_atomic_add_f32 v4, v24, s[16:17]
        v_add_u32_e64 v4, v4, s31
        s_addk_i32 s33, 1
        s_cmp_lt_i32 s33, s55
        s_cbranch_scc0 .Lexit
        global_atomic_add_f32 v4, v25, s[16:17]
        v_add_u32_e64 v4, v4, s31
        s_addk_i32 s33, 1
        s_cmp_lt_i32 s33, s55
        s_cbranch_scc0 .Lexit
        global_atomic_add_f32 v4, v26, s[16:17]
        .Lexit:
        s_endpgm
    "#;
    let mut items: Vec<_> = mica_isa::parse_asm(input)
        .unwrap()
        .into_iter()
        .map(|item| match item {
            mica_isa::AsmItem::Instruction(ins) => super::Item::Instr(ins.into()),
            mica_isa::AsmItem::Label { name, .. } => super::Item::Label(name),
            _ => unreachable!(),
        })
        .collect();
    let mut stats = super::WaitOptStats::default();
    assert!(super::crossblock::sink_pure_ops_into_single_pred_arm(
        &mut items,
        Target::Gfx942,
        &mut stats,
    )
    .unwrap());
    verify_asm_equivalence(input, &super::render_items(&items), Target::Gfx942).unwrap();
}

const PACKED_CALL: &str = "
    s_waitcnt vmcnt(0)
    s_waitcnt vmcnt(0) lgkmcnt(0)
    s_getpc_b64 vcc
    s_add_i32 vcc_lo, vcc_lo, 8
    s_branch leaf
    s_branch done
leaf:
    v_pk_mul_f32 v[2:3], v[2:3], v[4:5]
    s_setpc_b64 vcc
done:
    s_endpgm";

#[test]
fn packed_leaf_equivalence_requires_a_surviving_drain_and_fixed_pc() {
    let check = |a: &str, b: &str| verify_asm_equivalence(a, b, Target::Gfx950);
    let candidate = PACKED_CALL.replacen("s_waitcnt vmcnt(0)", "s_nop 0", 1);
    let report = check(PACKED_CALL, &candidate).unwrap();
    assert_eq!((report.waits_before, report.waits_after), (2, 1));
    for bad in [
        candidate.replace("s_waitcnt vmcnt(0) lgkmcnt(0)", "s_nop 0"),
        candidate.replace("v[4:5]", "v[6:7]"),
        candidate.replace("vcc_lo, 8", "vcc_lo, 12"),
        candidate.replace("s_nop 0", ""),
        candidate.replace("s_branch leaf", "s_branch done"),
        candidate.replace("s_branch done", "s_branch leaf"),
        candidate.replace("s_setpc_b64 vcc", "s_setpc_b64 s[2:3]"),
    ] {
        assert!(check(PACKED_CALL, &bad).is_err(), "{bad}");
    }
    for extra in [
        "s_waitcnt expcnt(0)",
        "s_waitcnt 0",
        "s_waitcnt vmcnt(0)\nv_mov_b32 v6, v0",
    ] {
        let asm = PACKED_CALL.replacen("s_waitcnt vmcnt(0)", extra, 1);
        let changed = asm.replacen(
            extra,
            &extra.replacen(extra.lines().next().unwrap(), "s_nop 0", 1),
            1,
        );
        assert!(check(&asm, &changed).is_err(), "{asm}");
    }
}

#[test]
fn packed_leaf_order_checks_dependencies_and_memory_order() {
    for pair in [
        "v_mad_u64_u32 v[2:3], vcc, v0, 0, v[14:15]\ns_mov_b32 m0, vccz",
        "ds_read_b64 v[4:5], v1\nv_cmp_neq_f32 vcc, 1.0, v5",
        "ds_read_b64 v[4:5], v1\nds_read_b64 v[6:7], v1",
        "v_mov_b32 v6, v8\nv_mov_b32 v8, v3",
        "s_waitcnt vmcnt(0)\nv_mov_b32 v1, v0",
    ] {
        let cfg = crate::flow::flow(pair).unwrap();
        for order in [&[1, 0][..], &[0, 0], &[0], &[2, 0]] {
            assert!(
                super::equiv_leaf::check_order(&cfg, order, Target::Gfx950).is_err(),
                "{pair}"
            );
        }
    }
}

#[test]
fn packed_leaf_m0_compaction_needs_dead_carry_and_local_space() {
    let asm=format!("s_add_u32 m0, m0, 0x410\nglobal_load_lds_dwordx4 v[6:7], off\ns_cmp_eq_u32 s8, 1\n{PACKED_CALL}");
    let repair = |s: &str| super::leaf::repair(s, Target::Gfx950, true);
    let fixed = repair(&asm).unwrap();
    assert!(fixed.contains("s_addk_i32 m0, 1040\ns_nop 0\nglobal_load_lds"));
    for bad in [
        asm.replace("s_cmp_eq", "v_mov_b32 v0, src_scc\ns_cmp_eq"),
        asm.replace("s_cmp_eq", "v_mov_b32 v0, scc\ns_cmp_eq"),
        asm.replace("s_cmp_eq_u32 s8, 1", "s_addc_u32 s8, s8, 1"),
        asm.replace("0x410", "0x8000"),
        asm.replace("global_load", "entry:\nglobal_load"),
        asm.replace("s_cmp_eq", "s_cbranch_scc0 done\ns_cmp_eq"),
    ] {
        assert!(repair(&bad).is_err(), "{bad}");
    }
}

#[test]
fn condition_sources_depend_on_their_entire_register() {
    use super::{dep, equiv_indep::indep_rw};
    for (writer, name) in [
        ("s_mov_b32 vcc_lo, 1", "vccz"),
        ("s_mov_b32 vcc_hi, 1", "vccz"),
        ("s_mov_b32 exec_lo, 1", "execz"),
        ("s_mov_b32 exec_hi, 1", "execz"),
        ("s_cmp_eq_u32 s0, 1", "scc"),
    ] {
        for prefix in ["", "src_"] {
            let asm = format!("{writer}\ns_mov_b32 s9, {prefix}{name}");
            let cfg = crate::flow::flow(&asm).unwrap();
            let a = &cfg.instrs[0];
            let b = &cfg.instrs[1];
            assert!(
                dep::regs_conflict(&dep::full_rw(a), &dep::full_rw(b)),
                "{asm}"
            );
            for t in [Target::Gfx942, Target::Gfx950] {
                assert!(indep_rw(a, t).conflicts_with(&indep_rw(b, t)), "{asm}");
            }
        }
    }
}

#[test]
fn packed_leaf_dispatch_uses_instructions_not_comments_or_spacing() {
    let t = Target::Gfx950;
    let ordinary = "// s_setpc_b64 vcc\ns_endpgm";
    assert!(!super::leaf::applies(ordinary, t));
    let metadata = ".amdgpu_metadata\ns_setpc_b64 vcc\n.end_amdgpu_metadata\ns_endpgm";
    assert!(!super::leaf::applies(metadata, t));
    super::optimize_binary_asm(ordinary, t).unwrap();
    verify_asm_equivalence(ordinary, ordinary, t).unwrap();
    let asm = PACKED_CALL
        .replace("s_setpc_b64 vcc", "s_setpc_b64  vcc // return")
        .replace("s_getpc_b64 vcc", "s_getpc_b64\tvcc")
        .replace("vcc_lo, vcc_lo, 8", "vcc_lo,vcc_lo, 0x8");
    let out = super::optimize_binary_asm(&asm, t).unwrap();
    assert_eq!(out.stats.waits_merged, 1);
    verify_asm_equivalence(&asm, &out.assembly, t).unwrap();
    for invalid in [
        asm.replace("0x8", "0xc"),
        asm.replace("s_getpc_b64\tvcc", "s_getpc_b64\t-vcc"),
        asm.replace("s_setpc_b64  vcc", "s_setpc_b64  vcc, s0"),
        asm.replace("vcc_lo,vcc_lo", "vcc_lo,vcc_hi"),
    ] {
        assert!(
            super::optimize_binary_asm(&invalid, t).is_err(),
            "{invalid}"
        );
    }
}
