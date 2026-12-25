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
