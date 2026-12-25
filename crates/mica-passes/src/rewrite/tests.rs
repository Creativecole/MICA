use super::*;

#[test]
fn sinks_waitcnt_past_independent_alu_and_cross_queue_ops() {
    let asm = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v3, v2, v2\n\
        ds_read_b32 v4, v0\n\
        v_add_f32 v5, v1, v3\n\
        s_waitcnt lgkmcnt(0)\n\
        v_add_f32 v6, v4, v5\n\
        s_endpgm\n";
    let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
    assert!(res.stats.instructions_sunk >= 2, "{:?}", res.stats);
    let lines: Vec<_> = res.assembly.lines().collect();
    let vm_pos = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
    let use_pos = lines
        .iter()
        .position(|l| l.contains("v_add_f32 v5, v1, v3"))
        .unwrap();
    let ds_pos = lines
        .iter()
        .position(|l| l.contains("ds_read_b32 v4, v0"))
        .unwrap();
    assert!(ds_pos < vm_pos && vm_pos < use_pos, "{}", res.assembly);
    assert!(verify_asm_waits(&res.assembly, Target::Gfx942).is_empty());
    assert!(audit_asm_hazards_for_target(&res.assembly, Target::Gfx942).is_empty());
}

#[test]
fn stops_sinking_at_raw_waw_lds_dma_and_store_fences() {
    let asm = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_mov_b32 v1, v2\n\
        s_endpgm\n";
    let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
    assert_eq!(res.stats.instructions_sunk, 0, "{}", res.assembly);

    let dma_asm = "\
        buffer_load_dword v0, s[4:7], 0 offen lds\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v2, v2, v2\n\
        ds_read_b32 v3, v1\n\
        s_waitcnt lgkmcnt(0)\n\
        v_add_f32 v4, v3, v2\n\
        s_endpgm\n";
    let res_dma = optimize_asm_waits(dma_asm, Target::Gfx942).unwrap();
    let lines: Vec<_> = res_dma.assembly.lines().collect();
    let vm_pos = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
    let alu_pos = lines
        .iter()
        .position(|l| l.contains("v_add_f32 v2, v2, v2"))
        .unwrap();
    let ds_pos = lines
        .iter()
        .position(|l| l.contains("ds_read_b32 v3, v1"))
        .unwrap();
    assert!(alu_pos < vm_pos && vm_pos < ds_pos, "{}", res_dma.assembly);

    let store_asm = "\
        buffer_store_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v3, v2, v2\n\
        buffer_load_dword v4, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v5, v4, v3\n\
        s_endpgm\n";
    let res_store = optimize_asm_waits(store_asm, Target::Gfx942).unwrap();
    let lines: Vec<_> = res_store.assembly.lines().collect();
    let first_vm = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
    let load_pos = lines
        .iter()
        .position(|l| l.contains("buffer_load_dword v4"))
        .unwrap();
    assert!(first_vm < load_pos, "{}", res_store.assembly);
}

#[test]
fn backtracks_sinking_to_preserve_pipeline_hazards() {
    let asm = "\
        s_load_dword s1, s[0:1], 0x0\n\
        s_mov_b32 m0, s4\n\
        s_waitcnt lgkmcnt(0)\n\
        buffer_load_dword v0, s[8:11], 0 offen lds\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v2, v1, v1\n\
        s_endpgm\n";
    let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
    assert!(
        audit_asm_hazards_for_target(&res.assembly, Target::Gfx942).is_empty(),
        "{}",
        res.assembly
    );
    let lines: Vec<_> = res.assembly.lines().collect();
    let m0_pos = lines
        .iter()
        .position(|l| l.contains("s_mov_b32 m0"))
        .unwrap();
    let dma_pos = lines
        .iter()
        .position(|l| l.contains("buffer_load_dword"))
        .unwrap();
    assert!(
        dma_pos > m0_pos + 1,
        "must keep spacer between m0 write and DMA:\n{}",
        res.assembly
    );
}

#[test]
fn eliminates_redundant_wait_when_queue_empty_and_merges_adjacent() {
    let asm = "\
        s_waitcnt vmcnt(0)\n\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        buffer_load_dword v2, v0, s[8:11], 0 offen\n\
        s_waitcnt vmcnt(1)\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v3, v1, v2\n\
        s_endpgm\n";
    let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
    assert_eq!(res.stats.waits_eliminated, 1, "{:?}", res.stats);
    assert_eq!(res.stats.waits_merged, 1, "{:?}", res.stats);
    assert_eq!(res.stats.after_waits, 1, "{}", res.assembly);
}

#[test]
fn preserves_raw_immediate_and_expcnt_fences() {
    let asm = "\
        s_waitcnt 0xcf7f\n\
        s_waitcnt expcnt(0)\n\
        s_waitcnt vmcnt(0)\n\
        s_endpgm\n";
    let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
    assert!(
        res.assembly.contains("s_waitcnt 0xcf7f"),
        "{}",
        res.assembly
    );
    assert!(
        res.assembly.contains("s_waitcnt expcnt(0)"),
        "{}",
        res.assembly
    );
    assert!(!res.assembly.contains("vmcnt(0)"), "{}", res.assembly);
    assert_eq!(res.stats.waits_eliminated, 1);
}

#[test]
fn alias_analysis_proves_kernarg_scratch_and_disjoint_offsets() {
    // Kernarg s_load is read-only and does not alias global buffer_store.
    let asm = "\
        s_load_dword s4, s[0:1], 0x0\n\
        s_waitcnt lgkmcnt(0)\n\
        buffer_store_dword v1, v0, s[8:11], 0 offen\n\
        v_add_u32 v2, s4, v0\n\
        s_endpgm\n";
    let res = optimize_asm_waits(asm, Target::Gfx942).unwrap();
    let lines: Vec<_> = res.assembly.lines().collect();
    let st_pos = lines
        .iter()
        .position(|l| l.contains("buffer_store_dword"))
        .unwrap();
    let wait_pos = lines.iter().position(|l| l.contains("lgkmcnt(0)")).unwrap();
    assert!(
        st_pos < wait_pos,
        "kernarg wait should sink past global store:\n{}",
        res.assembly
    );
    assert!(res.stats.no_alias_proven >= 1);

    // Disjoint LDS offsets on same base register prove NoAlias; overlapping offsets MayAlias.
    let parsed = parse_asm(
        "ds_read_b32 v1, v0 offset:0\n\
         ds_write_b32 v0, v2 offset:64\n\
         ds_read_b32 v3, v0 offset:64\n",
    )
    .unwrap();
    let instrs: Vec<_> = parsed
        .iter()
        .filter_map(|it| match it {
            AsmItem::Instruction(ins) => Some(ins),
            _ => None,
        })
        .collect();
    let mems = alias::analyze_block_memory(&instrs, true);
    assert_eq!(
        alias::may_alias(mems[0].as_ref().unwrap(), mems[1].as_ref().unwrap()),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        alias::may_alias(mems[1].as_ref().unwrap(), mems[2].as_ref().unwrap()),
        alias::AliasResult::MayAlias
    );
}

#[test]
fn dag_scheduler_hoists_loads_shrinks_nops_and_preserves_scc() {
    let asm = "\
        v_add_f32 v3, v2, v2\n\
        v_mul_f32 v4, v2, v2\n\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_mov_b32 v5, v1\n\
        s_nop 5\n\
        v_mov_b32_dpp v6, v5 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf\n\
        s_endpgm\n";
    let res = optimize_binary_asm(asm, Target::Gfx942).unwrap();
    assert!(res.stats.load_slots_hoisted >= 2, "{:?}", res.stats);
    assert!(res.stats.nops_shrunk >= 1, "{:?}", res.stats);
    assert!(res.stats.nop_wait_states_saved >= 4, "{:?}", res.stats);
    let eq = equiv::verify_asm_equivalence(asm, &res.assembly, Target::Gfx942).unwrap();
    assert!(eq.verified && eq.reordered_ops >= 2, "{eq:?}");
    assert!(res.assembly.contains("s_nop 1"), "{}", res.assembly);

    // Implicit SCC hazard between s_add_u32 and s_addc_u32 must never be inverted.
    let scc_asm = "\
        s_add_u32 s8, s4, s5\n\
        s_addc_u32 s9, s6, 0\n\
        s_endpgm\n";
    let scc_swapped = "\
        s_addc_u32 s9, s6, 0\n\
        s_add_u32 s8, s4, s5\n\
        s_endpgm\n";
    assert!(equiv::verify_asm_equivalence(scc_asm, scc_swapped, Target::Gfx942).is_err());
}

#[test]
fn conditional_branch_wait_moves_into_needed_arm() {
    let asm = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        s_cbranch_scc1 .Lwait\n\
        v_add_f32 v3, v2, v2\n\
        v_add_f32 v4, v1, v3\n\
        s_branch .Ldone\n\
.Lwait:\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v4, v1, v2\n\
.Ldone:\n\
        s_endpgm\n";
    let mut items = Vec::new();
    for item in parse_asm(asm).unwrap() {
        match item {
            AsmItem::Label { name, .. } => items.push(Item::Label(name)),
            AsmItem::Instruction(ins) => items.push(Item::Instr(ins)),
            AsmItem::Directive { .. } => {}
        }
    }
    let mut stats = WaitOptStats::default();
    assert!(binary::move_across_branches(&mut items, Target::Gfx942, &mut stats).unwrap());
    assert_eq!(stats.branch_waits_moved, 1, "{stats:?}");
    let out = render_items(&items);
    let lines: Vec<_> = out.lines().collect();
    let br = lines
        .iter()
        .position(|l| l.contains("s_cbranch_scc1"))
        .unwrap();
    let wait = lines.iter().position(|l| l.contains("vmcnt(0)")).unwrap();
    let use_pos = lines
        .iter()
        .position(|l| l.contains("v_add_f32 v4, v1, v3"))
        .unwrap();
    assert!(br < wait && wait < use_pos, "{out}");
    equiv::verify_asm_equivalence(asm, &out, Target::Gfx942).unwrap();
    // End-to-end optimizer also reduces waits cleanly and preserves equivalence.
    let res = optimize_binary_asm(asm, Target::Gfx942).unwrap();
    assert_eq!(res.stats.after_waits, 1);
    equiv::verify_asm_equivalence(asm, &res.assembly, Target::Gfx942).unwrap();
}

#[test]
fn register_pressure_and_metrics_track_peak_and_occupancy() {
    let asm = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        v_add_f32 v2, v0, v0\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v3, v1, v2\n\
        s_endpgm\n";
    let m = metrics::analyze_asm_metrics(asm, Target::Gfx942).unwrap();
    assert_eq!(m.vmem_loads, 1);
    assert_eq!(m.waits, 1);
    assert_eq!(m.load_to_wait_alu_slots, 1);
    assert!(m.pressure.peak_live_vgprs >= 2, "{:?}", m.pressure);
    assert_eq!(m.pressure.estimated_waves_per_simd, 8);
}

#[test]
fn equivalence_verifier_rejects_inverted_raw_and_alias_edges() {
    let orig = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v2, v1, v0\n\
        s_endpgm\n";
    let bad_raw = "\
        v_add_f32 v2, v1, v0\n\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        s_endpgm\n";
    assert!(equiv::verify_asm_equivalence(orig, bad_raw, Target::Gfx942).is_err());

    let alias_orig = "\
        ds_write_b32 v0, v1 offset:0\n\
        s_waitcnt lgkmcnt(0)\n\
        ds_read_b32 v2, v0 offset:0\n\
        s_waitcnt lgkmcnt(0)\n\
        s_endpgm\n";
    let alias_bad = "\
        ds_read_b32 v2, v0 offset:0\n\
        s_waitcnt lgkmcnt(0)\n\
        ds_write_b32 v0, v1 offset:0\n\
        s_waitcnt lgkmcnt(0)\n\
        s_endpgm\n";
    assert!(equiv::verify_asm_equivalence(alias_orig, alias_bad, Target::Gfx942).is_err());
}

#[test]
fn s_clause_bundle_is_preserved_while_surrounding_code_optimizes() {
    let asm = "\
        s_nop 0\n\
        s_clause 1\n\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        buffer_load_dword v2, v0, s[8:11], 0 offen\n\
        v_add_f32 v3, v7, v7\n\
        v_mul_f32 v4, v8, v8\n\
        buffer_load_dword v5, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v6, v1, v2\n\
        v_add_f32 v9, v6, v5\n\
        s_endpgm\n";
    let res = optimize_binary_asm(asm, Target::Gfx942).unwrap();
    let lines: Vec<_> = res.assembly.lines().collect();
    let idx = lines.iter().position(|l| *l == "s_clause 1").unwrap();
    assert_eq!(lines[idx + 1], "buffer_load_dword v1, v0, s[4:7], 0 offen");
    assert_eq!(lines[idx + 2], "buffer_load_dword v2, v0, s[8:11], 0 offen");
    assert!(res.stats.nops_removed >= 1, "{:?}", res.stats);
    equiv::verify_asm_equivalence(asm, &res.assembly, Target::Gfx942).unwrap();
}
