use super::*;
use crate::{hazards::audit_asm_hazards_for_target, waitcnt::verify_asm_waits};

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

    // Distinct offsets can still overlap across lanes.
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
        alias::AliasResult::MayAlias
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

#[test]
fn fallthrough_and_loop_edges_preserve_war_drains() {
    for (issue, counter, write) in [
        ("ds_read_b32 v1, v0", "lgkmcnt", "ds_write_b32 v0, v2"),
        (
            "buffer_load_dword v1, v0, s[4:7], 0 offen",
            "vmcnt",
            "buffer_store_dword v2, v0, s[4:7], 0 offen",
        ),
    ] {
        let second = issue.replace("v1", "v3");
        let asm = format!("{issue}\n{second}\ns_waitcnt {counter}(0)\n.Lnext:\n{write}\ns_waitcnt {counter}(0)\ns_cbranch_scc1 .Lnext\ns_endpgm");
        for target in [Target::Gfx942, Target::Gfx950] {
            let opt = optimize_binary_asm(&asm, target).unwrap();
            assert!(opt
                .assembly
                .split_once(write)
                .unwrap()
                .0
                .contains(&format!("{counter}(0)")));
            equiv::verify_asm_equivalence(&asm, &opt.assembly, target).unwrap();
            let bad = asm.replacen(&format!("s_waitcnt {counter}(0)"), "", 1);
            assert!(equiv::verify_asm_equivalence(&asm, &bad, target).is_err());
        }
    }
}

#[test]
fn capped_age_requires_an_explicit_non_maximal_wait() {
    let prefix = format!(
        "buffer_load_dword v38, s[12:15], 0 offen lds\n{}",
        "buffer_load_dword v2, v0, s[4:7], 0 offen\n".repeat(65)
    );
    for count in [63, 16, 0] {
        let asm = format!("{prefix}s_waitcnt vmcnt({count})\ns_barrier\ns_endpgm");
        let flow = flow::flow(&asm).unwrap();
        let target = Target::Gfx942;
        assert_eq!(verify_flow_waits(&flow, target).is_empty(), count != 63);
        assert_eq!(verify_flow_waits_clean(&flow, target), count != 63);
    }
}

#[test]
fn loop_waits_move_only_across_producer_free_paths() {
    let load = "buffer_load_dword v1, v0, s[4:7], 0 offen";
    let use_value = "v_add_f32 v2, v1, v3";
    let wait = "s_waitcnt vmcnt(0)";
    let invariant = format!("{load}\n.Lhead:\ns_add_u32 s9, s9, 1\n{wait}\n{use_value}\ns_cbranch_scc1 .Lhead\ns_endpgm");
    let exit = format!("s_mov_b32 s9, 0\n.Lhead:\n{load}\ns_add_u32 s9, s9, 1\n{wait}\ns_cbranch_scc1 .Lhead\n{use_value}\ns_endpgm");
    for target in [Target::Gfx942, Target::Gfx950] {
        for (body, hoist) in [(&invariant, true), (&exit, false)] {
            let out = optimize_binary_asm(body, target).unwrap();
            equiv::verify_asm_equivalence(body, &out.assembly, target).unwrap();
            let position = out.assembly.find(wait).unwrap();
            let boundary = if hoist { ".Lhead:" } else { "s_cbranch_scc1" };
            assert_eq!(
                position < out.assembly.find(boundary).unwrap(),
                hoist,
                "{}",
                out.assembly
            );
            assert!(position < out.assembly.find(use_value).unwrap());
        }
    }
}

#[test]
fn masked_kernarg_load_must_drain_before_global_store() {
    let asm = "s_and_b32 s1, s1, 0xffff\n\
               s_load_dword s4, s[0:1], 0x100\n\
               s_waitcnt lgkmcnt(0)\n\
               buffer_store_dword v1, v0, s[8:11], 0 offen\n\
               v_add_u32 v2, s4, v0\n\
               s_endpgm\n";
    let res = optimize_binary_asm(asm, Target::Gfx942).unwrap();
    assert!(res.assembly.find("lgkmcnt(0)").unwrap() < res.assembly.find("buffer_store").unwrap());
    equiv::verify_asm_equivalence(asm, &res.assembly, Target::Gfx942).unwrap();
}

#[test]
fn local_window_counts_only_states_between_mfma_and_branch_target() {
    for (nop, safe) in [(7, false), (8, true)] {
        let asm = format!(
            "v_mov_b32 v1, 0\n\
            v_mfma_f32_32x32x16_fp8_fp8 v[36:51], v[162:163], v[146:147], v[36:51]\n\
            s_nop {nop}\ns_cmp_lt_i32 s52, s54\ns_cbranch_scc1 .Luse\n\
            s_nop 1\n.Luse:\nv_max3_f32 v25, v36, v37, v28\ns_endpgm\n"
        );
        let flow = crate::flow::flow(&asm).unwrap();
        let mut model = crate::hazards::HazardModel::new(&flow);
        assert_eq!(audit_flow_hazards(&flow, Target::Gfx942).is_empty(), safe);
        assert_eq!(model.check_local_window_range(0, 2, Target::Gfx942), safe);
    }
}
