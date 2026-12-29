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
            AsmItem::Instruction(ins) => items.push(Item::Instr(ins.into())),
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

fn mem_pair_alias(asm: &str, i: usize, j: usize) -> alias::AliasResult {
    let parsed = parse_asm(asm).unwrap();
    let owned: Vec<_> = parsed
        .into_iter()
        .filter_map(|it| match it {
            AsmItem::Instruction(ins) => Some(ins),
            _ => None,
        })
        .collect();
    let instrs: Vec<_> = owned.iter().collect();
    let mems = alias::analyze_block_memory(&instrs, true);
    let res = alias::may_alias(mems[i].as_ref().unwrap(), mems[j].as_ref().unwrap());
    let rws: Vec<_> = owned
        .iter()
        .map(|ins| equiv_indep::indep_rw(ins, Target::Gfx942))
        .collect();
    let indep_mems = equiv_alias::indep_block_memory(&owned, &rws, true);
    let indep_res = equiv_alias::indep_may_alias(
        indep_mems[i].as_ref().unwrap(),
        indep_mems[j].as_ref().unwrap(),
    );
    assert_eq!(
        indep_res,
        res == alias::AliasResult::MayAlias,
        "alias.rs ({res:?}) and equiv_alias.rs ({indep_res}) disagreed on:\n{asm}"
    );
    res
}

#[test]
fn cross_lane_simt_alias_positive_and_counterexamples() {
    // Positive NoAlias: wave-uniform LDS, non-offen buffer, SMEM, stride-aligned LDS/global, and_mask.
    assert_eq!(
        mem_pair_alias(
            "v_mov_b32 v4, s8\nds_write_b32 v4, v1 offset:0\nds_read_b32 v2, v4 offset:4\n",
            1,
            2
        ),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        mem_pair_alias(
            "v_mov_b32 v4, 0\nds_write_b32 v4, v1 offset:0\nds_read_b32 v2, v4 offset:4\n",
            1,
            2
        ),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        mem_pair_alias(
            "buffer_store_dword v1, off, s[8:11], 0 offset:0\n\
             buffer_load_dword v2, off, s[8:11], 0 offset:4\n",
            0,
            1
        ),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        mem_pair_alias(
            "s_load_dword s4, s[2:3], 0x0\ns_store_dword s5, s[2:3], 0x4\n",
            0,
            1
        ),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        mem_pair_alias(
            "s_load_dwordx8 s[4:11], s[2:3], 0x0\ns_store_dword s12, s[2:3], 0x10\n",
            0,
            1
        ),
        alias::AliasResult::MayAlias
    );
    assert_eq!(
        mem_pair_alias(
            "s_load_dwordx8 s[4:11], s[2:3], 0x0\ns_store_dword s12, s[2:3], 0x20\n",
            0,
            1
        ),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        mem_pair_alias("ds_append v2\nds_read_b32 v3, v0\n", 0, 1),
        alias::AliasResult::MayAlias
    );
    assert_eq!(
        mem_pair_alias(
            "v_lshlrev_b32 v1, 4, v0\nv_lshlrev_b32 v3, 4, v2\n\
             ds_write_b32 v1, v5 offset:0\nds_read_b32 v6, v3 offset:4\n",
            2,
            3
        ),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        mem_pair_alias(
            "v_lshlrev_b32 v1, 4, v0\n\
             global_store_dword v1, v5, s[4:5] offset:0\n\
             global_load_dword v6, v1, s[4:5] offset:8\n",
            1,
            2
        ),
        alias::AliasResult::NoAlias
    );
    assert_eq!(
        mem_pair_alias(
            "v_and_b32 v1, v0, -16\n\
             ds_write_b32 v1, v5 offset:0\nds_read_b32 v6, v1 offset:4\n",
            1,
            2
        ),
        alias::AliasResult::NoAlias
    );

    // PendingMemBits remains strictly alias-blind: swapping unwaited ds_write/ds_read is rejected
    // even when both alias analyzers prove NoAlias, preserving same-queue FIFO order.
    let stride_orig = "v_lshlrev_b32 v1, 4, v0\n\
        ds_write_b32 v1, v5 offset:0\n\
        ds_read_b32 v6, v1 offset:4\n\
        s_waitcnt lgkmcnt(0)\ns_endpgm\n";
    let stride_swapped = "v_lshlrev_b32 v1, 4, v0\n\
        ds_read_b32 v6, v1 offset:4\n\
        ds_write_b32 v1, v5 offset:0\n\
        s_waitcnt lgkmcnt(0)\ns_endpgm\n";
    assert!(equiv::verify_asm_equivalence(stride_orig, stride_swapped, Target::Gfx942).is_err());

    // Disjoint scratch offsets optimize and pass independent equivalence verification.
    let scratch_orig = "v_add_f32 v3, v2, v2\n\
        scratch_store_dword off, v1, off offset:0\n\
        scratch_load_dword v4, off, off offset:16\n\
        s_waitcnt vmcnt(0)\ns_endpgm\n";
    let scratch_opt = optimize_binary_asm(scratch_orig, Target::Gfx942).unwrap();
    equiv::verify_asm_equivalence(scratch_orig, &scratch_opt.assembly, Target::Gfx942).unwrap();

    // Negative MayAlias counterexamples.
    for asm in [
        "ds_write_b32 v0, v1 offset:0\nds_read_b32 v2, v0 offset:4\n",
        "v_lshlrev_b32 v1, 2, v0\nds_write_b32 v1, v5 offset:0\nds_read_b32 v6, v1 offset:4\n",
        "v_lshlrev_b32 v1, 4, v0\nds_write_b32 v1, v5 offset:0\nds_read_b32 v6, v1 offset:16\n",
        "v_lshlrev_b32 v1, 3, v0\nds_write_b64 v1, v[5:6] offset:0\nds_read_b32 v7, v1 offset:4\n",
        "s_and_saveexec_b64 s[10:11], vcc\nv_lshlrev_b32 v1, 4, v0\n\
         ds_write_b32 v1, v5 offset:0\nds_read_b32 v6, v1 offset:4\n",
        "v_lshlrev_b32 v1, 4, v0\n\
         buffer_store_dword v5, v1, s[8:11], 0 offen offset:0\n\
         buffer_load_dword v6, v1, s[8:11], 0 offen offset:4\n",
        "v_lshlrev_b32 v1, 4, v0\n\
         global_store_dword v1, v5, s[4:5] offset:0\n\
         global_load_dword v6, v1, s[6:7] offset:8\n",
    ] {
        let parsed = parse_asm(asm).unwrap();
        let n = parsed
            .iter()
            .filter(|it| matches!(it, AsmItem::Instruction(_)))
            .count();
        assert_eq!(
            mem_pair_alias(asm, n - 2, n - 1),
            alias::AliasResult::MayAlias,
            "{asm}"
        );
    }
}

#[test]
fn ds_mutating_smem_store_and_global_war_are_enforced() {
    assert!(
        !verify_asm_waits("ds_sub_u32 v0, v1\ns_barrier\ns_endpgm\n", Target::Gfx942).is_empty()
    );
    assert!(!verify_asm_waits(
        "ds_append v2\nv_add_u32 v3, v2, 1\ns_endpgm\n",
        Target::Gfx942
    )
    .is_empty());
    assert!(!verify_asm_waits(
        "s_load_dword s4, s[0:1], 0x0\ns_store_dword s4, s[8:9], 0x0\ns_endpgm\n",
        Target::Gfx942
    )
    .is_empty());

    // Global WAR: vmcnt(0) after buffer_load must NOT sink past s_store_dword.
    let war_asm = "buffer_load_dword v2, v0, s[8:11], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        s_store_dword s4, s[12:13], 0x0\n\
        s_endpgm\n";
    let opt = optimize_asm_waits(war_asm, Target::Gfx942).unwrap();
    assert!(opt.assembly.find("vmcnt(0)").unwrap() < opt.assembly.find("s_store_dword").unwrap());
    let war_bad = "buffer_load_dword v2, v0, s[8:11], 0 offen\n\
        s_store_dword s4, s[12:13], 0x0\n\
        s_waitcnt vmcnt(0)\ns_endpgm\n";
    assert!(equiv::verify_asm_equivalence(war_asm, war_bad, Target::Gfx942).is_err());

    // Global RAW: s_store -> buffer_load and buffer_store -> s_load.
    let s2v_orig = "s_store_dword s4, s[8:9], 0x0\ns_waitcnt lgkmcnt(0)\n\
        buffer_load_dword v2, v0, s[12:15], 0 offen\ns_waitcnt vmcnt(0)\ns_endpgm\n";
    let s2v_bad = "s_store_dword s4, s[8:9], 0x0\n\
        buffer_load_dword v2, v0, s[12:15], 0 offen\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_endpgm\n";
    assert!(equiv::verify_asm_equivalence(s2v_orig, s2v_bad, Target::Gfx942).is_err());

    let v2s_orig = "buffer_store_dword v1, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\n\
        s_load_dword s4, s[12:13], 0x0\ns_waitcnt lgkmcnt(0)\ns_endpgm\n";
    let v2s_bad = "buffer_store_dword v1, v0, s[8:11], 0 offen\n\
        s_load_dword s4, s[12:13], 0x0\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_endpgm\n";
    assert!(equiv::verify_asm_equivalence(v2s_orig, v2s_bad, Target::Gfx942).is_err());
}

#[test]
fn flat_dual_queue_and_cache_gws_fences_are_enforced() {
    let flat_lds_orig = "flat_store_dword v[6:7], v1\ns_waitcnt lgkmcnt(0)\n\
        ds_read_b32 v2, v0\ns_waitcnt lgkmcnt(0)\ns_endpgm\n";
    let flat_lds_bad = "flat_store_dword v[6:7], v1\n\
        ds_read_b32 v2, v0\ns_waitcnt lgkmcnt(0)\ns_endpgm\n";
    assert!(equiv::verify_asm_equivalence(flat_lds_orig, flat_lds_bad, Target::Gfx942).is_err());

    let flat_vm_orig = "flat_store_dword v[6:7], v1\ns_waitcnt vmcnt(0)\n\
        buffer_load_dword v2, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\ns_endpgm\n";
    let flat_vm_bad = "flat_store_dword v[6:7], v1\n\
        buffer_load_dword v2, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\ns_endpgm\n";
    assert!(equiv::verify_asm_equivalence(flat_vm_orig, flat_vm_bad, Target::Gfx942).is_err());

    for fence in ["buffer_wbl2", "s_dcache_wb"] {
        let orig = format!(
            "buffer_store_dword v1, v0, s[8:11], 0 offen\ns_waitcnt vmcnt(0)\n{fence}\ns_endpgm\n"
        );
        let bad = format!(
            "buffer_store_dword v1, v0, s[8:11], 0 offen\n{fence}\ns_waitcnt vmcnt(0)\ns_endpgm\n"
        );
        assert!(
            equiv::verify_asm_equivalence(&orig, &bad, Target::Gfx942).is_err(),
            "{fence}"
        );
    }
    for fence in ["buffer_wbl2", "s_dcache_wb", "ds_gws_barrier"] {
        let orig = format!("v_add_f32 v3, v2, v1\n{fence}\ns_endpgm\n");
        let bad = format!("{fence}\nv_add_f32 v3, v2, v1\ns_endpgm\n");
        assert!(
            equiv::verify_asm_equivalence(&orig, &bad, Target::Gfx942).is_err(),
            "{fence}"
        );
    }
}

#[test]
fn irreducible_loop_wait_hoist_stays_sound() {
    let asm = "buffer_load_dword v2, v0, s[8:11], 0 offen\n\
        s_cmp_eq_u32 s4, 0\n\
        s_cbranch_scc1 .Lbody\n\
        .Lhdr:\n\
        v_add_f32 v3, v1, v1\n\
        .Lbody:\n\
        s_waitcnt vmcnt(0)\n\
        v_add_f32 v4, v2, v3\n\
        s_sub_u32 s5, s5, 1\n\
        s_cmp_lg_u32 s5, 0\n\
        s_cbranch_scc1 .Lhdr\n\
        s_endpgm\n";
    let opt = optimize_binary_asm(asm, Target::Gfx942).unwrap();
    assert!(verify_asm_waits(&opt.assembly, Target::Gfx942).is_empty());
    equiv::verify_asm_equivalence(asm, &opt.assembly, Target::Gfx942).unwrap();
}

#[test]
fn xor_swizzle_counterexample_must_may_alias() {
    let parsed = parse_asm(
        "v_xor_b32 v2, v0, 2048\n\
         ds_write_b128 v0, v[4:7] offset:2048\n\
         ds_read_b128 v[8:11], v2 offset:4096\n",
    )
    .unwrap();
    let ins: Vec<_> = parsed
        .iter()
        .filter_map(|it| match it {
            AsmItem::Instruction(i) => Some(i),
            _ => None,
        })
        .collect();
    let mems = alias::analyze_block_memory(&ins, true);
    assert_eq!(
        alias::may_alias(mems[1].as_ref().unwrap(), mems[2].as_ref().unwrap()),
        alias::AliasResult::MayAlias
    );
}

#[test]
fn ds2_omitted_offsets_and_2st64_and_base_update_remain_sound() {
    let parsed = parse_asm(
        "ds_write_b64 v0, v[2:3]\n\
         ds_read2_b64 v[4:7], v0 offset1:1\n\
         ds_read2st64_b64 v[8:11], v0 offset0:0 offset1:1\n\
         global_store_dword v0, v1, s[4:5] offset:64\n\
         s_add_u32 s4, s4, 64\n\
         global_load_dword v2, v0, s[4:5] offset:0\n\
         flat_store_dword v[6:7], v1\n\
         s_store_dword s0, s[2:3], 0x0\n\
         ds_add_u32 v0, v1\n",
    )
    .unwrap();
    let ins: Vec<_> = parsed
        .iter()
        .filter_map(|it| match it {
            AsmItem::Instruction(i) => Some(i),
            _ => None,
        })
        .collect();
    let mems = alias::analyze_block_memory(&ins, false);
    assert_eq!(
        alias::may_alias(mems[0].as_ref().unwrap(), mems[1].as_ref().unwrap()),
        alias::AliasResult::MayAlias
    );
    assert_eq!(mems[2].as_ref().unwrap().ranges, vec![(0, 8), (512, 8)]);
    assert_eq!(
        alias::may_alias(mems[3].as_ref().unwrap(), mems[5].as_ref().unwrap()),
        alias::AliasResult::MayAlias
    );
    assert_eq!(
        mems[6].as_ref().unwrap().space,
        alias::AddressSpace::Unknown
    );
    assert_eq!(mems[7].as_ref().unwrap().kind, alias::MemKind::Store);
    assert_eq!(mems[8].as_ref().unwrap().kind, alias::MemKind::Store);
}

#[test]
fn metrics_splits_smem_stores_and_tracks_store_queues() {
    let asm = "\
        s_load_dword s4, s[0:1], 0x0\n\
        s_store_dword s4, s[8:9], 0x0\n\
        s_dcache_wb\n\
        buffer_store_dword v1, v0, s[12:15], 0 offen\n\
        ds_write_b32 v0, v1\n\
        s_waitcnt vmcnt(0) lgkmcnt(0)\n\
        s_endpgm\n";
    let m = metrics::analyze_asm_metrics(asm, Target::Gfx942).unwrap();
    assert_eq!(m.smem_loads, 1);
    assert_eq!(m.stores, 3);
    assert!(m.estimated_stall_cycles > 0);
}

#[test]
fn execution_limit_is_distinct_from_timeline_truncation() {
    let asm = "s_nop 0\ns_endpgm\n";
    let target = Target::Gfx942;
    let pressure = pressure::analyze_register_pressure(asm, target).unwrap();
    let mut cfg = perf::PerfConfig {
        waves_override: Some(1),
        max_steps_per_wave: 1,
        ..Default::default()
    };
    let trace =
        perf::simulate_asm_perf_timeline_with_pressure(asm, target, &pressure, &cfg, 10).unwrap();
    assert!(!trace.truncated && !trace.summary.completed);
    assert_eq!(trace.summary.stop_reason, perf::StopReason::StepLimit);
    assert_eq!(trace.summary.steps_per_wave, [1]);
    cfg.max_steps_per_wave = 2;
    let trace =
        perf::simulate_asm_perf_timeline_with_pressure(asm, target, &pressure, &cfg, 1).unwrap();
    assert!(trace.truncated && trace.summary.completed);
    assert_eq!(trace.summary.stop_reason, perf::StopReason::Completed);
    assert_eq!(trace.summary.steps_per_wave, [2]);
    cfg.loop_iters = 0;
    assert!(perf::simulate_asm_perf_with_pressure(asm, target, &pressure, &cfg).is_err());
}

#[test]
fn perf_sim_attributes_stalls_and_scales_with_waves() {
    let with_nop = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        s_nop 3\n\
        v_add_u32 v2, v1, 1\n\
        s_endpgm\n";
    let no_nop = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        v_add_u32 v2, v1, 1\n\
        s_endpgm\n";
    let p_base = pressure::analyze_register_pressure(with_nop, Target::Gfx942).unwrap();
    let cfg_1w = perf::PerfConfig {
        waves_override: Some(1),
        ..perf::PerfConfig::default()
    };
    let cfg_4w = perf::PerfConfig {
        waves_override: Some(4),
        ..perf::PerfConfig::default()
    };
    let r_nop =
        perf::simulate_asm_perf_with_pressure(with_nop, Target::Gfx942, &p_base, &cfg_1w).unwrap();
    let r_clean =
        perf::simulate_asm_perf_with_pressure(no_nop, Target::Gfx942, &p_base, &cfg_1w).unwrap();
    let r_4w =
        perf::simulate_asm_perf_with_pressure(no_nop, Target::Gfx942, &p_base, &cfg_4w).unwrap();

    assert!(!r_nop.calibrated_on_silicon);
    assert!(!r_clean.calibrated_on_silicon);
    assert!(r_nop.stalls.vmem_wait_cycles > 0);
    assert!(r_nop.stalls.nop_stall_cycles > r_clean.stalls.nop_stall_cycles);
    assert!(r_nop.total_cycles > r_clean.total_cycles);
    // 4 resident waves overlap VMEM latency so cycles per wave drop below 1-wave execution.
    assert!(r_4w.total_cycles < r_clean.total_cycles * 4);
}

#[test]
fn perf_sim_penalizes_lds_bank_conflicts_per_op() {
    let swizzled = "\
        v_and_b32 v21, 15, v0\n\
        v_lshrrev_b32 v0, 4, v0\n\
        v_and_b32 v22, 3, v0\n\
        v_lshlrev_b32 v0, 7, v21\n\
        v_xor_b32 v1, v21, v22\n\
        v_lshlrev_b32 v1, 3, v1\n\
        v_add_u32 v23, v0, v1\n\
        ds_read_b64 v[4:5], v23 offset:49152\n\
        s_waitcnt lgkmcnt(0)\n\
        s_endpgm\n";
    let plain = "\
        v_and_b32 v21, 15, v0\n\
        v_lshrrev_b32 v0, 4, v0\n\
        v_and_b32 v22, 3, v0\n\
        v_lshlrev_b32 v0, 7, v21\n\
        v_lshlrev_b32 v1, 3, v22\n\
        v_add_u32 v23, v0, v1\n\
        ds_read_b64 v[4:5], v23 offset:49152\n\
        s_waitcnt lgkmcnt(0)\n\
        s_endpgm\n";
    let r_swz = perf::simulate_asm_perf(swizzled, Target::Gfx942).unwrap();
    let r_pln = perf::simulate_asm_perf(plain, Target::Gfx942).unwrap();
    assert_eq!(r_swz.lds_conflicted_ops, 0);
    assert_eq!(r_swz.stalls.lds_bank_conflict_cycles, 0);
    assert!(r_pln.lds_conflicted_ops > 0);
    assert!(r_pln.stalls.lds_bank_conflict_cycles > 0);
    assert!(r_pln.total_cycles > r_swz.total_cycles);
}

#[test]
fn perf_timeline_conserves_stalls_issues_and_truncation() {
    let asm = "\
        buffer_load_dword v1, v0, s[4:7], 0 offen\n\
        s_waitcnt vmcnt(0)\n\
        s_nop 2\n\
        v_add_u32 v2, v1, 1\n\
        s_endpgm\n";
    let tl = perf::simulate_asm_perf_timeline(asm, Target::Gfx942, 4096).unwrap();
    assert!(!tl.truncated);
    assert_eq!(tl.issues.len() as u64, tl.summary.issued_instructions);
    let mut vmem_s = 0u64;
    let mut nop_s = 0u64;
    let mut total_s = 0u64;
    for st in &tl.stalls {
        total_s += st.duration;
        match st.reason.as_str() {
            "vmem_wait" => vmem_s += st.duration,
            "nop_stall" => nop_s += st.duration,
            _ => {}
        }
    }
    assert_eq!(total_s, tl.summary.stall_cycles);
    assert_eq!(vmem_s, tl.summary.stalls.vmem_wait_cycles);
    assert_eq!(nop_s, tl.summary.stalls.nop_stall_cycles);
    assert!(tl.issues.windows(2).all(|w| w[0].cycle <= w[1].cycle));

    let capped = perf::simulate_asm_perf_timeline(asm, Target::Gfx942, 2).unwrap();
    assert!(capped.truncated);
    assert_eq!(capped.issues.len(), 2);
}

#[test]
fn only_linear_labels_enable_superblock_analysis() {
    for (asm, expected) in [
        ("v_mov_b32 v1, v2\ns_endpgm", false),
        (".Lentry:\nv_mov_b32 v1, v2\ns_endpgm", false),
        (
            "s_cbranch_scc1 .Ljoin\nv_mov_b32 v1, v2\n.Ljoin:\ns_endpgm",
            false,
        ),
        (
            "v_mov_b32 v1, v2\n.La:\n.Lb:\nv_mov_b32 v3, v4\ns_endpgm",
            true,
        ),
        ("v_mov_b32 v1, v2\ns_endpgm\n.Ltail:", false),
    ] {
        let items: Vec<_> = parse_asm(asm)
            .unwrap()
            .into_iter()
            .map(|item| match item {
                AsmItem::Instruction(ins) => Item::Instr(ins.into()),
                AsmItem::Label { name, .. } => Item::Label(name),
                AsmItem::Directive { .. } => unreachable!(),
            })
            .collect();
        let cfg = items_to_flow(&items).unwrap();
        assert_eq!(
            crossblock::has_linear_label(&items, &cfg),
            expected,
            "{asm}"
        );
    }
}

#[test]
fn fast_checks_match_diagnostics_through_joins_and_backedges() {
    use crate::waitcnt::{analyze_asm_queues_fast, verify_flow_waits_clean};

    for target in [Target::Gfx942, Target::Gfx950] {
        for delay in ["", "s_nop 0", "s_nop 4", "s_nop 12"] {
            for body in [
                format!("s_mov_b32 m0, s8\n{delay}\nbuffer_load_dword v0, s[4:7], 0 offen lds"),
                format!("s_cbranch_scc0 .join\nv_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0\n.join:\n{delay}\nv_accvgpr_read v2, a0"),
                format!(".loop:\n{delay}\nv_accvgpr_read v2, a0\nv_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0\ns_cbranch_scc1 .loop"),
            ] {
                let cfg = flow::flow(&format!("{body}\ns_endpgm")).unwrap();
                assert_eq!(audit_flow_hazards_clean(&cfg, target),
                    audit_flow_hazards(&cfg, target).is_empty(), "{body}");
            }
        }

        // The backedge changes the queue at the wait, but the block exit
        // stays empty. Keep the new entry even if no successor gets dirty.
        for count in [0, 1] {
            let body = format!("s_nop 0\n.loop:\ns_waitcnt vmcnt({count})\nv_mov_b32 v3, v2\ns_waitcnt vmcnt(0)\ns_cbranch_scc0 .done\nbuffer_load_dword v2, v0, s[4:7], 0 offen\ns_branch .loop\n.done:\ns_endpgm");
            let cfg = flow::flow(&body).unwrap();
            let queues = analyze_asm_queues_fast(&cfg, target).unwrap();
            assert_eq!(queues[1].vm.len(), 1);
            assert_eq!(queues[1].vm[0].producer_idx, 5);
            assert_eq!(verify_flow_waits_clean(&cfg, target), count == 0);
            assert_eq!(verify_flow_waits(&cfg, target).is_empty(), count == 0);
        }
    }
}

#[test]
fn dense_nop_compaction_preserves_labels_and_required_delays() {
    let nops = "s_nop 0\n".repeat(128);
    let body = format!("{nops}s_cbranch_scc0 .dma\n{nops}.dma:\ns_mov_b32 m0, s5\ns_nop 4\nbuffer_load_dword v0, s[4:7], 0 offen lds\ns_waitcnt vmcnt(0)\ns_barrier\ns_endpgm");
    let out = optimize_binary_asm(&body, Target::Gfx942).unwrap();
    assert_eq!(out.stats.nops_removed, 256);
    assert!(out.assembly.contains(".dma:"));
    assert_eq!(out.assembly.matches("s_nop 0").count(), 1);
    assert!(audit_asm_hazards_for_target(&out.assembly, Target::Gfx942).is_empty());
}

#[test]
fn flow_snapshots_share_unchanged_instructions_and_isolate_wait_edits() {
    let mut items = vec![
        Item::Label("entry".into()),
        Item::Instr(make_nop_instr(1)),
        Item::Instr(make_wait_instr(Some(2), None).unwrap()),
    ];
    let before = items_to_flow(&items).unwrap().instrs;
    items[2] = Item::Instr(make_wait_instr(Some(0), None).unwrap());
    let after = items_to_flow(&items).unwrap().instrs;
    assert!(flow::Instruction::ptr_eq(&before[0], &after[0]));
    assert_eq!(before[1].text, "s_waitcnt vmcnt(2)");
    assert_eq!(after[1].text, "s_waitcnt vmcnt(0)");
    items.swap(1, 2);
    let moved = items_to_flow(&items).unwrap().instrs;
    assert!(flow::Instruction::ptr_eq(&before[0], &moved[1]));
    assert!(flow::Instruction::ptr_eq(&after[1], &moved[0]));
}
