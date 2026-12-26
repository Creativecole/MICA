use super::*;
use mica_ir::{Instr, InstrMod, Operand, ValId};
use std::collections::BTreeSet;

mod async_tests;
mod effects_tests;

fn val(
    id: u32,
    name: &str,
    file: RegFile,
    dwords: u16,
    align: u16,
    pinned: Option<u16>,
    entry_live: bool,
) -> ValueDef {
    ValueDef {
        id: ValId(id),
        name: name.to_owned(),
        file,
        dwords,
        align,
        pinned,
        entry_live,
    }
}

fn rewrite_program(prog: &Program, assignments: &BTreeMap<u32, u16>) -> Program {
    let mut out = prog.clone();
    for ins in &mut out.instrs {
        for op in ins.dsts.iter_mut().chain(ins.srcs.iter_mut()) {
            match op {
                Operand::Virt(id) => {
                    let def = &prog.values[id.0 as usize];
                    *op = Operand::Phys {
                        file: def.file,
                        start: assignments[&id.0],
                        count: def.dwords,
                    };
                }
                Operand::VirtSlice { id, offset, dwords } => {
                    let def = &prog.values[id.0 as usize];
                    *op = Operand::Phys {
                        file: def.file,
                        start: assignments[&id.0] + *offset,
                        count: *dwords,
                    };
                }
                _ => {}
            }
        }
    }
    out
}

fn base_valid_triple() -> (Program, Program, RegAllocClaim) {
    let values = vec![
        val(0, "tid", RegFile::V, 1, 1, Some(0), true),
        val(1, "tile_a", RegFile::V, 4, 4, None, false),
        val(2, "tile_b", RegFile::V, 4, 4, None, false),
        val(3, "acc", RegFile::A, 4, 4, None, false),
        val(4, "kernarg", RegFile::S, 2, 2, Some(0), true),
    ];
    let instrs = vec![
        Instr::op(
            "ds_read_b128",
            vec![Operand::Virt(ValId(1))],
            vec![Operand::Virt(ValId(0))],
            vec![],
        ),
        Instr::op(
            "s_waitcnt",
            vec![],
            vec![],
            vec![InstrMod::WaitCnt {
                counter: "lgkmcnt".into(),
                value: 0,
            }],
        ),
        Instr::op(
            "v_add_f32",
            vec![Operand::VirtSlice {
                id: ValId(2),
                offset: 0,
                dwords: 1,
            }],
            vec![
                Operand::VirtSlice {
                    id: ValId(1),
                    offset: 0,
                    dwords: 1,
                },
                Operand::Virt(ValId(0)),
            ],
            vec![],
        ),
        Instr::op(
            "v_mfma_f32_16x16x16_bf16",
            vec![Operand::Virt(ValId(3))],
            vec![
                Operand::VirtSlice {
                    id: ValId(1),
                    offset: 0,
                    dwords: 2,
                },
                Operand::VirtSlice {
                    id: ValId(2),
                    offset: 0,
                    dwords: 2,
                },
                Operand::Int(0),
            ],
            vec![],
        ),
        Instr::op(
            "s_mov_b32",
            vec![Operand::Named("m0".into())],
            vec![Operand::VirtSlice {
                id: ValId(4),
                offset: 0,
                dwords: 1,
            }],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let vprog = Program {
        name: "valid_kernel".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [true, false, false],
    };
    let assignments = BTreeMap::from([(0, 0), (1, 4), (2, 8), (3, 0), (4, 0)]);
    let pprog = rewrite_program(&vprog, &assignments);
    let claim = RegAllocClaim {
        assignments,
        vgpr_allocated: 12,
        sgpr_allocated: 2,
        agpr_allocated: 4,
        vgpr_peak_live: Some(9), // tid(1) + tile_a(4) + tile_b(4) at instr 2
        sgpr_peak_live: Some(2), // kernarg(2)
        agpr_peak_live: Some(0), // acc is defined at instr 3 and never read afterward
    };
    (vprog, pprog, claim)
}

#[test]
fn accepts_clean_valid_allocation_and_inserted_nops() {
    let (vprog, mut pprog, claim) = base_valid_triple();
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(
        rep.status, "CHECKED",
        "unexpected violations: {:?}",
        rep.violations
    );
    assert!(rep.violations.is_empty());
    assert_eq!(rep.recomputed_allocated, [12, 2, 4]);
    assert_eq!(rep.recomputed_peak_live, [9, 2, 0]);
    assert_eq!(rep.async_loads_tracked, 1);
    assert!(rep.interference_pairs_checked >= 3);

    // Insert a pure hazard `s_nop 0` before s_endpgm: rejected when allow_inserted_nops=false,
    // accepted when allow_inserted_nops=true.
    pprog
        .instrs
        .insert(5, Instr::op("s_nop", vec![], vec![Operand::Int(0)], vec![]));
    let strict_rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(strict_rep.status, "FAILED");
    assert!(strict_rep
        .violations
        .iter()
        .any(|v| v.code == "IR_LENGTH_MISMATCH"));

    let post_hazards_rep = validate_regalloc(&vprog, &pprog, &claim, true);
    assert_eq!(
        post_hazards_rep.status, "CHECKED",
        "unexpected violations: {:?}",
        post_hazards_rep.violations
    );
}

#[test]
fn mutation_1_live_overlap_caught() {
    let (vprog, _, mut claim) = base_valid_triple();
    // Overlap tile_b (id 2) onto tile_a (id 1) at v[4:7].
    claim.assignments.insert(2, 4);
    claim.vgpr_allocated = 8;
    let pprog = rewrite_program(&vprog, &claim.assignments);
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
}

#[test]
fn mutation_2_partial_tuple_overlap_caught() {
    let (mut vprog, _, mut claim) = base_valid_triple();
    // Set tile_b align=2 and place at v[6:9], overlapping tile_a v[4:7] on v[6:7].
    vprog.values[2].align = 2;
    claim.assignments.insert(2, 6);
    claim.vgpr_allocated = 10;
    let pprog = rewrite_program(&vprog, &claim.assignments);
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
}

#[test]
fn mutation_3_broken_pinned_caught() {
    let (vprog, _, mut claim) = base_valid_triple();
    claim.assignments.insert(0, 1); // tid pinned to v0
    let pprog = rewrite_program(&vprog, &claim.assignments);
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep.violations.iter().any(|v| v.code == "PINNED_MISMATCH"));
}

#[test]
fn mutation_4_broken_alignment_caught_for_pinned_and_unpinned() {
    let (mut vprog, _, mut claim) = base_valid_triple();
    // Unpinned 4-aligned tile_a placed at v2.
    claim.assignments.insert(1, 2);
    let pprog = rewrite_program(&vprog, &claim.assignments);
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "ALIGNMENT_VIOLATION" && v.values == vec![1]));

    // Pinned 4-aligned value pinned to misaligned s1.
    vprog.values[4].align = 2;
    vprog.values[4].pinned = Some(1);
    claim.assignments.insert(1, 4);
    claim.assignments.insert(4, 1);
    claim.sgpr_allocated = 3;
    let pprog2 = rewrite_program(&vprog, &claim.assignments);
    let rep2 = validate_regalloc(&vprog, &pprog2, &claim, false);
    assert_eq!(rep2.status, "FAILED");
    assert!(rep2
        .violations
        .iter()
        .any(|v| v.code == "ALIGNMENT_VIOLATION" && v.values == vec![4]));
}

#[test]
fn mutation_5_exceeds_hardware_limit_caught() {
    let (vprog, _, mut claim) = base_valid_triple();
    claim.assignments.insert(2, 256);
    claim.vgpr_allocated = 260;
    let pprog = rewrite_program(&vprog, &claim.assignments);
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "PHYS_RANGE_EXCEEDS_LIMIT"));
}

#[test]
fn mutation_6_reg_file_mismatch_caught() {
    let (vprog, mut pprog, claim) = base_valid_triple();
    // Corrupt dst of ds_read_b128 from V to S in physical IR.
    pprog.instrs[0].dsts[0] = Operand::Phys {
        file: RegFile::S,
        start: 4,
        count: 4,
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep.violations.iter().any(|v| v.code == "REG_FILE_MISMATCH"));
}

#[test]
fn mutation_7_deleted_assignment_caught() {
    let (vprog, pprog, mut claim) = base_valid_triple();
    claim.assignments.remove(&2);
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "MISSING_ASSIGNMENT" && v.values == vec![2]));
}

#[test]
fn mutation_8_mutated_single_src_operand_in_physical_ir_caught() {
    let (vprog, mut pprog, claim) = base_valid_triple();
    pprog.instrs[2].srcs[1] = Operand::Phys {
        file: RegFile::V,
        start: 99,
        count: 1,
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "OPERAND_REWRITE_MISMATCH" && v.instr_index == Some(2)));
}

#[test]
fn mutation_9_loop_backedge_early_reuse_caught() {
    // Value `acc` is live across the loop backedge; reusing its register for `tmp` inside
    // the loop body must be caught by backward CFG fixpoint liveness.
    let values = vec![
        val(0, "cnt", RegFile::S, 1, 1, Some(2), true),
        val(1, "acc", RegFile::V, 1, 1, None, false),
        val(2, "tmp", RegFile::V, 1, 1, None, false),
    ];
    let instrs = vec![
        Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(1))],
            vec![Operand::Int(0)],
            vec![],
        ),
        Instr::label(".Lloop"),
        Instr::op(
            "v_add_f32",
            vec![Operand::Virt(ValId(1))],
            vec![Operand::Virt(ValId(1)), Operand::Int(1)],
            vec![],
        ),
        Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(2))],
            vec![Operand::Int(42)],
            vec![],
        ),
        Instr::op(
            "s_sub_u32",
            vec![Operand::Virt(ValId(0))],
            vec![Operand::Virt(ValId(0)), Operand::Int(1)],
            vec![],
        ),
        Instr::op(
            "s_cbranch_scc0",
            vec![],
            vec![Operand::Label(".Lloop".into())],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let vprog = Program {
        name: "loop_test".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [true, false, false],
    };
    // Illegal reuse: `tmp` (2) shares v0 with `acc` (1), which is live around `.Lloop`.
    let bad_assign = BTreeMap::from([(0, 2), (1, 0), (2, 0)]);
    let pprog = rewrite_program(&vprog, &bad_assign);
    let claim = RegAllocClaim {
        assignments: bad_assign,
        vgpr_allocated: 1,
        sgpr_allocated: 3,
        agpr_allocated: 0,
        vgpr_peak_live: Some(1),
        sgpr_peak_live: Some(1),
        agpr_peak_live: Some(0),
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
}

#[test]
fn mutation_10_unwaited_async_load_overwrite_and_unordered_smem_caught() {
    // Dead async buffer_load targeting v4; allocator reuses v4 for `tmp` before vmcnt(0).
    let values = vec![
        val(0, "tid", RegFile::V, 1, 1, Some(0), true),
        val(1, "rsrc", RegFile::S, 4, 4, Some(4), true),
        val(2, "dead_ld", RegFile::V, 1, 1, None, false),
        val(3, "tmp", RegFile::V, 1, 1, None, false),
    ];
    let instrs = vec![
        Instr::op(
            "buffer_load_dword",
            vec![Operand::Virt(ValId(2))],
            vec![
                Operand::Virt(ValId(0)),
                Operand::Virt(ValId(1)),
                Operand::Int(0),
            ],
            vec![InstrMod::Flag("offen".into())],
        ),
        Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(3))],
            vec![Operand::Int(7)],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let vprog = Program {
        name: "dead_async".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    // Both dead_ld and tmp assigned v1: no liveness overlap, but ASYNC_LOAD_OVERWRITE!
    let assign = BTreeMap::from([(0, 0), (1, 4), (2, 1), (3, 1)]);
    let pprog = rewrite_program(&vprog, &assign);
    let claim = RegAllocClaim {
        assignments: assign,
        vgpr_allocated: 2,
        sgpr_allocated: 8,
        agpr_allocated: 0,
        vgpr_peak_live: Some(1),
        sgpr_peak_live: Some(4),
        agpr_peak_live: Some(0),
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "ASYNC_LOAD_OVERWRITE"));

    // Unordered SMEM: s_load_dword followed by ds_read + lgkmcnt(1) STILL leaves s_load in flight!
    let smem_vals = vec![
        val(0, "kptr", RegFile::S, 2, 2, Some(0), true),
        val(1, "tid", RegFile::V, 1, 1, Some(0), true),
        val(2, "sval", RegFile::S, 1, 1, None, false),
        val(3, "vval", RegFile::V, 1, 1, None, false),
        val(4, "sout", RegFile::S, 1, 1, None, false),
    ];
    let smem_instrs = vec![
        Instr::op(
            "s_load_dword",
            vec![Operand::Virt(ValId(2))],
            vec![Operand::Virt(ValId(0)), Operand::Int(0)],
            vec![],
        ),
        Instr::op(
            "ds_read_b32",
            vec![Operand::Virt(ValId(3))],
            vec![Operand::Virt(ValId(1))],
            vec![],
        ),
        Instr::op(
            "s_waitcnt",
            vec![],
            vec![],
            vec![InstrMod::WaitCnt {
                counter: "lgkmcnt".into(),
                value: 1,
            }],
        ),
        Instr::op(
            "s_mov_b32",
            vec![Operand::Virt(ValId(4))],
            vec![Operand::Virt(ValId(2))],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let smem_vprog = Program {
        name: "smem_unordered".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: smem_vals,
        instrs: smem_instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let smem_assign = BTreeMap::from([(0, 0), (1, 0), (2, 2), (3, 1), (4, 3)]);
    let smem_pprog = rewrite_program(&smem_vprog, &smem_assign);
    let smem_claim = RegAllocClaim {
        assignments: smem_assign,
        vgpr_allocated: 2,
        sgpr_allocated: 4,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let smem_rep = validate_regalloc(&smem_vprog, &smem_pprog, &smem_claim, false);
    assert_eq!(smem_rep.status, "FAILED");
    assert!(smem_rep
        .violations
        .iter()
        .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"));
}

#[test]
fn mutation_11_forged_resource_stats_caught() {
    let (vprog, pprog, mut claim) = base_valid_triple();
    claim.vgpr_allocated = 4; // forged lower than actual 12
    claim.vgpr_peak_live = Some(2); // forged lower than actual 9
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "RESOURCE_ALLOCATED_MISMATCH"));
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "RESOURCE_PEAK_LIVE_MISMATCH"));
}

#[test]
fn rmw_instruction_preserves_dst_liveness_across_definition() {
    // `v_fmac_f32 acc, x, y` reads AND writes `acc`; `x` cannot share a register with `acc`!
    let values = vec![
        val(0, "acc", RegFile::V, 1, 1, None, false),
        val(1, "x", RegFile::V, 1, 1, None, false),
    ];
    let instrs = vec![
        Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(0))],
            vec![Operand::Int(1)],
            vec![],
        ),
        Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(1))],
            vec![Operand::Int(2)],
            vec![],
        ),
        Instr::op(
            "v_fmac_f32",
            vec![Operand::Virt(ValId(0))],
            vec![Operand::Virt(ValId(1)), Operand::Int(3)],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let vprog = Program {
        name: "rmw_test".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    // Illegal: assigning both `acc` and `x` to v0 clobbers `acc` before `v_fmac_f32`!
    let assign = BTreeMap::from([(0, 0), (1, 0)]);
    let pprog = rewrite_program(&vprog, &assign);
    let claim = RegAllocClaim {
        assignments: assign,
        vgpr_allocated: 1,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));
}

#[test]
fn explicit_phys_conflict_and_named_reg_corruption_caught() {
    let (mut vprog, mut pprog, claim) = base_valid_triple();
    // Corrupt named register `m0` -> `vcc` in physical IR.
    pprog.instrs[4].dsts[0] = Operand::Named("vcc".into());
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "NAMED_REG_MISMATCH"));

    // Explicit Operand::Phys v5 conflicts with live tile_a (v[4:7]) at instr 2.
    vprog.instrs[2].srcs.push(Operand::Phys {
        file: RegFile::V,
        start: 5,
        count: 1,
    });
    let pprog2 = rewrite_program(&vprog, &claim.assignments);
    let rep2 = validate_regalloc(&vprog, &pprog2, &claim, false);
    assert_eq!(rep2.status, "FAILED");
    assert!(rep2
        .violations
        .iter()
        .any(|v| v.code == "EXPLICIT_PHYS_CONFLICT"));
}

#[test]
fn validate_regalloc_json_roundtrips() {
    let (vprog, pprog, claim) = base_valid_triple();
    let vj = serde_json::to_string(&vprog).unwrap();
    let pj = serde_json::to_string(&pprog).unwrap();
    let cj = serde_json::to_string(&claim).unwrap();
    let rep = validate_regalloc_json(&vj, &pj, &cj, false).unwrap();
    assert_eq!(rep.status, "CHECKED");
}

#[test]
fn rejects_entry_live_overlap_and_cfg_errors() {
    // Two entry-live SGPRs overlapping in a 0-instruction program.
    let vprog = Program {
        name: "entry_overlap".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            val(0, "kptr", RegFile::S, 2, 2, Some(0), true),
            val(1, "wgid", RegFile::S, 1, 1, Some(1), true),
        ],
        instrs: vec![],
        user_sgpr_count: 2,
        workgroup_ids: [true, false, false],
    };
    let assign = BTreeMap::from([(0, 0), (1, 1)]);
    let claim = RegAllocClaim {
        assignments: assign,
        vgpr_allocated: 0,
        sgpr_allocated: 2,
        agpr_allocated: 0,
        vgpr_peak_live: Some(0),
        sgpr_peak_live: Some(0),
        agpr_peak_live: Some(0),
    };
    let rep = validate_regalloc(&vprog, &vprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "ENTRY_LIVE_OVERLAP"));

    // Duplicate label & unresolved branch.
    let cfg_prog = Program {
        name: "bad_cfg".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![],
        instrs: vec![
            Instr::label(".Ldup"),
            Instr::label(".Ldup"),
            Instr::op(
                "s_branch",
                vec![],
                vec![Operand::Label(".Lmissing".into())],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let empty_claim = RegAllocClaim {
        assignments: BTreeMap::new(),
        vgpr_allocated: 0,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let cfg_rep = validate_regalloc(&cfg_prog, &cfg_prog, &empty_claim, false);
    assert_eq!(cfg_rep.status, "FAILED");
    assert!(cfg_rep
        .violations
        .iter()
        .any(|v| v.code == "CFG_DUPLICATE_LABEL"));
    assert!(cfg_rep
        .violations
        .iter()
        .any(|v| v.code == "CFG_UNRESOLVED_BRANCH"));
}

#[test]
fn rejects_malformed_value_table_and_unresolved_virtual_without_panicking() {
    let vprog = Program {
        name: "malformed".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![val(5, "bad_id", RegFile::V, 0, 0, None, false)],
        instrs: vec![
            Instr::op(
                "v_mov_b32",
                vec![Operand::VirtSlice {
                    id: ValId(5),
                    offset: 0,
                    dwords: 1,
                }],
                vec![Operand::Virt(ValId(99))],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let claim = RegAllocClaim {
        assignments: BTreeMap::from([(5, 0), (123, 0)]),
        vgpr_allocated: 0,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    // Passing virtual_prog as physical_prog leaves unresolved virtual operands.
    let rep = validate_regalloc(&vprog, &vprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    let codes: BTreeSet<&str> = rep.violations.iter().map(|v| v.code.as_str()).collect();
    assert!(codes.contains("VALUE_TABLE_ID_MISMATCH"));
    assert!(codes.contains("VALUE_INVALID_DWORDS"));
    assert!(codes.contains("VALUE_INVALID_ALIGN"));
    assert!(codes.contains("UNKNOWN_ASSIGNMENT_ID"));
    assert!(codes.contains("UNKNOWN_VIRTUAL_VALUE"));
    assert!(codes.contains("INVALID_VIRT_SLICE"));
    assert!(codes.contains("UNRESOLVED_VIRTUAL_OPERAND"));
}

#[test]
fn rejects_multi_dst_overlap_and_invalid_inserted_nop() {
    let values = vec![
        val(0, "d0", RegFile::V, 1, 1, None, false),
        val(1, "d1", RegFile::V, 1, 1, None, false),
    ];
    let vprog = Program {
        name: "multi_dst".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs: vec![
            Instr::op(
                "v_add_co_u32",
                vec![Operand::Virt(ValId(0)), Operand::Virt(ValId(1))],
                vec![Operand::Int(1), Operand::Int(2)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    // Illegal: two destinations of the same instruction assigned the same register v0.
    let bad_assign = BTreeMap::from([(0, 0), (1, 0)]);
    let bad_pprog = rewrite_program(&vprog, &bad_assign);
    let bad_claim = RegAllocClaim {
        assignments: bad_assign,
        vgpr_allocated: 1,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep = validate_regalloc(&vprog, &bad_pprog, &bad_claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"));

    // Valid assignment, but physical IR inserts an illegal `s_nop 20` (> 15) under allow_inserted_nops=true.
    let good_assign = BTreeMap::from([(0, 0), (1, 1)]);
    let mut pprog_bad_nop = rewrite_program(&vprog, &good_assign);
    pprog_bad_nop.instrs.insert(
        1,
        Instr::op("s_nop", vec![], vec![Operand::Int(20)], vec![]),
    );
    let good_claim = RegAllocClaim {
        assignments: good_assign,
        vgpr_allocated: 2,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: Some(0),
        sgpr_peak_live: Some(0),
        agpr_peak_live: Some(0),
    };
    let rep_nop = validate_regalloc(&vprog, &pprog_bad_nop, &good_claim, true);
    assert_eq!(rep_nop.status, "FAILED");
    assert!(rep_nop
        .violations
        .iter()
        .any(|v| v.code == "IR_REWRITE_MISMATCH" || v.code == "IR_LENGTH_MISMATCH"));
}

#[test]
fn rejects_sgpr_and_unified_vgpr_agpr_limits() {
    let vprog = Program {
        name: "limit_test".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            val(0, "s_over", RegFile::S, 4, 4, None, false),
            val(1, "v_hi", RegFile::V, 4, 4, None, false),
            val(2, "a_hi", RegFile::A, 4, 4, None, false),
        ],
        instrs: vec![Instr::op("s_endpgm", vec![], vec![], vec![])],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let assign = BTreeMap::from([(0, 100), (1, 256), (2, 256)]);
    let claim = RegAllocClaim {
        assignments: assign,
        vgpr_allocated: 260,
        sgpr_allocated: 104,
        agpr_allocated: 260,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep = validate_regalloc(&vprog, &vprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    let codes: BTreeSet<&str> = rep.violations.iter().map(|v| v.code.as_str()).collect();
    assert!(codes.contains("SGPR_LIMIT_EXCEEDED"));
    assert!(codes.contains("UNIFIED_VGPR_AGPR_EXCEEDS_LIMIT"));
    assert!(codes.contains("PHYS_RANGE_EXCEEDS_LIMIT"));
}
