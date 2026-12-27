use super::*;

#[test]
fn rejects_async_overwrite_and_read_after_16_unwaited_ds_reads() {
    // 16 unwaited ds_read_b32 instructions (exceeding max_lgkmcnt = 15) must NOT evict
    // the earliest load targeting v1 when no `s_waitcnt` is issued.
    let mut base_values = vec![val(0, "addr", RegFile::V, 1, 1, Some(0), true)];
    let mut base_instrs = Vec::new();
    let mut base_assign = BTreeMap::from([(0u32, 0u16)]);
    for k in 0..16u32 {
        let vid = k + 1;
        base_values.push(val(vid, &format!("ld{k}"), RegFile::V, 1, 1, None, false));
        base_assign.insert(vid, vid as u16);
        base_instrs.push(Instr::op(
            "ds_read_b32",
            vec![Operand::Virt(ValId(vid))],
            vec![Operand::Virt(ValId(0))],
            vec![],
        ));
    }

    // Case 1: Overwrite v1 (same physical reg as dead ld0) without any s_waitcnt.
    let mut ow_values = base_values.clone();
    ow_values.push(val(17, "clobber", RegFile::V, 1, 1, None, false));
    let mut ow_instrs = base_instrs.clone();
    ow_instrs.push(Instr::op(
        "v_mov_b32",
        vec![Operand::Virt(ValId(17))],
        vec![Operand::Int(99)],
        vec![],
    ));
    ow_instrs.push(Instr::op("s_endpgm", vec![], vec![], vec![]));
    let mut ow_assign = base_assign.clone();
    ow_assign.insert(17, 1);
    let ow_vprog = Program {
        name: "unwaited_16_ds_overwrite".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: ow_values,
        instrs: ow_instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let ow_pprog = rewrite_program(&ow_vprog, &ow_assign);
    let ow_claim = RegAllocClaim {
        assignments: ow_assign,
        vgpr_allocated: 17,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let ow_rep = validate_regalloc(&ow_vprog, &ow_pprog, &ow_claim, false);
    assert_eq!(ow_rep.status, "FAILED");
    assert!(
        ow_rep
            .violations
            .iter()
            .any(|v| v.code == "ASYNC_LOAD_OVERWRITE"),
        "expected ASYNC_LOAD_OVERWRITE, got: {:?}",
        ow_rep.violations
    );

    // Case 2: Read v1 (ld0) after 16 unwaited ds_read_b32 with no s_waitcnt.
    let mut rd_values = base_values;
    rd_values.push(val(17, "out", RegFile::V, 1, 1, None, false));
    let mut rd_instrs = base_instrs;
    rd_instrs.push(Instr::op(
        "v_add_f32",
        vec![Operand::Virt(ValId(17))],
        vec![Operand::Virt(ValId(1)), Operand::Int(1)],
        vec![],
    ));
    rd_instrs.push(Instr::op("s_endpgm", vec![], vec![], vec![]));
    let mut rd_assign = base_assign;
    rd_assign.insert(17, 17);
    let rd_vprog = Program {
        name: "unwaited_16_ds_read".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: rd_values,
        instrs: rd_instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let rd_pprog = rewrite_program(&rd_vprog, &rd_assign);
    let rd_claim = RegAllocClaim {
        assignments: rd_assign.clone(),
        vgpr_allocated: 18,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rd_rep = validate_regalloc(&rd_vprog, &rd_pprog, &rd_claim, false);
    assert_eq!(rd_rep.status, "FAILED");
    assert!(
        rd_rep
            .violations
            .iter()
            .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"),
        "expected ASYNC_LOAD_UNWAITED_READ, got: {:?}",
        rd_rep.violations
    );

    // Case 3: `s_waitcnt lgkmcnt(15)` (equal to max_lgkmcnt) must NOT drain ld0, whereas
    // `s_waitcnt lgkmcnt(14)` drains ld0 (younger saturated at 15 >= 14) and passes.
    let mut wait15_vprog = rd_vprog.clone();
    wait15_vprog.instrs.insert(
        16,
        Instr::op(
            "s_waitcnt",
            vec![],
            vec![],
            vec![InstrMod::WaitCnt {
                counter: "lgkmcnt".into(),
                value: 15,
            }],
        ),
    );
    let wait15_pprog = rewrite_program(&wait15_vprog, &rd_assign);
    let wait15_rep = validate_regalloc(&wait15_vprog, &wait15_pprog, &rd_claim, false);
    assert_eq!(wait15_rep.status, "FAILED");
    assert!(wait15_rep
        .violations
        .iter()
        .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"));

    let mut wait14_vprog = rd_vprog;
    wait14_vprog.instrs.insert(
        16,
        Instr::op(
            "s_waitcnt",
            vec![],
            vec![],
            vec![InstrMod::WaitCnt {
                counter: "lgkmcnt".into(),
                value: 14,
            }],
        ),
    );
    let wait14_pprog = rewrite_program(&wait14_vprog, &rd_assign);
    let wait14_rep = validate_regalloc(&wait14_vprog, &wait14_pprog, &rd_claim, false);
    assert_eq!(
        wait14_rep.status, "CHECKED",
        "expected lgkmcnt(14) to drain ld0 cleanly, got: {:?}",
        wait14_rep.violations
    );
}

#[test]
fn rejects_virtual_value_clobbering_live_explicit_phys_across_instructions() {
    // Explicit v5 is written at instr 0 and read at instr 2; assigning %tmp to v5 at instr 1
    // clobbers live v5 across instructions.
    let v5 = Operand::Phys {
        file: RegFile::V,
        start: 5,
        count: 1,
    };
    let values = vec![
        val(0, "tmp", RegFile::V, 1, 1, None, false),
        val(1, "out", RegFile::V, 1, 1, None, false),
    ];
    let instrs = vec![
        Instr::op(
            "v_mov_b32",
            vec![v5.clone()],
            vec![Operand::Int(123)],
            vec![],
        ),
        Instr::op(
            "v_mov_b32",
            vec![Operand::Virt(ValId(0))],
            vec![Operand::Int(7)],
            vec![],
        ),
        Instr::op(
            "v_add_f32",
            vec![Operand::Virt(ValId(1))],
            vec![v5.clone(), Operand::Virt(ValId(0))],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let vprog = Program {
        name: "explicit_phys_cross_instr".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: values.clone(),
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let assign = BTreeMap::from([(0, 5), (1, 6)]);
    let pprog = rewrite_program(&vprog, &assign);
    let claim = RegAllocClaim {
        assignments: assign.clone(),
        vgpr_allocated: 7,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(
        rep.violations
            .iter()
            .any(|v| v.code == "EXPLICIT_PHYS_CONFLICT" && v.instr_index == Some(1)),
        "expected cross-instruction EXPLICIT_PHYS_CONFLICT at instr 1, got: {:?}",
        rep.violations
    );

    // Also check the strictly cross-instruction case where %tmp is dead before v5 is read
    // (so %tmp is not live at instr 0 or instr 2, only defined at instr 1).
    let dead_tmp_vprog = Program {
        name: "explicit_phys_dead_clobber".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs: vec![
            Instr::op(
                "v_mov_b32",
                vec![v5.clone()],
                vec![Operand::Int(123)],
                vec![],
            ),
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(0))],
                vec![Operand::Int(7)],
                vec![],
            ),
            Instr::op(
                "v_add_f32",
                vec![Operand::Virt(ValId(1))],
                vec![v5, Operand::Int(1)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let dead_tmp_pprog = rewrite_program(&dead_tmp_vprog, &assign);
    let dead_rep = validate_regalloc(&dead_tmp_vprog, &dead_tmp_pprog, &claim, false);
    assert_eq!(dead_rep.status, "FAILED");
    assert!(
        dead_rep
            .violations
            .iter()
            .any(|v| v.code == "EXPLICIT_PHYS_CONFLICT" && v.instr_index == Some(1)),
        "expected cross-instruction EXPLICIT_PHYS_CONFLICT at instr 1, got: {:?}",
        dead_rep.violations
    );
}

#[test]
fn rejects_rmw_s_bitset0_b32_overlap() {
    // `s_bitset0_b32 mask, bit` is read-modify-write on `mask`, so `mask` remains live across
    // `bit`'s definition and cannot share `s0` with `bit`.
    let values = vec![
        val(0, "mask", RegFile::S, 1, 1, None, false),
        val(1, "bit", RegFile::S, 1, 1, None, false),
    ];
    let instrs = vec![
        Instr::op(
            "s_mov_b32",
            vec![Operand::Virt(ValId(0))],
            vec![Operand::Int(0xff)],
            vec![],
        ),
        Instr::op(
            "s_mov_b32",
            vec![Operand::Virt(ValId(1))],
            vec![Operand::Int(3)],
            vec![],
        ),
        Instr::op(
            "s_bitset0_b32",
            vec![Operand::Virt(ValId(0))],
            vec![Operand::Virt(ValId(1))],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let vprog = Program {
        name: "rmw_s_bitset0".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let assign = BTreeMap::from([(0, 0), (1, 0)]);
    let pprog = rewrite_program(&vprog, &assign);
    let claim = RegAllocClaim {
        assignments: assign,
        vgpr_allocated: 0,
        sgpr_allocated: 1,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(
        rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"),
        "expected LIVE_OVERLAP for s_bitset0_b32 RMW dst alias, got: {:?}",
        rep.violations
    );
}

#[test]
fn clock_op_is_unordered_and_waitcnt_is_case_insensitive() {
    // `s_memtime` is unordered on LGKM: a younger `ds_read_b32` + `lgkmcnt(1)` must NOT drain
    // `s_memtime`, whereas an uppercase `S_WAITCNT lgkmcnt(0)` drains it cleanly.
    let values = vec![
        val(0, "tid", RegFile::V, 1, 1, Some(0), true),
        val(1, "clk", RegFile::S, 2, 2, None, false),
        val(2, "vval", RegFile::V, 1, 1, None, false),
        val(3, "clk_out", RegFile::S, 2, 2, None, false),
    ];
    let mk_prog = |wait_mnem: &str, lgkm: u8| Program {
        name: "clock_unordered".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: values.clone(),
        instrs: vec![
            Instr::op("s_memtime", vec![Operand::Virt(ValId(1))], vec![], vec![]),
            Instr::op(
                "ds_read_b32",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op(
                wait_mnem,
                vec![],
                vec![],
                vec![InstrMod::WaitCnt {
                    counter: "lgkmcnt".into(),
                    value: lgkm,
                }],
            ),
            Instr::op(
                "s_mov_b64",
                vec![Operand::Virt(ValId(3))],
                vec![Operand::Virt(ValId(1))],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let assign = BTreeMap::from([(0, 0), (1, 2), (2, 1), (3, 4)]);
    let claim = RegAllocClaim {
        assignments: assign.clone(),
        vgpr_allocated: 2,
        sgpr_allocated: 6,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };

    // lgkmcnt(1) leaves unordered s_memtime in flight -> FAILED (ASYNC_LOAD_UNWAITED_READ).
    let vprog1 = mk_prog("s_waitcnt", 1);
    let pprog1 = rewrite_program(&vprog1, &assign);
    let rep1 = validate_regalloc(&vprog1, &pprog1, &claim, false);
    assert_eq!(rep1.status, "FAILED");
    assert!(rep1
        .violations
        .iter()
        .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"));

    // Uppercase `S_WAITCNT` with lgkmcnt(0) drains s_memtime -> CHECKED.
    let vprog0 = mk_prog("S_WAITCNT", 0);
    let pprog0 = rewrite_program(&vprog0, &assign);
    let rep0 = validate_regalloc(&vprog0, &pprog0, &claim, false);
    assert_eq!(
        rep0.status, "CHECKED",
        "expected uppercase S_WAITCNT lgkmcnt(0) to drain s_memtime, got: {:?}",
        rep0.violations
    );
}

#[test]
fn rejects_overlap_across_exec_narrowed_vgpr_write() {
    let vprog = Program {
        name: "exec_narrow_verify".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "saved".into(),
                file: RegFile::S,
                dwords: 2,
                align: 2,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(1),
                name: "x".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: Some(0),
                entry_live: true,
            },
            ValueDef {
                id: ValId(2),
                name: "dst".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(3),
                name: "other".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
        ],
        instrs: vec![
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Int(1)],
                vec![],
            ),
            Instr::op(
                "s_and_saveexec_b64",
                vec![Operand::Virt(ValId(0))],
                vec![Operand::Named("vcc".into())],
                vec![],
            ),
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(3))],
                vec![Operand::Virt(ValId(1))],
                vec![],
            ),
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Int(2)],
                vec![],
            ),
            Instr::op(
                "s_mov_b64",
                vec![Operand::Named("exec".into())],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op(
                "v_add_u32",
                vec![Operand::Virt(ValId(1))],
                vec![Operand::Virt(ValId(2)), Operand::Virt(ValId(3))],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let mut bad_assign = BTreeMap::new();
    bad_assign.insert(0, 2);
    bad_assign.insert(1, 0);
    bad_assign.insert(2, 1);
    bad_assign.insert(3, 1); // overlaps dst across EXEC-narrowed write!
    let pprog = rewrite_program(&vprog, &bad_assign);
    let claim = RegAllocClaim {
        assignments: bad_assign,
        vgpr_allocated: 2,
        sgpr_allocated: 4,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, false);
    assert_eq!(rep.status, "FAILED");
    assert!(
        rep.violations.iter().any(|v| v.code == "LIVE_OVERLAP"),
        "expected LIVE_OVERLAP for EXEC-narrowed partial write, got {:?}",
        rep.violations
    );
}

#[test]
fn accepts_labeled_inserted_nop_and_rejects_partial_mfma_c_overlap_and_flat_ordering() {
    // 1. Label transferred from consumer to leading inserted `s_nop` must verify cleanly.
    let mut labeled_use = Instr::op(
        "v_add_u32",
        vec![Operand::Virt(ValId(1))],
        vec![Operand::Virt(ValId(0)), Operand::Int(1)],
        vec![],
    );
    labeled_use.label = Some(".Ltarget".into());
    let vprog = Program {
        name: "labeled_nop_transfer".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            val(0, "x", RegFile::V, 1, 1, Some(0), true),
            val(1, "y", RegFile::V, 1, 1, None, false),
        ],
        instrs: vec![labeled_use, Instr::op("s_endpgm", vec![], vec![], vec![])],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let assign = BTreeMap::from([(0, 0), (1, 1)]);
    let mut pprog = rewrite_program(&vprog, &assign);
    // Transfer `.Ltarget` from instr 0 onto a leading inserted `s_nop 0`.
    let lbl = pprog.instrs[0].label.take();
    let mut nop = Instr::op("s_nop", vec![], vec![Operand::Int(0)], vec![]);
    nop.label = lbl;
    pprog.instrs.insert(0, nop);
    let claim = RegAllocClaim {
        assignments: assign,
        vgpr_allocated: 2,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep = validate_regalloc(&vprog, &pprog, &claim, true);
    assert_eq!(
        rep.status, "CHECKED",
        "label transferred onto inserted s_nop must pass correspondence: {:?}",
        rep.violations
    );

    // 2. Partial overlap between MFMA dst and accumulator C must fail MATRIX_INPUT_OVERLAP.
    let mfma_partial = Program {
        name: "mfma_partial_c".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            val(0, "a", RegFile::V, 2, 2, Some(0), true),
            val(1, "b", RegFile::V, 2, 2, Some(2), true),
            val(2, "c", RegFile::A, 4, 2, Some(0), true),
            val(3, "d", RegFile::A, 4, 2, None, false),
        ],
        instrs: vec![
            Instr::op(
                "v_mfma_f32_16x16x16_f16",
                vec![Operand::Virt(ValId(3))],
                vec![
                    Operand::Virt(ValId(0)),
                    Operand::Virt(ValId(1)),
                    Operand::Virt(ValId(2)),
                ],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let bad_c_assign = BTreeMap::from([(0, 0), (1, 2), (2, 0), (3, 2)]);
    let bad_c_pprog = rewrite_program(&mfma_partial, &bad_c_assign);
    let bad_c_claim = RegAllocClaim {
        assignments: bad_c_assign,
        vgpr_allocated: 4,
        sgpr_allocated: 0,
        agpr_allocated: 6,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep_c = validate_regalloc(&mfma_partial, &bad_c_pprog, &bad_c_claim, false);
    assert_eq!(rep_c.status, "FAILED");
    assert!(
        rep_c
            .violations
            .iter()
            .any(|v| v.code == "MATRIX_INPUT_OVERLAP"),
        "partial D/C overlap must fail MATRIX_INPUT_OVERLAP: {:?}",
        rep_c.violations
    );

    // 3. Two flat_load_dword ops cannot order each other via vmcnt(1)/lgkmcnt(1).
    let flat_vprog = Program {
        name: "flat_unordered_pair".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            val(0, "p0", RegFile::V, 2, 2, Some(0), true),
            val(1, "p1", RegFile::V, 2, 2, Some(2), true),
            val(2, "x0", RegFile::V, 1, 1, None, false),
            val(3, "x1", RegFile::V, 1, 1, None, false),
            val(4, "out", RegFile::V, 1, 1, None, false),
        ],
        instrs: vec![
            Instr::op(
                "flat_load_dword",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op(
                "flat_load_dword",
                vec![Operand::Virt(ValId(3))],
                vec![Operand::Virt(ValId(1))],
                vec![],
            ),
            Instr::op(
                "s_waitcnt",
                vec![],
                vec![],
                vec![
                    InstrMod::WaitCnt {
                        counter: "vmcnt".into(),
                        value: 1,
                    },
                    InstrMod::WaitCnt {
                        counter: "lgkmcnt".into(),
                        value: 1,
                    },
                ],
            ),
            Instr::op(
                "v_add_u32",
                vec![Operand::Virt(ValId(4))],
                vec![Operand::Virt(ValId(2)), Operand::Int(1)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let flat_assign = BTreeMap::from([(0, 0), (1, 2), (2, 4), (3, 5), (4, 6)]);
    let flat_pprog = rewrite_program(&flat_vprog, &flat_assign);
    let flat_claim = RegAllocClaim {
        assignments: flat_assign,
        vgpr_allocated: 7,
        sgpr_allocated: 0,
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    let rep_f = validate_regalloc(&flat_vprog, &flat_pprog, &flat_claim, false);
    assert_eq!(rep_f.status, "FAILED");
    assert!(
        rep_f
            .violations
            .iter()
            .any(|v| v.code == "ASYNC_LOAD_UNWAITED_READ"),
        "flat_load pair must not drain under vmcnt(1) lgkmcnt(1): {:?}",
        rep_f.violations
    );
}
