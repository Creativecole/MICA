use super::*;
use mica_ir::InstrMod;
use mica_isa::Target;

#[test]
fn allocates_aligned_tuples_and_reuses_dead_regs() {
    let vals = vec![
        ValueDef {
            id: ValId(0),
            name: "tid".into(),
            file: RegFile::V,
            dwords: 1,
            align: 1,
            pinned: Some(0),
            entry_live: true,
        },
        ValueDef {
            id: ValId(1),
            name: "tile_a".into(),
            file: RegFile::V,
            dwords: 4,
            align: 4,
            pinned: None,
            entry_live: false,
        },
        ValueDef {
            id: ValId(2),
            name: "tile_b".into(),
            file: RegFile::V,
            dwords: 4,
            align: 4,
            pinned: None,
            entry_live: false,
        },
    ];
    let instrs = vec![
        Instr::op(
            "ds_read_b128",
            vec![Operand::Virt(ValId(1))],
            vec![Operand::Virt(ValId(0))],
            vec![],
        ),
        Instr::op(
            "v_add_f32",
            vec![Operand::Virt(ValId(2))],
            vec![Operand::Virt(ValId(1)), Operand::Virt(ValId(0))],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ];
    let prog = Program {
        name: "t".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vals,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [true, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let (_out, rep) = allocate_registers(&snap).unwrap();
    assert_eq!(rep.assignments[&0], 0);
    // tile_a must be 4-aligned and must not clobber pinned v0 => starts at v4.
    assert_eq!(rep.assignments[&1] % 4, 0);
    assert!(rep.assignments[&1] >= 4);
}

#[test]
fn rejects_misaligned_pinned_and_blocked_phys_conflicts() {
    let prog = Program {
        name: "bad_pin".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![ValueDef {
            id: ValId(0),
            name: "bad_rsrc".into(),
            file: RegFile::S,
            dwords: 4,
            align: 4,
            pinned: Some(2),
            entry_live: true,
        }],
        instrs: vec![Instr::op("s_endpgm", vec![], vec![], vec![])],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let err = allocate_registers(&snap).unwrap_err();
    assert_eq!(err.kind, DiagKind::ResourceBudget);
    assert!(err.message.contains("alignment"));

    // Explicit physical register conflict with pinned value.
    let prog_conflict = Program {
        name: "pin_phys_conflict".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![ValueDef {
            id: ValId(0),
            name: "tid".into(),
            file: RegFile::V,
            dwords: 1,
            align: 1,
            pinned: Some(0),
            entry_live: true,
        }],
        instrs: vec![
            Instr::op(
                "v_mov_b32",
                vec![Operand::Phys {
                    file: RegFile::V,
                    start: 0,
                    count: 1,
                }],
                vec![Operand::Int(1)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap_conflict = Snapshot::build(prog_conflict).unwrap();
    let err2 = allocate_registers(&snap_conflict).unwrap_err();
    assert_eq!(err2.kind, DiagKind::ResourceBudget);
    assert!(err2.message.contains("explicit physical"));
}

#[test]
fn rejects_invalid_virt_slice_bounds() {
    let prog = Program {
        name: "bad_slice".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![ValueDef {
            id: ValId(0),
            name: "pair".into(),
            file: RegFile::V,
            dwords: 2,
            align: 2,
            pinned: None,
            entry_live: false,
        }],
        instrs: vec![
            Instr::op(
                "v_mov_b32",
                vec![Operand::VirtSlice {
                    id: ValId(0),
                    offset: 2,
                    dwords: 1,
                }],
                vec![Operand::Int(0)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let err = allocate_registers(&snap).unwrap_err();
    assert_eq!(err.kind, DiagKind::DataflowError);
    assert!(err.message.contains("slice"));
}

#[test]
fn rmw_preserves_dst_liveness_across_definition() {
    // `v_fmac_f32 acc, x, 2` reads `acc` as well as writing it, so `acc` must stay live
    // across `v_mov_b32 x, 3` and receive a distinct VGPR from `x`.
    let prog = Program {
        name: "rmw_live".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "acc".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(1),
                name: "x".into(),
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
                vec![Operand::Virt(ValId(0))],
                vec![Operand::Int(1)],
                vec![],
            ),
            Instr::op(
                "v_mov_b32",
                vec![Operand::Virt(ValId(1))],
                vec![Operand::Int(3)],
                vec![],
            ),
            Instr::op(
                "v_fmac_f32",
                vec![Operand::Virt(ValId(0))],
                vec![Operand::Virt(ValId(1)), Operand::Int(2)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let (_out, rep) = allocate_registers(&snap).unwrap();
    assert_ne!(
        rep.assignments[&0], rep.assignments[&1],
        "RMW dst `acc` must not alias `x`"
    );
}

#[test]
fn protects_in_flight_dead_async_load_target_from_reuse() {
    // `dead_ld` is never read, so backward liveness considers it dead after buffer_load_dword.
    // Without forward async-load protection, `tmp` would reuse `dead_ld`'s VGPR while the
    // VMEM load is still in flight (WAW late-return hazard).
    let prog = Program {
        name: "dead_async_protect".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "tid".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: Some(0),
                entry_live: true,
            },
            ValueDef {
                id: ValId(1),
                name: "rsrc".into(),
                file: RegFile::S,
                dwords: 4,
                align: 4,
                pinned: Some(4),
                entry_live: true,
            },
            ValueDef {
                id: ValId(2),
                name: "dead_ld".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(3),
                name: "tmp".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
        ],
        instrs: vec![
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
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let (_out, rep) = allocate_registers(&snap).unwrap();
    assert_ne!(
        rep.assignments[&2], rep.assignments[&3],
        "unwaited dead async load destination must not be reused before s_waitcnt"
    );
}

#[test]
fn protects_unwaited_ds_load_past_16_younger_ops() {
    // 16 unwaited ds_read_b32 instructions must NOT evict ld0 from in-flight protection.
    let mut values = vec![ValueDef {
        id: ValId(0),
        name: "addr".into(),
        file: RegFile::V,
        dwords: 1,
        align: 1,
        pinned: Some(0),
        entry_live: true,
    }];
    let mut instrs = Vec::new();
    for k in 0..16u32 {
        let vid = k + 1;
        values.push(ValueDef {
            id: ValId(vid),
            name: format!("ld{k}"),
            file: RegFile::V,
            dwords: 1,
            align: 1,
            pinned: None,
            entry_live: false,
        });
        instrs.push(Instr::op(
            "ds_read_b32",
            vec![Operand::Virt(ValId(vid))],
            vec![Operand::Virt(ValId(0))],
            vec![],
        ));
    }
    values.push(ValueDef {
        id: ValId(17),
        name: "tmp".into(),
        file: RegFile::V,
        dwords: 1,
        align: 1,
        pinned: None,
        entry_live: false,
    });
    instrs.push(Instr::op(
        "v_mov_b32",
        vec![Operand::Virt(ValId(17))],
        vec![Operand::Int(99)],
        vec![],
    ));
    instrs.push(Instr::op("s_endpgm", vec![], vec![], vec![]));
    let prog = Program {
        name: "unwaited_16_ds_alloc".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let (_out, rep) = allocate_registers(&snap).unwrap();
    let tmp_reg = rep.assignments[&17];
    for vid in 1..=16u32 {
        assert_ne!(
            tmp_reg,
            rep.assignments[&vid],
            "tmp must not reuse unwaited ds_read destination ld{}",
            vid - 1
        );
    }
}

#[test]
fn avoids_clobbering_live_explicit_phys_across_instructions() {
    // Explicit v0 is written at instr 0 and read at instr 2; dead virtual %tmp written at
    // instr 1 must not be assigned v0 even though v0 is the lowest VGPR slot.
    let v0 = Operand::Phys {
        file: RegFile::V,
        start: 0,
        count: 1,
    };
    let prog = Program {
        name: "live_explicit_phys".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "tmp".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(1),
                name: "out".into(),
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
                vec![v0.clone()],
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
                vec![v0, Operand::Int(1)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(prog).unwrap();
    let (_out, rep) = allocate_registers(&snap).unwrap();
    assert_ne!(
        rep.assignments[&0], 0,
        "virtual %tmp must not clobber live explicit v0"
    );
}

#[test]
fn rmw_s_bitset0_and_unordered_clock_protect_registers() {
    // 1) s_bitset0_b32 is RMW on its destination SGPR.
    let rmw_prog = Program {
        name: "rmw_bitset0".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "mask".into(),
                file: RegFile::S,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(1),
                name: "bit".into(),
                file: RegFile::S,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
        ],
        instrs: vec![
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
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let snap = Snapshot::build(rmw_prog).unwrap();
    let (_out, rep) = allocate_registers(&snap).unwrap();
    assert_ne!(
        rep.assignments[&0], rep.assignments[&1],
        "s_bitset0_b32 RMW dst must not alias its source"
    );

    // 2) Dead s_memtime followed by ds_read + lgkmcnt(1) remains in flight because Clock is
    // unordered on LGKM, so a subsequent dead SGPR write must not reuse s_memtime's SGPRs.
    let clk_prog = Program {
        name: "clock_unordered_alloc".into(),
        target: Target::Gfx942,
        wgsize: 64,
        lds_bytes: 0,
        args: vec![],
        values: vec![
            ValueDef {
                id: ValId(0),
                name: "tid".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: Some(0),
                entry_live: true,
            },
            ValueDef {
                id: ValId(1),
                name: "clk".into(),
                file: RegFile::S,
                dwords: 2,
                align: 2,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(2),
                name: "vval".into(),
                file: RegFile::V,
                dwords: 1,
                align: 1,
                pinned: None,
                entry_live: false,
            },
            ValueDef {
                id: ValId(3),
                name: "stmp".into(),
                file: RegFile::S,
                dwords: 2,
                align: 2,
                pinned: None,
                entry_live: false,
            },
        ],
        instrs: vec![
            Instr::op("s_memtime", vec![Operand::Virt(ValId(1))], vec![], vec![]),
            Instr::op(
                "ds_read_b32",
                vec![Operand::Virt(ValId(2))],
                vec![Operand::Virt(ValId(0))],
                vec![],
            ),
            Instr::op(
                "S_WAITCNT",
                vec![],
                vec![],
                vec![InstrMod::WaitCnt {
                    counter: "lgkmcnt".into(),
                    value: 1,
                }],
            ),
            Instr::op(
                "s_mov_b64",
                vec![Operand::Virt(ValId(3))],
                vec![Operand::Int(0)],
                vec![],
            ),
            Instr::op("s_endpgm", vec![], vec![], vec![]),
        ],
        user_sgpr_count: 2,
        workgroup_ids: [false, false, false],
    };
    let clk_snap = Snapshot::build(clk_prog).unwrap();
    let (_out, clk_rep) = allocate_registers(&clk_snap).unwrap();
    assert_ne!(
        clk_rep.assignments[&1], clk_rep.assignments[&3],
        "unordered s_memtime target must remain protected after lgkmcnt(1)"
    );
}

#[test]
fn exec_narrowed_vgpr_write_preserves_inactive_lanes() {
    // v_temp (id 2) is written before EXEC narrows, then v_dst (id 3) is written
    // inside narrowed EXEC while v_temp is still read later. v_dst must NOT alias v_temp!
    let prog = Program {
        name: "exec_narrow_test".into(),
        target: mica_isa::Target::Gfx942,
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
    let snap = Snapshot::build(prog).unwrap();
    let (_out, rep) = allocate_registers(&snap).unwrap();
    assert_ne!(
        rep.assignments[&2], rep.assignments[&3],
        "EXEC-masked write to dst (id 2) must preserve inactive lanes and not alias live other (id 3)"
    );
}
