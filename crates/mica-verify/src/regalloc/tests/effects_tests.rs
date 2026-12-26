use super::*;

fn v(id: u32) -> Operand {
    Operand::Virt(ValId(id))
}

fn normal(file: RegFile, n: u32, instrs: Vec<Instr>, slots: &[u16]) -> RegAllocValidationReport {
    let mut p = base_valid_triple().0;
    p.values = (0..n)
        .map(|i| val(i, "x", file, 1, 1, None, false))
        .collect();
    p.instrs = instrs;
    p.instrs.push(Instr::op("s_endpgm", vec![], vec![], vec![]));
    let count = 1 + u32::from(*slots.iter().max().unwrap());
    let claim = RegAllocClaim {
        assignments: (0..n).zip(slots.iter().copied()).collect(),
        vgpr_allocated: if file == RegFile::V { count } else { 0 },
        sgpr_allocated: if file == RegFile::S { count } else { 0 },
        agpr_allocated: 0,
        vgpr_peak_live: None,
        sgpr_peak_live: None,
        agpr_peak_live: None,
    };
    validate_regalloc(&p, &rewrite_program(&p, &claim.assignments), &claim, false)
}

fn has(rep: &RegAllocValidationReport, code: &str) -> bool {
    rep.violations.iter().any(|v| v.code == code)
}

#[test]
fn returning_atomics_require_a_matching_wait() {
    for (name, counter) in [
        ("ds_add_rtn_u32", "lgkmcnt"),
        ("ds_append", "lgkmcnt"),
        ("ds_consume", "lgkmcnt"),
        ("global_atomic_add_f32", "vmcnt"),
        ("buffer_atomic_add_f32", "vmcnt"),
    ] {
        let producer = Instr::op(
            name,
            vec![v(0)],
            vec![v(1), v(2)],
            if counter == "vmcnt" {
                vec![InstrMod::Flag("glc".into())]
            } else {
                vec![]
            },
        );
        for (sink, code) in [
            (
                Instr::op("v_mov_b32", vec![v(1)], vec![v(0)], vec![]),
                "ASYNC_LOAD_UNWAITED_READ",
            ),
            (
                Instr::op("v_mov_b32", vec![v(0)], vec![Operand::Int(0)], vec![]),
                "ASYNC_LOAD_OVERWRITE",
            ),
        ] {
            for wait in ["vmcnt", "lgkmcnt"] {
                let ins = vec![
                    producer.clone(),
                    Instr::op(
                        " S_WAITCNT ",
                        vec![],
                        vec![],
                        vec![InstrMod::WaitCnt {
                            counter: wait.into(),
                            value: 0,
                        }],
                    ),
                    sink.clone(),
                ];
                let rep = normal(RegFile::V, 3, ins, &[0, 1, 2]);
                assert_eq!(rep.async_loads_tracked, 1, "{name}");
                assert_eq!(
                    has(&rep, code),
                    counter != wait,
                    "{name}, {wait}: {:?}",
                    rep.violations
                );
                if wait == counter {
                    assert_eq!(rep.status, "CHECKED");
                }
            }
        }
    }
}

#[test]
fn swap_writes_its_second_operand_and_all_returns_are_ordered_within_vm() {
    let load = Instr::op("buffer_load_dword", vec![v(0)], vec![v(2)], vec![]);
    let ordered = normal(RegFile::V, 3, vec![load.clone(), load.clone()], &[0, 1, 2]);
    assert_eq!(ordered.status, "CHECKED");
    for swap in [
        "v_swap_b32",
        "v_permlane16_swap_b32",
        "v_permlane32_swap_b32",
    ] {
        let rep = normal(
            RegFile::V,
            3,
            vec![
                load.clone(),
                Instr::op(swap, vec![v(1)], vec![v(0)], vec![]),
            ],
            &[0, 1, 2],
        );
        assert!(
            has(&rep, "ASYNC_LOAD_OVERWRITE") && has(&rep, "ASYNC_LOAD_UNWAITED_READ"),
            "{swap}"
        );
    }
}

#[test]
fn partial_writes_and_implicit_exec_keep_prior_destinations_live() {
    let mov = |name, id| Instr::op(name, vec![v(id)], vec![Operand::Int(0)], vec![]);
    for name in [
        "s_cmovk_i32",
        "s_bitset1_b32",
        "v_cvt_sr_fp8_f32",
        "v_cvt_scalef32_sr_bf8_f32",
        "v_smfmac_f32_16x16x32_f16",
        "v_add_f32_dpp",
        "v_mov_b32_sdwa",
    ] {
        let (file, init) = if name.starts_with("s_") {
            (RegFile::S, "s_mov_b32")
        } else {
            (RegFile::V, "v_mov_b32")
        };
        let rep = normal(
            file,
            2,
            vec![mov(init, 0), mov(init, 1), mov(name, 0)],
            &[0, 0],
        );
        assert!(has(&rep, "LIVE_OVERLAP"), "{name}");
    }
    for name in [
        "s_nor_saveexec_b64",
        "s_orn2_saveexec_b64",
        "s_andn2_wrexec_b64",
        "s_nand_saveexec_b64",
        "s_mov_b64",
        "s_mov_b32",
    ] {
        let out = match name {
            "s_mov_b32" => Operand::Named("EXEC_HI".into()),
            "s_mov_b64" => Operand::Named("EXEC".into()),
            _ => Operand::Phys {
                file: RegFile::S,
                start: 0,
                count: 2,
            },
        };
        let rep = normal(
            RegFile::V,
            2,
            vec![
                mov("v_mov_b32", 0),
                Instr::op(name, vec![out], vec![Operand::Int(1)], vec![]),
                mov("v_mov_b32", 1),
                mov("v_mov_b32", 0),
            ],
            &[0, 0],
        );
        assert!(has(&rep, "LIVE_OVERLAP"), "{name}: {:?}", rep.violations);
    }
}

#[test]
fn alignment_and_matrix_constraints_are_checked_even_at_last_use() {
    let (mut p, _, mut claim) = base_valid_triple();
    p.values[4].align = 1;
    p.values[4].pinned = None;
    claim.assignments.insert(4, 1);
    let rep = validate_regalloc(&p, &rewrite_program(&p, &claim.assignments), &claim, false);
    assert!(has(&rep, "ALIGNMENT_VIOLATION"));
    let rep = normal(
        RegFile::V,
        3,
        vec![Instr::op(
            "v_mfma_f32_16x16x16_bf16",
            vec![v(0)],
            vec![v(1), v(2), Operand::Int(0)],
            vec![],
        )],
        &[0, 0, 1],
    );
    assert!(has(&rep, "MATRIX_INPUT_OVERLAP"));
}

#[test]
fn bitset_interference_matches_pair_enumeration_across_word_boundaries() {
    for n in [63u32, 64, 65, 127, 128, 129, 173] {
        let slots: Vec<_> = (0..n as u16).collect();
        let mut ops: Vec<_> = (0..n)
            .map(|id| Instr::op("v_mov_b32", vec![v(id)], vec![Operand::Int(7)], vec![]))
            .collect();
        ops.extend((1..n).map(|id| Instr::op("v_add_u32", vec![v(0)], vec![v(0), v(id)], vec![])));
        let rep = normal(RegFile::V, n, ops.clone(), &slots);
        assert_eq!(rep.status, "CHECKED");
        assert_eq!(rep.recomputed_peak_live[0], n);
        assert_eq!(rep.interference_pairs_checked, (n * (n - 1) / 2) as usize);
        let mut bad = slots;
        bad[0] = (n - 1) as u16;
        assert!(has(&normal(RegFile::V, n, ops, &bad), "LIVE_OVERLAP"));
    }
}
