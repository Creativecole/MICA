use super::*;
use crate::mem::MemSpace;
use mica_isa::{parse_asm, AsmItem};

fn issue(w: &mut Wave, code: &str) -> Result<(), String> {
    let mut report = Report::default();
    let mut empty: Vec<Vec<u8>> = Vec::new();
    let mut mem = MemSpace::Direct(&mut empty);
    for item in parse_asm(code).unwrap() {
        if let AsmItem::Instruction(ins) = item {
            w.step(&ins, &[], &[], &mut mem, &mut report)?;
        }
    }
    Ok(())
}

#[test]
fn condition_sources_read_live_masks_and_propagate_undefined_words() {
    for target in [mica_isa::Target::Gfx942, mica_isa::Target::Gfx950] {
        let mut w = Wave::new(target, 0, None, None, 0, 64, 0);
        assert!(issue(&mut w, "s_mov_b32 s9, src_scc").is_err());
        issue(&mut w, "s_mov_b32 vcc_lo, 1").unwrap();
        assert!(issue(&mut w, "s_mov_b32 s9, vccz").is_err());
        for mask in [0, 1, 1_u64 << 32, u64::MAX, 0] {
            w.write_vcc(mask).unwrap();
            w.exec = mask;
            w.scc = Some(mask == 0);
            for name in ["vccz", "execz", "scc", "src_vccz", "src_execz", "src_scc"] {
                issue(&mut w, &format!("s_mov_b32 s9, {name}")).unwrap();
                assert_eq!(w.s[9].read().unwrap(), u32::from(mask == 0), "{name}");
            }
        }
        w.vcc[1] = Word::Pending(0);
        assert!(issue(&mut w, "s_mov_b32 s9, src_vccz")
            .unwrap_err()
            .contains("waitcnt"));
    }
}

#[test]
fn addk_updates_m0_and_reports_signed_overflow() {
    for target in [mica_isa::Target::Gfx942, mica_isa::Target::Gfx950] {
        let mut wave = Wave::new(target, 0, None, None, 0, 64, 0);
        issue(&mut wave, "s_mov_b32 m0, 0x7fffffff\ns_addk_i32 m0, 1").unwrap();
        assert_eq!(wave.m0.read().unwrap(), 0x8000_0000);
        assert_eq!(wave.scc, Some(true));
        issue(&mut wave, "s_mov_b32 m0, -1\ns_addk_i32 m0, 1").unwrap();
        assert_eq!(wave.m0.read().unwrap(), 0);
        assert_eq!(wave.scc, Some(false));
    }
}

#[test]
fn directed_rounding_handles_overflow_underflow_and_tiny_fma_addends() {
    let up = FpMode {
        denorm: 3,
        rounding: 1,
    };
    let down = FpMode {
        denorm: 3,
        rounding: 2,
    };
    let tiny = f32::from_bits(1);
    assert_eq!(up.multiply(tiny, 0.5), 1);
    assert_eq!(down.multiply(-tiny, 0.5), 0x8000_0001);
    assert_eq!(up.multiply(-f32::MAX, 2.0), (-f32::MAX).to_bits());
    assert_eq!(down.multiply(f32::MAX, 2.0), f32::MAX.to_bits());
    assert_eq!(up.f32_fma(2.0, 0.5, tiny), 0x3f80_0001);
    assert_eq!(down.f32_fma(2.0, 0.5, -tiny), 0x3f7f_ffff);
    assert_eq!(down.f32_fma(2.0, 0.5, -1.0), 0x8000_0000);
    assert_eq!(up.f32_minmax(-0.0, 0.0, true), 0);
    assert_eq!(up.f32_minmax(0.0, -0.0, false), 0x8000_0000);
}

#[test]
fn mx_sdwa_and_pending_destinations() {
    let mut w = Wave::new(mica_isa::Target::Gfx950, 0, None, None, 0, 64, 16);
    for row in w.v.iter_mut().take(4) {
        row.fill(Word::Ready(0x22222222));
    }
    w.v[4].fill(Word::Ready(128));
    w.v[5].fill(Word::Ready(127));
    issue(
        &mut w,
        "v_mfma_scale_f32_32x32x64_f8f6f4 a[0:15], v[0:3], v[0:3], 0, v4, v5 cbsz:4 blgp:4",
    )
    .unwrap();
    assert_eq!(w.a[15][63].read().unwrap(), 128f32.to_bits());
    w.v[9][0] = Word::Pending(1);
    assert!(
        issue(&mut w, "v_mfma_f32_32x32x8_bf16 v[8:23], v[0:1], v[2:3], 0")
            .unwrap_err()
            .contains("overwrite")
    );
    w.s[2] = Word::Ready(2);
    w.v[1][0] = Word::Ready(0xffff);
    issue(&mut w,"v_mul_i32_i24_sdwa v5, sext(v1), s2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD").unwrap();
    assert_eq!(w.v[5][0].read().unwrap(), u32::MAX - 1);
}

#[test]
fn exec_restore_preserves_inactive_registers_and_pending_lanes() {
    let mut w = Wave::new(mica_isa::Target::Gfx950, 0, None, None, 0, 64, 0);
    issue(
        &mut w,
        "v_mov_b32 v1, 9
s_mov_b64 s[6:7], exec
v_cmpx_gt_u32 vcc, 4, v0
v_mov_b32 v1, 3",
    )
    .unwrap();
    assert_eq!(w.exec, 15);
    assert_eq!(w.v[1][3].read().unwrap(), 3);
    assert_eq!(w.v[1][4].read().unwrap(), 9);
    w.v[2][0] = Word::Pending(7);
    w.v[2][63] = Word::Pending(8);
    w.vm.push_back(VmOp::Load(2..3, w.exec, RegFile::V));
    w.vm.push_back(VmOp::Load(2..3, 1 << 63, RegFile::V));
    issue(
        &mut w,
        "s_mov_b64 exec, s[6:7]
s_waitcnt vmcnt(1)",
    )
    .unwrap();
    assert_eq!(w.exec, u64::MAX);
    assert_eq!(w.v[2][0].read().unwrap(), 7);
    assert!(w.v[2][63].read().is_err());
    issue(&mut w, "s_waitcnt vmcnt(0)").unwrap();
    assert_eq!(w.v[2][63].read().unwrap(), 8);
}

#[test]
fn separate_accumulator_source_and_destination() {
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 8);
    for r in 0..2 {
        w.v[r].fill(Word::Ready(0x3f80_3f80));
        w.v[2 + r].fill(Word::Ready(0xc000_c000));
    }
    for (r, acc) in w.a.iter_mut().take(4).enumerate() {
        acc.fill(Word::Ready((r as f32).to_bits()));
    }
    issue(
        &mut w,
        "v_mfma_f32_16x16x16_bf16 a[4:7], v[0:1], v[2:3], a[0:3]",
    )
    .unwrap();
    for r in 0..4 {
        for lane in 0..64 {
            assert_eq!(w.a[r][lane].read().unwrap(), (r as f32).to_bits());
            assert_eq!(
                w.a[4 + r][lane].read().unwrap(),
                (r as f32 - 32.0).to_bits()
            );
        }
    }
    assert!(issue(&mut w, "v_accvgpr_read v0, a8")
        .unwrap_err()
        .contains("outside descriptor"));
}

#[test]
fn carry_borrow_and_high_product() {
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 0);
    assert!(w.taken("s_cbranch_scc1").is_err());
    assert!(w.taken("s_branch").unwrap());
    issue(&mut w, "s_add_u32 s4, -1, 1\ns_mul_hi_u32 s5, -1, -1").unwrap();
    assert_eq!(w.s[4].read().unwrap(), 0);
    assert_eq!(w.s[5].read().unwrap(), 0xfffffffe);
    assert!(w.taken("s_cbranch_scc1").unwrap());
    issue(&mut w, "s_addc_u32 s6, -1, 0\ns_addc_u32 s7, 3, 4").unwrap();
    assert_eq!(w.s[6].read().unwrap(), 0);
    assert_eq!(w.s[7].read().unwrap(), 8);
    assert!(w.taken("s_cbranch_scc0").unwrap());
    issue(&mut w, "s_sub_u32 s4, 1, 1").unwrap();
    assert!(w.taken("s_cbranch_scc0").unwrap());
    issue(&mut w, "s_sub_u32 s4, s4, 1").unwrap();
    assert!(w.taken("s_cbranch_scc1").unwrap());
    assert_eq!(w.s[4].read().unwrap(), u32::MAX);
}

#[test]
fn scalar_arithmetic_preserves_the_other_vcc_half() {
    for target in [mica_isa::Target::Gfx942, mica_isa::Target::Gfx950] {
        let mut w = Wave::new(target, 0, None, None, 0, 64, 0);
        w.write_vcc(0x1234_5678_7fff_fffc).unwrap();
        issue(&mut w, "s_add_i32 vcc_lo, vcc_lo, 8").unwrap();
        assert_eq!(w.read_vcc().unwrap(), 0x1234_5678_8000_0004);
        assert!(w.taken("s_cbranch_scc1").unwrap());
        issue(&mut w, "s_addk_i32 vcc_hi, 1").unwrap();
        assert_eq!(w.read_vcc().unwrap(), 0x1234_5679_8000_0004);
        assert!(w.taken("s_cbranch_scc0").unwrap());
        w.write_vcc(0x1234_5678_ffff_fffc).unwrap();
        issue(&mut w, "s_add_i32 vcc_lo, vcc_lo, 8").unwrap();
        assert_eq!(w.read_vcc().unwrap(), 0x1234_5678_0000_0004);
        assert!(w.taken("s_cbranch_scc0").unwrap());
    }
}

#[test]
fn vcc_halves_scalar_masks_and_gpr_indexing() {
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 0);
    issue(
        &mut w,
        "s_mov_b32 vcc_lo, 0x10
s_mov_b32 vcc_hi, 0
s_ff1_i32_b64 s4, vcc
s_bfm_b64 s[6:7], 4, 2
s_cmp_eq_u32 s4, 4
s_cselect_b32 s8, 42, 99
v_mov_b32 v1, 7
v_mov_b32 v2, 8
s_mov_b32 s9, 1
s_set_gpr_idx_on s9, 8
v_writelane_b32 v1, s8, 5
s_set_gpr_idx_off
v_readlane_b32 s10, v2, 5",
    )
    .unwrap();
    assert_eq!(w.read_vcc().unwrap(), 0x10);
    assert_eq!(w.s[4].read().unwrap(), 4);
    assert_eq!(w.pair(6).unwrap(), 0x3c);
    assert_eq!(w.s[8].read().unwrap(), 42);
    assert_eq!(w.s[10].read().unwrap(), 42);
    assert_eq!(w.v[2][0].read().unwrap(), 8);
    assert_eq!(w.v[1][5].read().unwrap(), 7);
    issue(&mut w, "s_set_gpr_idx_on s9, 8").unwrap();
    assert!(issue(&mut w, "v_mov_b32 v1, 0")
        .unwrap_err()
        .contains("unsupported GPR indexing"));
}

#[test]
fn dpp_quad_perm_ror_bound_ctrl_and_fp_mods() {
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 0);
    for lane in 0..64 {
        w.v[1][lane] = Word::Ready((lane as f32).to_bits());
        w.v[2][lane] = Word::Ready(2.0f32.to_bits());
        w.v[3][lane] = Word::Ready((-3.0f32).to_bits());
        w.v[4][lane] = Word::Ready(1.0f32.to_bits());
    }
    issue(
        &mut w,
        "v_add_f32_dpp v5, v1, v1 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v6, v1, v1 dpp_ctrl:0x124 row_mask:0xf bank_mask:0xf
v_mov_b32_dpp v7, v1 dpp_ctrl:0x111 row_mask:0xf bank_mask:0xf bound_ctrl:1
v_fma_f32 v8, -v2, |v3|, v4",
    )
    .unwrap();
    assert_eq!(f32::from_bits(w.v[5][0].read().unwrap()), 1.0);
    assert_eq!(f32::from_bits(w.v[5][1].read().unwrap()), 1.0);
    assert_eq!(f32::from_bits(w.v[6][0].read().unwrap()), 12.0);
    assert_eq!(w.v[7][0].read().unwrap(), 0);
    assert_eq!(f32::from_bits(w.v[7][1].read().unwrap()), 0.0);
    assert_eq!(f32::from_bits(w.v[8][0].read().unwrap()), -5.0);
}

#[test]
fn buffer_short_d16_preserves_high_bits_and_suppresses_oob() {
    let mut w = Wave::new(mica_isa::Target::Gfx950, 0, None, None, 0, 64, 0);
    let mut report = Report::default();
    let mut buffers = vec![vec![0x34u8, 0x12u8, 0x78u8, 0x56u8]];
    let ptr = 2u64 << 32;
    w.s[4] = Word::Ready(ptr as u32);
    w.s[5] = Word::Ready(((ptr >> 32) as u32) | 0x40000);
    w.s[6] = Word::Ready(4);
    w.s[7] = Word::Ready(0x20000);
    w.v[1].fill(Word::Ready(0xaaaa_bbbb));
    w.v[2].fill(Word::Ready(4));
    w.v[2][0] = Word::Ready(0);
    w.v[2][1] = Word::Ready(2);
    let code = "buffer_load_short_d16 v1, v2, s[4:7], 0 offen\ns_waitcnt vmcnt(0) expcnt(0)";
    let mut mem = MemSpace::Direct(&mut buffers);
    for item in parse_asm(code).unwrap() {
        if let AsmItem::Instruction(ins) = item {
            w.step(&ins, &[], &[], &mut mem, &mut report).unwrap();
        }
    }
    assert_eq!(w.v[1][0].read().unwrap(), 0xaaaa_1234);
    assert_eq!(w.v[1][1].read().unwrap(), 0xaaaa_5678);
    assert_eq!(w.v[1][2].read().unwrap(), 0xaaaa_0000);
    assert_eq!(report.loads, 2);
    assert_eq!(report.suppressed, 62);
}

#[test]
fn ds128_pending_and_publication() {
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 4);
    let mut report = Report::default();
    report.lds.banks = 32;
    let mut lds = [None; 256];
    for lane in 0..64 {
        w.v[0][lane] = Word::Ready(16 * lane as u32);
        for j in 0..4 {
            w.v[4 + j][lane] = Word::Ready((4 * lane + j) as u32);
        }
    }
    let ds = |code: &str| {
        let AsmItem::Instruction(ins) = parse_asm(code).unwrap().remove(0) else {
            unreachable!()
        };
        ins
    };
    let mut empty_bufs: Vec<Vec<u8>> = Vec::new();
    let mut mem = MemSpace::Direct(&mut empty_bufs);
    w.step(
        &ds("ds_write_b128 v0, v[4:7]"),
        &[],
        &lds,
        &mut mem,
        &mut report,
    )
    .unwrap();
    assert!(issue(&mut w, "s_barrier")
        .unwrap_err()
        .contains("pending LDS"));
    issue(&mut w, "s_waitcnt lgkmcnt(0)\ns_barrier").unwrap();
    w.publish(&mut lds);
    assert!(lds.iter().enumerate().all(|(j, v)| *v == Some(j as u32)));
    w.step(
        &ds("ds_read_b128 a[0:3], v0"),
        &[],
        &lds,
        &mut mem,
        &mut report,
    )
    .unwrap();
    assert!(w.a[3][63].read().unwrap_err().contains("s_waitcnt"));
    issue(&mut w, "s_waitcnt lgkmcnt(0)").unwrap();
    assert_eq!(w.a[3][63].read().unwrap(), 255);
}

#[test]
fn unpublished_lds_poison_propagates_and_errors_on_store() {
    let mut w = Wave::new(mica_isa::Target::Gfx950, 0, None, None, 0, 64, 0);
    let mut report = Report::default();
    report.lds.banks = 64;
    let lds = vec![None; 16];
    let mut buffers = vec![vec![0u8; 4]];
    let ptr = 2u64 << 32;
    w.s[4] = Word::Ready(ptr as u32);
    w.s[5] = Word::Ready((ptr >> 32) as u32);
    w.s[6] = Word::Ready(4);
    w.s[7] = Word::Ready(0x20000);
    w.v[1].fill(Word::Ready(0));
    w.v[2].fill(Word::Ready(1.0f32.to_bits()));
    let code = "ds_read_b32 v3, v1\ns_waitcnt lgkmcnt(0)\nv_add_f32 v3, v3, v2";
    let mut mem = MemSpace::Direct(&mut buffers);
    for item in parse_asm(code).unwrap() {
        if let AsmItem::Instruction(ins) = item {
            w.step(&ins, &[], &lds, &mut mem, &mut report).unwrap();
        }
    }
    let store = parse_asm("buffer_store_dword v3, v1, s[4:7], 0 offen")
        .unwrap()
        .pop()
        .unwrap();
    let AsmItem::Instruction(store_ins) = store else {
        unreachable!()
    };
    assert!(w
        .step(&store_ins, &[], &lds, &mut mem, &mut report)
        .unwrap_err()
        .contains("unpublished LDS address 0"));
    // When lane offset is OOB, hardware suppresses the store and does not read the poison.
    w.v[1].fill(Word::Ready(0x7fff_fff0));
    w.step(&store_ins, &[], &lds, &mut mem, &mut report)
        .unwrap();
}

#[test]
fn f32_canonical_nan_and_snan_minmax() {
    let p_inf = f32::INFINITY;
    let n_inf = f32::NEG_INFINITY;
    let qnan = f32::from_bits(0x7fc0_0042);
    let snan = f32::from_bits(0x7f80_0001);
    let quieted_snan = 0x7fc0_0001;

    assert_eq!(
        FpMode::default().f32_binop(p_inf, n_inf, p_inf + n_inf),
        CANONICAL_NAN
    );
    assert_eq!(
        FpMode::default().f32_binop(p_inf, p_inf, p_inf - p_inf),
        CANONICAL_NAN
    );
    assert_eq!(
        FpMode::default().f32_binop(0.0, p_inf, 0.0 * p_inf),
        CANONICAL_NAN
    );
    assert_eq!(
        FpMode::default().f32_binop(n_inf, 0.0, n_inf * 0.0),
        CANONICAL_NAN
    );
    assert_eq!(FpMode::default().f32_fma(0.0, p_inf, 1.0), CANONICAL_NAN);

    assert_eq!(
        FpMode::default().f32_binop(qnan, 1.0, qnan + 1.0),
        qnan.to_bits()
    );
    assert_eq!(
        FpMode::default().f32_binop(1.0, snan, 1.0 + snan),
        quieted_snan
    );
    assert_eq!(FpMode::default().f32_fma(1.0, 2.0, snan), quieted_snan);

    for is_max in [false, true] {
        assert_eq!(
            FpMode::default().f32_minmax(snan, 0.0, is_max),
            quieted_snan
        );
        assert_eq!(
            FpMode::default().f32_minmax(0.0, snan, is_max),
            quieted_snan
        );
        assert_eq!(
            FpMode::default().f32_minmax(qnan, 3.0, is_max),
            3.0f32.to_bits()
        );
        assert_eq!(
            FpMode::default().f32_minmax(3.0, qnan, is_max),
            3.0f32.to_bits()
        );
        assert_eq!(
            FpMode::default().f32_minmax(qnan, snan, is_max),
            quieted_snan
        );
    }
}

#[test]
fn global_off_64bit_vgpr_address_and_carry_add() {
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 0);
    let mut report = Report::default();
    let buf0_words: Vec<u32> = (0..16).map(|i| 0x1000 + i).collect();
    let buf1_words: Vec<u32> = (0..16).map(|i| 0x2000 + i).collect();
    let mut buffers = vec![
        buf0_words
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
        buf1_words
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    ];

    // Partial exec mask: inactive lanes must stay 0 in vcc and explicit sdst.
    w.exec = 0x0f;
    w.v[1].fill(Word::Ready(u32::MAX));
    w.v[2].fill(Word::Ready(1));
    w.v[3].fill(Word::Ready(1));
    w.v[4].fill(Word::Ready(2));
    issue(
        &mut w,
        "v_add_co_u32 v5, v1, v2
v_addc_co_u32 v6, v3, v4
v_add_co_u32_e64 v7, s[10:11], v1, v2
v_addc_co_u32_e64 v8, s[12:13], v3, v4, s[10:11]",
    )
    .unwrap();
    assert_eq!(w.v[5][0].read().unwrap(), 0);
    assert_eq!(w.v[6][0].read().unwrap(), 4);
    assert_eq!(w.v[7][0].read().unwrap(), 0);
    assert_eq!(w.v[8][0].read().unwrap(), 4);
    assert_eq!(w.read_vcc().unwrap(), 0);
    assert_eq!(w.pair(10).unwrap(), 0x0f);
    assert_eq!(w.pair(12).unwrap(), 0);

    // Construct 64-bit address crossing 32-bit boundary: lane 0 -> buf1+0, lane 1 -> buf0+16.
    w.exec = 0x03;
    w.v[10][0] = Word::Ready(0xffff_fff0);
    w.v[11][0] = Word::Ready(2);
    w.v[12][0] = Word::Ready(0x10);
    w.v[10][1] = Word::Ready(0x10);
    w.v[11][1] = Word::Ready(2);
    w.v[12][1] = Word::Ready(0);
    let code = "v_add_co_u32 v20, v10, v12
v_addc_co_u32 v21, v11, 0
global_load_dword v22, v[20:21], off offset:4
global_load_dwordx4 v[24:27], v[20:21], off
s_waitcnt vmcnt(0)
v_add_u32 v22, v22, 0x55
global_store_dword v[20:21], v22, off
s_waitcnt vmcnt(0)";
    let mut mem = MemSpace::Direct(&mut buffers);
    for item in parse_asm(code).unwrap() {
        if let AsmItem::Instruction(ins) = item {
            w.step(&ins, &[], &[], &mut mem, &mut report).unwrap();
        }
    }
    assert_eq!(w.v[22][0].read().unwrap(), 0x2001 + 0x55);
    assert_eq!(w.v[22][1].read().unwrap(), 0x1005 + 0x55);
    assert_eq!(w.v[24][0].read().unwrap(), 0x2000);
    assert_eq!(w.v[27][0].read().unwrap(), 0x2003);
    assert_eq!(w.v[24][1].read().unwrap(), 0x1004);
    assert_eq!(w.v[27][1].read().unwrap(), 0x1007);
    assert_eq!(
        u32::from_le_bytes(buffers[1][0..4].try_into().unwrap()),
        0x2056
    );
    assert_eq!(
        u32::from_le_bytes(buffers[0][16..20].try_into().unwrap()),
        0x105a
    );
}

#[test]
fn cvt_f32_f16_and_pk_fp8_fnuz_and_ocp() {
    let f16_cases = [
        (0x0001u32, 0x3380_0000u32),
        (0x7bff, 0x477f_e000),
        (0xfc00, 0xff80_0000),
        (0x7e00, 0x7fc0_0000),
        (0x7c01, 0x7fc0_2000),
        (0xfe01, 0xffc0_2000),
        (0x1234_3c00, 0x3f80_0000),
    ];
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 0);
    w.exec = (1u64 << f16_cases.len()) - 1;
    for (lane, &(inp, _)) in f16_cases.iter().enumerate() {
        w.v[1][lane] = Word::Ready(inp);
    }
    issue(&mut w, "v_cvt_f32_f16 v2, v1").unwrap();
    for (lane, &(_, want)) in f16_cases.iter().enumerate() {
        assert_eq!(w.v[2][lane].read().unwrap(), want, "f16 lane {lane}");
    }

    let cases: &[(u32, u8, u8)] = &[
        (0x0000_0000, 0x00, 0x00), // +0.0
        (0x8000_0000, 0x00, 0x80), // -0.0
        (0x7fc0_0000, 0x80, 0xff), // +qNaN
        (0x7f80_0001, 0x80, 0xff), // +sNaN
        (0x7f80_0000, 0x80, 0x7f), // +Inf
        (0xff80_0000, 0x80, 0xff), // -Inf
        (240.0f32.to_bits(), 0x7f, 0x77),
        (247.0f32.to_bits(), 0x7f, 0x77),
        (248.0f32.to_bits(), 0x80, 0x78),
        (448.0f32.to_bits(), 0x80, 0x7e),
        (464.0f32.to_bits(), 0x80, 0x7e),
        (464.0f32.next_up().to_bits(), 0x80, 0x7f),
        (480.0f32.to_bits(), 0x80, 0x7f),
        (1.0625f32.to_bits(), 0x40, 0x38),
        (1.1875f32.to_bits(), 0x42, 0x3a),
        ((1.0f32 / 16384.0).to_bits(), 0x00, 0x00),
        ((-1.0f32 / 16384.0).to_bits(), 0x00, 0x80),
    ];

    for target in [mica_isa::Target::Gfx942, mica_isa::Target::Gfx950] {
        let mut w = Wave::new(target, 0, None, None, 0, 64, 0);
        w.exec = (1u64 << cases.len()) - 1;
        for (lane, &(bits, _, _)) in cases.iter().enumerate() {
            w.v[1][lane] = Word::Ready(bits);
            w.v[2][lane] = Word::Ready(1.0f32.to_bits());
            w.v[3][lane] = Word::Ready(0xdead_beef);
        }
        // Write into Word::Undefined v4 (low) and existing v3 (low + high).
        issue(
            &mut w,
            "v_cvt_pk_fp8_f32 v4, v1, v2
v_cvt_pk_fp8_f32 v3, v1, v2
v_cvt_pk_fp8_f32 v3, v1, v2 op_sel:[0,0,1]",
        )
        .unwrap();
        let one_byte = if target == mica_isa::Target::Gfx942 {
            0x40u32
        } else {
            0x38u32
        };
        for (lane, &(_, fnuz_want, ocp_want)) in cases.iter().enumerate() {
            let b0 = u32::from(if target == mica_isa::Target::Gfx942 {
                fnuz_want
            } else {
                ocp_want
            });
            let pair = b0 | (one_byte << 8);
            assert_eq!(
                w.v[4][lane].read().unwrap(),
                pair,
                "{target:?} undef lane {lane}"
            );
            assert_eq!(
                w.v[3][lane].read().unwrap(),
                pair | (pair << 16),
                "{target:?} hi/lo lane {lane}"
            );
        }
        w.v[5].fill(Word::Ready(0xdead_beef));
        issue(&mut w, "v_cvt_pk_fp8_f32 v5, v1, v2 op_sel:[0,0,1]").unwrap();
        for (lane, &(_, fnuz_want, ocp_want)) in cases.iter().enumerate() {
            let b0 = u32::from(if target == mica_isa::Target::Gfx942 {
                fnuz_want
            } else {
                ocp_want
            });
            let pair = b0 | (one_byte << 8);
            assert_eq!(
                w.v[5][lane].read().unwrap(),
                0xbeef | (pair << 16),
                "{target:?} preserve lo lane {lane}"
            );
        }
    }
}

#[test]
fn ds2_and_dsl_alu_ops_behave_accurately() {
    for target in [mica_isa::Target::Gfx942, mica_isa::Target::Gfx950] {
        let mut w = Wave::new(target, 0, None, None, 0, 64, 0);
        w.exec = 0b1;
        w.lanes = 1;
        w.v[0][0] = Word::Ready(16);
        w.v[4][0] = Word::Ready(0x1111_2222);
        w.v[5][0] = Word::Ready(0x3333_4444);
        w.v[6][0] = Word::Ready(0x5555_6666);
        w.v[7][0] = Word::Ready(0x7777_8888);
        let mut lds = vec![None; 64];
        let mut report = Report::default();
        report.lds.banks = target.spec().lds_banks as usize;
        let exec_ds = |w: &mut Wave, text: &str, lds: &mut [Option<u32>], report: &mut Report| {
            let mut items = parse_asm(text).unwrap();
            let Some(AsmItem::Instruction(ins)) = items.pop() else {
                panic!("expected instruction");
            };
            w.ds(&ins.mnemonic, &ins, lds, report).unwrap();
        };
        // offset0=1 -> +8B (24B = idx 6), offset1=3 -> +24B (40B = idx 10)
        exec_ds(
            &mut w,
            "ds_write2_b64 v0, v[4:5], v[6:7] offset0:1 offset1:3",
            &mut lds,
            &mut report,
        );
        for (idx, val) in w.ds_writes.drain(..) {
            lds[idx] = match val {
                LdsWord::Value(v) => Some(v),
                LdsWord::Unpublished(_) => panic!("unexpected poison"),
            };
        }
        assert_eq!(lds[6], Some(0x1111_2222));
        assert_eq!(lds[7], Some(0x3333_4444));
        assert_eq!(lds[10], Some(0x5555_6666));
        assert_eq!(lds[11], Some(0x7777_8888));
        exec_ds(
            &mut w,
            "ds_read2_b64 v[8:11], v0 offset0:1 offset1:3",
            &mut lds,
            &mut report,
        );
        issue(&mut w, "s_waitcnt lgkmcnt(0)").unwrap();
        assert_eq!(w.v[8][0].read().unwrap(), 0x1111_2222);
        assert_eq!(w.v[9][0].read().unwrap(), 0x3333_4444);
        assert_eq!(w.v[10][0].read().unwrap(), 0x5555_6666);
        assert_eq!(w.v[11][0].read().unwrap(), 0x7777_8888);

        // s_setprio, s_sleep, v_subrev_f32, v_ashrrev_i32
        issue(&mut w, "s_setprio 0x2").unwrap();
        issue(&mut w, "s_sleep 0x1").unwrap();
        w.v[1][0] = Word::Ready(2.0f32.to_bits());
        w.v[2][0] = Word::Ready(5.0f32.to_bits());
        issue(&mut w, "v_subrev_f32 v3, v1, v2").unwrap();
        assert_eq!(f32::from_bits(w.v[3][0].read().unwrap()), 3.0);
        w.v[1][0] = Word::Ready((-16i32) as u32);
        issue(&mut w, "v_ashrrev_i32 v3, 2, v1").unwrap();
        assert_eq!(w.v[3][0].read().unwrap() as i32, -4);
    }
}

#[test]
fn milestone5_math_fp16_bitfield_ballot_and_scalar_ops() {
    let mut w = Wave::new(mica_isa::Target::Gfx942, 0, None, None, 0, 64, 0);
    w.exec = 1;

    // FP16 convert + packed add/mul/fma
    w.v[1][0] = Word::Ready(1.5f32.to_bits());
    issue(&mut w, "v_cvt_f16_f32 v2, v1").unwrap();
    assert_eq!(w.v[2][0].read().unwrap(), 0x3e00);
    let pk_a = 0x3c00u32 | (0x4000u32 << 16); // (1.0, 2.0)
    let pk_b = 0x4000u32 | (0x4200u32 << 16); // (2.0, 3.0)
    let pk_c = 0x3800u32 | (0x3c00u32 << 16); // (0.5, 1.0)
    w.v[1][0] = Word::Ready(pk_a);
    w.v[2][0] = Word::Ready(pk_b);
    w.v[3][0] = Word::Ready(pk_c);
    issue(&mut w, "v_pk_add_f16 v4, v1, v2").unwrap();
    assert_eq!(w.v[4][0].read().unwrap(), 0x4200u32 | (0x4500u32 << 16)); // (3.0, 5.0)
    issue(&mut w, "v_pk_mul_f16 v5, v1, v2").unwrap();
    assert_eq!(w.v[5][0].read().unwrap(), 0x4000u32 | (0x4600u32 << 16)); // (2.0, 6.0)
    issue(&mut w, "v_pk_fma_f16 v6, v1, v2, v3").unwrap();
    assert_eq!(w.v[6][0].read().unwrap(), 0x4100u32 | (0x4700u32 << 16)); // (2.5, 7.0)

    // FP32 rounding, sqrt, sin/cos (normalized turns), min3, med3
    w.v[1][0] = Word::Ready(2.5f32.to_bits());
    issue(&mut w, "v_floor_f32 v2, v1").unwrap();
    issue(&mut w, "v_ceil_f32 v3, v1").unwrap();
    issue(&mut w, "v_trunc_f32 v4, v1").unwrap();
    issue(&mut w, "v_rndne_f32 v5, v1").unwrap();
    assert_eq!(f32::from_bits(w.v[2][0].read().unwrap()), 2.0);
    assert_eq!(f32::from_bits(w.v[3][0].read().unwrap()), 3.0);
    assert_eq!(f32::from_bits(w.v[4][0].read().unwrap()), 2.0);
    assert_eq!(f32::from_bits(w.v[5][0].read().unwrap()), 2.0);
    w.v[1][0] = Word::Ready(9.0f32.to_bits());
    issue(&mut w, "v_sqrt_f32 v2, v1").unwrap();
    assert_eq!(f32::from_bits(w.v[2][0].read().unwrap()), 3.0);
    w.v[1][0] = Word::Ready(0.25f32.to_bits());
    issue(&mut w, "v_sin_f32 v2, v1").unwrap();
    issue(&mut w, "v_cos_f32 v3, v1").unwrap();
    assert!((f32::from_bits(w.v[2][0].read().unwrap()) - 1.0).abs() < 1e-6);
    assert!(f32::from_bits(w.v[3][0].read().unwrap()).abs() < 1e-6);
    w.v[1][0] = Word::Ready(3.0f32.to_bits());
    w.v[2][0] = Word::Ready(1.0f32.to_bits());
    w.v[3][0] = Word::Ready(2.0f32.to_bits());
    issue(&mut w, "v_min3_f32 v4, v1, v2, v3").unwrap();
    issue(&mut w, "v_med3_f32 v5, v1, v2, v3").unwrap();
    assert_eq!(f32::from_bits(w.v[4][0].read().unwrap()), 1.0);
    assert_eq!(f32::from_bits(w.v[5][0].read().unwrap()), 2.0);

    // Bitfield & wave-ballot ops
    w.v[1][0] = Word::Ready(0x00ff_00ff);
    w.v[2][0] = Word::Ready(0x1234_5678);
    w.v[3][0] = Word::Ready(0xaabb_ccdd);
    issue(&mut w, "v_bfi_b32 v4, v1, v2, v3").unwrap();
    assert_eq!(w.v[4][0].read().unwrap(), 0xaa34_cc78);
    w.v[1][0] = Word::Ready(0x0000_0ff0);
    issue(&mut w, "v_bfe_i32 v4, v1, 4, 8").unwrap();
    assert_eq!(w.v[4][0].read().unwrap() as i32, -1);
    issue(&mut w, "v_ffbl_b32 v4, v1").unwrap();
    assert_eq!(w.v[4][0].read().unwrap(), 4);

    // mbcnt prefix sum for mask 0b10110 (lo) and 0b101 (hi)
    w.exec = u64::MAX;
    for lane in 0..64 {
        w.v[1][lane] = Word::Ready(0b10110);
        w.v[2][lane] = Word::Ready(0b101);
    }
    issue(&mut w, "v_mbcnt_lo_u32_b32 v3, v1, 0").unwrap();
    issue(&mut w, "v_mbcnt_hi_u32_b32 v4, v2, v3").unwrap();
    assert_eq!(w.v[4][2].read().unwrap(), 1); // bit 1 set below lane 2
    assert_eq!(w.v[4][4].read().unwrap(), 2); // bits 1,2 set below lane 4
    assert_eq!(w.v[4][34].read().unwrap(), 4); // 3 from lo + bit 0 in hi

    // Scalar ff1 / bcnt1
    w.s[0] = Word::Ready(0x00f0_0000);
    w.s[1] = Word::Ready(0x0000_0003);
    issue(&mut w, "s_ff1_i32_b32 s2, s0").unwrap();
    assert_eq!(w.s[2].read().unwrap(), 20);
    issue(&mut w, "s_bcnt1_i32_b32 s3, s0").unwrap();
    assert_eq!(w.s[3].read().unwrap(), 4);
    assert_eq!(w.scc, Some(true));
    issue(&mut w, "s_bcnt1_i32_b64 s4, s[0:1]").unwrap();
    assert_eq!(w.s[4].read().unwrap(), 6);
    assert_eq!(w.scc, Some(true));
}

#[test]
fn ordered_dword_loads_keep_younger_lanes_pending_until_their_own_wait() {
    for target in [mica_isa::Target::Gfx942, mica_isa::Target::Gfx950] {
        let mut w = Wave::new(target, 0, None, None, 0, 64, 0);
        issue(&mut w, "v_mov_b32 v1, 0\ns_mov_b32 s4, 0\ns_mov_b32 s5, 2\ns_mov_b32 s6, 8\ns_mov_b32 s7, 0x20000").unwrap();
        let mut buf = vec![vec![1, 0, 0, 0, 2, 0, 0, 0]];
        let mut mem = MemSpace::Direct(&mut buf);
        let load = |w: &mut Wave, mem: &mut MemSpace, offset| {
            w.buffer_raw(
                true,
                1,
                4,
                false,
                Some((RegFile::V, 2)),
                1,
                4,
                0,
                offset,
                0,
                mem,
                &mut Report::default(),
            )
        };
        load(&mut w, &mut mem, 0).unwrap();
        w.exec = 3;
        load(&mut w, &mut mem, 4).unwrap();
        w.exec = 1;
        load(&mut w, &mut mem, 8).unwrap();
        assert_eq!(w.vm.len(), 3);
        w.retire_vm(2, &mut mem);
        assert_eq!(w.v[2][63].read().unwrap(), 1);
        assert!(w.v[2][1].read().is_err());
        w.retire_vm(1, &mut mem);
        assert_eq!(w.v[2][1].read().unwrap(), 2);
        assert!(w.v[2][0].read().is_err());
        w.retire_vm(0, &mut mem);
        assert_eq!(w.v[2][0].read().unwrap(), 0);

        // A pending DS read has no matching ordered VMEM writer.
        w.v[2][0] = Word::Pending(17);
        w.ds_reads.push_back((2..3, 1, RegFile::V));
        assert!(load(&mut w, &mut mem, 0)
            .unwrap_err()
            .contains("overwrite before"));
    }
}

#[test]
fn ocp_mxfp_decode_and_rne_encode_match_spec() {
    // Exhaustively check all OCP MXFP4 (E2M1), MXFP6 (E2M3/E3M2), MXFP8 (E4M3/E5M2) decodes
    // and midpoint RNE encodes calibrated against ROCm mxDataGenerator & OCP MX Spec v1.0.
    let fp4_expected = [
        0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (code, &want) in fp4_expected.iter().enumerate() {
        let got = super::matrix_ext::fp4_decode(code as u32);
        assert_eq!(got.to_bits(), want.to_bits(), "fp4 code {code}");
        assert_eq!(super::matrix_ext::fp4_encode_rne(want), code as u32);
    }
    // FP4 RNE tie-to-even midpoints & saturation.
    assert_eq!(super::matrix_ext::fp4_encode_rne(0.25), 0); // 0.0 (even)
    assert_eq!(super::matrix_ext::fp4_encode_rne(0.75), 2); // 1.0 (even)
    assert_eq!(super::matrix_ext::fp4_encode_rne(1.25), 2); // 1.0 (even)
    assert_eq!(super::matrix_ext::fp4_encode_rne(1.75), 4); // 2.0 (even)
    assert_eq!(super::matrix_ext::fp4_encode_rne(2.5), 4); // 2.0 (even)
    assert_eq!(super::matrix_ext::fp4_encode_rne(3.5), 6); // 4.0 (even)
    assert_eq!(super::matrix_ext::fp4_encode_rne(5.0), 6); // 4.0 (even)
    assert_eq!(super::matrix_ext::fp4_encode_rne(5.01), 7); // 6.0
    assert_eq!(super::matrix_ext::fp4_encode_rne(f32::INFINITY), 7);
    assert_eq!(super::matrix_ext::fp4_encode_rne(f32::NEG_INFINITY), 0xf);

    // All 64 OCP E2M3 (FP6) and 64 OCP E3M2 (BF6) bit patterns round-trip through RNE encode.
    for code in 0..64u32 {
        let f6 = super::matrix_ext::fp6_decode(code);
        assert!(f6.is_finite());
        assert_eq!(super::matrix_ext::fp6_encode_rne(f6, false), code);
        let b6 = super::matrix_ext::bf6_decode(code);
        assert!(b6.is_finite());
        assert_eq!(super::matrix_ext::fp6_encode_rne(b6, true), code);
    }
    assert_eq!(super::matrix_ext::fp6_decode(0b011111), 7.5);
    assert_eq!(super::matrix_ext::fp6_decode(0b000001), 0.125);
    assert_eq!(super::matrix_ext::bf6_decode(0b011111), 28.0);
    assert_eq!(super::matrix_ext::bf6_decode(0b000001), 0.0625);

    // All 256 OCP E4M3 (FP8) and E5M2 (BF8) bit patterns: NaN/Inf/subnormal/normal parity.
    for code in 0..256u32 {
        let fp8 = super::matrix::ocp(code);
        if (code & 0x7f) == 0x7f {
            assert!(fp8.is_nan(), "ocp e4m3 code {code:#x}");
        } else {
            assert!(fp8.is_finite(), "ocp e4m3 code {code:#x}");
            assert_eq!(u32::from(super::vector::pack_fp8_ocp(fp8)), code);
        }
        let bf8 = super::matrix::bf8_ocp(code);
        let mag = code & 0x7f;
        if mag > 0x7c {
            assert!(bf8.is_nan(), "ocp e5m2 code {code:#x}");
        } else if mag == 0x7c {
            assert!(bf8.is_infinite(), "ocp e5m2 code {code:#x}");
        } else {
            assert!(bf8.is_finite(), "ocp e5m2 code {code:#x}");
            assert_eq!(u32::from(super::vector::pack_bf8(bf8, false)), code);
        }
    }
}
