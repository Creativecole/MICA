use super::*;

#[test]
fn parses_dma_waitcnt_and_mfma() {
    let src = r#"
        .Lloop:
            s_mov_b32 m0, s12
            s_nop 0
            buffer_load_dwordx4 v4, s[8:11], 0 offen offset:256 lds // 000000000494: E0540000
            s_waitcnt vmcnt(4) lgkmcnt(0)
            v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
            s_cbranch_scc1 .Lloop
            s_endpgm
    "#;
    let items = parse_asm(src).unwrap();
    assert_eq!(items.len(), 8);
    match &items[3] {
        AsmItem::Instruction(ins) => {
            assert_eq!(ins.mnemonic, "buffer_load_dwordx4");
            assert!(ins.has_lds_mod());
            assert_eq!(ins.offset_mod(), Some(256));
            assert_eq!(ins.byte_offset, Some(0x494));
        }
        _ => panic!("expected instruction"),
    }
    match &items[4] {
        AsmItem::Instruction(ins) => {
            assert_eq!(ins.wait_counts(), (Some(4), Some(0), None));
        }
        _ => panic!("expected s_waitcnt"),
    }
}

#[test]
fn parses_standard_amdgcn_dpp_modifiers() {
    let cases = [
        (
            "v_add_f32_dpp v0, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
            0xb1,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_add_f32_dpp v0, v0, v0 quad_perm:[2, 3, 0, 1]",
            0x4e,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 row_mirror",
            0x140,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 row_half_mirror row_mask:0xa bank_mask:0x5 bound_ctrl:1 fi:1",
            0x141,
            0xa,
            0x5,
            true,
            true,
        ),
        (
            "v_mov_b32_dpp v0, v1 quad_perm:[1,2,3,0] bound_ctrl:0",
            0x39,
            0xf,
            0xf,
            true,
            false,
        ),
        (
            "v_add_f32_dpp v0, v1, v2 row_shl:1 row_mask:0xf bank_mask:0xf",
            0x101,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_add_f32_dpp v0, v1, v2 row_shr:2 row_mask:0xf bank_mask:0xf",
            0x112,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_add_f32_dpp v0, v1, v2 row_ror:4 row_mask:0xf bank_mask:0xf",
            0x124,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 wave_shl:1",
            0x130,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 wave_rol:1",
            0x134,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 wave_shr:1",
            0x138,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 wave_ror:1",
            0x13c,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 row_bcast:15",
            0x142,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 row_bcast:31",
            0x143,
            0xf,
            0xf,
            false,
            false,
        ),
        (
            "v_mov_b32_dpp v0, v1 row_newbcast:7",
            0x157,
            0xf,
            0xf,
            false,
            false,
        ),
    ];
    for (src, ctrl, row_mask, bank_mask, bound_ctrl, fi) in cases {
        let AsmItem::Instruction(ins) = &parse_asm(src).unwrap()[0] else {
            panic!("expected instruction for {src}");
        };
        let want = DppControl {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            fi,
        };
        assert_eq!(ins.dpp_control(), Some(want), "mismatch for {src}");
    }
    for bad in [
        "v_mov_b32_dpp v0, v1 quad_perm:[4,0,0,0]",
        "v_mov_b32_dpp v0, v1 row_shl:0",
        "v_mov_b32_dpp v0, v1 row_bcast:7",
        "v_mov_b32_dpp v0, v1 wave_shr:2",
        "v_mov_b32_dpp v0, v1 row_mirror row_half_mirror",
        "v_mov_b32_dpp v0, v1 row_newbcast:16",
    ] {
        let AsmItem::Instruction(ins) = &parse_asm(bad).unwrap()[0] else {
            panic!("expected instruction");
        };
        assert_eq!(ins.dpp_control(), None, "should reject {bad}");
    }
}
