//! End-to-end Rust integration tests covering:
//! 1. Full deterministic compilation (`Program` -> `.s` -> native ELF64 `.co`)
//! 2. Pure-Rust ELF64 `.co` reading + MessagePack metadata round-trip
//! 3. Native reversible CDNA codec decoding + auditing of emitted `.co` binaries
//! 4. Rejection of cross-wavefront LDS races and `gfx950`-only ops on `gfx942`

use mica_audit::{audit_code_object, read_code_object};
use mica_codegen::{compile_program, emit_code_object, CompileOptions};
use mica_ir::{
    DiagKind, Instr, KernelArg, LdsAccess, Operand, Program, RegFile, ValId, ValueDef, WaitTarget,
};
use mica_isa::Target;

fn sample_dma_mfma_program(target: Target, include_barrier: bool) -> Program {
    let values = vec![
        ValueDef {
            id: ValId(0),
            name: "kernarg".into(),
            file: RegFile::S,
            dwords: 2,
            align: 2,
            pinned: Some(0),
            entry_live: true,
        },
        ValueDef {
            id: ValId(1),
            name: "tid".into(),
            file: RegFile::V,
            dwords: 1,
            align: 1,
            pinned: Some(0),
            entry_live: true,
        },
        ValueDef {
            id: ValId(2),
            name: "rsrc".into(),
            file: RegFile::S,
            dwords: 4,
            align: 4,
            pinned: None,
            entry_live: false,
        },
        ValueDef {
            id: ValId(3),
            name: "voff".into(),
            file: RegFile::V,
            dwords: 1,
            align: 1,
            pinned: None,
            entry_live: false,
        },
        ValueDef {
            id: ValId(4),
            name: "frag_a".into(),
            file: RegFile::V,
            dwords: 2,
            align: 2,
            pinned: None,
            entry_live: false,
        },
        ValueDef {
            id: ValId(5),
            name: "frag_b".into(),
            dwords: 2,
            file: RegFile::V,
            align: 2,
            pinned: None,
            entry_live: false,
        },
        ValueDef {
            id: ValId(6),
            name: "acc".into(),
            file: RegFile::A,
            dwords: 4,
            align: 4,
            pinned: None,
            entry_live: false,
        },
    ];

    let mut dma = Instr::op(
        "buffer_load_dword",
        vec![],
        vec![
            Operand::Virt(ValId(3)),
            Operand::Virt(ValId(2)),
            Operand::Int(0),
        ],
        vec![
            mica_ir::InstrMod::Flag("offen".into()),
            mica_ir::InstrMod::Flag("lds".into()),
        ],
    );
    dma.lds_access = Some(LdsAccess {
        region: "tile_a".into(),
        is_write: true,
        byte_range: Some((0, 4096)),
        abs_range: Some((0, 4096)),
    });

    let mut ds_a = Instr::op(
        "ds_read_b64",
        vec![Operand::Virt(ValId(4))],
        vec![Operand::Virt(ValId(3))],
        vec![],
    );
    ds_a.lds_access = Some(LdsAccess {
        region: "tile_a".into(),
        is_write: false,
        byte_range: Some((0, 2048)),
        abs_range: Some((0, 2048)),
    });

    let mut ds_b = Instr::op(
        "ds_read_b64",
        vec![Operand::Virt(ValId(5))],
        vec![Operand::Virt(ValId(3))],
        vec![mica_ir::InstrMod::KeyVal {
            key: "offset".into(),
            value: "2048".into(),
        }],
    );
    ds_b.lds_access = Some(LdsAccess {
        region: "tile_a".into(),
        is_write: false,
        byte_range: Some((2048, 4096)),
        abs_range: Some((2048, 4096)),
    });

    let mut instrs = vec![
        Instr::op(
            "s_mov_b32",
            vec![Operand::VirtSlice {
                id: ValId(2),
                offset: 0,
                dwords: 1,
            }],
            vec![Operand::Int(0)],
            vec![],
        ),
        Instr::op(
            "s_mov_b32",
            vec![Operand::VirtSlice {
                id: ValId(2),
                offset: 1,
                dwords: 1,
            }],
            vec![Operand::Int(0)],
            vec![],
        ),
        Instr::op(
            "s_mov_b32",
            vec![Operand::VirtSlice {
                id: ValId(2),
                offset: 2,
                dwords: 1,
            }],
            vec![Operand::Int(4096)],
            vec![],
        ),
        Instr::op(
            "s_mov_b32",
            vec![Operand::VirtSlice {
                id: ValId(2),
                offset: 3,
                dwords: 1,
            }],
            vec![Operand::Int(0x0002_0000)],
            vec![],
        ),
        Instr::op(
            "v_lshlrev_b32",
            vec![Operand::Virt(ValId(3))],
            vec![Operand::Int(4), Operand::Virt(ValId(1))],
            vec![],
        ),
        Instr::op(
            "s_mov_b32",
            vec![Operand::Named("m0".into())],
            vec![Operand::Int(0)],
            vec![],
        ),
        dma,
        Instr::wait(WaitTarget::LdsRegion("tile_a".into()), Some(10)),
    ];

    if include_barrier {
        instrs.push(Instr::op("s_barrier", vec![], vec![], vec![]));
    }

    instrs.extend([
        ds_a,
        ds_b,
        Instr::wait(WaitTarget::Values(vec![ValId(4), ValId(5)]), Some(12)),
        Instr::op(
            "v_mfma_f32_16x16x16_bf16",
            vec![Operand::Virt(ValId(6))],
            vec![
                Operand::Virt(ValId(4)),
                Operand::Virt(ValId(5)),
                Operand::Int(0),
            ],
            vec![],
        ),
        Instr::op("s_endpgm", vec![], vec![], vec![]),
    ]);

    Program {
        name: "dma_mfma_test".into(),
        target,
        wgsize: 256,
        lds_bytes: 4096,
        args: vec![KernelArg {
            dtype: Some("ptr".into()),
            name: "a".into(),
            kind: "global_buffer".into(),
            size: 8,
            align: 8,
            offset: 0,
        }],
        values,
        instrs,
        user_sgpr_count: 2,
        workgroup_ids: [true, false, false],
    }
}

#[test]
fn full_compile_emit_co_and_binary_audit_round_trip() {
    let prog = sample_dma_mfma_program(Target::Gfx942, true);
    let artifact = compile_program(&prog, CompileOptions::default()).expect("compile succeeds");
    assert_eq!(artifact.manifest.hazards_inserted, 1);
    assert!(artifact.asm.contains("s_nop 0"));

    let co = emit_code_object(&artifact).expect("emit ELF64 .co");
    let obj = read_code_object(&co).expect("read back ELF64 .co");
    assert_eq!(obj.target, Target::Gfx942);
    assert_eq!(obj.kernels.len(), 1);
    assert_eq!(obj.kernels[0].name, "dma_mfma_test");
    assert_eq!(obj.kernels[0].descriptor.as_ref().unwrap().lds_bytes, 4096);

    let reports = audit_code_object(&co, Some(Target::Gfx942)).expect("audit .co");
    assert_eq!(reports.len(), 1);
    assert!(reports[0].decoded_ok);
    assert!(
        reports[0].findings.is_empty(),
        "clean compiled .co must have 0 audit findings, got {:?}",
        reports[0].findings
    );
}

#[test]
fn wide_lds_dma_requires_gfx950() {
    let mut prog = sample_dma_mfma_program(Target::Gfx942, true);
    let ins = prog
        .instrs
        .iter_mut()
        .find(|i| i.mnemonic == "buffer_load_dword")
        .unwrap();
    ins.mnemonic = "buffer_load_dwordx4".into();
    let errors = compile_program(&prog, CompileOptions::default()).unwrap_err();
    assert!(errors.iter().any(|e| e.kind == DiagKind::TargetUnsupported));
    prog.target = Target::Gfx950;
    compile_program(&prog, CompileOptions::default()).unwrap();
}

#[test]
fn compile_rejects_missing_barrier_on_shared_lds_region() {
    let prog = sample_dma_mfma_program(Target::Gfx942, false);
    let errs = compile_program(&prog, CompileOptions::default()).expect_err("must reject LDS race");
    assert!(errs.iter().any(|d| d.kind == DiagKind::LdsRace));
}
