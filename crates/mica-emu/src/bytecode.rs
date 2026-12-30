//! Pre-decoded bytecode representation for zero-string-match Wave64 execution.

use mica_isa::{asm::RegFile, ParsedInstruction, ParsedMod, ParsedOperand as Op, Target};

#[derive(Clone, Copy, Debug)]
pub(crate) enum BranchKind {
    Always,
    Scc0,
    Scc1,
    Execz,
    Execnz,
    Vccz,
    Vccnz,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FastScalarSrc {
    Sgpr(u16),
    Imm(u32),
    M0,
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    Vccz,
    Execz,
    Scc,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FastScalarDst {
    Sgpr(u16),
    M0,
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FastVecSrc {
    Vgpr(u16),
    Sgpr(u16),
    Imm(u32),
    M0,
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    Vccz,
    Execz,
    Scc,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SCmpOp {
    EqU32,
    LgU32,
    LtU32,
    LeU32,
    GtU32,
    GeU32,
    LtI32,
    LeI32,
    GtI32,
    GeI32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MfmaShape {
    M16x16x16,
    M32x32x8,
    M16x16x32,
    M32x32x16,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MfmaKind {
    F16,
    Bf16,
    Fp8Fp8,
    Fp8Bf8,
    Bf8Fp8,
    Bf8Bf8,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SaluBinOp {
    AddU32,
    AddI32,
    SubU32,
    SubI32,
    AddcU32,
    MulI32,
    MulHiU32,
    LshlB32,
    LshrB32,
    AshrI32,
    AndB32,
    OrB32,
    XorB32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ValuBinOp {
    AddF32,
    MulF32,
    AddU32,
    SubU32,
    LshlrevB32,
    LshrrevB32,
    AndB32,
    OrB32,
    XorB32,
}

/// Pre-decoded instruction covering hot Wave64 kernels; rare instructions fall back to `Slow`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FastOp {
    Endpgm,
    Barrier,
    Nop,
    WaitCnt {
        vm: Option<u8>,
        lgkm: Option<u8>,
        exp: Option<u8>,
    },
    Branch {
        kind: BranchKind,
        target: usize,
    },
    Mfma {
        shape: MfmaShape,
        kind: MfmaKind,
        dst_file: RegFile,
        dst: u16,
        a_file: RegFile,
        a: u16,
        b_file: RegFile,
        b: u16,
        c: Option<(RegFile, u16)>,
    },
    DsRead {
        width: u8,
        dst_file: RegFile,
        dst: u16,
        addr: u16,
        offset: u32,
    },
    DsWrite {
        width: u8,
        addr: u16,
        src_file: RegFile,
        src: u16,
        offset: u32,
    },
    DsRead2 {
        width: u8,
        st64: bool,
        dst_file: RegFile,
        dst: u16,
        addr: u16,
        off0: u8,
        off1: u8,
    },
    DsWrite2 {
        width: u8,
        st64: bool,
        addr: u16,
        src0_file: RegFile,
        src0: u16,
        src1_file: RegFile,
        src1: u16,
        off0: u8,
        off1: u8,
    },
    BufferLoad {
        width: u8,
        elem_bytes: u8,
        lds: bool,
        offset: u32,
        dst: Option<(RegFile, u16)>,
        voff: u16,
        srsrc: u16,
        soff: FastScalarSrc,
    },
    BufferStore {
        width: u8,
        offset: u32,
        src: (RegFile, u16),
        voff: u16,
        srsrc: u16,
        soff: FastScalarSrc,
    },
    SMov {
        dst: FastScalarDst,
        src: FastScalarSrc,
    },
    SaluBin {
        op: SaluBinOp,
        dst: FastScalarDst,
        a: FastScalarSrc,
        b: FastScalarSrc,
    },
    SCmp {
        op: SCmpOp,
        a: FastScalarSrc,
        b: FastScalarSrc,
    },
    VMovB32 {
        dst: u16,
        src: FastVecSrc,
    },
    ValuBin {
        op: ValuBinOp,
        dst: u16,
        a: FastVecSrc,
        b: FastVecSrc,
    },
    VFmaF32 {
        dst: u16,
        a: FastVecSrc,
        b: FastVecSrc,
        c: FastVecSrc,
    },
    VFmacF32 {
        dst: u16,
        a: FastVecSrc,
        b: FastVecSrc,
    },
    VLshlAddU32 {
        dst: u16,
        a: FastVecSrc,
        b: FastVecSrc,
        c: FastVecSrc,
    },
    VAccvgprWrite {
        dst: u16,
        src: FastVecSrc,
    },
    VAccvgprRead {
        dst: u16,
        src: u16,
    },
    Slow,
}

fn reg_checked(op: &Op, file: RegFile, width: u16) -> Option<u16> {
    if let Op::Reg {
        file: f,
        start,
        count,
    } = op
    {
        let limit = if file == RegFile::S { 102 } else { 256 };
        if *f == file && *count == width && *start <= limit - width {
            return Some(*start);
        }
    }
    None
}

fn vec_range(op: &Op, width: u16) -> Option<(RegFile, u16)> {
    match op {
        Op::Reg {
            file: f @ (RegFile::V | RegFile::A),
            start,
            count,
        } if *count == width && *start <= 256 - width => Some((*f, *start)),
        _ => None,
    }
}

fn scalar_src(op: &Op) -> Option<FastScalarSrc> {
    Some(match op {
        Op::Int(x) => FastScalarSrc::Imm(*x as u32),
        Op::Float(s) => FastScalarSrc::Imm(s.parse::<f32>().ok()?.to_bits()),
        Op::Named(n) if n == "vcc_lo" => FastScalarSrc::VccLo,
        Op::Named(n) if n == "vcc_hi" => FastScalarSrc::VccHi,
        Op::Named(n) if n == "exec_lo" => FastScalarSrc::ExecLo,
        Op::Named(n) if n == "exec_hi" => FastScalarSrc::ExecHi,
        Op::Named(n) if n == "m0" => FastScalarSrc::M0,
        Op::Named(n) if matches!(n.as_str(), "vccz" | "src_vccz") => FastScalarSrc::Vccz,
        Op::Named(n) if matches!(n.as_str(), "execz" | "src_execz") => FastScalarSrc::Execz,
        Op::Named(n) if matches!(n.as_str(), "scc" | "src_scc") => FastScalarSrc::Scc,
        Op::Reg {
            file: RegFile::S,
            start,
            count: 1,
        } if *start < 102 => FastScalarSrc::Sgpr(*start),
        _ => return None,
    })
}

fn scalar_dst(op: &Op, allow_special: bool) -> Option<FastScalarDst> {
    match op {
        Op::Named(n) if allow_special && n == "m0" => Some(FastScalarDst::M0),
        Op::Named(n) if allow_special && n == "exec_lo" => Some(FastScalarDst::ExecLo),
        Op::Named(n) if allow_special && n == "exec_hi" => Some(FastScalarDst::ExecHi),
        Op::Named(n) if allow_special && n == "vcc_lo" => Some(FastScalarDst::VccLo),
        Op::Named(n) if allow_special && n == "vcc_hi" => Some(FastScalarDst::VccHi),
        Op::Reg {
            file: RegFile::S,
            start,
            count: 1,
        } if *start < 102 => Some(FastScalarDst::Sgpr(*start)),
        _ => None,
    }
}

fn vec_src(op: &Op) -> Option<FastVecSrc> {
    match op {
        Op::Reg {
            file: RegFile::V,
            start,
            count: 1,
        } if *start < 256 => Some(FastVecSrc::Vgpr(*start)),
        _ => match scalar_src(op)? {
            FastScalarSrc::Sgpr(r) => Some(FastVecSrc::Sgpr(r)),
            FastScalarSrc::Imm(v) => Some(FastVecSrc::Imm(v)),
            FastScalarSrc::M0 => Some(FastVecSrc::M0),
            FastScalarSrc::VccLo => Some(FastVecSrc::VccLo),
            FastScalarSrc::VccHi => Some(FastVecSrc::VccHi),
            FastScalarSrc::ExecLo => Some(FastVecSrc::ExecLo),
            FastScalarSrc::ExecHi => Some(FastVecSrc::ExecHi),
            FastScalarSrc::Vccz => Some(FastVecSrc::Vccz),
            FastScalarSrc::Execz => Some(FastVecSrc::Execz),
            FastScalarSrc::Scc => Some(FastVecSrc::Scc),
        },
    }
}

fn parse_ds2_mods(mods: &[ParsedMod]) -> Option<(u8, u8)> {
    let mut off0 = 0u8;
    let mut off1 = 0u8;
    let parse_off = |raw: &str| -> Option<u8> {
        if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
            u8::from_str_radix(hex, 16).ok()
        } else {
            raw.parse::<u8>().ok()
        }
    };
    for m in mods {
        match m {
            ParsedMod::KeyValue { key, value } if key == "offset0" => off0 = parse_off(value)?,
            ParsedMod::KeyValue { key, value } if key == "offset1" => off1 = parse_off(value)?,
            _ => return None,
        }
    }
    Some((off0, off1))
}

fn only_ds_offset(mods: &[ParsedMod]) -> Option<u32> {
    if !mods
        .iter()
        .all(|m| matches!(m, ParsedMod::KeyValue { key, .. } if key == "offset"))
    {
        return None;
    }
    let mut offset = 0u32;
    for m in mods {
        if let ParsedMod::KeyValue { key, value } = m {
            if key == "offset" {
                let raw = if let Some(h) = value
                    .strip_prefix("0x")
                    .or_else(|| value.strip_prefix("0X"))
                {
                    i64::from_str_radix(h, 16).ok()?
                } else {
                    value.parse::<i64>().ok()?
                };
                offset = u32::try_from(raw).ok()?;
            }
        }
    }
    Some(offset)
}

fn mubuf_ok_mods(mods: &[ParsedMod]) -> Option<u32> {
    if !mods.contains(&ParsedMod::Flag("offen".into())) {
        return None;
    }
    let mut offset = 0u32;
    for m in mods {
        match m {
            ParsedMod::Flag(f) if matches!(f.as_str(), "offen" | "nt" | "lds") => {}
            ParsedMod::KeyValue { key, value } if key == "offset" => {
                let raw = if let Some(h) = value
                    .strip_prefix("0x")
                    .or_else(|| value.strip_prefix("0X"))
                {
                    i64::from_str_radix(h, 16).ok()?
                } else {
                    value.parse::<i64>().ok()?
                };
                offset = u32::try_from(raw).ok()?;
            }
            _ => return None,
        }
    }
    Some(offset)
}

/// Lowers one decoded instruction to `FastOp`, falling back to `FastOp::Slow` when unsupported.
pub(crate) fn lower_fast_op(
    ins: &ParsedInstruction,
    branch_target: Option<usize>,
    target: Target,
) -> FastOp {
    if let Some(dest) = branch_target {
        let kind = match ins.mnemonic.as_str() {
            "s_branch" => BranchKind::Always,
            "s_cbranch_scc0" => BranchKind::Scc0,
            "s_cbranch_scc1" => BranchKind::Scc1,
            "s_cbranch_execz" => BranchKind::Execz,
            "s_cbranch_execnz" => BranchKind::Execnz,
            "s_cbranch_vccz" => BranchKind::Vccz,
            "s_cbranch_vccnz" => BranchKind::Vccnz,
            _ => return FastOp::Slow,
        };
        return FastOp::Branch { kind, target: dest };
    }
    if ins.op_abs != 0 || ins.op_neg != 0 || ins.op_sext != 0 {
        return FastOp::Slow;
    }
    let op = ins
        .mnemonic
        .strip_suffix("_e64")
        .or_else(|| ins.mnemonic.strip_suffix("_e32"))
        .unwrap_or(ins.mnemonic.as_str());

    // DS ops
    if op.starts_with("ds_") {
        return match (op, ins.operands.as_slice()) {
            ("ds_read_b32" | "ds_read_b64" | "ds_read_b128", [d, a]) => {
                let width: u8 = match op {
                    "ds_read_b64" => 2,
                    "ds_read_b128" => 4,
                    _ => 1,
                };
                match (
                    only_ds_offset(&ins.mods),
                    vec_range(d, u16::from(width)),
                    reg_checked(a, RegFile::V, 1),
                ) {
                    (Some(offset), Some((dst_file, dst)), Some(addr)) => FastOp::DsRead {
                        width,
                        dst_file,
                        dst,
                        addr,
                        offset,
                    },
                    _ => FastOp::Slow,
                }
            }
            ("ds_write_b32" | "ds_write_b64" | "ds_write_b128", [a, s]) => {
                let width: u8 = match op {
                    "ds_write_b64" => 2,
                    "ds_write_b128" => 4,
                    _ => 1,
                };
                match (
                    only_ds_offset(&ins.mods),
                    reg_checked(a, RegFile::V, 1),
                    vec_range(s, u16::from(width)),
                ) {
                    (Some(offset), Some(addr), Some((src_file, src))) => FastOp::DsWrite {
                        width,
                        addr,
                        src_file,
                        src,
                        offset,
                    },
                    _ => FastOp::Slow,
                }
            }
            ("ds_read2_b32" | "ds_read2_b64" | "ds_read2st64_b32" | "ds_read2st64_b64", [d, a]) => {
                let width: u8 = if op.ends_with("_b64") { 2 } else { 1 };
                let st64 = op.contains("2st64_");
                match (
                    parse_ds2_mods(&ins.mods),
                    vec_range(d, u16::from(width) * 2),
                    reg_checked(a, RegFile::V, 1),
                ) {
                    (Some((off0, off1)), Some((dst_file, dst)), Some(addr)) => FastOp::DsRead2 {
                        width,
                        st64,
                        dst_file,
                        dst,
                        addr,
                        off0,
                        off1,
                    },
                    _ => FastOp::Slow,
                }
            }
            (
                "ds_write2_b32" | "ds_write2_b64" | "ds_write2st64_b32" | "ds_write2st64_b64",
                [a, s0, s1],
            ) => {
                let width: u8 = if op.ends_with("_b64") { 2 } else { 1 };
                let st64 = op.contains("2st64_");
                match (
                    parse_ds2_mods(&ins.mods),
                    reg_checked(a, RegFile::V, 1),
                    vec_range(s0, u16::from(width)),
                    vec_range(s1, u16::from(width)),
                ) {
                    (
                        Some((off0, off1)),
                        Some(addr),
                        Some((src0_file, src0)),
                        Some((src1_file, src1)),
                    ) if src0_file == src1_file => FastOp::DsWrite2 {
                        width,
                        st64,
                        addr,
                        src0_file,
                        src0,
                        src1_file,
                        src1,
                        off0,
                        off1,
                    },
                    _ => FastOp::Slow,
                }
            }
            _ => FastOp::Slow,
        };
    }

    // MUBUF ops
    if matches!(
        op,
        "buffer_load_dword"
            | "buffer_load_dwordx2"
            | "buffer_load_dwordx4"
            | "buffer_load_short_d16"
            | "buffer_store_dword"
            | "buffer_store_dwordx2"
            | "buffer_store_dwordx4"
    ) {
        let Some(offset) = mubuf_ok_mods(&ins.mods) else {
            return FastOp::Slow;
        };
        let (load, width, elem_bytes): (bool, u8, u8) = match op {
            "buffer_load_dword" => (true, 1, 4),
            "buffer_load_dwordx2" => (true, 2, 4),
            "buffer_load_dwordx4" => (true, 4, 4),
            "buffer_load_short_d16" => (true, 1, 2),
            "buffer_store_dword" => (false, 1, 4),
            "buffer_store_dwordx2" => (false, 2, 4),
            _ => (false, 4, 4),
        };
        let lds = ins.has_lds_mod();
        if lds && (!matches!(op, "buffer_load_dword" | "buffer_load_dwordx4") || offset != 0) {
            return FastOp::Slow;
        }
        return match (load, lds, ins.operands.as_slice()) {
            (true, true, [v, r, s]) => match (
                reg_checked(v, RegFile::V, 1),
                reg_checked(r, RegFile::S, 4),
                scalar_src(s),
            ) {
                (Some(voff), Some(srsrc), Some(soff)) => FastOp::BufferLoad {
                    width,
                    elem_bytes,
                    lds: true,
                    offset,
                    dst: None,
                    voff,
                    srsrc,
                    soff,
                },
                _ => FastOp::Slow,
            },
            (true, false, [d, v, r, s]) => match (
                vec_range(d, u16::from(width)),
                reg_checked(v, RegFile::V, 1),
                reg_checked(r, RegFile::S, 4),
                scalar_src(s),
            ) {
                (Some(dst), Some(voff), Some(srsrc), Some(soff)) => FastOp::BufferLoad {
                    width,
                    elem_bytes,
                    lds: false,
                    offset,
                    dst: Some(dst),
                    voff,
                    srsrc,
                    soff,
                },
                _ => FastOp::Slow,
            },
            (false, false, [d, v, r, s]) => match (
                vec_range(d, u16::from(width)),
                reg_checked(v, RegFile::V, 1),
                reg_checked(r, RegFile::S, 4),
                scalar_src(s),
            ) {
                (Some(src), Some(voff), Some(srsrc), Some(soff)) => FastOp::BufferStore {
                    width,
                    offset,
                    src,
                    voff,
                    srsrc,
                    soff,
                },
                _ => FastOp::Slow,
            },
            _ => FastOp::Slow,
        };
    }

    if op == "s_waitcnt" {
        let (vm, lgkm, exp) = ins.wait_counts();
        return FastOp::WaitCnt { vm, lgkm, exp };
    }
    if !ins.mods.is_empty() {
        return FastOp::Slow;
    }

    match (op, ins.operands.as_slice()) {
        ("s_endpgm", []) => FastOp::Endpgm,
        ("s_barrier", []) => FastOp::Barrier,
        ("s_nop" | "s_setprio" | "s_sleep", [Op::Int(_)]) => FastOp::Nop,
        ("s_mov_b32", [d, s]) => match (scalar_dst(d, true), scalar_src(s)) {
            (Some(dst), Some(src)) => FastOp::SMov { dst, src },
            _ => FastOp::Slow,
        },
        (
            "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_addc_u32" | "s_mul_i32"
            | "s_mul_hi_u32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_and_b32"
            | "s_or_b32" | "s_xor_b32",
            [d, a, b],
        ) => {
            let Some(dst) = scalar_dst(d, matches!(d, Op::Named(n) if n == "m0")) else {
                return FastOp::Slow;
            };
            let (Some(a), Some(b)) = (scalar_src(a), scalar_src(b)) else {
                return FastOp::Slow;
            };
            let sop = match op {
                "s_add_u32" => SaluBinOp::AddU32,
                "s_add_i32" => SaluBinOp::AddI32,
                "s_sub_u32" => SaluBinOp::SubU32,
                "s_sub_i32" => SaluBinOp::SubI32,
                "s_addc_u32" => SaluBinOp::AddcU32,
                "s_mul_i32" => SaluBinOp::MulI32,
                "s_mul_hi_u32" => SaluBinOp::MulHiU32,
                "s_lshl_b32" => SaluBinOp::LshlB32,
                "s_lshr_b32" => SaluBinOp::LshrB32,
                "s_ashr_i32" => SaluBinOp::AshrI32,
                "s_and_b32" => SaluBinOp::AndB32,
                "s_or_b32" => SaluBinOp::OrB32,
                _ => SaluBinOp::XorB32,
            };
            FastOp::SaluBin { op: sop, dst, a, b }
        }
        (
            "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_lt_u32" | "s_cmp_le_u32" | "s_cmp_gt_u32"
            | "s_cmp_ge_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32" | "s_cmp_lt_i32" | "s_cmp_le_i32"
            | "s_cmp_gt_i32" | "s_cmp_ge_i32",
            [a, b],
        ) => {
            let (Some(a), Some(b)) = (scalar_src(a), scalar_src(b)) else {
                return FastOp::Slow;
            };
            let cmp = match op {
                "s_cmp_eq_u32" | "s_cmp_eq_i32" => SCmpOp::EqU32,
                "s_cmp_lg_u32" | "s_cmp_lg_i32" => SCmpOp::LgU32,
                "s_cmp_lt_u32" => SCmpOp::LtU32,
                "s_cmp_le_u32" => SCmpOp::LeU32,
                "s_cmp_gt_u32" => SCmpOp::GtU32,
                "s_cmp_ge_u32" => SCmpOp::GeU32,
                "s_cmp_lt_i32" => SCmpOp::LtI32,
                "s_cmp_le_i32" => SCmpOp::LeI32,
                "s_cmp_gt_i32" => SCmpOp::GtI32,
                _ => SCmpOp::GeI32,
            };
            FastOp::SCmp { op: cmp, a, b }
        }
        ("v_mov_b32", [d, s]) => match (reg_checked(d, RegFile::V, 1), vec_src(s)) {
            (Some(dst), Some(src)) => FastOp::VMovB32 { dst, src },
            _ => FastOp::Slow,
        },
        (
            "v_add_f32" | "v_mul_f32" | "v_add_u32" | "v_sub_u32" | "v_lshlrev_b32"
            | "v_lshrrev_b32" | "v_and_b32" | "v_or_b32" | "v_xor_b32",
            [d, a, b],
        ) => match (reg_checked(d, RegFile::V, 1), vec_src(a), vec_src(b)) {
            (Some(dst), Some(a), Some(b)) => {
                let vop = match op {
                    "v_add_f32" => ValuBinOp::AddF32,
                    "v_mul_f32" => ValuBinOp::MulF32,
                    "v_add_u32" => ValuBinOp::AddU32,
                    "v_sub_u32" => ValuBinOp::SubU32,
                    "v_lshlrev_b32" => ValuBinOp::LshlrevB32,
                    "v_lshrrev_b32" => ValuBinOp::LshrrevB32,
                    "v_and_b32" => ValuBinOp::AndB32,
                    "v_or_b32" => ValuBinOp::OrB32,
                    _ => ValuBinOp::XorB32,
                };
                FastOp::ValuBin { op: vop, dst, a, b }
            }
            _ => FastOp::Slow,
        },
        ("v_fma_f32", [d, a, b, c]) => {
            match (
                reg_checked(d, RegFile::V, 1),
                vec_src(a),
                vec_src(b),
                vec_src(c),
            ) {
                (Some(dst), Some(a), Some(b), Some(c)) => FastOp::VFmaF32 { dst, a, b, c },
                _ => FastOp::Slow,
            }
        }
        ("v_fmac_f32", [d, a, b]) => {
            match (reg_checked(d, RegFile::V, 1), vec_src(a), vec_src(b)) {
                (Some(dst), Some(a), Some(b)) => FastOp::VFmacF32 { dst, a, b },
                _ => FastOp::Slow,
            }
        }
        ("v_lshl_add_u32", [d, a, b, c]) => {
            match (
                reg_checked(d, RegFile::V, 1),
                vec_src(a),
                vec_src(b),
                vec_src(c),
            ) {
                (Some(dst), Some(a), Some(b), Some(c)) => FastOp::VLshlAddU32 { dst, a, b, c },
                _ => FastOp::Slow,
            }
        }
        ("v_accvgpr_write" | "v_accvgpr_write_b32", [d, s]) => {
            match (reg_checked(d, RegFile::A, 1), vec_src(s)) {
                (Some(dst), Some(src)) => FastOp::VAccvgprWrite { dst, src },
                _ => FastOp::Slow,
            }
        }
        ("v_accvgpr_read" | "v_accvgpr_read_b32", [d, s]) => {
            match (reg_checked(d, RegFile::V, 1), reg_checked(s, RegFile::A, 1)) {
                (Some(dst), Some(src)) => FastOp::VAccvgprRead { dst, src },
                _ => FastOp::Slow,
            }
        }
        (name, [d, a, b, c]) if name.starts_with("v_mfma_f32_") => {
            let Some((shape_s, kind_s)) = name[11..].split_once('_') else {
                return FastOp::Slow;
            };
            let wide = target == Target::Gfx950;
            let (shape, kind, dst_w, ab_w): (MfmaShape, MfmaKind, u16, u16) =
                match (shape_s, kind_s) {
                    ("16x16x16", "f16") => (MfmaShape::M16x16x16, MfmaKind::F16, 4, 2),
                    ("16x16x16", "bf16") => (MfmaShape::M16x16x16, MfmaKind::Bf16, 4, 2),
                    ("32x32x8", "f16") => (MfmaShape::M32x32x8, MfmaKind::F16, 16, 2),
                    ("32x32x8", "bf16") => (MfmaShape::M32x32x8, MfmaKind::Bf16, 16, 2),
                    ("16x16x32", "f16") if wide => (MfmaShape::M16x16x32, MfmaKind::F16, 4, 4),
                    ("16x16x32", "bf16") if wide => (MfmaShape::M16x16x32, MfmaKind::Bf16, 4, 4),
                    ("32x32x16", "f16") if wide => (MfmaShape::M32x32x16, MfmaKind::F16, 16, 4),
                    ("32x32x16", "bf16") if wide => (MfmaShape::M32x32x16, MfmaKind::Bf16, 16, 4),
                    ("16x16x32", "fp8_fp8") => (MfmaShape::M16x16x32, MfmaKind::Fp8Fp8, 4, 2),
                    ("16x16x32", "fp8_bf8") => (MfmaShape::M16x16x32, MfmaKind::Fp8Bf8, 4, 2),
                    ("16x16x32", "bf8_fp8") => (MfmaShape::M16x16x32, MfmaKind::Bf8Fp8, 4, 2),
                    ("16x16x32", "bf8_bf8") => (MfmaShape::M16x16x32, MfmaKind::Bf8Bf8, 4, 2),
                    ("32x32x16", "fp8_fp8") => (MfmaShape::M32x32x16, MfmaKind::Fp8Fp8, 16, 2),
                    ("32x32x16", "fp8_bf8") => (MfmaShape::M32x32x16, MfmaKind::Fp8Bf8, 16, 2),
                    ("32x32x16", "bf8_fp8") => (MfmaShape::M32x32x16, MfmaKind::Bf8Fp8, 16, 2),
                    ("32x32x16", "bf8_bf8") => (MfmaShape::M32x32x16, MfmaKind::Bf8Bf8, 16, 2),
                    _ => return FastOp::Slow,
                };
            let (Some((dst_file, dst)), Some((a_file, a)), Some((b_file, b))) =
                (vec_range(d, dst_w), vec_range(a, ab_w), vec_range(b, ab_w))
            else {
                return FastOp::Slow;
            };
            let c_op = if matches!(c, Op::Int(0)) {
                None
            } else {
                match vec_range(c, dst_w) {
                    Some(pair) => Some(pair),
                    None => return FastOp::Slow,
                }
            };
            FastOp::Mfma {
                shape,
                kind,
                dst_file,
                dst,
                a_file,
                a,
                b_file,
                b,
                c: c_op,
            }
        }
        _ => FastOp::Slow,
    }
}

/// Computes the smallest VGPR table size covering all static VGPR operands (or 256 if GPR-indexed).
pub(crate) fn compute_vgpr_slots(instrs: &[ParsedInstruction]) -> usize {
    let mut max_end = 1usize;
    for ins in instrs {
        if matches!(
            ins.mnemonic.as_str(),
            "s_set_gpr_idx_on" | "s_set_gpr_idx_mode"
        ) {
            return 256;
        }
        for op in &ins.operands {
            if let Op::Reg {
                file: RegFile::V,
                start,
                count,
            } = op
            {
                max_end = max_end.max(usize::from(*start) + usize::from(*count));
            }
        }
    }
    max_end.min(256)
}
