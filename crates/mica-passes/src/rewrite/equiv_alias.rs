//! Independent conservative memory-alias model for `equiv.rs`.
//!
//! Intentionally shares zero code or types with `rewrite::alias`, consuming only `equiv_indep`'s
//! independent XML-backed register write masks.

use std::collections::HashMap;

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile},
    lookup_op, OpClass,
};

use super::equiv_indep::{base_mnem, IndepRw, IND_EXEC};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndepSpace {
    Kernarg,
    Global,
    Lds,
    Scratch,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndepMemKind {
    Load,
    Store,
    LdsDma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RegVer {
    file: RegFile,
    idx: u16,
    ver: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum IndepBase {
    Lds(RegVer),
    Buffer {
        srsrc: [RegVer; 4],
        vaddr: Option<RegVer>,
        soff: Option<RegVer>,
    },
    Global {
        saddr: Option<[RegVer; 2]>,
        vaddr: [RegVer; 2],
    },
    Scratch {
        vaddr: Option<RegVer>,
        soff: Option<RegVer>,
    },
    Smem {
        sbase: [RegVer; 2],
        soff: Option<RegVer>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct IndepMemAccess {
    space: IndepSpace,
    kind: IndepMemKind,
    base: Option<IndepBase>,
    ranges: Vec<(i64, u32)>,
    xor_mask: u64,
    uniform: bool,
    align: u32,
}

#[derive(Clone, Copy)]
struct LinearExpr {
    root: RegVer,
    offset: i64,
    xor_mask: u64,
    uniform: bool,
    align: u32,
}

const CONST_ROOT: RegVer = RegVer {
    file: RegFile::S,
    idx: u16::MAX,
    ver: 0,
};

#[derive(Default)]
struct IndepEnv {
    next_syn: u32,
    exec_narrowed: bool,
    saved_full_exec: Option<u16>,
    ver: HashMap<(RegFile, u16), u32>,
    expr: HashMap<(RegFile, u16), LinearExpr>,
}

impl IndepEnv {
    fn syn_root(&mut self) -> RegVer {
        self.next_syn += 1;
        RegVer {
            file: RegFile::V,
            idx: u16::MAX,
            ver: self.next_syn,
        }
    }

    fn cur(&self, file: RegFile, idx: u16) -> RegVer {
        RegVer {
            file,
            idx,
            ver: self.ver.get(&(file, idx)).copied().unwrap_or(0),
        }
    }

    fn resolve(&self, file: RegFile, idx: u16) -> LinearExpr {
        self.expr.get(&(file, idx)).copied().unwrap_or(LinearExpr {
            root: self.cur(file, idx),
            offset: 0,
            xor_mask: 0,
            uniform: file == RegFile::S,
            align: 0,
        })
    }

    fn bump(&mut self, file: RegFile, idx: u16) {
        let e = self.ver.entry((file, idx)).or_insert(0);
        *e += 1;
        self.expr.remove(&(file, idx));
    }

    fn step(&mut self, ins: &ParsedInstruction, rw: &IndepRw) {
        let mnem = ins.mnemonic.as_str();
        let base = base_mnem(mnem);
        if mnem.contains("_saveexec_") {
            if !self.exec_narrowed {
                self.saved_full_exec = match ins.operands.first() {
                    Some(ParsedOperand::Reg {
                        file: RegFile::S,
                        start,
                        count: 2,
                    }) => Some(*start),
                    _ => None,
                };
            }
            self.exec_narrowed = true;
        } else if mnem.starts_with("v_cmpx_") {
            self.exec_narrowed = true;
            self.saved_full_exec = None;
        } else if (rw.spec_writes & IND_EXEC) != 0 {
            let restored = mnem == "s_mov_b64"
                && (matches!(ins.operands.get(1), Some(ParsedOperand::Int(-1)))
                    || self.saved_full_exec.is_some_and(|saved| {
                        matches!(
                            ins.operands.get(1),
                            Some(ParsedOperand::Reg {
                                file: RegFile::S,
                                start,
                                count: 2,
                            }) if *start == saved
                        )
                    }));
            self.exec_narrowed = !restored;
            self.saved_full_exec = None;
        }

        let has_op_mods =
            ins.op_abs != 0 || ins.op_neg != 0 || ins.op_sext != 0 || !ins.mods.is_empty();
        let is_vec_op = base.starts_with("v_");
        let single_reg = |op: &ParsedOperand| match op {
            ParsedOperand::Reg {
                file,
                start,
                count: 1,
            } => Some((*file, *start)),
            _ => None,
        };
        let derived = if has_op_mods || (is_vec_op && self.exec_narrowed) {
            None
        } else {
            match (base, ins.operands.as_slice()) {
                ("v_mov_b32" | "s_mov_b32", [dst, ParsedOperand::Int(imm)])
                    if (0..65536).contains(imm) =>
                {
                    single_reg(dst).map(|(df, di)| {
                        (
                            df,
                            di,
                            LinearExpr {
                                root: CONST_ROOT,
                                offset: *imm,
                                xor_mask: 0,
                                uniform: true,
                                align: 0,
                            },
                        )
                    })
                }
                ("v_mov_b32" | "s_mov_b32", [dst, src]) => single_reg(dst)
                    .zip(single_reg(src))
                    .map(|((df, di), (sf, si))| (df, di, self.resolve(sf, si))),
                ("v_add_u32" | "s_add_u32", [dst, src, ParsedOperand::Int(imm)])
                | ("v_add_u32" | "s_add_u32", [dst, ParsedOperand::Int(imm), src])
                    if (0..65536).contains(imm) =>
                {
                    single_reg(dst)
                        .zip(single_reg(src))
                        .and_then(|((df, di), (sf, si))| {
                            let mut e = self.resolve(sf, si);
                            if e.xor_mask != 0 {
                                return None;
                            }
                            e.offset.checked_add(*imm).map(|off| {
                                e.offset = off;
                                (df, di, e)
                            })
                        })
                }
                ("s_addk_i32", [dst, ParsedOperand::Int(imm)]) if (0..32768).contains(imm) => {
                    single_reg(dst).and_then(|(df, di)| {
                        let mut e = self.resolve(df, di);
                        if e.xor_mask != 0 {
                            return None;
                        }
                        e.offset.checked_add(*imm).map(|off| {
                            e.offset = off;
                            (df, di, e)
                        })
                    })
                }
                ("v_add_u32", [dst, a, b]) => single_reg(dst)
                    .zip(single_reg(a))
                    .zip(single_reg(b))
                    .and_then(|(((df, di), (af, ai)), (bf, bi))| {
                        let ea = self.resolve(af, ai);
                        let eb = self.resolve(bf, bi);
                        if ea.xor_mask != 0 || eb.xor_mask != 0 || ea.align < 4 || eb.align < 4 {
                            return None;
                        }
                        ea.offset.checked_add(eb.offset).map(|off| {
                            let root = self.syn_root();
                            (
                                df,
                                di,
                                LinearExpr {
                                    root,
                                    offset: off,
                                    xor_mask: 0,
                                    uniform: ea.uniform && eb.uniform,
                                    align: ea.align.min(eb.align),
                                },
                            )
                        })
                    }),
                ("v_lshlrev_b32", [dst, ParsedOperand::Int(k), src]) if (2..=12).contains(k) => {
                    single_reg(dst)
                        .zip(single_reg(src))
                        .map(|((df, di), (sf, si))| {
                            let uni = self.resolve(sf, si).uniform;
                            let root = self.syn_root();
                            (
                                df,
                                di,
                                LinearExpr {
                                    root,
                                    offset: 0,
                                    xor_mask: 0,
                                    uniform: uni,
                                    align: 1u32 << (*k as u32),
                                },
                            )
                        })
                }
                ("s_lshl_b32", [dst, src, ParsedOperand::Int(k)]) if (2..=12).contains(k) => {
                    single_reg(dst).zip(single_reg(src)).map(|((df, di), _)| {
                        let root = self.syn_root();
                        (
                            df,
                            di,
                            LinearExpr {
                                root,
                                offset: 0,
                                xor_mask: 0,
                                uniform: true,
                                align: 1u32 << (*k as u32),
                            },
                        )
                    })
                }
                ("v_lshl_add_u32", [dst, src, ParsedOperand::Int(k), ParsedOperand::Int(imm)])
                    if (2..=12).contains(k) && (0..65536).contains(imm) =>
                {
                    single_reg(dst)
                        .zip(single_reg(src))
                        .map(|((df, di), (sf, si))| {
                            let uni = self.resolve(sf, si).uniform;
                            let root = self.syn_root();
                            (
                                df,
                                di,
                                LinearExpr {
                                    root,
                                    offset: *imm,
                                    xor_mask: 0,
                                    uniform: uni,
                                    align: 1u32 << (*k as u32),
                                },
                            )
                        })
                }
                ("v_and_b32", [dst, src, ParsedOperand::Int(m)])
                | ("v_and_b32", [dst, ParsedOperand::Int(m), src]) => single_reg(dst)
                    .zip(single_reg(src))
                    .and_then(|((df, di), (sf, si))| {
                        if *m == 0 {
                            return Some((
                                df,
                                di,
                                LinearExpr {
                                    root: CONST_ROOT,
                                    offset: 0,
                                    xor_mask: 0,
                                    uniform: true,
                                    align: 0,
                                },
                            ));
                        }
                        let tz = (*m as u32).trailing_zeros();
                        if tz < 2 {
                            return None;
                        }
                        let uni = self.resolve(sf, si).uniform;
                        let root = self.syn_root();
                        Some((
                            df,
                            di,
                            LinearExpr {
                                root,
                                offset: 0,
                                xor_mask: 0,
                                uniform: uni,
                                align: 1u32 << tz.min(12),
                            },
                        ))
                    }),
                ("v_xor_b32", [dst, src, ParsedOperand::Int(imm)])
                | ("v_xor_b32", [dst, ParsedOperand::Int(imm), src])
                    if (1..4096).contains(imm) =>
                {
                    single_reg(dst)
                        .zip(single_reg(src))
                        .map(|((df, di), (sf, si))| {
                            let mut e = self.resolve(sf, si);
                            e.xor_mask |= *imm as u64;
                            e.align = 0;
                            (df, di, e)
                        })
                }
                _ => None,
            }
        };

        for file in [RegFile::V, RegFile::A, RegFile::S] {
            let limit: u16 = if file == RegFile::S { 128 } else { 256 };
            for idx in 0..limit {
                if rw.writes.has(file, idx) {
                    self.bump(file, idx);
                    if file == RegFile::S
                        && self
                            .saved_full_exec
                            .is_some_and(|s| idx == s || idx == s + 1)
                    {
                        self.saved_full_exec = None;
                    }
                }
            }
        }
        if let Some((df, di, lin)) = derived {
            self.expr.insert((df, di), lin);
        }
    }
}

fn parse_mod_int(s: &str) -> Option<i64> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = t.strip_prefix("-0x").or_else(|| t.strip_prefix("-0X")) {
        i64::from_str_radix(hex, 16).ok().map(|v| -v)
    } else {
        t.parse::<i64>().ok()
    }
}

fn mod_offset(ins: &ParsedInstruction, name: &str) -> Option<i64> {
    ins.mods.iter().find_map(|m| match m {
        ParsedMod::KeyValue { key, value } if key == name => parse_mod_int(value),
        _ => None,
    })
}

fn mem_width_bytes(mnem: &str) -> Option<u32> {
    if mnem.contains("dwordx16") {
        Some(64)
    } else if mnem.contains("dwordx8") {
        Some(32)
    } else if mnem.contains("b128") || mnem.contains("dwordx4") {
        Some(16)
    } else if mnem.contains("b96") || mnem.contains("dwordx3") {
        Some(12)
    } else if mnem.contains("b64") || mnem.contains("dwordx2") {
        Some(8)
    } else if mnem.contains("b32")
        || mnem.contains("dword")
        || mnem.contains("_f32")
        || mnem.contains("_u32")
        || mnem.contains("_i32")
    {
        Some(4)
    } else if mnem.contains("short")
        || mnem.contains("b16")
        || mnem.contains("u16")
        || mnem.contains("i16")
        || mnem.contains("d16")
    {
        Some(2)
    } else if mnem.contains("byte")
        || mnem.contains("b8")
        || mnem.contains("u8")
        || mnem.contains("i8")
    {
        Some(1)
    } else {
        None
    }
}

fn classify_indep_access(
    env: &IndepEnv,
    ins: &ParsedInstruction,
    kernarg_ok: bool,
) -> Option<IndepMemAccess> {
    let mnem = ins.mnemonic.as_str();
    let spec = lookup_op(mnem, ins.has_lds_mod())?;
    let is_lds_dma =
        ins.has_lds_mod() || mnem.contains("_lds_") || spec.class == OpClass::VmemLdsDma;

    if is_lds_dma {
        return Some(IndepMemAccess {
            space: IndepSpace::Lds,
            kind: IndepMemKind::LdsDma,
            base: None,
            ranges: Vec::new(),
            xor_mask: 0,
            uniform: false,
            align: 0,
        });
    }

    if mnem.starts_with("s_dcache_") || mnem.starts_with("s_atc_probe") {
        return None;
    }

    let is_ds_meta = matches!(
        mnem,
        "ds_bpermute_b32"
            | "ds_permute_b32"
            | "ds_swizzle_b32"
            | "ds_nop"
            | "ds_gws_init"
            | "ds_gws_sema_v"
            | "ds_gws_sema_br"
            | "ds_gws_sema_p"
            | "ds_gws_barrier"
            | "ds_gws_sema_release_all"
    );
    if is_ds_meta {
        return None;
    }

    let (space, kind) = match spec.class {
        OpClass::DsRead => {
            if mnem.contains("atomic")
                || mnem.contains("wrxchg")
                || mnem.contains("add_rtn")
                || mnem.contains("sub_rtn")
                || mnem.contains("min_rtn")
                || mnem.contains("max_rtn")
                || mnem.contains("and_rtn")
                || mnem.contains("or_rtn")
                || mnem.contains("xor_rtn")
                || mnem.contains("inc_rtn")
                || mnem.contains("dec_rtn")
                || mnem.contains("cmpst")
            {
                (IndepSpace::Lds, IndepMemKind::Store)
            } else {
                (IndepSpace::Lds, IndepMemKind::Load)
            }
        }
        OpClass::DsWrite => (IndepSpace::Lds, IndepMemKind::Store),
        OpClass::ScratchLoad => (IndepSpace::Scratch, IndepMemKind::Load),
        OpClass::ScratchStore => (IndepSpace::Scratch, IndepMemKind::Store),
        OpClass::Smem => {
            if mnem.starts_with("s_scratch_store_") {
                (IndepSpace::Scratch, IndepMemKind::Store)
            } else if mnem.starts_with("s_scratch_load_") {
                (IndepSpace::Scratch, IndepMemKind::Load)
            } else if mnem.starts_with("s_store_")
                || mnem.starts_with("s_buffer_store_")
                || mnem.contains("atomic")
            {
                (IndepSpace::Global, IndepMemKind::Store)
            } else if kernarg_ok
                && mnem.starts_with("s_load_")
                && matches!(
                    ins.operands.get(1),
                    Some(ParsedOperand::Reg {
                        file: RegFile::S,
                        start: 0,
                        count: 2
                    })
                )
            {
                (IndepSpace::Kernarg, IndepMemKind::Load)
            } else if mnem.starts_with("s_load_") || mnem.starts_with("s_buffer_load_") {
                (IndepSpace::Global, IndepMemKind::Load)
            } else {
                return None;
            }
        }
        OpClass::VmemLoad => {
            let sp = if mnem.starts_with("flat_") {
                IndepSpace::Unknown
            } else {
                IndepSpace::Global
            };
            let k = if mnem.contains("atomic") {
                IndepMemKind::Store
            } else {
                IndepMemKind::Load
            };
            (sp, k)
        }
        OpClass::VmemStore => {
            let sp = if mnem.starts_with("flat_") {
                IndepSpace::Unknown
            } else {
                IndepSpace::Global
            };
            (sp, IndepMemKind::Store)
        }
        _ => return None,
    };

    let Some(width) = mem_width_bytes(mnem) else {
        return Some(IndepMemAccess {
            space,
            kind,
            base: None,
            ranges: Vec::new(),
            xor_mask: 0,
            uniform: space == IndepSpace::Kernarg,
            align: 0,
        });
    };
    let mut base = None;
    let mut ranges = Vec::new();
    let mut xor_mask = 0u64;
    let mut uniform = space == IndepSpace::Kernarg;
    let mut align = 0u32;

    if space == IndepSpace::Lds {
        let addr_op = if kind == IndepMemKind::Load {
            ins.operands.get(1)
        } else {
            ins.operands.first()
        };
        if let Some(ParsedOperand::Reg {
            file: RegFile::V,
            start,
            count: 1,
        }) = addr_op
        {
            let lin = env.resolve(RegFile::V, *start);
            base = Some(IndepBase::Lds(lin.root));
            xor_mask = lin.xor_mask;
            uniform = lin.uniform;
            align = if lin.xor_mask == 0 { lin.align } else { 0 };
            if mnem.contains("read2") || mnem.contains("write2") {
                let stride = i64::from(if mnem.contains("2st64") {
                    width * 64
                } else {
                    width
                });
                let o0 = mod_offset(ins, "offset0").unwrap_or(0);
                let o1 = mod_offset(ins, "offset1").unwrap_or(0);
                if let (Some(a0), Some(a1)) = (
                    o0.checked_mul(stride)
                        .and_then(|v| lin.offset.checked_add(v)),
                    o1.checked_mul(stride)
                        .and_then(|v| lin.offset.checked_add(v)),
                ) {
                    ranges.push((a0, width));
                    ranges.push((a1, width));
                }
            } else {
                let off = mod_offset(ins, "offset").unwrap_or(0);
                if let Some(a0) = lin.offset.checked_add(off) {
                    ranges.push((a0, width));
                }
            }
        }
    } else if space == IndepSpace::Global
        && (mnem.starts_with("s_load_") || mnem.starts_with("s_store_"))
    {
        uniform = true;
        if let (
            Some(ParsedOperand::Reg {
                file: RegFile::S,
                start: sb,
                count: 2,
            }),
            Some(soff_op),
        ) = (ins.operands.get(1), ins.operands.get(2))
        {
            let sbase = [env.cur(RegFile::S, *sb), env.cur(RegFile::S, *sb + 1)];
            let off_mod = mod_offset(ins, "offset").unwrap_or(0);
            let parsed = match soff_op {
                ParsedOperand::Int(n) => Some((None, *n, 0)),
                ParsedOperand::Reg {
                    file: RegFile::S,
                    start: so,
                    count: 1,
                } => {
                    let sl = env.resolve(RegFile::S, *so);
                    Some((Some(sl.root), sl.offset, sl.xor_mask))
                }
                _ => None,
            };
            if let Some((soff, so_val, so_xor)) = parsed {
                if let Some(tot) = so_val.checked_add(off_mod) {
                    base = Some(IndepBase::Smem { sbase, soff });
                    xor_mask = so_xor;
                    ranges.push((tot, width));
                }
            }
        }
    } else if space == IndepSpace::Global && mnem.starts_with("buffer_") {
        let srsrc = ins.operands.get(2);
        let vaddr = ins.operands.get(1);
        let soff = ins.operands.get(3);
        let off_mod = mod_offset(ins, "offset").unwrap_or(0);
        let offen = ins
            .mods
            .iter()
            .any(|m| matches!(m, ParsedMod::Flag(f) if f == "offen"));
        let idxen = ins
            .mods
            .iter()
            .any(|m| matches!(m, ParsedMod::Flag(f) if f == "idxen"));
        if !idxen {
            if let Some(ParsedOperand::Reg {
                file: RegFile::S,
                start: sr,
                count: 4,
            }) = srsrc
            {
                let sr_arr = [
                    env.cur(RegFile::S, *sr),
                    env.cur(RegFile::S, *sr + 1),
                    env.cur(RegFile::S, *sr + 2),
                    env.cur(RegFile::S, *sr + 3),
                ];
                let so_parsed = match soff {
                    Some(ParsedOperand::Int(so)) => Some((None, *so, 0)),
                    Some(ParsedOperand::Reg {
                        file: RegFile::S,
                        start: so,
                        count: 1,
                    }) => {
                        let sl = env.resolve(RegFile::S, *so);
                        Some((Some(sl.root), sl.offset, sl.xor_mask))
                    }
                    _ => None,
                };
                if let Some((so_root, so_val, so_xor)) = so_parsed {
                    if !offen {
                        if let Some(a0) = so_val.checked_add(off_mod) {
                            base = Some(IndepBase::Buffer {
                                srsrc: sr_arr,
                                vaddr: None,
                                soff: so_root,
                            });
                            xor_mask = so_xor;
                            uniform = true;
                            ranges.push((a0, width));
                        }
                    } else if let Some(ParsedOperand::Reg {
                        file: RegFile::V,
                        start: va,
                        count: 1,
                    }) = vaddr
                    {
                        let vlin = env.resolve(RegFile::V, *va);
                        if let Some(a0) = vlin
                            .offset
                            .checked_add(so_val)
                            .and_then(|x| x.checked_add(off_mod))
                        {
                            base = Some(IndepBase::Buffer {
                                srsrc: sr_arr,
                                vaddr: Some(vlin.root),
                                soff: so_root,
                            });
                            xor_mask = vlin.xor_mask | so_xor;
                            uniform = vlin.uniform;
                            ranges.push((a0, width));
                        }
                    }
                }
            }
        }
    } else if space == IndepSpace::Global && mnem.starts_with("global_") {
        let (vaddr, saddr) = if kind == IndepMemKind::Load {
            (ins.operands.get(1), ins.operands.get(2))
        } else {
            (ins.operands.first(), ins.operands.get(2))
        };
        let off_mod = mod_offset(ins, "offset").unwrap_or(0);
        match (vaddr, saddr) {
            (
                Some(ParsedOperand::Reg {
                    file: RegFile::V,
                    start: va,
                    count: 1,
                }),
                Some(ParsedOperand::Reg {
                    file: RegFile::S,
                    start: sa,
                    count: 2,
                }),
            ) => {
                let s0 = env.cur(RegFile::S, *sa);
                let s1 = env.cur(RegFile::S, *sa + 1);
                let vlin = env.resolve(RegFile::V, *va);
                if let Some(a0) = vlin.offset.checked_add(off_mod) {
                    base = Some(IndepBase::Global {
                        saddr: Some([s0, s1]),
                        vaddr: [vlin.root, CONST_ROOT],
                    });
                    xor_mask = vlin.xor_mask;
                    uniform = vlin.uniform;
                    align = if vlin.xor_mask == 0 { vlin.align } else { 0 };
                    ranges.push((a0, width));
                }
            }
            (
                Some(ParsedOperand::Reg {
                    file: RegFile::V,
                    start: va,
                    count: 2,
                }),
                Some(ParsedOperand::Named(n)),
            ) if n == "off" => {
                let l0 = env.resolve(RegFile::V, *va);
                let l1 = env.resolve(RegFile::V, *va + 1);
                base = Some(IndepBase::Global {
                    saddr: None,
                    vaddr: [env.cur(RegFile::V, *va), env.cur(RegFile::V, *va + 1)],
                });
                uniform = l0.uniform && l1.uniform;
                ranges.push((off_mod, width));
            }
            _ => {}
        }
    } else if space == IndepSpace::Scratch && mnem.starts_with("scratch_") {
        let (addr_op, soff_op) = if kind == IndepMemKind::Load {
            (ins.operands.get(1), ins.operands.get(2))
        } else {
            (ins.operands.first(), ins.operands.get(2))
        };
        let off_mod = mod_offset(ins, "offset").unwrap_or(0);
        let vparsed = match addr_op {
            Some(ParsedOperand::Named(n)) if n == "off" => Some((None, 0, 0)),
            Some(ParsedOperand::Reg {
                file: RegFile::V,
                start: va,
                count: 1,
            }) => {
                let vl = env.resolve(RegFile::V, *va);
                Some((Some(vl.root), vl.offset, vl.xor_mask))
            }
            _ => None,
        };
        let sparsed = match soff_op {
            Some(ParsedOperand::Int(n)) => Some((None, *n, 0)),
            Some(ParsedOperand::Named(n)) if n == "off" => Some((None, 0, 0)),
            Some(ParsedOperand::Reg {
                file: RegFile::S,
                start: sa,
                count: 1,
            }) => {
                let sl = env.resolve(RegFile::S, *sa);
                Some((Some(sl.root), sl.offset, sl.xor_mask))
            }
            _ => None,
        };
        if let (Some((va_root, vo, vx)), Some((so_root, so, sx))) = (vparsed, sparsed) {
            if let Some(tot) = vo.checked_add(so).and_then(|x| x.checked_add(off_mod)) {
                base = Some(IndepBase::Scratch {
                    vaddr: va_root,
                    soff: so_root,
                });
                xor_mask = vx | sx;
                ranges.push((tot, width));
            }
        }
    }

    Some(IndepMemAccess {
        space,
        kind,
        base,
        ranges,
        xor_mask,
        uniform,
        align,
    })
}

pub(super) fn indep_block_memory(
    ops: &[ParsedInstruction],
    rws: &[IndepRw],
    kernarg_ok: bool,
) -> Vec<Option<IndepMemAccess>> {
    let mut env = IndepEnv::default();
    let mut out = Vec::with_capacity(ops.len());
    for (ins, rw) in ops.iter().zip(rws) {
        out.push(classify_indep_access(&env, ins, kernarg_ok));
        env.step(ins, rw);
    }
    out
}

fn indep_ranges_disjoint(a: &[(i64, u32)], ax: u64, b: &[(i64, u32)], bx: u64) -> bool {
    if a.is_empty() || b.is_empty() || ax > 65536 || bx > 65536 {
        return false;
    }
    let ax_i = ax as i64;
    let bx_i = bx as i64;
    let in_bounds = |rs: &[(i64, u32)], xm: i64| {
        rs.iter().all(|&(o, w)| {
            o >= xm
                && w > 0
                && o.checked_add(xm)
                    .and_then(|v| v.checked_add(i64::from(w)))
                    .is_some_and(|hi| hi <= 65536)
        })
    };
    if !in_bounds(a, ax_i) || !in_bounds(b, bx_i) {
        return false;
    }
    for &(oa, wa) in a {
        let lo_a = oa - ax_i;
        let hi_a = oa + ax_i + i64::from(wa);
        for &(ob, wb) in b {
            let lo_b = ob - bx_i;
            let hi_b = ob + bx_i + i64::from(wb);
            if lo_a < hi_b && lo_b < hi_a {
                return false;
            }
        }
    }
    true
}

fn indep_stride_ranges_disjoint(a: &[(i64, u32)], b: &[(i64, u32)], stride: u32) -> bool {
    if a.is_empty() || b.is_empty() || stride < 4 || !stride.is_power_of_two() {
        return false;
    }
    let s = i64::from(stride);
    let mod_interval = |&(o, w): &(i64, u32)| -> Option<(i64, i64)> {
        if w == 0 || w > stride {
            return None;
        }
        let r = o.rem_euclid(s);
        let hi = r + i64::from(w);
        (hi <= s).then_some((r, hi))
    };
    for ra in a {
        let Some((lo_a, hi_a)) = mod_interval(ra) else {
            return false;
        };
        for rb in b {
            let Some((lo_b, hi_b)) = mod_interval(rb) else {
                return false;
            };
            if lo_a < hi_b && lo_b < hi_a {
                return false;
            }
        }
    }
    true
}

/// Conservative independent alias decision: returns `true` whenever two accesses may alias.
pub(super) fn indep_may_alias(a: &IndepMemAccess, b: &IndepMemAccess) -> bool {
    if a.kind == IndepMemKind::Load && b.kind == IndepMemKind::Load {
        return false;
    }
    if a.space == IndepSpace::Kernarg || b.space == IndepSpace::Kernarg {
        return false;
    }
    match (a.kind, b.kind) {
        (IndepMemKind::LdsDma, IndepMemKind::Load) => {
            return matches!(b.space, IndepSpace::Lds | IndepSpace::Unknown);
        }
        (IndepMemKind::Load, IndepMemKind::LdsDma) => return indep_may_alias(b, a),
        (IndepMemKind::LdsDma, IndepMemKind::Store) => {
            return !matches!(b.space, IndepSpace::Scratch | IndepSpace::Kernarg);
        }
        (IndepMemKind::Store, IndepMemKind::LdsDma) => return indep_may_alias(b, a),
        (IndepMemKind::LdsDma, IndepMemKind::LdsDma) => return true,
        _ => {}
    }
    if a.space == IndepSpace::Unknown || b.space == IndepSpace::Unknown {
        return true;
    }
    if a.space != b.space {
        return false;
    }
    if a.space == IndepSpace::Scratch {
        return !(a.base.is_some()
            && a.base == b.base
            && indep_ranges_disjoint(&a.ranges, a.xor_mask, &b.ranges, b.xor_mask));
    }
    if a.uniform
        && b.uniform
        && a.base.is_some()
        && a.base == b.base
        && indep_ranges_disjoint(&a.ranges, a.xor_mask, &b.ranges, b.xor_mask)
    {
        return false;
    }
    if a.xor_mask == 0 && b.xor_mask == 0 && a.align >= 4 && b.align >= 4 {
        let same_linear_root = match (&a.base, &b.base) {
            (Some(IndepBase::Lds(_)), Some(IndepBase::Lds(_))) => true,
            (
                Some(IndepBase::Global {
                    saddr: Some(sa), ..
                }),
                Some(IndepBase::Global {
                    saddr: Some(sb), ..
                }),
            ) => sa == sb,
            _ => false,
        };
        if same_linear_root
            && indep_stride_ranges_disjoint(&a.ranges, &b.ranges, a.align.min(b.align))
        {
            return false;
        }
    }
    true
}
