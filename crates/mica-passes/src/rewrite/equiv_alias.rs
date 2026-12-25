//! Independent conservative memory-alias model for `equiv.rs`.
//!
//! Intentionally shares zero code or types with `rewrite::alias`, consuming only `equiv_indep`'s
//! independent XML-backed register write masks.

use std::collections::HashMap;

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile},
    lookup_op, OpClass,
};

use super::equiv_indep::{base_mnem, IndepRw};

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
struct IndepBase {
    primary: RegVer,
    secondary: Option<RegVer>,
    extra_vers: [u32; 3],
}

#[derive(Clone, Debug)]
pub(super) struct IndepMemAccess {
    space: IndepSpace,
    kind: IndepMemKind,
    base: Option<IndepBase>,
    ranges: Vec<(i64, u32)>,
    xor_mask: u64,
}

#[derive(Clone, Copy)]
struct LinearExpr {
    root: RegVer,
    offset: i64,
    xor_mask: u64,
}

#[derive(Default)]
struct IndepEnv {
    ver: HashMap<(RegFile, u16), u32>,
    expr: HashMap<(RegFile, u16), LinearExpr>,
}

impl IndepEnv {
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
        let derived = match (base, ins.operands.as_slice()) {
            (
                "v_mov_b32" | "s_mov_b32",
                [ParsedOperand::Reg {
                    file: df,
                    start: di,
                    count: 1,
                }, ParsedOperand::Reg {
                    file: sf,
                    start: si,
                    count: 1,
                }],
            ) => Some((*df, *di, self.resolve(*sf, *si))),
            (
                "v_add_u32" | "v_add_i32" | "s_add_u32" | "s_add_i32",
                [ParsedOperand::Reg {
                    file: df,
                    start: di,
                    count: 1,
                }, ParsedOperand::Reg {
                    file: sf,
                    start: si,
                    count: 1,
                }, ParsedOperand::Int(imm)],
            )
            | (
                "v_add_u32" | "v_add_i32" | "s_add_u32" | "s_add_i32",
                [ParsedOperand::Reg {
                    file: df,
                    start: di,
                    count: 1,
                }, ParsedOperand::Int(imm), ParsedOperand::Reg {
                    file: sf,
                    start: si,
                    count: 1,
                }],
            ) => {
                let mut e = self.resolve(*sf, *si);
                e.offset.checked_add(*imm).map(|off| {
                    e.offset = off;
                    (*df, *di, e)
                })
            }
            (
                "v_xor_b32" | "s_xor_b32",
                [ParsedOperand::Reg {
                    file: df,
                    start: di,
                    count: 1,
                }, ParsedOperand::Reg {
                    file: sf,
                    start: si,
                    count: 1,
                }, ParsedOperand::Int(imm)],
            )
            | (
                "v_xor_b32" | "s_xor_b32",
                [ParsedOperand::Reg {
                    file: df,
                    start: di,
                    count: 1,
                }, ParsedOperand::Int(imm), ParsedOperand::Reg {
                    file: sf,
                    start: si,
                    count: 1,
                }],
            ) if *imm >= 0 => {
                let mut e = self.resolve(*sf, *si);
                if e.offset == 0 {
                    e.xor_mask |= *imm as u64;
                    Some((*df, *di, e))
                } else {
                    None
                }
            }
            _ => None,
        };

        for file in [RegFile::V, RegFile::A, RegFile::S] {
            let limit: u16 = if file == RegFile::S { 128 } else { 256 };
            for idx in 0..limit {
                if rw.writes.has(file, idx) {
                    self.bump(file, idx);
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

fn mem_width_bytes(mnem: &str) -> u32 {
    if mnem.contains("b128") || mnem.contains("dwordx4") {
        16
    } else if mnem.contains("b96") || mnem.contains("dwordx3") {
        12
    } else if mnem.contains("b64") || mnem.contains("dwordx2") {
        8
    } else if mnem.contains("b32")
        || mnem.contains("dword")
        || mnem.contains("_f32")
        || mnem.contains("_u32")
        || mnem.contains("_i32")
    {
        4
    } else if mnem.contains("short")
        || mnem.contains("b16")
        || mnem.contains("u16")
        || mnem.contains("i16")
        || mnem.contains("d16")
    {
        2
    } else if mnem.contains("byte")
        || mnem.contains("b8")
        || mnem.contains("u8")
        || mnem.contains("i8")
    {
        1
    } else {
        16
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
        });
    }

    let is_ds_meta = matches!(
        mnem,
        "ds_bpermute_b32"
            | "ds_permute_b32"
            | "ds_swizzle_b32"
            | "ds_nop"
            | "ds_consume"
            | "ds_append"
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
            if mnem.starts_with("s_store_")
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

    let width = mem_width_bytes(mnem);
    let mut base = None;
    let mut ranges = Vec::new();
    let mut xor_mask = 0u64;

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
            base = Some(IndepBase {
                primary: lin.root,
                secondary: None,
                extra_vers: [0; 3],
            });
            xor_mask = lin.xor_mask;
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
    } else if space == IndepSpace::Global && mnem.starts_with("buffer_") {
        let srsrc = ins.operands.get(2);
        let vaddr = ins.operands.get(1);
        let soff = ins.operands.get(3);
        let off_mod = mod_offset(ins, "offset").unwrap_or(0);
        if let (
            Some(ParsedOperand::Reg {
                file: RegFile::S,
                start: sr,
                count: 4,
            }),
            Some(ParsedOperand::Int(so)),
        ) = (srsrc, soff)
        {
            let sr_root = env.cur(RegFile::S, *sr);
            let sr_extra = [
                env.cur(RegFile::S, *sr + 1).ver,
                env.cur(RegFile::S, *sr + 2).ver,
                env.cur(RegFile::S, *sr + 3).ver,
            ];
            match vaddr {
                Some(ParsedOperand::Reg {
                    file: RegFile::V,
                    start: va,
                    count: 1,
                }) => {
                    let vlin = env.resolve(RegFile::V, *va);
                    if let Some(a0) = vlin
                        .offset
                        .checked_add(*so)
                        .and_then(|x| x.checked_add(off_mod))
                    {
                        base = Some(IndepBase {
                            primary: sr_root,
                            secondary: Some(vlin.root),
                            extra_vers: sr_extra,
                        });
                        xor_mask = vlin.xor_mask;
                        ranges.push((a0, width));
                    }
                }
                Some(ParsedOperand::Named(n)) if n == "off" => {
                    if let Some(a0) = so.checked_add(off_mod) {
                        base = Some(IndepBase {
                            primary: sr_root,
                            secondary: None,
                            extra_vers: sr_extra,
                        });
                        ranges.push((a0, width));
                    }
                }
                _ => {}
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
                    base = Some(IndepBase {
                        primary: s0,
                        secondary: Some(vlin.root),
                        extra_vers: [s1.ver, 0, 0],
                    });
                    xor_mask = vlin.xor_mask;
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
                let v0 = env.cur(RegFile::V, *va);
                let v1 = env.cur(RegFile::V, *va + 1);
                base = Some(IndepBase {
                    primary: v0,
                    secondary: Some(v1),
                    extra_vers: [0; 3],
                });
                ranges.push((off_mod, width));
            }
            _ => {}
        }
    }

    Some(IndepMemAccess {
        space,
        kind,
        base,
        ranges,
        xor_mask,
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
            o >= 0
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
    if a.space == IndepSpace::Scratch
        && a.base.is_some()
        && a.base == b.base
        && indep_ranges_disjoint(&a.ranges, a.xor_mask, &b.ranges, b.xor_mask)
    {
        return false;
    }
    true
}
