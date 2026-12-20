//! Sound alias-aware memory dependency analysis for AMDGCN binary rewrites.

use std::collections::HashMap;

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile as AsmRegFile},
    lookup_op, OpClass,
};

use crate::waitcnt::{physical_rw_sets, PhysReg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AddressSpace {
    Kernarg,
    Global,
    Lds,
    Scratch,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemKind {
    Load,
    Store,
    LdsDma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AliasResult {
    NoAlias,
    MayAlias,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MemBase {
    Kernarg,
    Lds(u32),
    Buffer {
        srsrc: [u32; 4],
        vaddr: Option<u32>,
        soff: Option<u32>,
    },
    Global {
        saddr: Option<[u32; 2]>,
        vaddr: [u32; 2],
    },
    Scratch {
        vaddr: Option<u32>,
        soff: Option<u32>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MemoryAccess {
    pub(crate) space: AddressSpace,
    pub(crate) kind: MemKind,
    pub(crate) base: Option<MemBase>,
    /// Byte intervals `(offset, width)` relative to `base` when offsets are provably bounded.
    pub(crate) ranges: Vec<(i64, u32)>,
    /// Bitmask of XOR-swizzled low offset bits (0 for exact linear intervals).
    pub(crate) xor_mask: u64,
}

/// Returns true if kernel entry `s[0:1]` still holds the read-only ABI kernarg pointer.
///
/// Permits the common `s_and_b32 s1, s1, 0xffff` aperture mask before the first `s_load`.
pub(crate) fn kernarg_base_unmodified(instrs: &[ParsedInstruction]) -> bool {
    let mut saw_load = false;
    for ins in instrs {
        let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
        let class = spec.map(|s| s.class);
        if class == Some(OpClass::Smem) {
            saw_load = true;
        }
        let (writes, _) = physical_rw_sets(ins, class);
        for w in writes {
            if w.file != AsmRegFile::S {
                continue;
            }
            if w.idx == 0 {
                return false;
            }
            if w.idx == 1 {
                let is_aperture_mask = !saw_load
                    && ins.mnemonic == "s_and_b32"
                    && matches!(
                        ins.operands.as_slice(),
                        [
                            ParsedOperand::Reg {
                                file: AsmRegFile::S,
                                start: 1,
                                count: 1
                            },
                            ParsedOperand::Reg {
                                file: AsmRegFile::S,
                                start: 1,
                                count: 1
                            },
                            ParsedOperand::Int(0xffff),
                        ]
                    );
                if !is_aperture_mask {
                    return false;
                }
            }
        }
    }
    true
}

/// Cross-block coarse space classification for ops without shared intra-block base numbering.
pub(crate) fn classify_space(
    ins: &ParsedInstruction,
    kernarg_ok: bool,
) -> Option<(AddressSpace, MemKind)> {
    let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod())?;
    let space = match spec.class {
        OpClass::Smem => {
            if kernarg_ok && is_kernarg_sload(ins) {
                AddressSpace::Kernarg
            } else {
                AddressSpace::Global
            }
        }
        OpClass::VmemLoad | OpClass::VmemStore | OpClass::VmemLdsDma => AddressSpace::Global,
        OpClass::DsRead | OpClass::DsWrite => AddressSpace::Lds,
        OpClass::ScratchLoad | OpClass::ScratchStore => AddressSpace::Scratch,
        _ => return None,
    };
    let kind = match spec.class {
        OpClass::Smem | OpClass::VmemLoad | OpClass::DsRead | OpClass::ScratchLoad => MemKind::Load,
        OpClass::VmemStore | OpClass::DsWrite | OpClass::ScratchStore => MemKind::Store,
        OpClass::VmemLdsDma => MemKind::LdsDma,
        _ => return None,
    };
    Some((space, kind))
}

fn is_kernarg_sload(ins: &ParsedInstruction) -> bool {
    ins.mnemonic.starts_with("s_load_")
        && matches!(
            ins.operands.get(1),
            Some(ParsedOperand::Reg {
                file: AsmRegFile::S,
                start: 0,
                count: 2
            })
        )
}

#[derive(Clone, Copy, Debug)]
struct SymAddr {
    base: u32,
    offset: i64,
    xor_mask: u64,
}

#[derive(Default)]
struct BlockValueEnv {
    next_id: u32,
    vals: HashMap<PhysReg, SymAddr>,
}

impl BlockValueEnv {
    fn fresh(&mut self, r: PhysReg) -> SymAddr {
        self.next_id += 1;
        let sym = SymAddr {
            base: self.next_id,
            offset: 0,
            xor_mask: 0,
        };
        self.vals.insert(r, sym);
        sym
    }

    fn get(&mut self, r: PhysReg) -> SymAddr {
        if let Some(&v) = self.vals.get(&r) {
            v
        } else {
            self.fresh(r)
        }
    }

    fn operand_sym(&mut self, op: &ParsedOperand) -> Option<SymAddr> {
        match op {
            ParsedOperand::Reg {
                file,
                start,
                count: 1,
            } => Some(self.get(PhysReg {
                file: *file,
                idx: *start,
            })),
            _ => None,
        }
    }

    fn step(&mut self, ins: &ParsedInstruction) {
        let mnem = ins.mnemonic.as_str();
        let base = mnem
            .strip_suffix("_e64")
            .or_else(|| mnem.strip_suffix("_e32"))
            .unwrap_or(mnem);
        let class = lookup_op(mnem, ins.has_lds_mod()).map(|s| s.class);
        let (writes, _) = physical_rw_sets(ins, class);

        // Simple intra-block constant-offset tracking for mov/add/addk.
        let tracked = match (base, ins.operands.as_slice()) {
            ("v_mov_b32" | "s_mov_b32", [dst, src]) if writes.len() == 1 => {
                self.operand_sym(src).map(|s| (dst, s))
            }
            ("v_add_u32" | "s_add_u32", [dst, a, ParsedOperand::Int(imm)])
                if writes.len() == 1 && (0..65536).contains(imm) =>
            {
                self.operand_sym(a)
                    .and_then(|s| {
                        (s.xor_mask == 0)
                            .then(|| s.offset.checked_add(*imm))
                            .flatten()
                            .map(|o| SymAddr {
                                base: s.base,
                                offset: o,
                                xor_mask: 0,
                            })
                    })
                    .map(|s| (dst, s))
            }
            ("v_add_u32" | "s_add_u32", [dst, ParsedOperand::Int(imm), b])
                if writes.len() == 1 && (0..65536).contains(imm) =>
            {
                self.operand_sym(b)
                    .and_then(|s| {
                        (s.xor_mask == 0)
                            .then(|| s.offset.checked_add(*imm))
                            .flatten()
                            .map(|o| SymAddr {
                                base: s.base,
                                offset: o,
                                xor_mask: 0,
                            })
                    })
                    .map(|s| (dst, s))
            }
            ("s_addk_i32", [dst, ParsedOperand::Int(imm)])
                if writes.len() == 1 && (0..65536).contains(imm) =>
            {
                self.operand_sym(dst)
                    .and_then(|s| {
                        (s.xor_mask == 0)
                            .then(|| s.offset.checked_add(*imm))
                            .flatten()
                            .map(|o| SymAddr {
                                base: s.base,
                                offset: o,
                                xor_mask: 0,
                            })
                    })
                    .map(|s| (dst, s))
            }
            ("v_xor_b32", [dst, a, ParsedOperand::Int(imm)])
                if writes.len() == 1 && *imm > 0 && *imm < 4096 =>
            {
                self.operand_sym(a).map(|s| {
                    (
                        dst,
                        SymAddr {
                            base: s.base,
                            offset: s.offset,
                            xor_mask: s.xor_mask | (*imm as u64),
                        },
                    )
                })
            }
            ("v_xor_b32", [dst, ParsedOperand::Int(imm), b])
                if writes.len() == 1 && *imm > 0 && *imm < 4096 =>
            {
                self.operand_sym(b).map(|s| {
                    (
                        dst,
                        SymAddr {
                            base: s.base,
                            offset: s.offset,
                            xor_mask: s.xor_mask | (*imm as u64),
                        },
                    )
                })
            }
            _ => None,
        };

        if let Some((
            ParsedOperand::Reg {
                file,
                start,
                count: 1,
            },
            sym,
        )) = tracked
        {
            self.vals.insert(
                PhysReg {
                    file: *file,
                    idx: *start,
                },
                sym,
            );
        } else {
            for w in writes {
                self.fresh(w);
            }
        }
    }
}

fn mem_width(mnem: &str) -> Option<u32> {
    if mnem.ends_with("_dwordx4") || mnem.ends_with("_b128") {
        Some(16)
    } else if mnem.ends_with("_dwordx2") || mnem.ends_with("_b64") || mnem.ends_with("2_b32") {
        Some(8)
    } else if mnem.ends_with("_dword") || mnem.ends_with("_b32") {
        Some(4)
    } else if mnem.ends_with("_short_d16") || mnem.ends_with("_short") || mnem.ends_with("_b16") {
        Some(2)
    } else if mnem.ends_with("_ubyte") || mnem.ends_with("_sbyte") || mnem.ends_with("_b8") {
        Some(1)
    } else {
        None
    }
}

fn mod_int(ins: &ParsedInstruction, name: &str) -> Option<i64> {
    ins.mods.iter().find_map(|m| match m {
        ParsedMod::KeyValue { key, value } if key == name => {
            if let Some(hex) = value
                .strip_prefix("0x")
                .or_else(|| value.strip_prefix("0X"))
            {
                i64::from_str_radix(hex, 16).ok()
            } else {
                value.parse::<i64>().ok()
            }
        }
        _ => None,
    })
}

fn reg_tuple_ids(env: &mut BlockValueEnv, op: &ParsedOperand) -> Option<Vec<u32>> {
    let ParsedOperand::Reg { file, start, count } = op else {
        return None;
    };
    let mut ids = Vec::with_capacity(usize::from(*count));
    for k in 0..*count {
        ids.push(
            env.get(PhysReg {
                file: *file,
                idx: start + k,
            })
            .base,
        );
    }
    Some(ids)
}

fn access_for_instr(
    env: &mut BlockValueEnv,
    ins: &ParsedInstruction,
    kernarg_ok: bool,
) -> Option<MemoryAccess> {
    let (space, kind) = classify_space(ins, kernarg_ok)?;
    let mnem = ins.mnemonic.as_str();
    let imm_off = ins.offset_mod().unwrap_or(0);

    if space == AddressSpace::Kernarg {
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Kernarg),
            ranges: Vec::new(),
            xor_mask: 0,
        });
    }

    if space == AddressSpace::Lds {
        let addr_op = if kind == MemKind::Load {
            ins.operands.get(1)
        } else {
            ins.operands.first()
        }?;
        let sym = env.operand_sym(addr_op)?;
        let ranges = if mnem.contains("2_b32") || mnem.contains("2_b64") {
            let stride = if mnem.contains("2_b64") { 8i64 } else { 4i64 };
            let width = stride as u32;
            let o0 = mod_int(ins, "offset0")?;
            let o1 = mod_int(ins, "offset1")?;
            let a0 = sym.offset.checked_add(o0 * stride)?;
            let a1 = sym.offset.checked_add(o1 * stride)?;
            vec![(a0, width), (a1, width)]
        } else {
            let width = mem_width(mnem)?;
            vec![(sym.offset.checked_add(imm_off)?, width)]
        };
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Lds(sym.base)),
            ranges,
            xor_mask: sym.xor_mask,
        });
    }

    if mnem.starts_with("buffer_") {
        let width = mem_width(mnem)?;
        let is_dma = ins.has_lds_mod();
        let (vaddr_op, srsrc_op, soff_op) = if is_dma {
            (
                ins.operands.first()?,
                ins.operands.get(1)?,
                ins.operands.get(2)?,
            )
        } else {
            (
                ins.operands.get(1)?,
                ins.operands.get(2)?,
                ins.operands.get(3)?,
            )
        };
        let srsrc: [u32; 4] = reg_tuple_ids(env, srsrc_op)?.try_into().ok()?;
        let offen = ins
            .mods
            .iter()
            .any(|m| matches!(m, ParsedMod::Flag(f) if f == "offen"));
        let idxen = ins
            .mods
            .iter()
            .any(|m| matches!(m, ParsedMod::Flag(f) if f == "idxen"));
        let (vaddr, voff, vxor) = if offen && !idxen {
            match env.operand_sym(vaddr_op) {
                Some(s) => (Some(s.base), s.offset, s.xor_mask),
                None => {
                    return Some(MemoryAccess {
                        space,
                        kind,
                        base: None,
                        ranges: Vec::new(),
                        xor_mask: 0,
                    })
                }
            }
        } else if !offen && !idxen {
            (None, 0, 0)
        } else {
            return Some(MemoryAccess {
                space,
                kind,
                base: None,
                ranges: Vec::new(),
                xor_mask: 0,
            });
        };
        let (soff, soff_val, sxor) = match soff_op {
            ParsedOperand::Int(n) => (None, *n, 0),
            _ => match env.operand_sym(soff_op) {
                Some(s) => (Some(s.base), s.offset, s.xor_mask),
                None => {
                    return Some(MemoryAccess {
                        space,
                        kind,
                        base: None,
                        ranges: Vec::new(),
                        xor_mask: 0,
                    })
                }
            },
        };
        let total = voff.checked_add(soff_val)?.checked_add(imm_off)?;
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Buffer { srsrc, vaddr, soff }),
            ranges: vec![(total, width)],
            xor_mask: vxor | sxor,
        });
    }

    if mnem.starts_with("global_") {
        let width = mem_width(mnem)?;
        let (addr_op, saddr_op) = if kind == MemKind::Load {
            (ins.operands.get(1)?, ins.operands.get(2)?)
        } else {
            (ins.operands.first()?, ins.operands.get(2)?)
        };
        if matches!(saddr_op, ParsedOperand::Named(n) if n == "off") {
            let vaddr: [u32; 2] = reg_tuple_ids(env, addr_op)?.try_into().ok()?;
            return Some(MemoryAccess {
                space,
                kind,
                base: Some(MemBase::Global { saddr: None, vaddr }),
                ranges: vec![(imm_off, width)],
                xor_mask: 0,
            });
        }
        let saddr: [u32; 2] = reg_tuple_ids(env, saddr_op)?.try_into().ok()?;
        let sym = env.operand_sym(addr_op)?;
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Global {
                saddr: Some(saddr),
                vaddr: [sym.base, 0],
            }),
            ranges: vec![(sym.offset.checked_add(imm_off)?, width)],
            xor_mask: sym.xor_mask,
        });
    }

    if mnem.starts_with("scratch_") {
        let width = mem_width(mnem)?;
        let (addr_op, soff_op) = if kind == MemKind::Load {
            (ins.operands.get(1)?, ins.operands.get(2)?)
        } else {
            (ins.operands.first()?, ins.operands.get(2)?)
        };
        let (vaddr, voff) = if matches!(addr_op, ParsedOperand::Named(n) if n == "off") {
            (None, 0)
        } else {
            let s = env.operand_sym(addr_op)?;
            (Some(s.base), s.offset)
        };
        let (soff, soff_val) = match soff_op {
            ParsedOperand::Int(n) => (None, *n),
            ParsedOperand::Named(n) if n == "off" => (None, 0),
            _ => {
                let s = env.operand_sym(soff_op)?;
                (Some(s.base), s.offset)
            }
        };
        let total = voff.checked_add(soff_val)?.checked_add(imm_off)?;
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Scratch { vaddr, soff }),
            ranges: vec![(total, width)],
            xor_mask: 0,
        });
    }

    Some(MemoryAccess {
        space,
        kind,
        base: None,
        ranges: Vec::new(),
        xor_mask: 0,
    })
}

/// Computes intra-block memory access descriptors using value-versioned base tracking.
pub(crate) fn analyze_block_memory(
    instrs: &[&ParsedInstruction],
    kernarg_ok: bool,
) -> Vec<Option<MemoryAccess>> {
    let mut env = BlockValueEnv::default();
    let mut out = Vec::with_capacity(instrs.len());
    for ins in instrs {
        out.push(access_for_instr(&mut env, ins, kernarg_ok));
        env.step(ins);
    }
    out
}

fn ranges_disjoint(a: &[(i64, u32)], ax: u64, b: &[(i64, u32)], bx: u64) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let valid = |rs: &[(i64, u32)]| rs.iter().all(|&(o, w)| (0..65536).contains(&o) && w > 0);
    if !valid(a) || !valid(b) {
        return false;
    }
    let mask = ax | bx;
    for &(oa, wa) in a {
        for &(ob, wb) in b {
            if mask == 0 {
                let ea = oa + i64::from(wa);
                let eb = ob + i64::from(wb);
                if oa < eb && ob < ea {
                    return false;
                }
            } else {
                // Sound high-region separation for power-of-2 XOR-swizzled double buffers.
                let span = (mask | u64::from(wa.max(wb).saturating_sub(1)))
                    .checked_next_power_of_two()
                    .map_or(u64::MAX, |p| p - 1);
                if (oa as u64 & !span) == (ob as u64 & !span) {
                    return false;
                }
            }
        }
    }
    true
}

/// Conservative alias test between two memory operations.
pub(crate) fn may_alias(a: &MemoryAccess, b: &MemoryAccess) -> AliasResult {
    // Two reads never alias.
    if a.kind == MemKind::Load && b.kind == MemKind::Load {
        return AliasResult::NoAlias;
    }
    // Read-only kernarg segment never aliases writes or DMAs.
    if a.space == AddressSpace::Kernarg || b.space == AddressSpace::Kernarg {
        return AliasResult::NoAlias;
    }
    // VMEM-to-LDS DMA reads global memory and writes LDS.
    match (a.kind, b.kind) {
        (MemKind::LdsDma, MemKind::Load) => {
            return match b.space {
                AddressSpace::Global | AddressSpace::Scratch | AddressSpace::Kernarg => {
                    AliasResult::NoAlias
                }
                AddressSpace::Lds | AddressSpace::Unknown => AliasResult::MayAlias,
            };
        }
        (MemKind::Load, MemKind::LdsDma) => return may_alias(b, a),
        (MemKind::LdsDma, MemKind::Store) => {
            return match b.space {
                AddressSpace::Scratch | AddressSpace::Kernarg => AliasResult::NoAlias,
                AddressSpace::Global | AddressSpace::Lds | AddressSpace::Unknown => {
                    AliasResult::MayAlias
                }
            };
        }
        (MemKind::Store, MemKind::LdsDma) => return may_alias(b, a),
        (MemKind::LdsDma, MemKind::LdsDma) => return AliasResult::MayAlias,
        _ => {}
    }

    if a.space == AddressSpace::Unknown || b.space == AddressSpace::Unknown {
        return AliasResult::MayAlias;
    }
    if a.space != b.space {
        return AliasResult::NoAlias;
    }
    if a.base.is_some()
        && a.base == b.base
        && ranges_disjoint(&a.ranges, a.xor_mask, &b.ranges, b.xor_mask)
    {
        return AliasResult::NoAlias;
    }
    AliasResult::MayAlias
}
