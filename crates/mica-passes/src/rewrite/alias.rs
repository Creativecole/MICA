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

fn opaque_access(space: AddressSpace, kind: MemKind) -> MemoryAccess {
    MemoryAccess {
        space,
        kind,
        base: None,
        ranges: Vec::new(),
        xor_mask: 0,
    }
}

/// Cross-block coarse space classification for ops without shared intra-block base numbering.
pub(crate) fn classify_space(
    ins: &ParsedInstruction,
    kernarg_ok: bool,
) -> Option<(AddressSpace, MemKind)> {
    let mnem = ins.mnemonic.as_str();
    if mnem.starts_with("ds_bpermute_")
        || mnem.starts_with("ds_permute_")
        || mnem.starts_with("ds_swizzle_")
    {
        return None;
    }
    let spec = lookup_op(mnem, ins.has_lds_mod())?;
    let space = if mnem.starts_with("flat_") {
        AddressSpace::Unknown
    } else {
        match spec.class {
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
        }
    };
    let kind = if mnem.starts_with("global_load_lds_") {
        MemKind::LdsDma
    } else if mnem.starts_with("s_store_")
        || mnem.starts_with("s_buffer_store_")
        || mnem.starts_with("s_atomic_")
        || (mnem.starts_with("ds_") && !mnem.starts_with("ds_read"))
    {
        MemKind::Store
    } else {
        match spec.class {
            OpClass::Smem | OpClass::VmemLoad | OpClass::DsRead | OpClass::ScratchLoad => {
                MemKind::Load
            }
            OpClass::VmemStore | OpClass::DsWrite | OpClass::ScratchStore => MemKind::Store,
            OpClass::VmemLdsDma => MemKind::LdsDma,
            _ => return None,
        }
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
    version: u32,
    base: u32,
    offset: i64,
    xor_mask: u64,
}

#[derive(Default)]
struct BlockValueEnv {
    next_id: u32,
    exec_narrowed: bool,
    saved_full_exec: Option<PhysReg>,
    vals: HashMap<PhysReg, SymAddr>,
}

impl BlockValueEnv {
    fn next_sym_id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id
    }

    fn fresh(&mut self, r: PhysReg) -> SymAddr {
        let id = self.next_sym_id();
        let sym = SymAddr {
            version: id,
            base: id,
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

        // Update EXEC-narrowing state conservatively for intra-block vector tracking.
        let is_saveexec = mnem.starts_with("s_and_saveexec_")
            || mnem.starts_with("s_andn2_saveexec_")
            || mnem.starts_with("s_or_saveexec_")
            || mnem.starts_with("s_xor_saveexec_");
        if is_saveexec {
            if !self.exec_narrowed {
                if let Some(ParsedOperand::Reg {
                    file: AsmRegFile::S,
                    start,
                    count: 2,
                }) = ins.operands.first()
                {
                    self.saved_full_exec = Some(PhysReg {
                        file: AsmRegFile::S,
                        idx: *start,
                    });
                } else {
                    self.saved_full_exec = None;
                }
            }
            self.exec_narrowed = true;
        } else if mnem.starts_with("v_cmpx_") {
            self.exec_narrowed = true;
            self.saved_full_exec = None;
        } else if matches!(
            ins.operands.first(),
            Some(ParsedOperand::Named(n)) if matches!(n.as_str(), "exec" | "exec_lo" | "exec_hi")
        ) {
            let restored_full = mnem == "s_mov_b64"
                && matches!(ins.operands.get(1), Some(ParsedOperand::Int(-1)))
                || (mnem == "s_mov_b64"
                    && self.saved_full_exec.is_some_and(|saved| {
                        matches!(
                            ins.operands.get(1),
                            Some(ParsedOperand::Reg {
                                file: AsmRegFile::S,
                                start,
                                count: 2,
                            }) if *start == saved.idx
                        )
                    }));
            if restored_full {
                self.exec_narrowed = false;
                self.saved_full_exec = None;
            } else {
                self.exec_narrowed = true;
                self.saved_full_exec = None;
            }
        }
        if let Some(saved) = self.saved_full_exec {
            if writes
                .iter()
                .any(|w| w.file == AsmRegFile::S && (w.idx == saved.idx || w.idx == saved.idx + 1))
            {
                self.saved_full_exec = None;
            }
        }

        let has_op_mods =
            ins.op_abs != 0 || ins.op_neg != 0 || ins.op_sext != 0 || !ins.mods.is_empty();
        let is_vec_op = base.starts_with("v_");

        // Simple intra-block constant-offset tracking for mov/add/addk/xor.
        let tracked = if has_op_mods || (is_vec_op && self.exec_narrowed) {
            None
        } else {
            match (base, ins.operands.as_slice()) {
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
                                .map(|o| {
                                    let ver = self.next_sym_id();
                                    SymAddr {
                                        version: ver,
                                        base: s.base,
                                        offset: o,
                                        xor_mask: 0,
                                    }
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
                                .map(|o| {
                                    let ver = self.next_sym_id();
                                    SymAddr {
                                        version: ver,
                                        base: s.base,
                                        offset: o,
                                        xor_mask: 0,
                                    }
                                })
                        })
                        .map(|s| (dst, s))
                }
                ("s_addk_i32", [dst, ParsedOperand::Int(imm)])
                    if writes.len() == 1 && (0..32768).contains(imm) =>
                {
                    self.operand_sym(dst)
                        .and_then(|s| {
                            (s.xor_mask == 0)
                                .then(|| s.offset.checked_add(*imm))
                                .flatten()
                                .map(|o| {
                                    let ver = self.next_sym_id();
                                    SymAddr {
                                        version: ver,
                                        base: s.base,
                                        offset: o,
                                        xor_mask: 0,
                                    }
                                })
                        })
                        .map(|s| (dst, s))
                }
                ("v_xor_b32", [dst, a, ParsedOperand::Int(imm)])
                    if writes.len() == 1 && *imm > 0 && *imm < 4096 =>
                {
                    self.operand_sym(a).map(|s| {
                        let ver = self.next_sym_id();
                        (
                            dst,
                            SymAddr {
                                version: ver,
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
                        let ver = self.next_sym_id();
                        (
                            dst,
                            SymAddr {
                                version: ver,
                                base: s.base,
                                offset: s.offset,
                                xor_mask: s.xor_mask | (*imm as u64),
                            },
                        )
                    })
                }
                _ => None,
            }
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
    if mnem == "ds_read_b64_tr_b16" || mnem == "ds_read_b64_tr_b8" {
        return Some(8);
    }
    if mnem == "ds_read_b96_tr_b6" {
        return Some(12);
    }
    if mnem.ends_with("_dwordx4") || mnem.ends_with("_b128") {
        Some(16)
    } else if mnem.ends_with("_dwordx3") || mnem.ends_with("_b96") {
        Some(12)
    } else if mnem.ends_with("_dwordx2") || mnem.ends_with("_b64") || mnem.ends_with("2_b32") {
        Some(8)
    } else if mnem.ends_with("_dword") || mnem.ends_with("_b32") {
        Some(4)
    } else if mnem.ends_with("_short_d16_hi")
        || mnem.ends_with("_short_d16")
        || mnem.ends_with("_ushort")
        || mnem.ends_with("_sshort")
        || mnem.ends_with("_short")
        || mnem.ends_with("_b16")
    {
        Some(2)
    } else if mnem.ends_with("_ubyte")
        || mnem.ends_with("_sbyte")
        || mnem.ends_with("_byte")
        || mnem.ends_with("_b8")
    {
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
            .version,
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
    Some(detailed_access(env, ins, space, kind).unwrap_or_else(|| opaque_access(space, kind)))
}

fn detailed_access(
    env: &mut BlockValueEnv,
    ins: &ParsedInstruction,
    space: AddressSpace,
    kind: MemKind,
) -> Option<MemoryAccess> {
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
        let ranges = if mnem.contains("2st64_b32") || mnem.contains("2st64_b64") {
            let (width, stride) = if mnem.contains("2st64_b64") {
                (8u32, 512i64)
            } else {
                (4u32, 256i64)
            };
            let o0 = mod_int(ins, "offset0").unwrap_or(0);
            let o1 = mod_int(ins, "offset1").unwrap_or(0);
            let a0 = sym.offset.checked_add(o0.checked_mul(stride)?)?;
            let a1 = sym.offset.checked_add(o1.checked_mul(stride)?)?;
            vec![(a0, width), (a1, width)]
        } else if mnem.contains("2_b32") || mnem.contains("2_b64") {
            let stride = if mnem.contains("2_b64") { 8i64 } else { 4i64 };
            let width = stride as u32;
            let o0 = mod_int(ins, "offset0").unwrap_or(0);
            let o1 = mod_int(ins, "offset1").unwrap_or(0);
            let a0 = sym.offset.checked_add(o0.checked_mul(stride)?)?;
            let a1 = sym.offset.checked_add(o1.checked_mul(stride)?)?;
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
            let s = env.operand_sym(vaddr_op)?;
            (Some(s.base), s.offset, s.xor_mask)
        } else if !offen && !idxen {
            (None, 0, 0)
        } else {
            return None;
        };
        let (soff, soff_val, sxor) = match soff_op {
            ParsedOperand::Int(n) => (None, *n, 0),
            _ => {
                let s = env.operand_sym(soff_op)?;
                (Some(s.base), s.offset, s.xor_mask)
            }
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
        if kind == MemKind::LdsDma {
            return None;
        }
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
        let (vaddr, voff, vxor) = if matches!(addr_op, ParsedOperand::Named(n) if n == "off") {
            (None, 0, 0)
        } else {
            let s = env.operand_sym(addr_op)?;
            (Some(s.base), s.offset, s.xor_mask)
        };
        let (soff, soff_val, sxor) = match soff_op {
            ParsedOperand::Int(n) => (None, *n, 0),
            ParsedOperand::Named(n) if n == "off" => (None, 0, 0),
            _ => {
                let s = env.operand_sym(soff_op)?;
                (Some(s.base), s.offset, s.xor_mask)
            }
        };
        let total = voff.checked_add(soff_val)?.checked_add(imm_off)?;
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Scratch { vaddr, soff }),
            ranges: vec![(total, width)],
            xor_mask: vxor | sxor,
        });
    }

    None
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
    if a.is_empty() || b.is_empty() || ax > 65536 || bx > 65536 {
        return false;
    }
    let ax_i = ax as i64;
    let bx_i = bx as i64;
    let valid = |rs: &[(i64, u32)], xm: i64| {
        rs.iter().all(|&(o, w)| {
            o >= 0
                && w > 0
                && o.checked_add(xm)
                    .and_then(|v| v.checked_add(i64::from(w)))
                    .is_some_and(|hi| hi <= 65536)
        })
    };
    if !valid(a, ax_i) || !valid(b, bx_i) {
        return false;
    }
    for &(oa, wa) in a {
        // Sound interval hull: for any u and 0 <= k <= m, u - m <= (u ^ k) <= u + m.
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
    // Equality of vector bases relates the same lane only. A different lane
    // can still address the same byte through a distinct immediate offset.
    if matches!(a.space, AddressSpace::Lds | AddressSpace::Global) {
        return AliasResult::MayAlias;
    }
    if a.base.is_some()
        && a.base == b.base
        && ranges_disjoint(&a.ranges, a.xor_mask, &b.ranges, b.xor_mask)
    {
        return AliasResult::NoAlias;
    }
    AliasResult::MayAlias
}

#[cfg(test)]
mod tests {
    use super::*;
    use mica_isa::{parse_asm, AsmItem};

    fn parse_instrs(src: &str) -> Vec<ParsedInstruction> {
        parse_asm(src)
            .unwrap()
            .into_iter()
            .filter_map(|it| match it {
                AsmItem::Instruction(ins) => Some(ins),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn xor_swizzle_counterexample_must_may_alias() {
        let ins = parse_instrs(
            "v_xor_b32 v2, v0, 2048\n\
             ds_write_b128 v0, v[4:7] offset:2048\n\
             ds_read_b128 v[8:11], v2 offset:4096\n",
        );
        let refs: Vec<_> = ins.iter().collect();
        let mems = analyze_block_memory(&refs, true);
        let w = mems[1].as_ref().expect("write access");
        let r = mems[2].as_ref().expect("read access");
        assert_eq!(may_alias(w, r), AliasResult::MayAlias);
    }

    #[test]
    fn ds2_omitted_offsets_and_2st64_and_base_update_remain_sound() {
        let ins = parse_instrs(
            "ds_write_b64 v0, v[2:3]\n\
             ds_read2_b64 v[4:7], v0 offset1:1\n\
             ds_read2st64_b64 v[8:11], v0 offset0:0 offset1:1\n\
             global_store_dword v0, v1, s[4:5] offset:64\n\
             s_add_u32 s4, s4, 64\n\
             global_load_dword v2, v0, s[4:5] offset:0\n\
             flat_store_dword v[6:7], v1\n\
             s_store_dword s0, s[2:3], 0x0\n\
             ds_add_u32 v0, v1\n",
        );
        let refs: Vec<_> = ins.iter().collect();
        let mems = analyze_block_memory(&refs, false);
        assert_eq!(
            may_alias(mems[0].as_ref().unwrap(), mems[1].as_ref().unwrap()),
            AliasResult::MayAlias
        );
        assert_eq!(mems[2].as_ref().unwrap().ranges, vec![(0, 8), (512, 8)]);
        assert_eq!(
            may_alias(mems[3].as_ref().unwrap(), mems[5].as_ref().unwrap()),
            AliasResult::MayAlias
        );
        assert_eq!(mems[6].as_ref().unwrap().space, AddressSpace::Unknown);
        assert_eq!(mems[7].as_ref().unwrap().kind, MemKind::Store);
        assert_eq!(mems[8].as_ref().unwrap().kind, MemKind::Store);
    }
}
