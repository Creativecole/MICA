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
    Smem {
        sbase: [u32; 2],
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
    /// True when every active lane is guaranteed to compute the exact same byte address.
    pub(crate) uniform: bool,
    /// Power-of-2 byte alignment (>= 4) of the dynamic base term when `xor_mask == 0`, else 0.
    pub(crate) align: u32,
}

/// Returns true if kernel entry `s[0:1]` still holds the read-only ABI kernarg pointer.
pub(crate) fn kernarg_base_unmodified(instrs: &[ParsedInstruction]) -> bool {
    // Even an aperture mask can change the address without an ABI proof of the high bits.
    instrs.iter().all(|ins| {
        let class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
        let (writes, _) = physical_rw_sets(ins, class);
        !writes.iter().any(|w| w.file == AsmRegFile::S && w.idx < 2)
    })
}

pub(crate) fn opaque_access(space: AddressSpace, kind: MemKind) -> MemoryAccess {
    MemoryAccess {
        space,
        kind,
        base: None,
        ranges: Vec::new(),
        xor_mask: 0,
        uniform: false,
        align: 0,
    }
}

/// Cross-block coarse space classification for ops without shared intra-block base numbering.
pub(crate) fn classify_space(
    ins: &ParsedInstruction,
    kernarg_ok: bool,
) -> Option<(AddressSpace, MemKind)> {
    let mnem = ins.mnemonic.as_str();
    if matches!(
        mnem,
        "ds_bpermute_b32" | "ds_permute_b32" | "ds_swizzle_b32" | "ds_nop"
    ) || mnem.starts_with("ds_gws_")
        || mnem.starts_with("s_dcache_")
        || mnem.starts_with("s_atc_probe")
    {
        return None;
    }
    let spec = lookup_op(mnem, ins.has_lds_mod())?;
    let space = if mnem.starts_with("flat_") {
        AddressSpace::Unknown
    } else if mnem.starts_with("s_scratch_") {
        AddressSpace::Scratch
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
        || mnem.starts_with("s_scratch_store_")
        || mnem.contains("_atomic_")
        || (mnem.starts_with("ds_") && !mnem.starts_with("ds_read"))
    {
        MemKind::Store
    } else if mnem.starts_with("s_scratch_load_") {
        MemKind::Load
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

const CONST_BASE: u32 = 0;

#[derive(Clone, Copy, Debug)]
struct SymAddr {
    version: u32,
    base: u32,
    offset: i64,
    xor_mask: u64,
    uniform: bool,
    align: u32,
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

    fn mk(&mut self, base: u32, offset: i64, xor_mask: u64, uniform: bool, align: u32) -> SymAddr {
        SymAddr {
            version: self.next_sym_id(),
            base,
            offset,
            xor_mask,
            uniform,
            align,
        }
    }

    fn fresh(&mut self, r: PhysReg) -> SymAddr {
        let id = self.next_sym_id();
        let sym = SymAddr {
            version: id,
            base: id,
            offset: 0,
            xor_mask: 0,
            uniform: r.file == AsmRegFile::S,
            align: 0,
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
        let tracked = if has_op_mods || (is_vec_op && self.exec_narrowed) || writes.len() != 1 {
            None
        } else {
            let add_imm = |env: &mut Self, op: &ParsedOperand, imm: i64, max: i64| {
                if !(0..max).contains(&imm) {
                    return None;
                }
                let s = env.operand_sym(op)?;
                (s.xor_mask == 0)
                    .then(|| s.offset.checked_add(imm))
                    .flatten()
                    .map(|o| env.mk(s.base, o, 0, s.uniform, s.align))
            };
            let xor_imm = |env: &mut Self, op: &ParsedOperand, imm: i64| {
                if !(1..4096).contains(&imm) {
                    return None;
                }
                let s = env.operand_sym(op)?;
                Some(env.mk(s.base, s.offset, s.xor_mask | (imm as u64), s.uniform, 0))
            };
            let fresh_aligned = |env: &mut Self, offset: i64, uniform: bool, align: u32| {
                let id = env.next_sym_id();
                SymAddr {
                    version: id,
                    base: id,
                    offset,
                    xor_mask: 0,
                    uniform,
                    align,
                }
            };
            let and_mask = |env: &mut Self, op: &ParsedOperand, mask: i64| {
                if mask == 0 {
                    return Some(env.mk(CONST_BASE, 0, 0, true, 0));
                }
                let tz = (mask as u32).trailing_zeros();
                if tz < 2 {
                    return None;
                }
                let s = env.operand_sym(op)?;
                Some(fresh_aligned(env, 0, s.uniform, 1u32 << tz.min(12)))
            };
            match (base, ins.operands.as_slice()) {
                ("v_mov_b32" | "s_mov_b32", [dst, ParsedOperand::Int(imm)])
                    if (0..65536).contains(imm) =>
                {
                    Some((dst, self.mk(CONST_BASE, *imm, 0, true, 0)))
                }
                ("v_mov_b32" | "s_mov_b32", [dst, src]) => self.operand_sym(src).map(|s| (dst, s)),
                ("v_add_u32" | "s_add_u32", [dst, a, ParsedOperand::Int(imm)])
                | ("v_add_u32" | "s_add_u32", [dst, ParsedOperand::Int(imm), a]) => {
                    add_imm(self, a, *imm, 65536).map(|s| (dst, s))
                }
                ("s_addk_i32", [dst, ParsedOperand::Int(imm)]) => {
                    add_imm(self, dst, *imm, 32768).map(|s| (dst, s))
                }
                ("v_add_u32", [dst, a, b]) => self
                    .operand_sym(a)
                    .zip(self.operand_sym(b))
                    .and_then(|(sa, sb)| {
                        if sa.xor_mask != 0 || sb.xor_mask != 0 || sa.align < 4 || sb.align < 4 {
                            return None;
                        }
                        sa.offset.checked_add(sb.offset).map(|o| {
                            (
                                dst,
                                fresh_aligned(
                                    self,
                                    o,
                                    sa.uniform && sb.uniform,
                                    sa.align.min(sb.align),
                                ),
                            )
                        })
                    }),
                ("v_lshlrev_b32", [dst, ParsedOperand::Int(k), src]) if (2..=12).contains(k) => {
                    self.operand_sym(src)
                        .map(|s| (dst, fresh_aligned(self, 0, s.uniform, 1u32 << (*k as u32))))
                }
                ("s_lshl_b32", [dst, src, ParsedOperand::Int(k)]) if (2..=12).contains(k) => self
                    .operand_sym(src)
                    .map(|_| (dst, fresh_aligned(self, 0, true, 1u32 << (*k as u32)))),
                ("v_lshl_add_u32", [dst, src, ParsedOperand::Int(k), ParsedOperand::Int(imm)])
                    if (2..=12).contains(k) && (0..65536).contains(imm) =>
                {
                    self.operand_sym(src).map(|s| {
                        (
                            dst,
                            fresh_aligned(self, *imm, s.uniform, 1u32 << (*k as u32)),
                        )
                    })
                }
                ("v_and_b32", [dst, a, ParsedOperand::Int(m)])
                | ("v_and_b32", [dst, ParsedOperand::Int(m), a]) => {
                    and_mask(self, a, *m).map(|s| (dst, s))
                }
                ("v_xor_b32", [dst, a, ParsedOperand::Int(imm)])
                | ("v_xor_b32", [dst, ParsedOperand::Int(imm), a]) => {
                    xor_imm(self, a, *imm).map(|s| (dst, s))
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
    if mnem.ends_with("_dwordx16") {
        Some(64)
    } else if mnem.ends_with("_dwordx8") {
        Some(32)
    } else if mnem.ends_with("_dwordx4") || mnem.ends_with("_b128") {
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
            uniform: true,
            align: 0,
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
            uniform: sym.uniform,
            align: if sym.xor_mask == 0 { sym.align } else { 0 },
        });
    }

    if mnem.starts_with("s_load_") || mnem.starts_with("s_store_") {
        let width = mem_width(mnem)?;
        let sbase: [u32; 2] = reg_tuple_ids(env, ins.operands.get(1)?)?.try_into().ok()?;
        let soff_op = ins.operands.get(2)?;
        let (soff, soff_val, sxor) = match soff_op {
            ParsedOperand::Int(n) => (None, *n, 0),
            _ => {
                let s = env.operand_sym(soff_op)?;
                (Some(s.base), s.offset, s.xor_mask)
            }
        };
        let total = soff_val.checked_add(imm_off)?;
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Smem { sbase, soff }),
            ranges: vec![(total, width)],
            xor_mask: sxor,
            uniform: true,
            align: 0,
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
        let (vaddr, voff, vxor, vuni) = if offen && !idxen {
            let s = env.operand_sym(vaddr_op)?;
            (Some(s.base), s.offset, s.xor_mask, s.uniform)
        } else if !offen && !idxen {
            (None, 0, 0, true)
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
        // Keep align = 0 on lane-varying buffer_* because srsrc may enable descriptor swizzling.
        return Some(MemoryAccess {
            space,
            kind,
            base: Some(MemBase::Buffer { srsrc, vaddr, soff }),
            ranges: vec![(total, width)],
            xor_mask: vxor | sxor,
            uniform: vuni,
            align: 0,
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
            let uniform = match addr_op {
                ParsedOperand::Reg {
                    file,
                    start,
                    count: 2,
                } => {
                    env.get(PhysReg {
                        file: *file,
                        idx: *start,
                    })
                    .uniform
                        && env
                            .get(PhysReg {
                                file: *file,
                                idx: start + 1,
                            })
                            .uniform
                }
                _ => false,
            };
            return Some(MemoryAccess {
                space,
                kind,
                base: Some(MemBase::Global { saddr: None, vaddr }),
                ranges: vec![(imm_off, width)],
                xor_mask: 0,
                uniform,
                align: 0,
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
            uniform: sym.uniform,
            align: if sym.xor_mask == 0 { sym.align } else { 0 },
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
            uniform: false,
            align: 0,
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
            o >= xm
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

fn stride_ranges_disjoint(a: &[(i64, u32)], b: &[(i64, u32)], stride: u32) -> bool {
    if a.is_empty() || b.is_empty() || stride < 4 || !stride.is_power_of_two() {
        return false;
    }
    let s = i64::from(stride);
    let residue = |&(o, w): &(i64, u32)| -> Option<(i64, i64)> {
        if w == 0 || w > stride {
            return None;
        }
        let r = o.rem_euclid(s);
        let hi = r + i64::from(w);
        (hi <= s).then_some((r, hi))
    };
    for ra in a {
        let Some((lo_a, hi_a)) = residue(ra) else {
            return false;
        };
        for rb in b {
            let Some((lo_b, hi_b)) = residue(rb) else {
                return false;
            };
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
    if a.space == AddressSpace::Scratch {
        if a.base.is_some()
            && a.base == b.base
            && ranges_disjoint(&a.ranges, a.xor_mask, &b.ranges, b.xor_mask)
        {
            return AliasResult::NoAlias;
        }
        return AliasResult::MayAlias;
    }
    // Cross-lane SIMT rule 1: both accesses are provably wave-uniform with the same base.
    if a.uniform
        && b.uniform
        && a.base.is_some()
        && a.base == b.base
        && ranges_disjoint(&a.ranges, a.xor_mask, &b.ranges, b.xor_mask)
    {
        return AliasResult::NoAlias;
    }
    // Cross-lane SIMT rule 2: both share a linear root (LDS or identical scalar global saddr),
    // have zero XOR swizzle, and occupy disjoint residue intervals modulo min(align_a, align_b).
    if a.xor_mask == 0 && b.xor_mask == 0 && a.align >= 4 && b.align >= 4 {
        let same_linear_root = match (&a.base, &b.base) {
            (Some(MemBase::Lds(_)), Some(MemBase::Lds(_))) => true,
            (
                Some(MemBase::Global {
                    saddr: Some(sa), ..
                }),
                Some(MemBase::Global {
                    saddr: Some(sb), ..
                }),
            ) => sa == sb,
            _ => false,
        };
        if same_linear_root && stride_ranges_disjoint(&a.ranges, &b.ranges, a.align.min(b.align)) {
            return AliasResult::NoAlias;
        }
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
