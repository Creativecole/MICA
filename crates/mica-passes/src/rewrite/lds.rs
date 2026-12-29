//! Static Wave64 LDS bank-conflict analyzer over decoded AMDGCN assembly.
//!
//! Uses a forward abstract-interpretation pass seeded with `v0 = [0..63]` (Wave64
//! lane IDs) and wave-uniform SGPRs to resolve `ds_read*` / `ds_write*` per-lane
//! address expressions and estimate full-EXEC conflicts with the same
//! instruction-specific geometry as the Wave64 emulator.

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand, RegFile},
    lookup_op, Target,
};
use serde::{Deserialize, Serialize};
use std::rc::Rc;

use crate::{flow::Flow, waitcnt::physical_rw_sets};

/// Summary of static Wave64 LDS bank-conflict analysis for a kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticLdsConflictReport {
    /// Number of LDS banks on the target (`32` on `gfx942`, `64` on `gfx950`).
    pub banks: usize,
    /// Total `ds_read*` / `ds_write*` instructions seen (excluding lane shuffles).
    pub total_ds_ops: usize,
    /// DS instructions whose per-lane addresses were statically resolved.
    pub analyzed_ds_ops: usize,
    /// DS instructions whose addresses could not be statically resolved.
    pub unanalyzed_ds_ops: usize,
    /// Analyzed DS instructions with at least one bank-conflicted phase (`way > 1`).
    pub conflicted_ops: usize,
    /// Analyzed DS instructions with zero bank conflicts (`max_way <= 1`).
    pub conflict_free_ops: usize,
    /// Worst bank-conflict way count observed statically across all analyzed DS ops.
    pub max_way_conflict: usize,
    /// Sum of conflicted phases across all analyzed DS ops.
    pub total_conflicted_phases: usize,
    /// Estimated excess cycles for one full wave per analyzed instruction.
    #[serde(default)]
    pub excess_cycles: usize,
}

const MAX_VGPRS: usize = 256;
const MAX_SGPRS: usize = 106;
const MAX_CFG_ITERS: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
enum AbsVal {
    /// Exact 32-bit value per Wave64 lane.
    Exact([u32; 64]),
    /// `U + off[lane]` for an unknown 4-byte-aligned wave-uniform `U`.
    /// Bank conflicts are invariant under adding a uniform aligned base.
    PlusUniform([u32; 64]),
    /// Unknown wave-uniform value (all 64 lanes equal).
    UniformUnknown,
    /// Unknown potentially divergent value.
    Top,
}

impl AbsVal {
    fn const_u32(v: u32) -> Self {
        Self::Exact([v; 64])
    }

    fn lane_ids() -> Self {
        let mut arr = [0u32; 64];
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = i as u32;
        }
        Self::Exact(arr)
    }

    fn offset_diff_uniform_aligned(a: &[u32; 64], b: &[u32; 64]) -> bool {
        let diff = a[0].wrapping_sub(b[0]);
        if diff & 3 != 0 {
            return false;
        }
        (1..64).all(|i| a[i].wrapping_sub(b[i]) == diff)
    }

    fn join(&self, other: &Self) -> Self {
        if self == other {
            return self.clone();
        }
        match (self, other) {
            (Self::Exact(a), Self::Exact(b))
            | (Self::Exact(a), Self::PlusUniform(b))
            | (Self::PlusUniform(a), Self::Exact(b))
            | (Self::PlusUniform(a), Self::PlusUniform(b))
                if Self::offset_diff_uniform_aligned(a, b) =>
            {
                Self::PlusUniform(*a)
            }
            (Self::UniformUnknown, Self::Exact(a)) | (Self::Exact(a), Self::UniformUnknown)
                if a.iter().all(|&x| x == a[0]) =>
            {
                Self::UniformUnknown
            }
            _ => Self::Top,
        }
    }

    fn add(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Exact(a), Self::Exact(b)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_add(b[i]);
                }
                Self::Exact(out)
            }
            (Self::PlusUniform(a), Self::Exact(b))
            | (Self::Exact(b), Self::PlusUniform(a))
            | (Self::PlusUniform(a), Self::PlusUniform(b)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_add(b[i]);
                }
                Self::PlusUniform(out)
            }
            (Self::Exact(a) | Self::PlusUniform(a), Self::UniformUnknown)
            | (Self::UniformUnknown, Self::Exact(a) | Self::PlusUniform(a)) => {
                Self::PlusUniform(*a)
            }
            (Self::UniformUnknown, Self::UniformUnknown) => Self::UniformUnknown,
            _ => Self::Top,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Exact(a), Self::Exact(b)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_sub(b[i]);
                }
                Self::Exact(out)
            }
            (Self::PlusUniform(a), Self::Exact(b)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_sub(b[i]);
                }
                Self::PlusUniform(out)
            }
            (Self::PlusUniform(a), Self::PlusUniform(b)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_sub(b[i]);
                }
                Self::PlusUniform(out)
            }
            (Self::Exact(a) | Self::PlusUniform(a), Self::UniformUnknown) => Self::PlusUniform(*a),
            (Self::UniformUnknown, Self::Exact(a) | Self::PlusUniform(a)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = 0u32.wrapping_sub(a[i]);
                }
                Self::PlusUniform(out)
            }
            (Self::UniformUnknown, Self::UniformUnknown) => Self::UniformUnknown,
            _ => Self::Top,
        }
    }

    fn bin_exact(&self, other: &Self, f: impl Fn(u32, u32) -> u32) -> Self {
        match (self, other) {
            (Self::Exact(a), Self::Exact(b)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = f(a[i], b[i]);
                }
                Self::Exact(out)
            }
            (Self::UniformUnknown, Self::UniformUnknown) => Self::UniformUnknown,
            (Self::UniformUnknown, Self::Exact(a)) | (Self::Exact(a), Self::UniformUnknown)
                if a.iter().all(|&x| x == a[0]) =>
            {
                Self::UniformUnknown
            }
            _ => Self::Top,
        }
    }

    fn shl(&self, shift: &Self) -> Self {
        match (self, shift) {
            (Self::Exact(a), Self::Exact(s)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_shl(s[i] & 31);
                }
                Self::Exact(out)
            }
            (Self::PlusUniform(a), Self::Exact(s)) if s.iter().all(|&x| x == s[0]) => {
                let sh = s[0] & 31;
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_shl(sh);
                }
                Self::PlusUniform(out)
            }
            (Self::UniformUnknown, Self::Exact(s)) if s.iter().all(|&x| x == s[0]) => {
                Self::UniformUnknown
            }
            _ => Self::Top,
        }
    }

    fn mul_lo(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Exact(a), Self::Exact(b)) => {
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_mul(b[i]);
                }
                Self::Exact(out)
            }
            (Self::PlusUniform(a), Self::Exact(b)) | (Self::Exact(b), Self::PlusUniform(a))
                if b.iter().all(|&x| x == b[0]) =>
            {
                let c = b[0];
                let mut out = [0u32; 64];
                for i in 0..64 {
                    out[i] = a[i].wrapping_mul(c);
                }
                Self::PlusUniform(out)
            }
            (Self::UniformUnknown, Self::UniformUnknown) => Self::UniformUnknown,
            (Self::UniformUnknown, Self::Exact(a)) | (Self::Exact(a), Self::UniformUnknown)
                if a.iter().all(|&x| x == a[0]) =>
            {
                Self::UniformUnknown
            }
            _ => Self::Top,
        }
    }

    fn offsets(&self) -> Option<&[u32; 64]> {
        match self {
            Self::Exact(a) | Self::PlusUniform(a) => Some(a),
            Self::UniformUnknown | Self::Top => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct RegState {
    // Only known vector registers carry lane data. Copies at CFG forks share
    // immutable values, while scalar registers need at most one exact word.
    vgpr: Vec<Option<Rc<AbsVal>>>,
    sgpr: Vec<Option<u32>>,
}

impl RegState {
    fn entry() -> Self {
        let mut vgpr = vec![None; MAX_VGPRS];
        vgpr[0] = Some(Rc::new(AbsVal::lane_ids()));
        Self {
            vgpr,
            sgpr: vec![None; MAX_SGPRS],
        }
    }

    fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, src) in self.vgpr.iter_mut().zip(&other.vgpr) {
            let Some(value) = dst.as_ref() else { continue };
            let Some(incoming) = src else {
                *dst = None;
                changed = true;
                continue;
            };
            if Rc::ptr_eq(value, incoming) {
                continue;
            }
            let joined = value.join(incoming);
            if joined != **value {
                *dst = (joined != AbsVal::Top).then(|| Rc::new(joined));
                changed = true;
            }
        }
        for (dst, src) in self.sgpr.iter_mut().zip(&other.sgpr) {
            if dst.is_some() && dst != src {
                *dst = None;
                changed = true;
            }
        }
        changed
    }

    fn read_op(&self, op: &ParsedOperand) -> AbsVal {
        match op {
            ParsedOperand::Int(v) => AbsVal::const_u32(*v as u32),
            ParsedOperand::Reg {
                file: RegFile::V,
                start,
                ..
            } => self
                .vgpr
                .get(usize::from(*start))
                .and_then(Option::as_deref)
                .cloned()
                .unwrap_or(AbsVal::Top),
            ParsedOperand::Reg {
                file: RegFile::S,
                start,
                ..
            } => self
                .sgpr
                .get(usize::from(*start))
                .copied()
                .flatten()
                .map(AbsVal::const_u32)
                .unwrap_or(AbsVal::UniformUnknown),
            ParsedOperand::Named(name) if name == "vcc_lo" || name == "vcc_hi" => {
                AbsVal::UniformUnknown
            }
            _ => AbsVal::Top,
        }
    }

    fn write_op(&mut self, op: &ParsedOperand, val: AbsVal) {
        if let ParsedOperand::Reg { file, start, .. } = op {
            let idx = usize::from(*start);
            match file {
                RegFile::V if idx < self.vgpr.len() => {
                    self.vgpr[idx] = (val != AbsVal::Top).then(|| Rc::new(val))
                }
                RegFile::S if idx < self.sgpr.len() => {
                    self.sgpr[idx] = match val {
                        AbsVal::Exact(a) if a.iter().all(|&x| x == a[0]) => Some(a[0]),
                        _ => None,
                    };
                }
                _ => {}
            }
        }
    }

    fn invalidate_written(&mut self, ins: &ParsedInstruction) {
        let class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class);
        let (writes, _) = physical_rw_sets(ins, class);
        for w in writes {
            let idx = usize::from(w.idx);
            match w.file {
                RegFile::V if idx < self.vgpr.len() => self.vgpr[idx] = None,
                RegFile::S if idx < self.sgpr.len() => self.sgpr[idx] = None,
                _ => {}
            }
        }
    }
}

fn eval_i24(v: u32) -> i32 {
    ((v << 8) as i32) >> 8
}

fn step_state(state: &mut RegState, ins: &ParsedInstruction) {
    let m = ins.mnemonic.as_str();
    let ops = ins.operands.as_slice();
    // Strip common _e32 / _e64 suffixes for ALU pattern matching.
    let base = m
        .strip_suffix("_e32")
        .or_else(|| m.strip_suffix("_e64"))
        .unwrap_or(m);

    let res = match (base, ops) {
        ("v_mov_b32" | "s_mov_b32", [dst, src]) => Some((dst, state.read_op(src))),
        ("v_readfirstlane_b32", [dst, _]) => Some((dst, AbsVal::UniformUnknown)),
        ("v_and_b32" | "s_and_b32", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, va.bin_exact(&vb, |x, y| x & y)))
        }
        ("v_or_b32" | "s_or_b32", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, va.bin_exact(&vb, |x, y| x | y)))
        }
        ("v_xor_b32" | "s_xor_b32", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, va.bin_exact(&vb, |x, y| x ^ y)))
        }
        ("v_lshlrev_b32", [dst, sh, val]) => {
            let vs = state.read_op(sh);
            let vv = state.read_op(val);
            Some((dst, vv.shl(&vs)))
        }
        ("s_lshl_b32", [dst, val, sh]) => {
            let vv = state.read_op(val);
            let vs = state.read_op(sh);
            Some((dst, vv.shl(&vs)))
        }
        ("v_lshrrev_b32", [dst, sh, val]) => {
            let vs = state.read_op(sh);
            let vv = state.read_op(val);
            Some((dst, vv.bin_exact(&vs, |x, s| x.wrapping_shr(s & 31))))
        }
        ("s_lshr_b32", [dst, val, sh]) => {
            let vv = state.read_op(val);
            let vs = state.read_op(sh);
            Some((dst, vv.bin_exact(&vs, |x, s| x.wrapping_shr(s & 31))))
        }
        ("v_add_u32" | "s_add_u32" | "s_add_i32", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, va.add(&vb)))
        }
        ("v_add_co_u32", [dst, _, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, va.add(&vb)))
        }
        ("v_sub_u32" | "s_sub_u32" | "s_sub_i32", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, va.sub(&vb)))
        }
        ("v_subrev_u32", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, vb.sub(&va)))
        }
        ("v_mul_lo_u32" | "s_mul_i32", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((dst, va.mul_lo(&vb)))
        }
        ("v_mul_u32_u24", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((
                dst,
                va.bin_exact(&vb, |x, y| (x & 0x00ff_ffff).wrapping_mul(y & 0x00ff_ffff)),
            ))
        }
        ("v_mul_i32_i24", [dst, a, b]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            Some((
                dst,
                va.bin_exact(&vb, |x, y| eval_i24(x).wrapping_mul(eval_i24(y)) as u32),
            ))
        }
        ("v_mad_u32_u24", [dst, a, b, c]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            let vc = state.read_op(c);
            let prod = va.bin_exact(&vb, |x, y| (x & 0x00ff_ffff).wrapping_mul(y & 0x00ff_ffff));
            Some((dst, prod.add(&vc)))
        }
        ("v_lshl_add_u32", [dst, a, sh, b]) => {
            let va = state.read_op(a);
            let vs = state.read_op(sh);
            let vb = state.read_op(b);
            Some((dst, va.shl(&vs).add(&vb)))
        }
        ("v_add_lshl_u32", [dst, a, b, sh]) => {
            let va = state.read_op(a);
            let vb = state.read_op(b);
            let vs = state.read_op(sh);
            Some((dst, va.add(&vb).shl(&vs)))
        }
        ("v_lshl_or_b32", [dst, a, sh, b]) => {
            let va = state.read_op(a);
            let vs = state.read_op(sh);
            let vb = state.read_op(b);
            Some((dst, va.shl(&vs).bin_exact(&vb, |x, y| x | y)))
        }
        ("v_and_or_b32", [dst, a, mask, b]) => {
            let va = state.read_op(a);
            let vm = state.read_op(mask);
            let vb = state.read_op(b);
            Some((
                dst,
                va.bin_exact(&vm, |x, y| x & y).bin_exact(&vb, |x, y| x | y),
            ))
        }
        _ => None,
    };

    if let Some((dst, val)) = res {
        state.write_op(dst, val);
    } else {
        state.invalidate_written(ins);
    }
}

fn mod_int(ins: &ParsedInstruction, key: &str) -> u32 {
    for m in &ins.mods {
        if let ParsedMod::KeyValue { key: k, value } = m {
            if k == key {
                if let Some(hex) = value
                    .strip_prefix("0x")
                    .or_else(|| value.strip_prefix("0X"))
                {
                    if let Ok(v) = u32::from_str_radix(hex, 16) {
                        return v;
                    }
                } else if let Ok(v) = value.parse::<u32>() {
                    return v;
                }
            }
        }
    }
    0
}

#[derive(Clone, Copy)]
struct DsAccessSpec {
    addr_operand: usize,
    width_dwords: usize,
    dual: bool,
    stride_bytes: u32,
}

fn classify_ds_access(mnemonic: &str) -> Option<DsAccessSpec> {
    if !mnemonic.starts_with("ds_")
        || mnemonic.starts_with("ds_bpermute")
        || mnemonic.starts_with("ds_permute")
        || mnemonic.starts_with("ds_swizzle")
        || mnemonic.starts_with("ds_nop")
        || mnemonic.starts_with("ds_gws_")
        || mnemonic.starts_with("ds_ordered_")
        || mnemonic.starts_with("ds_consume")
        || mnemonic.starts_with("ds_append")
    {
        return None;
    }
    let is_read = mnemonic.starts_with("ds_read");
    let is_write = mnemonic.starts_with("ds_write");
    if !is_read && !is_write {
        return None;
    }
    let addr_operand = usize::from(is_read);
    let is_st64 = mnemonic.contains("st64");
    if mnemonic.starts_with("ds_read2") || mnemonic.starts_with("ds_write2") {
        let (width_dwords, unit) = if mnemonic.contains("b64") {
            (2, 8u32)
        } else {
            (1, 4u32)
        };
        let stride_bytes = if is_st64 { unit * 64 } else { unit };
        return Some(DsAccessSpec {
            addr_operand,
            width_dwords,
            dual: true,
            stride_bytes,
        });
    }
    let width_dwords = if mnemonic.contains("b128") {
        4
    } else if mnemonic.contains("b96") {
        3
    } else if mnemonic.contains("b64") {
        2
    } else {
        1
    };
    Some(DsAccessSpec {
        addr_operand,
        width_dwords,
        dual: false,
        stride_bytes: 0,
    })
}

/// Statically analyzes Wave64 LDS bank conflicts across AMDGCN assembly text.
pub fn analyze_asm_lds_conflicts(
    asm_text: &str,
    target: Target,
) -> Result<StaticLdsConflictReport, String> {
    let f = crate::flow::flow(asm_text)?;
    Ok(analyze_flow_lds_conflicts(&f, target))
}

/// Statically analyzes Wave64 LDS bank conflicts across a decoded instruction flow.
pub(crate) fn analyze_flow_lds_conflicts(f: &Flow, target: Target) -> StaticLdsConflictReport {
    analyze_flow_lds_conflicts_with_ops(f, target).0
}

/// Statically analyzes Wave64 LDS bank conflicts, returning per-instruction excess arbitration cycles.
pub(crate) fn analyze_flow_lds_conflicts_with_ops(
    f: &Flow,
    target: Target,
) -> (StaticLdsConflictReport, Vec<usize>) {
    let banks = target.spec().lds_banks as usize;
    let mut report = StaticLdsConflictReport {
        banks,
        ..StaticLdsConflictReport::default()
    };
    let n = f.instrs.len();
    let mut per_op = vec![0usize; n];
    if !f
        .instrs
        .iter()
        .any(|ins| classify_ds_access(&ins.mnemonic).is_some())
    {
        return (report, per_op);
    }

    // Snapshot DS addresses before their operands are overwritten.
    let cfg = f.block_cfg();
    let mut entries = vec![None; cfg.blocks.len()];
    let mut dirty = vec![false; cfg.blocks.len()];
    let mut addresses = vec![None; n];
    entries[0] = Some(RegState::entry());
    dirty[0] = true;
    for _ in 0..MAX_CFG_ITERS {
        for &bid in &cfg.rpo {
            if !std::mem::take(&mut dirty[bid]) {
                continue;
            }
            let block = &cfg.blocks[bid];
            let mut state = entries[bid].as_ref().unwrap().clone();
            for (slot, ins) in addresses[block.start..block.end]
                .iter_mut()
                .zip(&f.instrs[block.start..block.end])
            {
                if let Some(spec) = classify_ds_access(&ins.mnemonic) {
                    *slot = ins
                        .operands
                        .get(spec.addr_operand)
                        .and_then(|op| state.read_op(op).offsets().copied())
                        .map(Box::new);
                }
                step_state(&mut state, ins);
            }
            for &succ in &block.succs {
                if let Some(existing) = &mut entries[succ] {
                    dirty[succ] |= existing.join_from(&state);
                } else {
                    entries[succ] = Some(state.clone());
                    dirty[succ] = true;
                }
            }
        }
        if !dirty.contains(&true) {
            break;
        }
    }
    // Never report a provisional address from an unconverged loop or its exits.
    let mut pending: Vec<_> = cfg.rpo.iter().copied().filter(|&b| dirty[b]).collect();
    while let Some(bid) = pending.pop() {
        let block = &cfg.blocks[bid];
        addresses[block.start..block.end].fill(None);
        for &succ in &block.succs {
            if !std::mem::replace(&mut dirty[succ], true) {
                pending.push(succ);
            }
        }
    }

    for (i, ins) in f.instrs.iter().enumerate() {
        if !f.reachable[i] {
            continue;
        }
        let Some(spec) = classify_ds_access(&ins.mnemonic) else {
            continue;
        };
        report.total_ds_ops += 1;
        let Some(base_offsets) = addresses[i].as_deref() else {
            report.unanalyzed_ds_ops += 1;
            continue;
        };

        report.analyzed_ds_ops += 1;
        let geometry = mica_isa::lds::LdsGeometry::new(banks, &ins.mnemonic, spec.width_dwords);
        let mut op_max_way = 0;
        let mut op_conflicted = 0;
        let offsets = if spec.dual {
            [
                Some(mod_int(ins, "offset0").wrapping_mul(spec.stride_bytes)),
                Some(mod_int(ins, "offset1").wrapping_mul(spec.stride_bytes)),
            ]
        } else {
            [Some(mod_int(ins, "offset")), None]
        };
        for offset in offsets.into_iter().flatten() {
            let addrs = base_offsets.map(|addr| addr.wrapping_add(offset));
            for way in geometry.phases(&addrs, u64::MAX) {
                op_max_way = op_max_way.max(way);
                op_conflicted += usize::from(way > 1);
                per_op[i] += way.saturating_sub(1);
            }
        }

        if op_max_way > report.max_way_conflict {
            report.max_way_conflict = op_max_way;
        }
        report.total_conflicted_phases += op_conflicted;
        report.excess_cycles += per_op[i];
        if op_max_way > 1 {
            report.conflicted_ops += 1;
        } else {
            report.conflict_free_ops += 1;
        }
    }

    (report, per_op)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::flow;

    #[test]
    fn forked_registers_join_without_mutating_sibling_lanes() {
        let mut left = RegState::entry();
        let v = ParsedOperand::Reg {
            file: RegFile::V,
            start: 0,
            count: 1,
        };
        let s = ParsedOperand::Reg {
            file: RegFile::S,
            start: 2,
            count: 1,
        };
        left.write_op(&s, AbsVal::const_u32(16));
        let mut right = left.clone();
        right.write_op(&v, AbsVal::lane_ids().add(&AbsVal::const_u32(4)));
        right.write_op(&s, AbsVal::const_u32(8));
        assert_eq!(left.read_op(&v), AbsVal::lane_ids());
        assert_eq!(left.read_op(&s), AbsVal::const_u32(16));
        assert!(left.join_from(&right));
        assert!(matches!(left.read_op(&v), AbsVal::PlusUniform(_)));
        assert_eq!(left.read_op(&s), AbsVal::UniformUnknown);
        assert!(!left.join_from(&right));
        right.write_op(&v, AbsVal::Top);
        assert!(left.join_from(&right));
        assert_eq!(left.read_op(&v), AbsVal::Top);
        assert!(!left.join_from(&RegState::entry()));
    }

    #[test]
    fn narrow_stores_and_independent_dual_offsets() {
        let asm = "v_lshlrev_b32 v1, 7, v0\nds_write_b32 v1, v2\ns_endpgm";
        let r = analyze_asm_lds_conflicts(asm, Target::Gfx950).unwrap();
        assert_eq!(
            (
                r.total_conflicted_phases,
                r.max_way_conflict,
                r.excess_cycles
            ),
            (2, 32, 62)
        );
        let dual =
            "v_lshlrev_b32 v1, 2, v0\nds_read2_b32 v[2:3], v1 offset0:0 offset1:32\ns_endpgm";
        for target in [Target::Gfx942, Target::Gfx950] {
            let r = analyze_asm_lds_conflicts(dual, target).unwrap();
            assert_eq!((r.conflict_free_ops, r.excess_cycles), (1, 0));
        }
    }

    #[test]
    fn distinguishes_swizzled_vs_unswizzled_ds_read_b64() {
        // Exact addressing pattern used by gemm_v3_swizzle_db for B tile reads.
        let swizzled = r#"
            v_and_b32 v21, 15, v0
            v_lshrrev_b32 v0, 4, v0
            v_and_b32 v22, 3, v0
            v_lshlrev_b32 v0, 7, v21
            v_xor_b32 v1, v21, v22
            v_lshlrev_b32 v1, 3, v1
            v_add_u32 v23, v0, v1
            ds_read_b64 v[4:5], v23 offset:49152
            s_waitcnt lgkmcnt(0)
            s_endpgm
        "#;
        let plain = r#"
            v_and_b32 v21, 15, v0
            v_lshrrev_b32 v0, 4, v0
            v_and_b32 v22, 3, v0
            v_lshlrev_b32 v0, 7, v21
            v_lshlrev_b32 v1, 3, v22
            v_add_u32 v23, v0, v1
            ds_read_b64 v[4:5], v23 offset:49152
            s_waitcnt lgkmcnt(0)
            s_endpgm
        "#;
        let f_swz = flow(swizzled).unwrap();
        let f_pln = flow(plain).unwrap();

        let r_swz_942 = analyze_flow_lds_conflicts(&f_swz, Target::Gfx942);
        assert_eq!(r_swz_942.banks, 32);
        assert_eq!(r_swz_942.analyzed_ds_ops, 1);
        assert_eq!(r_swz_942.max_way_conflict, 1);
        assert_eq!(r_swz_942.conflicted_ops, 0);

        let r_pln_942 = analyze_flow_lds_conflicts(&f_pln, Target::Gfx942);
        assert_eq!(r_pln_942.banks, 32);
        assert_eq!(r_pln_942.analyzed_ds_ops, 1);
        assert_eq!(r_pln_942.max_way_conflict, 16);
        assert_eq!(r_pln_942.conflicted_ops, 1);

        let r_swz_950 = analyze_flow_lds_conflicts(&f_swz, Target::Gfx950);
        assert_eq!(r_swz_950.banks, 64);
        assert_eq!(r_swz_950.max_way_conflict, 1);

        let r_pln_950 = analyze_flow_lds_conflicts(&f_pln, Target::Gfx950);
        assert_eq!(r_pln_950.banks, 64);
        assert_eq!(r_pln_950.max_way_conflict, 8);
    }

    #[test]
    fn preserves_plus_uniform_offset_across_loop_and_sgpr_add() {
        let asm = r#"
            v_lshlrev_b32 v1, 2, v0
            v_add_u32 v2, s10, v1
            .Lloop:
            ds_read_b32 v3, v2 offset:64
            v_add_u32 v2, s12, v2
            s_sub_u32 s8, s8, 1
            s_cmp_lg_u32 s8, 0
            s_cbranch_scc1 .Lloop
            s_endpgm
        "#;
        let f = flow(asm).unwrap();
        let rep = analyze_flow_lds_conflicts(&f, Target::Gfx942);
        assert_eq!(rep.total_ds_ops, 1);
        assert_eq!(rep.analyzed_ds_ops, 1);
        assert_eq!(rep.max_way_conflict, 1);
        assert_eq!(rep.conflict_free_ops, 1);
    }

    #[test]
    fn loop_backedge_invalidates_provisional_lane_offsets() {
        let asm = r#"
            v_lshlrev_b32 v1, 3, v0
            ds_read_b32 v4, v1
            .Lloop:
            ds_read_b32 v3, v1
            v_lshlrev_b32 v1, 2, v0
            s_cbranch_scc1 .Lloop
            s_endpgm
        "#;
        let (report, per_op) =
            analyze_flow_lds_conflicts_with_ops(&flow(asm).unwrap(), Target::Gfx942);
        assert_eq!(report.unanalyzed_ds_ops, 1);
        assert_eq!(report.excess_cycles, 2);
        assert_eq!(&per_op[1..=2], &[2, 0]);
    }

    #[test]
    fn skips_lane_shuffle_ops() {
        let asm = r#"
            ds_bpermute_b32 v2, v1, v3
            ds_swizzle_b32 v4, v2 offset:0x041f
            s_endpgm
        "#;
        let f = flow(asm).unwrap();
        let rep = analyze_flow_lds_conflicts(&f, Target::Gfx942);
        assert_eq!(rep.total_ds_ops, 0);
        assert_eq!(rep.analyzed_ds_ops, 0);
    }
}
