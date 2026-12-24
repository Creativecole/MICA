mod alu_cdna;
mod alu_ext;
mod buf_fmt;
mod ds;
mod flat;
mod global;
mod matrix;
mod matrix_ext;
mod memory;
mod scalar_ext;
mod vector;
use super::{Report, KERNARG, PRIVATE_APERTURE, PRIVATE_APERTURE_HI, SHARED_APERTURE_HI};
use crate::bytecode::{
    BranchKind, FastOp, FastScalarDst, FastScalarSrc, FastVecSrc, MfmaShape, SCmpOp, SaluBinOp,
    ValuBinOp,
};
use crate::mem::MemSpace;
pub(super) use memory::PendingMemory;
use mica_isa::{asm::RegFile, ParsedInstruction, ParsedMod, ParsedOperand as Op};
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Word {
    Undefined,
    Pending(u32),
    PendingUnpublished(u32),
    Ready(u32),
    Unpublished(u32),
}
impl Word {
    fn read(self) -> Result<u32, String> {
        match self {
            Self::Ready(v) => Ok(v),
            Self::Pending(_) | Self::PendingUnpublished(_) => Err("read before s_waitcnt".into()),
            Self::Unpublished(byte) => Err(format!("unpublished LDS address {byte}")),
            Self::Undefined => Err("undefined register".into()),
        }
    }
    fn read_or_poison(self) -> Result<Result<u32, u32>, String> {
        match self {
            Self::Ready(v) => Ok(Ok(v)),
            Self::Unpublished(byte) => Ok(Err(byte)),
            Self::Pending(_) | Self::PendingUnpublished(_) => Err("read before s_waitcnt".into()),
            Self::Undefined => Err("undefined register".into()),
        }
    }
    fn write(&mut self, next: Self) -> Result<(), String> {
        if matches!(self, Self::Pending(_) | Self::PendingUnpublished(_)) {
            return Err("overwrite before s_waitcnt".into());
        }
        *self = next;
        Ok(())
    }
    fn retire(&mut self) {
        *self = match *self {
            Self::Pending(v) => Self::Ready(v),
            Self::PendingUnpublished(byte) => Self::Unpublished(byte),
            other => other,
        };
    }
}

#[derive(Clone, Copy)]
pub(super) enum LdsWord {
    Value(u32),
    Unpublished(u32),
}

fn reg(op: &Op, file: RegFile, width: u16) -> Result<usize, String> {
    if let Op::Reg {
        file: f,
        start,
        count,
    } = op
    {
        let limit = if file == RegFile::S { 102 } else { 256 };
        if *f == file && *count == width && *start <= limit - width {
            return Ok(*start as usize);
        }
    }
    Err(format!("invalid register {op:?}"))
}

#[derive(Default, Clone, Copy)]
pub(super) struct FpMode {
    pub(super) denorm: u8,
    pub(super) rounding: u8,
}

impl FpMode {
    fn input(self, v: f32) -> f32 {
        if self.denorm & 1 != 0 {
            v
        } else {
            flush(v)
        }
    }
    fn output(self, v: f32) -> f32 {
        if self.denorm & 2 != 0 {
            v
        } else {
            flush(v)
        }
    }
}

fn flush(v: f32) -> f32 {
    if v.is_subnormal() {
        0.0f32.copysign(v)
    } else {
        v
    }
}

const CANONICAL_NAN: u32 = 0xffc0_0000;

fn is_snan(v: f32) -> bool {
    v.is_nan() && (v.to_bits() & 0x0040_0000) == 0
}

fn quiet_nan(v: f32) -> u32 {
    v.to_bits() | 0x0040_0000
}

impl FpMode {
    // A binary32 product fits exactly in binary64. TwoSum recovers the
    // residual when a tiny addend is lost even at binary64 precision.
    fn round_sum(self, nearest: f32, a: f64, b: f64) -> u32 {
        if self.rounding == 0 || !a.is_finite() || !b.is_finite() {
            return self.output(nearest).to_bits();
        }
        let sum = a + b;
        if sum == 0.0 {
            let negative = if a.is_sign_negative() == b.is_sign_negative() {
                a.is_sign_negative()
            } else {
                self.rounding == 2
            };
            return u32::from(negative) << 31;
        }
        let delta = if f64::from(nearest) == sum {
            let part = sum - a;
            (a - (sum - part)) + (b - part)
        } else {
            sum - f64::from(nearest)
        };
        let toward_positive = match self.rounding {
            1 => true,
            2 => false,
            _ => sum < 0.0,
        };
        let rounded = if delta != 0.0 && (delta > 0.0) == toward_positive {
            let bits = nearest.to_bits();
            f32::from_bits(if nearest.is_sign_negative() == toward_positive {
                bits - 1
            } else {
                bits + 1
            })
        } else {
            nearest
        };
        self.output(rounded).to_bits()
    }
    fn add(self, x: f32, y: f32, subtract: bool) -> u32 {
        let b = if subtract { -y } else { y };
        let out = x + b;
        if out.is_nan() {
            self.f32_binop(x, y, out)
        } else {
            self.round_sum(out, x.into(), b.into())
        }
    }
    fn multiply(self, x: f32, y: f32) -> u32 {
        let out = x * y;
        if out.is_nan() {
            self.f32_binop(x, y, out)
        } else {
            let product = f64::from(x) * f64::from(y);
            self.round_sum(out, product, 0.0f64.copysign(product))
        }
    }
    fn f32_binop(self, x: f32, y: f32, out: f32) -> u32 {
        if !out.is_nan() {
            self.output(out).to_bits()
        } else if x.is_nan() {
            quiet_nan(x)
        } else if y.is_nan() {
            quiet_nan(y)
        } else {
            CANONICAL_NAN
        }
    }

    fn f32_fma(self, x: f32, y: f32, z: f32) -> u32 {
        let out = x.mul_add(y, z);
        if !out.is_nan() {
            self.round_sum(out, f64::from(x) * f64::from(y), z.into())
        } else if x.is_nan() {
            quiet_nan(x)
        } else if y.is_nan() {
            quiet_nan(y)
        } else if z.is_nan() {
            quiet_nan(z)
        } else {
            CANONICAL_NAN
        }
    }

    fn f32_minmax(self, x: f32, y: f32, is_max: bool) -> u32 {
        if is_snan(x) {
            quiet_nan(x)
        } else if is_snan(y) {
            quiet_nan(y)
        } else if x.is_nan() && y.is_nan() {
            quiet_nan(x)
        } else if x.is_nan() {
            self.output(y).to_bits()
        } else if y.is_nan() {
            self.output(x).to_bits()
        } else {
            self.output(if x == 0.0 && y == 0.0 {
                f32::from_bits(if is_max {
                    x.to_bits() & y.to_bits()
                } else {
                    x.to_bits() | y.to_bits()
                })
            } else if is_max {
                x.max(y)
            } else {
                x.min(y)
            })
            .to_bits()
        }
    }
}

enum VmOp {
    Load(std::ops::Range<usize>, u64, RegFile),
    AtomicLoad(std::ops::Range<usize>, u64, RegFile),
    Store,
    ToLds(Vec<(usize, LdsWord)>),
}

pub(super) struct Wave {
    pub(super) fp: FpMode,
    target: mica_isa::Target,
    a: Vec<[Word; 64]>,
    m0: Word,
    s: [Word; 102],
    v: Vec<[Word; 64]>,
    lanes: usize,
    pub(super) exec: u64,
    vcc: [Word; 2],
    scc: Option<bool>,
    gpr_idx: Option<(u8, u8)>,
    pub(super) pending: Option<memory::PendingMemory>,
    vm: VecDeque<VmOp>,
    ds_reads: VecDeque<(std::ops::Range<usize>, u64, RegFile)>,
    ds_writes: Vec<(usize, LdsWord)>,
    /// Flat per-word staging buffer replacing `BTreeMap` for O(1) LDS read/write.
    local_lds: Vec<Option<LdsWord>>,
    local_dirty: Vec<usize>,
    /// Per-lane private scratch memory (allocated when descriptor `private_bytes > 0`).
    scratch: Vec<Vec<u8>>,
    flat_scratch_base: u64,
    pub(super) mode_reg: u32,
    pub(super) status_reg: u32,
    pub(super) trapsts_reg: u32,
    pub(super) hw_id_reg: u32,
    pub(super) ticks: u64,
    pub(super) halted: bool,
    pub(super) fork_stack: Vec<(u64, Option<usize>)>,
    gpr_idx_mode: u8,
    dispatch_packet: [u8; 64],
    pub(super) hazards: mica_passes::hazards::DynamicHazards,
    pub(super) index: usize,
    pub(super) budget: usize,
}

impl Wave {
    #[cfg(test)]
    pub(super) fn new(
        target: mica_isa::Target,
        group: u32,
        y: Option<u32>,
        z: Option<u32>,
        base: usize,
        lanes: usize,
        agprs: usize,
    ) -> Self {
        Self::with_sizes(target, group, y, z, base, lanes, agprs, 256, 0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_sizes(
        target: mica_isa::Target,
        group: u32,
        y: Option<u32>,
        z: Option<u32>,
        base: usize,
        lanes: usize,
        agprs: usize,
        vgpr_slots: usize,
        lds_words: usize,
        private_bytes: usize,
    ) -> Self {
        let mut s = [Word::Undefined; 102];
        s[0] = Word::Ready(KERNARG as u32);
        s[1] = Word::Ready((KERNARG >> 32) as u32);
        s[2] = Word::Ready(group);
        if let Some(y) = y {
            s[3] = Word::Ready(y);
        }
        if let Some(z) = z {
            s[4] = Word::Ready(z);
        }
        let mut v = vec![[Word::Undefined; 64]; vgpr_slots.clamp(1, 256)];
        for (lane, value) in v[0].iter_mut().take(lanes).enumerate() {
            *value = Word::Ready((base + lane) as u32);
        }
        Self {
            target,
            fp: FpMode::default(),
            s,
            v,
            a: vec![[Word::Undefined; 64]; agprs],
            m0: Word::Undefined,
            lanes,
            exec: u64::MAX >> (64 - lanes),
            vcc: [Word::Undefined; 2],
            scc: None,
            gpr_idx: None,
            pending: None,
            vm: VecDeque::new(),
            ds_reads: VecDeque::new(),
            ds_writes: Vec::new(),
            local_lds: vec![None; lds_words],
            local_dirty: Vec::new(),
            scratch: if private_bytes > 0 {
                vec![vec![0u8; private_bytes]; lanes]
            } else {
                Vec::new()
            },
            flat_scratch_base: PRIVATE_APERTURE,
            mode_reg: 0x0000_0030,
            status_reg: 0,
            trapsts_reg: 0,
            hw_id_reg: 0,
            ticks: 0,
            halted: false,
            fork_stack: Vec::new(),
            gpr_idx_mode: 0,
            dispatch_packet: [0u8; 64],
            hazards: Default::default(),
            index: 0,
            budget: 1_000_000,
        }
    }

    /// Initialize AMDHSA user SGPRs, system SGPRs, 2D/3D workitem IDs, and `HW_REG_MODE`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn configure_amdhsa(
        &mut self,
        rsrc2: u32,
        props: u16,
        wg_dims: (usize, usize, usize),
        group: (u32, u32, u32),
        groups: (u32, u32, u32),
        private_bytes: u32,
        rsrc1: u32,
    ) {
        // Clear any pre-populated legacy SGPRs so disabled AMDHSA slots remain Undefined.
        self.s.fill(Word::Undefined);
        // Build a minimal 64-byte HSA AQL dispatch packet for ENABLE_SGPR_DISPATCH_PTR.
        let mut pkt = [0u8; 64];
        pkt[4..6].copy_from_slice(&(wg_dims.0 as u16).to_le_bytes());
        pkt[6..8].copy_from_slice(&(wg_dims.1 as u16).to_le_bytes());
        pkt[8..10].copy_from_slice(&(wg_dims.2 as u16).to_le_bytes());
        pkt[12..16].copy_from_slice(&(groups.0.saturating_mul(wg_dims.0 as u32)).to_le_bytes());
        pkt[16..20].copy_from_slice(&(groups.1.saturating_mul(wg_dims.1 as u32)).to_le_bytes());
        pkt[20..24].copy_from_slice(&(groups.2.saturating_mul(wg_dims.2 as u32)).to_le_bytes());
        pkt[24..28].copy_from_slice(&private_bytes.to_le_bytes());
        pkt[28..32]
            .copy_from_slice(&((self.local_lds.len() as u32).saturating_mul(4)).to_le_bytes());
        self.dispatch_packet = pkt;
        // 1. User SGPRs in exact AMDHSA spec order (s0..):
        let mut s_idx = 0usize;
        if (props & (1 << 0)) != 0 {
            // ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER (4 SGPRs)
            for _ in 0..4 {
                if s_idx < self.s.len() {
                    self.s[s_idx] = Word::Ready(0);
                    s_idx += 1;
                }
            }
        }
        if (props & (1 << 1)) != 0 {
            // ENABLE_SGPR_DISPATCH_PTR (2 SGPRs)
            if s_idx + 1 < self.s.len() {
                self.s[s_idx] = Word::Ready(crate::DISPATCH_PTR as u32);
                self.s[s_idx + 1] = Word::Ready((crate::DISPATCH_PTR >> 32) as u32);
                s_idx += 2;
            }
        }
        if (props & (1 << 2)) != 0 {
            // ENABLE_SGPR_QUEUE_PTR (2 SGPRs)
            if s_idx + 1 < self.s.len() {
                self.s[s_idx] = Word::Ready(0);
                self.s[s_idx + 1] = Word::Ready(0);
                s_idx += 2;
            }
        }
        if (props & (1 << 3)) != 0 {
            // ENABLE_SGPR_KERNARG_SEGMENT_PTR (2 SGPRs)
            if s_idx + 1 < self.s.len() {
                self.s[s_idx] = Word::Ready(KERNARG as u32);
                self.s[s_idx + 1] = Word::Ready((KERNARG >> 32) as u32);
                s_idx += 2;
            }
        }
        if (props & (1 << 4)) != 0 {
            // ENABLE_SGPR_DISPATCH_ID (2 SGPRs)
            if s_idx + 1 < self.s.len() {
                self.s[s_idx] = Word::Ready(0);
                self.s[s_idx + 1] = Word::Ready(0);
                s_idx += 2;
            }
        }
        if (props & (1 << 5)) != 0 {
            // ENABLE_SGPR_FLAT_SCRATCH_INIT (2 SGPRs, legacy)
            if s_idx + 1 < self.s.len() {
                self.s[s_idx] = Word::Ready(PRIVATE_APERTURE as u32);
                self.s[s_idx + 1] = Word::Ready((PRIVATE_APERTURE >> 32) as u32);
                s_idx += 2;
            }
        }
        if (props & (1 << 6)) != 0 && s_idx < self.s.len() {
            // ENABLE_SGPR_PRIVATE_SEGMENT_SIZE (1 SGPR)
            self.s[s_idx] = Word::Ready(private_bytes);
            s_idx += 1;
        }
        // Align system SGPR start to USER_SGPR_COUNT if greater.
        let user_cnt = ((rsrc2 >> 1) & 0x1f) as usize;
        if user_cnt > s_idx {
            s_idx = user_cnt;
        }
        if (rsrc2 & (1 << 7)) != 0 && s_idx < self.s.len() {
            self.s[s_idx] = Word::Ready(group.0);
            s_idx += 1;
        }
        if (rsrc2 & (1 << 8)) != 0 && s_idx < self.s.len() {
            self.s[s_idx] = Word::Ready(group.1);
            s_idx += 1;
        }
        if (rsrc2 & (1 << 9)) != 0 && s_idx < self.s.len() {
            self.s[s_idx] = Word::Ready(group.2);
            s_idx += 1;
        }
        if (rsrc2 & (1 << 10)) != 0 && s_idx < self.s.len() {
            // WORKGROUP_INFO: waves_in_wg in [5:0]
            self.s[s_idx] = Word::Ready((wg_dims.0 * wg_dims.1 * wg_dims.2).div_ceil(64) as u32);
        }

        // 2. Workitem IDs (ENABLE_VGPR_WORKITEM_ID in rsrc2[12:11]).
        let tid_mode = (rsrc2 >> 11) & 3;
        if tid_mode >= 1 && self.v.len() >= 2 {
            let (wx, wy, _) = wg_dims;
            let base = match self.v[0][0] {
                Word::Ready(b) => b as usize,
                _ => 0,
            };
            for lane in 0..self.lanes {
                let flat = base + lane;
                let tx = flat % wx.max(1);
                let rem = flat / wx.max(1);
                let ty = rem % wy.max(1);
                let tz = rem / wy.max(1);
                self.v[0][lane] = Word::Ready(tx as u32);
                self.v[1][lane] = Word::Ready(ty as u32);
                if tid_mode >= 2 && self.v.len() >= 3 {
                    self.v[2][lane] = Word::Ready(tz as u32);
                }
            }
        }

        // 3. Sync descriptor FP mode / IEEE / DX10_CLAMP / FP16_OVFL into HW_REG_MODE.
        // CDNA HW_REG_MODE: FP_ROUND_32=[1:0], FP_ROUND_16_64=[3:2], FP_DENORM_32=[5:4],
        // FP_DENORM_16_64=[7:6], DX10_CLAMP=8, IEEE=9, FP16_OVFL=23.
        let ieee = (rsrc1 >> 23) & 1;
        let dx10_clamp = (rsrc1 >> 21) & 1;
        let fp16_ovfl = (rsrc1 >> 26) & 1;
        let round_16_64 = (rsrc1 >> 16) & 3;
        let denorm_16_64 = (rsrc1 >> 18) & 3;
        self.mode_reg = (round_16_64 << 2)
            | (denorm_16_64 << 6)
            | (dx10_clamp << 8)
            | (ieee << 9)
            | (fp16_ovfl << 23);
        self.sync_mode_from_fp();
    }

    #[inline]
    pub(super) fn write_local(&mut self, index: usize, word: LdsWord) {
        if index >= self.local_lds.len() {
            self.local_lds.resize(index + 1, None);
        }
        if self.local_lds[index].is_none() {
            self.local_dirty.push(index);
        }
        self.local_lds[index] = Some(word);
    }

    #[inline]
    fn read_local(&self, index: usize) -> Option<LdsWord> {
        self.local_lds.get(index).copied().flatten()
    }

    pub(super) fn snapshot(&self, lane: usize) -> Vec<Word> {
        self.s
            .iter()
            .copied()
            .chain(self.v.iter().chain(&self.a).map(|r| r[lane]))
            .chain([self.m0])
            .collect()
    }

    pub(super) fn finish_event(&self, before: Vec<Word>, event: &mut super::trace::Event) {
        event.scc = self.scc;
        event.exec = format!("0x{:016x}", self.exec);
        event.vcc = match self.vcc {
            [Word::Ready(lo), Word::Ready(hi)] => {
                Some(format!("0x{:016x}", u64::from(lo) | (u64::from(hi) << 32)))
            }
            _ => None,
        };
        event.vm_pending = self.vm.len();
        for (i, (old, new)) in before
            .into_iter()
            .zip(self.snapshot(event.lane))
            .enumerate()
        {
            if old == new {
                continue;
            }
            let name = if i < self.s.len() {
                format!("s{i}")
            } else if i < self.s.len() + self.v.len() {
                format!("v{}", i - self.s.len())
            } else if i < self.s.len() + self.v.len() + self.a.len() {
                format!("a{}", i - self.s.len() - self.v.len())
            } else {
                "m0".to_owned()
            };
            let pair = match new {
                Word::Ready(v) => ("ready", v),
                Word::Pending(v) | Word::PendingUnpublished(v) => ("pending", v),
                Word::Unpublished(v) => ("unpublished", v),
                Word::Undefined => continue,
            };
            event.changes.insert(name, pair);
        }
    }

    pub(super) fn scalar(&self, op: &Op) -> Result<u32, String> {
        match op {
            Op::Int(x) => Ok(*x as u32),
            Op::Float(x) => x
                .parse::<f32>()
                .map(f32::to_bits)
                .map_err(|e| e.to_string()),
            Op::Named(n) if n == "vcc_lo" => self.vcc[0].read(),
            Op::Named(n) if n == "vcc_hi" => self.vcc[1].read(),
            Op::Named(n) if n == "exec_lo" => Ok(self.exec as u32),
            Op::Named(n) if n == "exec_hi" => Ok((self.exec >> 32) as u32),
            Op::Named(n) if n == "flat_scratch_lo" => Ok(self.flat_scratch_base as u32),
            Op::Named(n) if n == "flat_scratch_hi" => Ok((self.flat_scratch_base >> 32) as u32),
            Op::Named(n) if matches!(n.as_str(), "shared_base" | "src_shared_base") => {
                Ok(SHARED_APERTURE_HI)
            }
            Op::Named(n) if matches!(n.as_str(), "private_base" | "src_private_base") => {
                Ok(PRIVATE_APERTURE_HI)
            }
            Op::Named(n) if n == "m0" => self.m0.read(),
            Op::Named(n) if n == "scc" => Ok(u32::from(self.scc.ok_or("undefined SCC")?)),
            _ => self.s[reg(op, RegFile::S, 1)?].read(),
        }
    }

    fn value(&self, op: &Op, lane: usize) -> Result<u32, String> {
        match op {
            Op::Reg {
                file: RegFile::V, ..
            } => self.v[reg(op, RegFile::V, 1)?][lane].read(),
            Op::Float(x) => x
                .parse::<f32>()
                .map(f32::to_bits)
                .map_err(|e| e.to_string()),
            _ => self.scalar(op),
        }
    }

    fn value_or_poison(&self, op: &Op, lane: usize) -> Result<Result<u32, u32>, String> {
        match op {
            Op::Reg {
                file: RegFile::V, ..
            } => self.v[reg(op, RegFile::V, 1)?][lane].read_or_poison(),
            _ => self.value(op, lane).map(Ok),
        }
    }

    fn f32_src(&self, i: &ParsedInstruction, idx: usize, lane: usize) -> Result<f32, String> {
        let mut v = self
            .fp
            .input(f32::from_bits(self.value(&i.operands[idx], lane)?));
        if i.op_abs & (1 << idx) != 0 {
            v = v.abs();
        }
        if i.op_neg & (1 << idx) != 0 {
            v = -v;
        }
        Ok(v)
    }

    fn pair(&self, r: usize) -> Result<u64, String> {
        Ok(u64::from(self.s[r].read()?) | (u64::from(self.s[r + 1].read()?) << 32))
    }

    fn vector_range(&self, operand: &Op, width: u16) -> Result<(RegFile, usize), String> {
        if matches!(
            operand,
            Op::Reg {
                file: RegFile::A,
                ..
            }
        ) {
            Ok((RegFile::A, self.acc_index(operand, width)?))
        } else {
            Ok((RegFile::V, reg(operand, RegFile::V, width)?))
        }
    }

    fn vectors(&mut self, file: RegFile) -> &mut [[Word; 64]] {
        if file == RegFile::A {
            &mut self.a
        } else {
            &mut self.v
        }
    }

    // Waits retire the lanes active at issue, even after EXEC changes.
    fn retire(&mut self, range: std::ops::Range<usize>, mask: u64, file: RegFile) {
        for values in &mut self.vectors(file)[range] {
            for (lane, word) in values.iter_mut().enumerate() {
                if mask & (1 << lane) != 0 {
                    word.retire()
                }
            }
        }
    }

    fn buffer(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        lds_words: usize,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        if let Some(kind) = op.strip_prefix("buffer_atomic_") {
            return self.buffer_atomic(kind, i, buffers, report);
        }
        let (load, width, elem_bytes, signed, keep_d16, write_hi16) = match op {
            "buffer_load_dword" => (true, 1, 4, false, false, false),
            "buffer_load_dwordx2" => (true, 2, 4, false, false, false),
            "buffer_load_dwordx3" => (true, 3, 4, false, false, false),
            "buffer_load_dwordx4" => (true, 4, 4, false, false, false),
            "buffer_load_short_d16" => (true, 1, 2, false, true, false),
            "buffer_load_short_d16_hi" => (true, 1, 2, false, true, true),
            "buffer_load_ubyte_d16" => (true, 1, 1, false, true, false),
            "buffer_load_ubyte_d16_hi" => (true, 1, 1, false, true, true),
            "buffer_load_sbyte_d16" => (true, 1, 1, true, true, false),
            "buffer_load_sbyte_d16_hi" => (true, 1, 1, true, true, true),
            "buffer_load_ushort" => (true, 1, 2, false, false, false),
            "buffer_load_sshort" => (true, 1, 2, true, false, false),
            "buffer_load_ubyte" => (true, 1, 1, false, false, false),
            "buffer_load_sbyte" => (true, 1, 1, true, false, false),
            "buffer_store_dword" => (false, 1, 4, false, false, false),
            "buffer_store_dwordx2" => (false, 2, 4, false, false, false),
            "buffer_store_dwordx3" => (false, 3, 4, false, false, false),
            "buffer_store_dwordx4" => (false, 4, 4, false, false, false),
            "buffer_store_short" => (false, 1, 2, false, false, false),
            "buffer_store_short_d16_hi" => (false, 1, 2, false, false, true),
            "buffer_store_byte" => (false, 1, 1, false, false, false),
            "buffer_store_byte_d16_hi" => (false, 1, 1, false, false, true),
            _ => return Err("unsupported MUBUF instruction".into()),
        };
        let keep_hi16 = keep_d16;
        let _ = write_hi16;
        let dma = i.has_lds_mod();
        if dma && op != "buffer_load_dword" {
            return Err("unsupported VM-to-LDS instruction".into());
        }
        let (data, voff, rsrc, soff) = match (dma, i.operands.as_slice()) {
            (false, [d, v, r, s]) => (Some(self.vector_range(d, width)?), v, r, s),
            (true, [v, r, s]) if load => (None, v, r, s),
            _ => return Err("invalid MUBUF operands".into()),
        };
        if !i.mods.contains(&ParsedMod::Flag("offen".into()))
            || !i.mods.iter().all(|m| match m {
                ParsedMod::Flag(f) => matches!(
                    f.as_str(),
                    "offen" | "nt" | "lds" | "sc0" | "sc1" | "glc" | "slc"
                ),
                ParsedMod::KeyValue { key, .. } => key == "offset",
                _ => false,
            })
        {
            return Err("unsupported MUBUF modifiers".into());
        }
        let r = reg(rsrc, RegFile::S, 4)?;
        let voff = reg(voff, RegFile::V, 1)?;
        let scalar = self.scalar(soff)?;
        let imm = u32::try_from(i.offset_mod().unwrap_or(0)).map_err(|_| "invalid offset")?;
        self.buffer_raw_ext2(
            load, width, elem_bytes, signed, keep_hi16, write_hi16, dma, data, voff, r, scalar,
            imm, lds_words, buffers, report,
        )
    }

    fn buffer_atomic(
        &mut self,
        kind: &str,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let (is_64, data_dw, vdst_dw) = global::atomic_shape(kind)?;
        let [data_op, voff_op, rsrc_op, soff_op] = i.operands.as_slice() else {
            return Err("invalid MUBUF atomic operands".into());
        };
        if !i.mods.contains(&ParsedMod::Flag("offen".into())) {
            return Err("unsupported MUBUF atomic modifiers".into());
        }
        let use_rtn = global::has_atomic_return_flag(i);
        let (df, d) = self.vector_range(data_op, data_dw)?;
        let voff = reg(voff_op, RegFile::V, 1)?;
        let r = reg(rsrc_op, RegFile::S, 4)?;
        let scalar = self.scalar(soff_op)?;
        let imm = u32::try_from(i.offset_mod().unwrap_or(0)).map_err(|_| "invalid offset")?;
        let base_lo = self.s[r].read()?;
        let base_hi = self.s[r + 1].read()?;
        let size = self.s[r + 2].read()?;
        if self.s[r + 3].read()? != 0x20000 || base_hi >> 30 != 0 {
            return Err("unsupported MUBUF descriptor".into());
        }
        let index = u64::from(base_hi & 0xffff)
            .checked_sub(2)
            .ok_or("invalid buffer pointer")? as usize;
        if buffers.buf_len(index).is_none() {
            return Err("unmapped buffer".into());
        }
        self.begin_store();
        let bytes = if is_64 { 8u32 } else { 4u32 };
        for lane in self.active() {
            let off = self.v[voff][lane]
                .read()?
                .checked_add(imm)
                .and_then(|n| n.checked_add(scalar))
                .ok_or("offset overflow")?;
            if off >= size {
                report.suppressed += 1;
                if use_rtn {
                    for j in 0..usize::from(vdst_dw) {
                        self.vectors(df)[d + j][lane].write(Word::Pending(0))?;
                    }
                }
                continue;
            }
            let addr = (base_lo as usize) + off as usize;
            if size - off < bytes || addr % bytes as usize != 0 {
                return Err(format!("lane {lane}: partial or unaligned atomic"));
            }
            if is_64 {
                let lo = buffers.read_u32(index, addr).ok_or("buffer atomic OOB")?;
                let hi = buffers
                    .read_u32(index, addr + 4)
                    .ok_or("buffer atomic OOB")?;
                let lo = self
                    .pending
                    .as_ref()
                    .map_or(lo, |pm| pm.read_u32_overlay(index, addr, lo));
                let hi = self
                    .pending
                    .as_ref()
                    .map_or(hi, |pm| pm.read_u32_overlay(index, addr + 4, hi));
                let old = u64::from(lo) | (u64::from(hi) << 32);
                let d0 = u64::from(self.vectors(df)[d][lane].read()?)
                    | (u64::from(self.vectors(df)[d + 1][lane].read()?) << 32);
                let d1 = if data_dw == 4 {
                    u64::from(self.vectors(df)[d + 2][lane].read()?)
                        | (u64::from(self.vectors(df)[d + 3][lane].read()?) << 32)
                } else {
                    0
                };
                let next = global::apply_atomic_u64(kind, old, d0, d1)?;
                self.store_direct(index, addr, next as u32, 4, buffers)?;
                self.store_direct(index, addr + 4, (next >> 32) as u32, 4, buffers)?;
                if use_rtn {
                    self.vectors(df)[d][lane].write(Word::Pending(old as u32))?;
                    self.vectors(df)[d + 1][lane].write(Word::Pending((old >> 32) as u32))?;
                }
                report.stores += 2;
            } else {
                let old = buffers.read_u32(index, addr).ok_or("buffer atomic OOB")?;
                let old = self
                    .pending
                    .as_ref()
                    .map_or(old, |pm| pm.read_u32_overlay(index, addr, old));
                let d0 = self.vectors(df)[d][lane].read()?;
                let d1 = if data_dw == 2 {
                    self.vectors(df)[d + 1][lane].read()?
                } else {
                    0
                };
                let next = global::apply_atomic_u32(kind, old, d0, d1, self.fp)?;
                self.store_direct(index, addr, next, 4, buffers)?;
                if use_rtn {
                    self.vectors(df)[d][lane].write(Word::Pending(old))?;
                }
                report.stores += 1;
            }
        }
        self.vm.push_back(if use_rtn {
            VmOp::AtomicLoad(d..d + usize::from(vdst_dw), self.exec, df)
        } else {
            VmOp::Store
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn buffer_raw(
        &mut self,
        load: bool,
        width: u16,
        elem_bytes: usize,
        dma: bool,
        data: Option<(RegFile, usize)>,
        voff: usize,
        r: usize,
        scalar: u32,
        imm: u32,
        lds_words: usize,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        self.buffer_raw_ext(
            load,
            width,
            elem_bytes,
            false,
            elem_bytes == 2,
            dma,
            data,
            voff,
            r,
            scalar,
            imm,
            lds_words,
            buffers,
            report,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn buffer_raw_ext(
        &mut self,
        load: bool,
        width: u16,
        elem_bytes: usize,
        signed: bool,
        keep_hi16: bool,
        dma: bool,
        data: Option<(RegFile, usize)>,
        voff: usize,
        r: usize,
        scalar: u32,
        imm: u32,
        lds_words: usize,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        self.buffer_raw_ext2(
            load, width, elem_bytes, signed, keep_hi16, false, dma, data, voff, r, scalar, imm,
            lds_words, buffers, report,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn buffer_raw_ext2(
        &mut self,
        load: bool,
        width: u16,
        elem_bytes: usize,
        signed: bool,
        keep_hi16: bool,
        write_hi16: bool,
        dma: bool,
        data: Option<(RegFile, usize)>,
        voff: usize,
        r: usize,
        scalar: u32,
        imm: u32,
        lds_words: usize,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        if !load {
            self.begin_store();
        }
        let base_lo = self.s[r].read()?;
        let base_hi = self.s[r + 1].read()?;
        let size = self.s[r + 2].read()?;
        if self.s[r + 3].read()? != 0x20000 || base_hi >> 30 != 0 {
            return Err("unsupported MUBUF descriptor".into());
        }
        // Hardware ignores V# stride bits [29:16] when idxen=0.
        let index = u64::from(base_hi & 0xffff)
            .checked_sub(2)
            .ok_or("invalid buffer pointer")?;
        if buffers.buf_len(index as usize).is_none() {
            return Err("unmapped buffer".into());
        }
        let mut writes = Vec::new();
        let mut start = 0;
        if dma {
            if imm != 0 {
                return Err("unsupported immediate on VM-to-LDS".into());
            }
            let byte = self.m0.read()? as usize;
            start = byte / 4;
            if byte % 4 != 0 || start + self.lanes > lds_words {
                return Err(format!("invalid M0 LDS destination {byte}"));
            }
            writes.reserve(self.lanes);
        }
        for lane in self.active() {
            let off = self.v[voff][lane]
                .read()?
                .checked_add(imm)
                .and_then(|n| n.checked_add(scalar))
                .ok_or("offset overflow")?;
            if let Some(event) = report.event() {
                if event.lane == lane {
                    event.global = Some(super::trace::Global {
                        buffer: index,
                        byte_offset: u64::from(base_lo) + u64::from(off),
                        suppressed: off >= size,
                    });
                }
            }
            if elem_bytes == 1 || elem_bytes == 2 {
                let (file, d) = data.expect("sub-dword MUBUF has data VGPR");
                let old_word = self.vectors(file)[d][lane];
                let old_keep = if load && keep_hi16 {
                    match old_word {
                        Word::Ready(old) => old,
                        _ => 0,
                    }
                } else {
                    0
                };
                if off >= size {
                    report.suppressed += 1;
                    if load {
                        let fill = if keep_hi16 {
                            if write_hi16 {
                                old_keep & 0x0000_ffff
                            } else {
                                old_keep & 0xffff_0000
                            }
                        } else {
                            0
                        };
                        self.vectors(file)[d][lane].write(Word::Pending(fill))?;
                    }
                    continue;
                }
                let addr = (base_lo as usize) + off as usize;
                if off as usize + elem_bytes > size as usize || addr % elem_bytes != 0 {
                    return Err(format!("lane {lane}: partial or unaligned sub-dword"));
                }
                if load {
                    let raw = buffers
                        .read_bytes(index as usize, addr, elem_bytes)
                        .ok_or_else(|| {
                            format!("lane {lane}: buffer {index} out of bounds at {addr}")
                        })?;
                    let merged = global::decode_subdword_load(
                        &raw, elem_bytes, signed, keep_hi16, write_hi16, old_word,
                    );
                    self.vectors(file)[d][lane].write(Word::Pending(merged))?;
                    report.loads += 1;
                } else {
                    if !buffers.can_access(index as usize, addr, elem_bytes) {
                        return Err(format!(
                            "lane {lane}: buffer {index} out of bounds at {addr}"
                        ));
                    }
                    let mut bits = self.vectors(file)[d][lane].read()?;
                    if write_hi16 {
                        bits >>= 16;
                    }
                    self.store_direct(index as usize, addr, bits, elem_bytes, buffers)?;
                    report.stores += 1;
                }
                continue;
            }
            for j in 0..usize::from(width) {
                let cur = off.checked_add(4 * j as u32).ok_or("offset overflow")?;
                if cur >= size {
                    report.suppressed += 1;
                    if dma {
                        writes.push((start + lane, LdsWord::Value(0)))
                    } else if let Some((file, d)) = data.filter(|_| load) {
                        self.vectors(file)[d + j][lane].write(Word::Pending(0))?;
                    }
                    continue;
                }
                let addr = (base_lo as usize) + cur as usize;
                if size - cur < 4 || addr % 4 != 0 {
                    return Err(format!("lane {lane}: partial or unaligned dword"));
                }
                if load {
                    let bits = buffers.read_u32(index as usize, addr).ok_or_else(|| {
                        format!("lane {lane}: buffer {index} out of bounds at {addr}")
                    })?;
                    if let Some((file, d)) = data {
                        self.vectors(file)[d + j][lane].write(Word::Pending(bits))?
                    } else {
                        writes.push((start + lane, LdsWord::Value(bits)))
                    }
                    report.loads += 1;
                } else if let Some((file, d)) = data {
                    if !buffers.can_access(index as usize, addr, 4) {
                        return Err(format!(
                            "lane {lane}: buffer {index} out of bounds at {addr}"
                        ));
                    }
                    let bits = self.vectors(file)[d + j][lane].read()?;
                    self.store_direct(index as usize, addr, bits, 4, buffers)?;
                    report.stores += 1;
                }
            }
        }
        if dma {
            for &(index, _) in &writes {
                self.check_dma(index)?;
            }
            if let Some(mem) = &mut self.pending {
                mem.record_dma_writes(&writes);
            }
            let offsets: [u32; 64] = std::array::from_fn(|l| ((start + l) * 4) as u32);
            report.record_lds(
                "buffer_load_dword_lds",
                &offsets[..self.lanes],
                1,
                self.exec,
            );
        }
        self.vm.push_back(match data {
            None => VmOp::ToLds(writes),
            Some((file, d)) if load => VmOp::Load(d..d + usize::from(width), self.exec, file),
            Some(_) => VmOp::Store,
        });
        Ok(())
    }

    pub(super) fn publish(&mut self, lds: &mut [Option<u32>]) {
        for index in self.local_dirty.drain(..) {
            if let Some(value) = self.local_lds[index].take() {
                lds[index] = match value {
                    LdsWord::Value(v) => Some(v),
                    LdsWord::Unpublished(_) => None,
                };
            }
        }
    }

    pub(super) fn take_local_publishes(&mut self) -> Vec<(usize, LdsWord)> {
        let mut out = Vec::with_capacity(self.local_dirty.len());
        for index in self.local_dirty.drain(..) {
            if let Some(value) = self.local_lds[index].take() {
                out.push((index, value));
            }
        }
        out
    }

    fn ds2(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        use RegFile::V;
        let mut off0 = 0u32;
        let mut off1 = 0u32;
        let parse_off = |raw: &str, name: &str| -> Result<u32, String> {
            let v = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
                u8::from_str_radix(hex, 16)
            } else {
                raw.parse::<u8>()
            }
            .map_err(|_| format!("invalid DS {name}"))?;
            Ok(u32::from(v))
        };
        for m in &i.mods {
            match m {
                ParsedMod::KeyValue { key, value } if key == "offset0" => {
                    off0 = parse_off(value, "offset0")?;
                }
                ParsedMod::KeyValue { key, value } if key == "offset1" => {
                    off1 = parse_off(value, "offset1")?;
                }
                _ => return Err("unsupported DS2 modifiers".into()),
            }
        }
        let width = if op.ends_with("_b64") { 2usize } else { 1usize };
        let align = (width as u32) * 4;
        let stride = if op.contains("2st64_") {
            align * 64
        } else {
            align
        };
        let (is_read, addr_op, dst_op, data_ops) = match (op, i.operands.as_slice()) {
            ("ds_read2_b32" | "ds_read2_b64" | "ds_read2st64_b32" | "ds_read2st64_b64", [d, a]) => {
                (true, a, Some(d), None)
            }
            (
                "ds_write2_b32" | "ds_write2_b64" | "ds_write2st64_b32" | "ds_write2st64_b64",
                [a, s0, s1],
            ) => (false, a, None, Some((s0, s1))),
            _ => return Err("unsupported DS2 instruction".into()),
        };
        let addr = reg(addr_op, V, 1)?;
        let srcs = match data_ops {
            Some((s0, s1)) => {
                let p0 = self.vector_range(s0, width as u16)?;
                let p1 = self.vector_range(s1, width as u16)?;
                if p0.0 != p1.0 {
                    return Err("DS2 data0 and data1 must use the same register file".into());
                }
                Some((p0, p1))
            }
            None => None,
        };
        if is_read {
            if let Some(mem) = &mut self.pending {
                mem.begin_read();
            }
        }
        let mut offsets0 = [0u32; 64];
        let mut offsets1 = [0u32; 64];
        let mut result = [[LdsWord::Value(0); 4]; 64];
        let mut staged_writes: Vec<(usize, LdsWord)> = Vec::new();
        for lane in self.active() {
            let base = self.v[addr][lane].read()?;
            let b0 = base.wrapping_add(off0.wrapping_mul(stride));
            let b1 = base.wrapping_add(off1.wrapping_mul(stride));
            offsets0[lane] = b0;
            offsets1[lane] = b1;
            let idx0 = (b0 / 4) as usize;
            let idx1 = (b1 / 4) as usize;
            if b0 % align != 0 || idx0 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b0}"));
            }
            if b1 % align != 0 || idx1 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b1}"));
            }
            self.check_ds(idx0, width)?;
            self.check_ds(idx1, width)?;
            if let Some(((f0, s0), (f1, s1))) = srcs {
                for j in 0..width {
                    let w0 = match self.vectors(f0)[s0 + j][lane].read_or_poison()? {
                        Ok(v) => LdsWord::Value(v),
                        Err(orig) => LdsWord::Unpublished(orig),
                    };
                    staged_writes.push((idx0 + j, w0));
                }
                for j in 0..width {
                    let w1 = match self.vectors(f1)[s1 + j][lane].read_or_poison()? {
                        Ok(v) => LdsWord::Value(v),
                        Err(orig) => LdsWord::Unpublished(orig),
                    };
                    staged_writes.push((idx1 + j, w1));
                }
            } else {
                for (slot, (idx, byte)) in [(0, (idx0, b0)), (width, (idx1, b1))] {
                    for j in 0..width {
                        if let Some(mem) = &mut self.pending {
                            mem.read(idx + j);
                        }
                        result[lane][slot + j] = match self.read_local(idx + j) {
                            Some(w) => w,
                            None => match lds[idx + j] {
                                Some(v) => LdsWord::Value(v),
                                None => LdsWord::Unpublished(byte + (j as u32) * 4),
                            },
                        };
                    }
                }
            }
        }
        if let Some(mem) = &mut self.pending {
            for &(idx, _) in &staged_writes {
                mem.record_ds_write(idx);
            }
        }
        self.ds_writes.extend(staged_writes);
        report.record_lds2(
            op,
            &offsets0[..self.lanes],
            &offsets1[..self.lanes],
            width,
            self.exec,
        );
        if let Some(d) = dst_op {
            let (file, d) = self.vector_range(d, (width * 2) as u16)?;
            for lane in self.active() {
                for (j, &word) in result[lane].iter().enumerate().take(width * 2) {
                    let pending = match word {
                        LdsWord::Value(bits) => Word::Pending(bits),
                        LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                    };
                    self.vectors(file)[d + j][lane].write(pending)?;
                }
            }
            self.ds_reads.push_back((d..d + width * 2, self.exec, file));
        }
        Ok(())
    }

    pub(super) fn taken(&self, op: &str) -> Result<bool, String> {
        match op {
            "s_branch" => Ok(true),
            "s_cbranch_execz" | "s_cbranch_execnz" => {
                Ok((self.exec == 0) == (op == "s_cbranch_execz"))
            }
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                Ok((self.read_vcc()? == 0) == (op == "s_cbranch_vccz"))
            }
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                Ok(self.scc.ok_or("undefined SCC")? == (op == "s_cbranch_scc1"))
            }
            "s_cbranch_cdbgsys"
            | "s_cbranch_cdbgsys_and_user"
            | "s_cbranch_cdbgsys_or_user"
            | "s_cbranch_cdbguser" => Ok(false),
            _ => Err("unsupported branch".into()),
        }
    }

    #[inline]
    fn read_scalar_fast(&self, src: FastScalarSrc) -> Result<u32, String> {
        match src {
            FastScalarSrc::Sgpr(r) => self.s[r as usize].read(),
            FastScalarSrc::Imm(v) => Ok(v),
            FastScalarSrc::M0 => self.m0.read(),
            FastScalarSrc::VccLo => self.vcc[0].read(),
            FastScalarSrc::VccHi => self.vcc[1].read(),
            FastScalarSrc::ExecLo => Ok(self.exec as u32),
            FastScalarSrc::ExecHi => Ok((self.exec >> 32) as u32),
            FastScalarSrc::Scc => Ok(u32::from(self.scc.ok_or("undefined SCC")?)),
        }
    }

    #[inline]
    fn write_scalar_fast(&mut self, dst: FastScalarDst, x: u32) -> Result<(), String> {
        match dst {
            FastScalarDst::Sgpr(r) => self.s[r as usize].write(Word::Ready(x)),
            FastScalarDst::M0 => self.m0.write(Word::Ready(x)),
            FastScalarDst::VccLo => self.vcc[0].write(Word::Ready(x)),
            FastScalarDst::VccHi => self.vcc[1].write(Word::Ready(x)),
            FastScalarDst::ExecLo => {
                self.exec = (self.exec & 0xffff_ffff_0000_0000) | u64::from(x);
                Ok(())
            }
            FastScalarDst::ExecHi => {
                self.exec = (self.exec & 0xffff_ffff) | (u64::from(x) << 32);
                Ok(())
            }
        }
    }

    #[inline]
    fn read_vec_fast(&self, src: FastVecSrc, lane: usize) -> Result<u32, String> {
        match src {
            FastVecSrc::Vgpr(r) => self.v[r as usize][lane].read(),
            FastVecSrc::Sgpr(r) => self.s[r as usize].read(),
            FastVecSrc::Imm(v) => Ok(v),
            FastVecSrc::M0 => self.m0.read(),
            FastVecSrc::VccLo => self.vcc[0].read(),
            FastVecSrc::VccHi => self.vcc[1].read(),
            FastVecSrc::ExecLo => Ok(self.exec as u32),
            FastVecSrc::ExecHi => Ok((self.exec >> 32) as u32),
            FastVecSrc::Scc => Ok(u32::from(self.scc.ok_or("undefined SCC")?)),
        }
    }

    #[inline]
    fn read_vec_or_poison_fast(
        &self,
        src: FastVecSrc,
        lane: usize,
    ) -> Result<Result<u32, u32>, String> {
        match src {
            FastVecSrc::Vgpr(r) => self.v[r as usize][lane].read_or_poison(),
            _ => self.read_vec_fast(src, lane).map(Ok),
        }
    }

    #[inline]
    fn exec_waitcnt(
        &mut self,
        vm: Option<u8>,
        lgkm: Option<u8>,
        exp: Option<u8>,
        buffers: &mut MemSpace<'_>,
    ) -> Result<(), String> {
        if matches!(exp, Some(n) if n > 0) {
            return Err("unsupported export wait".into());
        }
        if let Some(n) = lgkm {
            if n == 0 {
                self.s.iter_mut().for_each(Word::retire);
                if let Some(mem) = &mut self.pending {
                    mem.clear_ds_writes(&self.ds_writes);
                }
                let drained = std::mem::take(&mut self.ds_writes);
                for (idx, word) in drained {
                    self.write_local(idx, word);
                }
            } else if !self.ds_writes.is_empty()
                || self
                    .s
                    .iter()
                    .any(|w| matches!(w, Word::Pending(_) | Word::PendingUnpublished(_)))
            {
                return Err("partial LGKM wait requires DS reads only".into());
            }
            if let Some(mem) = &mut self.pending {
                mem.retire_lgkm(n as usize);
            }
            while self.ds_reads.len() > usize::from(n) {
                if let Some((range, mask, file)) = self.ds_reads.pop_front() {
                    self.retire(range, mask, file)
                }
            }
        }
        if let Some(n) = vm {
            self.retire_vm(n as usize, buffers);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ds_read_raw(
        &mut self,
        width: usize,
        dst_file: RegFile,
        dst: usize,
        addr: usize,
        offset: u32,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        if dst_file == RegFile::A && dst + width > self.a.len() {
            return Err("AGPR outside descriptor allocation".into());
        }
        let mut offsets = [0u32; 64];
        let mut result = [[LdsWord::Value(0); 4]; 64];
        if let Some(mem) = &mut self.pending {
            mem.begin_read();
        }
        for lane in self.active() {
            let byte = self.v[addr][lane].read()?.wrapping_add(offset);
            offsets[lane] = byte;
            let index = (byte / 4) as usize;
            if byte % 4 != 0 || index + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {byte}"));
            }
            self.check_ds(index, width)?;
            let value = &mut result[lane];
            for (j, word) in value.iter_mut().take(width).enumerate() {
                if let Some(mem) = &mut self.pending {
                    mem.read(index + j);
                }
                *word = match self.read_local(index + j) {
                    Some(w) => w,
                    None => match lds[index + j] {
                        Some(v) => LdsWord::Value(v),
                        None => LdsWord::Unpublished(byte + (j as u32) * 4),
                    },
                };
            }
        }
        let op = match width {
            2 => "ds_read_b64",
            4 => "ds_read_b128",
            _ => "ds_read_b32",
        };
        report.record_lds(op, &offsets[..self.lanes], width, self.exec);
        for lane in self.active() {
            let words = &result[lane];
            for (j, &word) in words.iter().take(width).enumerate() {
                let pending = match word {
                    LdsWord::Value(bits) => Word::Pending(bits),
                    LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                };
                self.vectors(dst_file)[dst + j][lane].write(pending)?;
            }
        }
        self.ds_reads
            .push_back((dst..dst + width, self.exec, dst_file));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ds_write_raw(
        &mut self,
        width: usize,
        addr: usize,
        src_file: RegFile,
        src: usize,
        offset: u32,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        if src_file == RegFile::A && src + width > self.a.len() {
            return Err("AGPR outside descriptor allocation".into());
        }
        let mut offsets = [0u32; 64];
        for lane in self.active() {
            let byte = self.v[addr][lane].read()?.wrapping_add(offset);
            offsets[lane] = byte;
            let index = (byte / 4) as usize;
            if byte % 4 != 0 || index + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {byte}"));
            }
            self.check_ds(index, width)?;
            for j in 0..width {
                let val = match self.vectors(src_file)[src + j][lane].read_or_poison()? {
                    Ok(v) => LdsWord::Value(v),
                    Err(orig) => LdsWord::Unpublished(orig),
                };
                if let Some(mem) = &mut self.pending {
                    mem.record_ds_write(index + j);
                }
                self.ds_writes.push((index + j, val));
            }
        }
        let op = match width {
            2 => "ds_write_b64",
            4 => "ds_write_b128",
            _ => "ds_write_b32",
        };
        report.record_lds(op, &offsets[..self.lanes], width, self.exec);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ds_read2_raw(
        &mut self,
        width: usize,
        st64: bool,
        dst_file: RegFile,
        dst: usize,
        addr: usize,
        off0: u8,
        off1: u8,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        if dst_file == RegFile::A && dst + width * 2 > self.a.len() {
            return Err("AGPR outside descriptor allocation".into());
        }
        let align = (width as u32) * 4;
        let stride = if st64 { align * 64 } else { align };
        if let Some(mem) = &mut self.pending {
            mem.begin_read();
        }
        let mut offsets0 = [0u32; 64];
        let mut offsets1 = [0u32; 64];
        let mut result = [[LdsWord::Value(0); 4]; 64];
        for lane in self.active() {
            let base = self.v[addr][lane].read()?;
            let b0 = base.wrapping_add(u32::from(off0).wrapping_mul(stride));
            let b1 = base.wrapping_add(u32::from(off1).wrapping_mul(stride));
            offsets0[lane] = b0;
            offsets1[lane] = b1;
            let idx0 = (b0 / 4) as usize;
            let idx1 = (b1 / 4) as usize;
            if b0 % align != 0 || idx0 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b0}"));
            }
            if b1 % align != 0 || idx1 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b1}"));
            }
            self.check_ds(idx0, width)?;
            self.check_ds(idx1, width)?;
            for (slot, (idx, byte)) in [(0, (idx0, b0)), (width, (idx1, b1))] {
                for j in 0..width {
                    if let Some(mem) = &mut self.pending {
                        mem.read(idx + j);
                    }
                    result[lane][slot + j] = match self.read_local(idx + j) {
                        Some(w) => w,
                        None => match lds[idx + j] {
                            Some(v) => LdsWord::Value(v),
                            None => LdsWord::Unpublished(byte + (j as u32) * 4),
                        },
                    };
                }
            }
        }
        let op = match (st64, width) {
            (true, 2) => "ds_read2st64_b64",
            (true, _) => "ds_read2st64_b32",
            (false, 2) => "ds_read2_b64",
            (false, _) => "ds_read2_b32",
        };
        report.record_lds2(
            op,
            &offsets0[..self.lanes],
            &offsets1[..self.lanes],
            width,
            self.exec,
        );
        for lane in self.active() {
            for (j, &word) in result[lane].iter().enumerate().take(width * 2) {
                let pending = match word {
                    LdsWord::Value(bits) => Word::Pending(bits),
                    LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                };
                self.vectors(dst_file)[dst + j][lane].write(pending)?;
            }
        }
        self.ds_reads
            .push_back((dst..dst + width * 2, self.exec, dst_file));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ds_write2_raw(
        &mut self,
        width: usize,
        st64: bool,
        addr: usize,
        src0_file: RegFile,
        src0: usize,
        src1_file: RegFile,
        src1: usize,
        off0: u8,
        off1: u8,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        if src0_file == RegFile::A && src0 + width > self.a.len() {
            return Err("AGPR outside descriptor allocation".into());
        }
        if src1_file == RegFile::A && src1 + width > self.a.len() {
            return Err("AGPR outside descriptor allocation".into());
        }
        let align = (width as u32) * 4;
        let stride = if st64 { align * 64 } else { align };
        let mut offsets0 = [0u32; 64];
        let mut offsets1 = [0u32; 64];
        let mut staged = Vec::new();
        for lane in self.active() {
            let base = self.v[addr][lane].read()?;
            let b0 = base.wrapping_add(u32::from(off0).wrapping_mul(stride));
            let b1 = base.wrapping_add(u32::from(off1).wrapping_mul(stride));
            offsets0[lane] = b0;
            offsets1[lane] = b1;
            let idx0 = (b0 / 4) as usize;
            let idx1 = (b1 / 4) as usize;
            if b0 % align != 0 || idx0 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b0}"));
            }
            if b1 % align != 0 || idx1 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b1}"));
            }
            self.check_ds(idx0, width)?;
            self.check_ds(idx1, width)?;
            for j in 0..width {
                let w0 = match self.vectors(src0_file)[src0 + j][lane].read_or_poison()? {
                    Ok(v) => LdsWord::Value(v),
                    Err(orig) => LdsWord::Unpublished(orig),
                };
                staged.push((idx0 + j, w0));
            }
            for j in 0..width {
                let w1 = match self.vectors(src1_file)[src1 + j][lane].read_or_poison()? {
                    Ok(v) => LdsWord::Value(v),
                    Err(orig) => LdsWord::Unpublished(orig),
                };
                staged.push((idx1 + j, w1));
            }
        }
        if let Some(mem) = &mut self.pending {
            for &(idx, _) in &staged {
                mem.record_ds_write(idx);
            }
        }
        self.ds_writes.extend(staged);
        let op = match (st64, width) {
            (true, 2) => "ds_write2st64_b64",
            (true, _) => "ds_write2st64_b32",
            (false, 2) => "ds_write2_b64",
            (false, _) => "ds_write2_b32",
        };
        report.record_lds2(
            op,
            &offsets0[..self.lanes],
            &offsets1[..self.lanes],
            width,
            self.exec,
        );
        Ok(())
    }

    #[inline]
    pub(super) fn exec_fast(
        &mut self,
        fop: FastOp,
        ins: &ParsedInstruction,
        args: &[u8],
        lds: &[Option<u32>],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<bool, String> {
        if self.gpr_idx.is_some() {
            self.step(ins, args, lds, buffers, report)?;
            return Ok(false);
        }
        match fop {
            FastOp::Endpgm => self.retire_vm(0, buffers),
            FastOp::Barrier => {
                if !self.ds_writes.is_empty()
                    || self.vm.iter().any(|op| matches!(op, VmOp::ToLds(..)))
                {
                    return Err("pending LDS write at barrier".into());
                }
            }
            FastOp::Nop => {}
            FastOp::WaitCnt { vm, lgkm, exp } => {
                self.exec_waitcnt(vm, lgkm, exp, buffers)?;
            }
            FastOp::Branch { kind, target } => {
                let take = match kind {
                    BranchKind::Always => true,
                    BranchKind::Scc0 => !self.scc.ok_or("undefined SCC")?,
                    BranchKind::Scc1 => self.scc.ok_or("undefined SCC")?,
                    BranchKind::Execz => self.exec == 0,
                    BranchKind::Execnz => self.exec != 0,
                    BranchKind::Vccz => self.read_vcc()? == 0,
                    BranchKind::Vccnz => self.read_vcc()? != 0,
                };
                if take {
                    self.index = target;
                    return Ok(true);
                }
            }
            FastOp::Mfma {
                shape,
                kind,
                dst_file,
                dst,
                a_file,
                a,
                b_file,
                b,
                c,
            } => {
                if self.fp.rounding != 0 {
                    return Err("unsupported FP32 rounding mode for v_mfma".into());
                }
                let d = (dst_file, dst as usize);
                let ap = (a_file, a as usize);
                let bp = (b_file, b as usize);
                let cp = c.map(|(f, r)| (f, r as usize));
                match shape {
                    MfmaShape::M16x16x16 => self.mfma_compiled::<16, 16, 2>(d, ap, bp, cp, kind)?,
                    MfmaShape::M32x32x8 => self.mfma_compiled::<32, 8, 2>(d, ap, bp, cp, kind)?,
                    MfmaShape::M16x16x32 => {
                        if matches!(
                            kind,
                            crate::bytecode::MfmaKind::F16 | crate::bytecode::MfmaKind::Bf16
                        ) {
                            self.mfma_compiled::<16, 32, 4>(d, ap, bp, cp, kind)?;
                        } else {
                            self.mfma_compiled::<16, 32, 2>(d, ap, bp, cp, kind)?;
                        }
                    }
                    MfmaShape::M32x32x16 => {
                        if matches!(
                            kind,
                            crate::bytecode::MfmaKind::F16 | crate::bytecode::MfmaKind::Bf16
                        ) {
                            self.mfma_compiled::<32, 16, 4>(d, ap, bp, cp, kind)?;
                        } else {
                            self.mfma_compiled::<32, 16, 2>(d, ap, bp, cp, kind)?;
                        }
                    }
                }
            }
            FastOp::DsRead {
                width,
                dst_file,
                dst,
                addr,
                offset,
            } => self.ds_read_raw(
                width as usize,
                dst_file,
                dst as usize,
                addr as usize,
                offset,
                lds,
                report,
            )?,
            FastOp::DsWrite {
                width,
                addr,
                src_file,
                src,
                offset,
            } => self.ds_write_raw(
                width as usize,
                addr as usize,
                src_file,
                src as usize,
                offset,
                lds,
                report,
            )?,
            FastOp::DsRead2 {
                width,
                st64,
                dst_file,
                dst,
                addr,
                off0,
                off1,
            } => self.ds_read2_raw(
                width as usize,
                st64,
                dst_file,
                dst as usize,
                addr as usize,
                off0,
                off1,
                lds,
                report,
            )?,
            FastOp::DsWrite2 {
                width,
                st64,
                addr,
                src0_file,
                src0,
                src1_file,
                src1,
                off0,
                off1,
            } => self.ds_write2_raw(
                width as usize,
                st64,
                addr as usize,
                src0_file,
                src0 as usize,
                src1_file,
                src1 as usize,
                off0,
                off1,
                lds,
                report,
            )?,
            FastOp::BufferLoad {
                width,
                elem_bytes,
                lds: dma,
                offset,
                dst,
                voff,
                srsrc,
                soff,
            } => {
                let scalar = self.read_scalar_fast(soff)?;
                self.buffer_raw(
                    true,
                    u16::from(width),
                    elem_bytes as usize,
                    dma,
                    dst.map(|(f, r)| (f, r as usize)),
                    voff as usize,
                    srsrc as usize,
                    scalar,
                    offset,
                    lds.len(),
                    buffers,
                    report,
                )?;
            }
            FastOp::BufferStore {
                width,
                offset,
                src,
                voff,
                srsrc,
                soff,
            } => {
                let scalar = self.read_scalar_fast(soff)?;
                self.buffer_raw(
                    false,
                    u16::from(width),
                    4,
                    false,
                    Some((src.0, src.1 as usize)),
                    voff as usize,
                    srsrc as usize,
                    scalar,
                    offset,
                    lds.len(),
                    buffers,
                    report,
                )?;
            }
            FastOp::SMov { dst, src } => {
                let x = self.read_scalar_fast(src)?;
                self.write_scalar_fast(dst, x)?;
            }
            FastOp::SaluBin { op, dst, a, b } => {
                let x = self.read_scalar_fast(a)?;
                let y = self.read_scalar_fast(b)?;
                let res = match op {
                    SaluBinOp::AddU32 => {
                        let sum = u64::from(x) + u64::from(y);
                        self.scc = Some(sum >> 32 != 0);
                        sum as u32
                    }
                    SaluBinOp::AddcU32 => {
                        let carry = self.scc.ok_or("undefined SCC")?;
                        let sum = u64::from(x) + u64::from(y) + u64::from(carry);
                        self.scc = Some(sum >> 32 != 0);
                        sum as u32
                    }
                    SaluBinOp::AddI32 => {
                        let (r, ovf) = (x as i32).overflowing_add(y as i32);
                        self.scc = Some(ovf);
                        r as u32
                    }
                    SaluBinOp::SubU32 => {
                        let (r, brw) = x.overflowing_sub(y);
                        self.scc = Some(brw);
                        r
                    }
                    SaluBinOp::SubI32 => {
                        let (r, ovf) = (x as i32).overflowing_sub(y as i32);
                        self.scc = Some(ovf);
                        r as u32
                    }
                    SaluBinOp::MulI32 => x.wrapping_mul(y),
                    SaluBinOp::MulHiU32 => ((u64::from(x) * u64::from(y)) >> 32) as u32,
                    SaluBinOp::LshlB32 => {
                        let r = x.wrapping_shl(y);
                        self.scc = Some(r != 0);
                        r
                    }
                    SaluBinOp::LshrB32 => {
                        let r = x.wrapping_shr(y);
                        self.scc = Some(r != 0);
                        r
                    }
                    SaluBinOp::AshrI32 => {
                        let r = (x as i32).wrapping_shr(y) as u32;
                        self.scc = Some(r != 0);
                        r
                    }
                    SaluBinOp::AndB32 => {
                        let r = x & y;
                        self.scc = Some(r != 0);
                        r
                    }
                    SaluBinOp::OrB32 => {
                        let r = x | y;
                        self.scc = Some(r != 0);
                        r
                    }
                    SaluBinOp::XorB32 => {
                        let r = x ^ y;
                        self.scc = Some(r != 0);
                        r
                    }
                };
                self.write_scalar_fast(dst, res)?;
            }
            FastOp::SCmp { op, a, b } => {
                let x = self.read_scalar_fast(a)?;
                let y = self.read_scalar_fast(b)?;
                self.scc = Some(match op {
                    SCmpOp::EqU32 => x == y,
                    SCmpOp::LgU32 => x != y,
                    SCmpOp::LtU32 => x < y,
                    SCmpOp::LeU32 => x <= y,
                    SCmpOp::GtU32 => x > y,
                    SCmpOp::GeU32 => x >= y,
                    SCmpOp::LtI32 => (x as i32) < (y as i32),
                    SCmpOp::LeI32 => (x as i32) <= (y as i32),
                    SCmpOp::GtI32 => (x as i32) > (y as i32),
                    SCmpOp::GeI32 => (x as i32) >= (y as i32),
                });
            }
            FastOp::VMovB32 { dst, src } => {
                let d = dst as usize;
                for lane in self.active() {
                    let x = self.read_vec_fast(src, lane)?;
                    self.v[d][lane].write(Word::Ready(x))?;
                }
            }
            FastOp::ValuBin { op, dst, a, b } => {
                let d = dst as usize;
                if matches!(op, ValuBinOp::AddF32) {
                    for lane in self.active() {
                        let ap = self.read_vec_or_poison_fast(a, lane)?;
                        let bp = self.read_vec_or_poison_fast(b, lane)?;
                        let next = match (ap, bp) {
                            (Err(byte), _) | (_, Err(byte)) => Word::Unpublished(byte),
                            (Ok(ab), Ok(bb)) => {
                                let x = self.fp.input(f32::from_bits(ab));
                                let y = self.fp.input(f32::from_bits(bb));
                                Word::Ready(self.fp.add(x, y, false))
                            }
                        };
                        self.v[d][lane].write(next)?;
                    }
                } else {
                    for lane in self.active() {
                        let x = self.read_vec_fast(a, lane)?;
                        let y = self.read_vec_fast(b, lane)?;
                        let out = match op {
                            ValuBinOp::MulF32 => {
                                let xf = self.fp.input(f32::from_bits(x));
                                let yf = self.fp.input(f32::from_bits(y));
                                self.fp.multiply(xf, yf)
                            }
                            ValuBinOp::AddU32 => x.wrapping_add(y),
                            ValuBinOp::SubU32 => x.wrapping_sub(y),
                            ValuBinOp::LshlrevB32 => y.wrapping_shl(x),
                            ValuBinOp::LshrrevB32 => y.wrapping_shr(x),
                            ValuBinOp::AndB32 => x & y,
                            ValuBinOp::OrB32 => x | y,
                            ValuBinOp::XorB32 => x ^ y,
                            ValuBinOp::AddF32 => unreachable!(),
                        };
                        self.v[d][lane].write(Word::Ready(out))?;
                    }
                }
            }
            FastOp::VFmaF32 { dst, a, b, c } => {
                let d = dst as usize;
                for lane in self.active() {
                    let x = self.fp.input(f32::from_bits(self.read_vec_fast(a, lane)?));
                    let y = self.fp.input(f32::from_bits(self.read_vec_fast(b, lane)?));
                    let z = self.fp.input(f32::from_bits(self.read_vec_fast(c, lane)?));
                    self.v[d][lane].write(Word::Ready(self.fp.f32_fma(x, y, z)))?;
                }
            }
            FastOp::VFmacF32 { dst, a, b } => {
                let d = dst as usize;
                for lane in self.active() {
                    let x = self.fp.input(f32::from_bits(self.read_vec_fast(a, lane)?));
                    let y = self.fp.input(f32::from_bits(self.read_vec_fast(b, lane)?));
                    let z = self.fp.input(f32::from_bits(self.v[d][lane].read()?));
                    self.v[d][lane].write(Word::Ready(self.fp.f32_fma(x, y, z)))?;
                }
            }
            FastOp::VLshlAddU32 { dst, a, b, c } => {
                let d = dst as usize;
                for lane in self.active() {
                    let x = self.read_vec_fast(a, lane)?;
                    let y = self.read_vec_fast(b, lane)?;
                    let z = self.read_vec_fast(c, lane)?;
                    self.v[d][lane].write(Word::Ready(x.wrapping_shl(y).wrapping_add(z)))?;
                }
            }
            FastOp::VAccvgprWrite { dst, src } => {
                let d = dst as usize;
                if d >= self.a.len() {
                    return Err("AGPR outside descriptor allocation".into());
                }
                for lane in self.active() {
                    self.a[d][lane] = Word::Ready(self.read_vec_fast(src, lane)?);
                }
            }
            FastOp::VAccvgprRead { dst, src } => {
                let d = dst as usize;
                let a = src as usize;
                if a >= self.a.len() {
                    return Err("AGPR outside descriptor allocation".into());
                }
                for lane in self.active() {
                    let val = self.a[a][lane].read()?;
                    self.v[d][lane].write(Word::Ready(val))?;
                }
            }
            FastOp::Slow => self.step(ins, args, lds, buffers, report)?,
        }
        Ok(false)
    }

    pub(super) fn step(
        &mut self,
        i: &ParsedInstruction,
        args: &[u8],
        lds: &[Option<u32>],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        use RegFile::{S, V};
        let op = i
            .mnemonic
            .strip_suffix("_e64")
            .or_else(|| i.mnemonic.strip_suffix("_e32"))
            .unwrap_or(i.mnemonic.as_str());
        if self.fp.rounding != 0
            && (op.starts_with("v_mfma_")
                || matches!(
                    op,
                    "v_dot2_f32_bf16"
                        | "v_exp_f32"
                        | "v_rcp_f32"
                        | "v_rsq_f32"
                        | "v_log_f32"
                        | "v_cvt_pk_bf16_f32"
                        | "v_cvt_pk_fp8_f32"
                        | "v_cvt_pk_bf8_f32"
                        | "v_cvt_scalef32_pk_bf16_fp8"
                ))
        {
            return Err(format!("unsupported FP32 rounding mode for {op}"));
        }
        if self.gpr_idx.is_none() {
            if let Some(base) = op.strip_suffix("_sdwa") {
                return self.sdwa(base, i);
            }
        }
        if self.gpr_idx.is_none()
            && i.op_abs == 0
            && i.op_neg == 0
            && op.starts_with("v_mfma_")
            && op.ends_with("_f8f6f4")
            && i.op_sext == 0
        {
            return self.scaled(i);
        }
        if i.op_sext != 0 {
            return Err("unsupported sext modifier".into());
        }
        if self.gpr_idx.is_some()
            && !matches!(
                op,
                "s_set_gpr_idx_off"
                    | "s_set_gpr_idx_idx"
                    | "s_set_gpr_idx_mode"
                    | "v_writelane_b32"
            )
        {
            return Err("unsupported GPR indexing on instruction".into());
        }
        self.ticks = self.ticks.wrapping_add(1);
        if op.starts_with("global_load_lds_") || op.starts_with("scratch_load_lds_") {
            return self.global_or_scratch_load_lds(i, lds.len(), buffers, report);
        }
        if op.starts_with("scratch_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.scratch(i, report);
        }
        if op.starts_with("flat_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.flat(i, lds, buffers, report);
        }
        if op.starts_with("global_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.global(i, buffers, report);
        }
        if let Some(base) = op.strip_suffix("_dpp") {
            return self.dpp(base, i);
        }
        if matches!(
            op,
            "v_mad_u32_u24"
                | "v_cndmask_b32"
                | "v_cvt_scalef32_pk_bf16_fp8"
                | "v_dot2_f32_bf16"
                | "v_cvt_pk_bf16_f32"
                | "v_cvt_pk_bf8_f32"
                | "v_cvt_pk_fp8_f32"
                | "v_cvt_pkrtz_f16_f32"
                | "v_add3_u32"
                | "v_lshl_add_u32"
                | "v_lshl_or_b32"
                | "v_and_or_b32"
                | "v_bfe_u32"
                | "v_bfe_i32"
                | "v_bfi_b32"
                | "v_pk_add_f16"
                | "v_pk_mul_f16"
                | "v_pk_fma_f16"
                | "v_perm_b32"
        ) {
            return self.packed(op, i);
        }
        if op.starts_with("buffer_load_format_")
            || op.starts_with("buffer_store_format_")
            || op.starts_with("tbuffer_")
            || matches!(op, "buffer_inv" | "buffer_wbl2")
        {
            return self.mubuf_or_mtbuf_format(op, i, buffers, report);
        }
        if op.starts_with("buffer_load_")
            || op.starts_with("buffer_store_")
            || op.starts_with("buffer_atomic_")
        {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.buffer(op, i, lds.len(), buffers, report);
        }
        if op.starts_with("ds_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.ds(op, i, lds, report);
        }
        let is_smem_op = op.starts_with("s_load_")
            || op.starts_with("s_buffer_load_")
            || op.starts_with("s_store_")
            || op.starts_with("s_buffer_store_")
            || op.starts_with("s_scratch_")
            || op.starts_with("s_atomic_")
            || op.starts_with("s_buffer_atomic_")
            || op.starts_with("s_dcache_")
            || op.starts_with("s_atc_");
        let is_mfma_or_smfmac = op.starts_with("v_mfma_") || op.starts_with("v_smfmac_");
        let is_alu_ext_mod_ok = if is_mfma_or_smfmac {
            i.mods.iter().all(|m| {
                matches!(m, ParsedMod::KeyValue { key, .. }
                    if matches!(key.as_str(), "cbsz" | "abid" | "blgp" | "op_sel" | "op_sel_hi"))
            })
        } else if op.starts_with("v_pk_")
            || op.starts_with("v_cvt_scalef32_")
            || op.starts_with("v_cvt_sr_")
            || op.starts_with("v_cvt_pk")
            || op.starts_with("v_mad_mix")
            || op.starts_with("v_bitop3_")
            || op.starts_with("v_permlane")
            || op.starts_with("v_dot")
        {
            i.mods.iter().all(|m| match m {
                ParsedMod::Flag(f) => f == "clamp",
                ParsedMod::KeyValue { key, .. } => matches!(
                    key.as_str(),
                    "op_sel" | "op_sel_hi" | "neg_lo" | "neg_hi" | "bound_ctrl" | "bitop3"
                ),
                _ => false,
            })
        } else {
            (op.starts_with("v_")
                && (op.ends_with("_f32")
                    || op.ends_with("_f64")
                    || op.ends_with("_f16")
                    || op.ends_with("_bf16")))
                && i.mods
                    .iter()
                    .all(|m| matches!(m, ParsedMod::Flag(f) if f == "clamp"))
        };
        if op != "s_waitcnt" && !i.mods.is_empty() {
            let smem_ok = is_smem_op
                && i.mods.iter().all(|m| {
                    matches!(m, ParsedMod::Flag(f) if matches!(f.as_str(), "glc" | "sc0" | "sc1" | "slc" | "nt"))
                        || matches!(m, ParsedMod::KeyValue { key, .. } if key == "offset")
                });
            if !smem_ok && !is_alu_ext_mod_ok {
                return Err("unsupported modifier".into());
            }
        }
        if op.starts_with("v_cmp_") || op.starts_with("v_cmpx_") {
            return self.compare(op, i);
        }
        if self.try_matrix_ext(op, i)? {
            return Ok(());
        }
        if self.try_alu_ext(op, i)? {
            return Ok(());
        }
        if self.try_alu_cdna(op, i)? {
            return Ok(());
        }
        if self.try_scalar_ext(op, i, buffers, report)? {
            return Ok(());
        }
        let allow_fp_mods = matches!(
            op,
            "v_exp_f32"
                | "v_rcp_f32"
                | "v_rsq_f32"
                | "v_log_f32"
                | "v_cvt_u32_f32"
                | "v_cvt_i32_f32"
                | "v_cvt_f32_f16"
                | "v_add_f32"
                | "v_sub_f32"
                | "v_subrev_f32"
                | "v_mul_f32"
                | "v_max_f32"
                | "v_min_f32"
                | "v_fma_f32"
                | "v_fmac_f32"
                | "v_max3_f32"
                | "v_min3_f32"
                | "v_med3_f32"
                | "v_floor_f32"
                | "v_ceil_f32"
                | "v_trunc_f32"
                | "v_rndne_f32"
                | "v_sqrt_f32"
                | "v_sin_f32"
                | "v_cos_f32"
                | "v_cvt_f16_f32"
        );
        if !allow_fp_mods && (i.op_abs != 0 || i.op_neg != 0) {
            return Err("unsupported source modifier".into());
        }
        match (op, i.operands.as_slice()) {
            ("s_endpgm", []) => self.retire_vm(0, buffers),
            ("s_nop" | "s_setprio" | "s_sleep", [Op::Int(_)]) => {}
            ("s_set_gpr_idx_on", [src, Op::Int(mode)]) => {
                if *mode != 8 {
                    return Err("unsupported GPR index mode".into());
                }
                self.gpr_idx = Some(((self.scalar(src)? & 0xff) as u8, 8));
            }
            ("s_set_gpr_idx_off", []) => {
                self.gpr_idx = None;
            }
            ("s_waitcnt", _) => {
                let (vm, lgkm, exp) = i.wait_counts();
                self.exec_waitcnt(vm, lgkm, exp, buffers)?;
            }
            ("s_barrier", []) => {
                if !self.ds_writes.is_empty()
                    || self.vm.iter().any(|op| matches!(op, VmOp::ToLds(..)))
                {
                    return Err("pending LDS write at barrier".into());
                }
            }
            (
                "s_buffer_load_dword"
                | "s_buffer_load_dwordx2"
                | "s_buffer_load_dwordx4"
                | "s_buffer_load_dwordx8"
                | "s_buffer_load_dwordx16",
                [dst, rsrc, off],
            ) => {
                let n: u16 = match op {
                    "s_buffer_load_dword" => 1,
                    "s_buffer_load_dwordx2" => 2,
                    "s_buffer_load_dwordx8" => 8,
                    "s_buffer_load_dwordx16" => 16,
                    _ => 4,
                };
                let d = reg(dst, S, n)?;
                let r = reg(rsrc, S, 4)?;
                let base_lo = self.s[r].read()?;
                let base_hi = self.s[r + 1].read()?;
                let size = self.s[r + 2].read()? as usize;
                if self.s[r + 3].read()? != 0x20000 || base_hi >> 30 != 0 {
                    return Err("unsupported scalar buffer descriptor".into());
                }
                let index = u64::from(base_hi & 0xffff)
                    .checked_sub(2)
                    .ok_or("invalid scalar buffer pointer")?;
                if buffers.buf_len(index as usize).is_none() {
                    return Err("unmapped scalar buffer".into());
                }
                let base_off = match off {
                    Op::Int(v) => *v,
                    _ => i64::from(self.scalar(off)?),
                };
                let eff_off = base_off.wrapping_add(scalar_ext::parse_smem_offset_mod(i)?);
                if eff_off < 0 {
                    return Err("negative scalar buffer offset".into());
                }
                let offset = eff_off as usize;
                if (base_lo as usize + offset) % 4 != 0 {
                    return Err("unaligned scalar buffer load".into());
                }
                for j in 0..usize::from(n) {
                    let pos = offset + 4 * j;
                    let value = if pos >= size {
                        0
                    } else {
                        if size - pos < 4 {
                            return Err("partial scalar dword".into());
                        }
                        let start = base_lo as usize + pos;
                        if let Some(m) = &mut self.pending {
                            m.scalar_load(index as usize, start)?;
                        }
                        let val = buffers
                            .read_u32(index as usize, start)
                            .ok_or("scalar buffer out of bounds")?;
                        report.loads += 1;
                        val
                    };
                    self.s[d + j].write(Word::Pending(value))?;
                }
            }
            (
                "s_load_dword" | "s_load_dwordx2" | "s_load_dwordx4" | "s_load_dwordx8"
                | "s_load_dwordx16",
                [dst, base, off],
            ) => {
                let n: u16 = match op {
                    "s_load_dword" => 1,
                    "s_load_dwordx2" => 2,
                    "s_load_dwordx8" => 8,
                    "s_load_dwordx16" => 16,
                    _ => 4,
                };
                let d = reg(dst, S, n)?;
                let ptr = self.pair(reg(base, S, 2)?)?;
                let base_off = match off {
                    Op::Int(v) => *v,
                    _ => i64::from(self.scalar(off)?),
                };
                let eff_off = base_off.wrapping_add(scalar_ext::parse_smem_offset_mod(i)?);
                let eff = ptr
                    .checked_add_signed(eff_off)
                    .ok_or("SMEM address overflow")?;
                if (KERNARG..(2 << 32)).contains(&eff) {
                    let pos = eff - KERNARG;
                    if pos > args.len() as u64 || pos % 4 != 0 {
                        return Err("invalid kernarg offset".into());
                    }
                    for j in 0..usize::from(n) {
                        let at = pos as usize + j * 4;
                        let bytes = args.get(at..at + 4).ok_or("kernarg out of bounds")?;
                        self.s[d + j]
                            .write(Word::Pending(u32::from_le_bytes(bytes.try_into().unwrap())))?;
                    }
                } else if (crate::DISPATCH_PTR..crate::DISPATCH_PTR + 64).contains(&eff) {
                    let pos = (eff - crate::DISPATCH_PTR) as usize;
                    if pos % 4 != 0 || pos + usize::from(n) * 4 > self.dispatch_packet.len() {
                        return Err("dispatch packet out of bounds".into());
                    }
                    for j in 0..usize::from(n) {
                        let at = pos + j * 4;
                        let val = u32::from_le_bytes(
                            self.dispatch_packet[at..at + 4].try_into().unwrap(),
                        );
                        self.s[d + j].write(Word::Pending(val))?;
                    }
                } else if eff >= (2 << 32) {
                    let index = ((eff >> 32) - 2) as usize;
                    let start = eff as u32 as usize;
                    if start % 4 != 0 {
                        return Err("unaligned SMEM global load".into());
                    }
                    if buffers.buf_len(index).is_none() {
                        return Err("unmapped SMEM buffer".into());
                    }
                    for j in 0..usize::from(n) {
                        let at = start + j * 4;
                        if let Some(m) = &mut self.pending {
                            m.scalar_load(index, at)?;
                        }
                        let val = buffers
                            .read_u32(index, at)
                            .ok_or("SMEM global load out of bounds")?;
                        self.s[d + j].write(Word::Pending(val))?;
                        report.loads += 1;
                    }
                } else {
                    return Err("invalid SMEM pointer".into());
                }
            }
            (
                "s_dcache_inv" | "s_dcache_wb" | "s_dcache_inv_vol" | "s_dcache_wb_vol"
                | "s_gl1_inv",
                [],
            ) => {}
            ("s_store_dword" | "s_store_dwordx2" | "s_store_dwordx4", [src, base, off]) => {
                let n: u16 = match op {
                    "s_store_dword" => 1,
                    "s_store_dwordx2" => 2,
                    _ => 4,
                };
                let s = reg(src, S, n)?;
                let ptr = self.pair(reg(base, S, 2)?)?;
                let base_off = match off {
                    Op::Int(v) => *v,
                    _ => i64::from(self.scalar(off)?),
                };
                let eff_off = base_off.wrapping_add(scalar_ext::parse_smem_offset_mod(i)?);
                let eff = ptr
                    .checked_add_signed(eff_off)
                    .ok_or("SMEM store address overflow")?;
                if eff < (2 << 32) {
                    return Err("invalid SMEM store pointer".into());
                }
                let index = ((eff >> 32) - 2) as usize;
                let start = eff as u32 as usize;
                if start % 4 != 0 || !buffers.can_access(index, start, usize::from(n) * 4) {
                    return Err("invalid or unaligned SMEM store".into());
                }
                for j in 0..usize::from(n) {
                    let val = self.s[s + j].read()?;
                    if !buffers.write_bytes(index, start + j * 4, &val.to_le_bytes()) {
                        return Err("SMEM store out of bounds".into());
                    }
                    report.stores += 1;
                }
            }
            ("s_movk_i32", [dst, Op::Int(imm)]) => {
                let val = *imm as i16 as i32 as u32;
                self.s[reg(dst, S, 1)?].write(Word::Ready(val))?;
            }
            ("s_cmovk_i32", [dst, Op::Int(imm)]) => {
                if self.scc.ok_or("undefined SCC")? {
                    let val = *imm as i16 as i32 as u32;
                    self.s[reg(dst, S, 1)?].write(Word::Ready(val))?;
                }
            }
            ("s_mulk_i32", [dst, Op::Int(imm)]) => {
                let cur = self.scalar(dst)? as i32;
                let val = cur.wrapping_mul(*imm as i16 as i32) as u32;
                self.s[reg(dst, S, 1)?].write(Word::Ready(val))?;
            }
            (
                "s_cmpk_eq_i32" | "s_cmpk_lg_i32" | "s_cmpk_gt_i32" | "s_cmpk_ge_i32"
                | "s_cmpk_lt_i32" | "s_cmpk_le_i32" | "s_cmpk_eq_u32" | "s_cmpk_lg_u32"
                | "s_cmpk_gt_u32" | "s_cmpk_ge_u32" | "s_cmpk_lt_u32" | "s_cmpk_le_u32",
                [src, Op::Int(imm)],
            ) => {
                let a = self.scalar(src)?;
                let res = if op.ends_with("_i32") {
                    let ai = a as i32;
                    let bi = *imm as i16 as i32;
                    match op {
                        "s_cmpk_eq_i32" => ai == bi,
                        "s_cmpk_lg_i32" => ai != bi,
                        "s_cmpk_gt_i32" => ai > bi,
                        "s_cmpk_ge_i32" => ai >= bi,
                        "s_cmpk_lt_i32" => ai < bi,
                        _ => ai <= bi,
                    }
                } else {
                    let bu = *imm as u16 as u32;
                    match op {
                        "s_cmpk_eq_u32" => a == bu,
                        "s_cmpk_lg_u32" => a != bu,
                        "s_cmpk_gt_u32" => a > bu,
                        "s_cmpk_ge_u32" => a >= bu,
                        "s_cmpk_lt_u32" => a < bu,
                        _ => a <= bu,
                    }
                };
                self.scc = Some(res);
            }
            ("s_not_b32", [dst, src]) => {
                let r = !self.scalar(src)?;
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_not_b64", [dst, src]) => {
                let r = !self.read_sgpr64(src)?;
                self.scc = Some(r != 0);
                self.write_sgpr64(dst, r)?;
            }
            ("s_wqm_b64", [dst, src]) => {
                let x = self.read_sgpr64(src)?;
                let mut r = 0u64;
                for q in 0..16 {
                    let m = 0xfu64 << (q * 4);
                    if (x & m) != 0 {
                        r |= m;
                    }
                }
                self.scc = Some(r != 0);
                self.write_sgpr64(dst, r)?;
            }
            ("s_quadmask_b64", [dst, src]) => {
                let x = self.read_sgpr64(src)?;
                let mut r = 0u64;
                for q in 0..16 {
                    if (x & (0xfu64 << (q * 4))) != 0 {
                        r |= 1u64 << q;
                    }
                }
                self.scc = Some(r != 0);
                self.write_sgpr64(dst, r)?;
            }
            ("s_brev_b32", [dst, src]) => {
                let r = self.scalar(src)?.reverse_bits();
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_brev_b64", [dst, src]) => {
                let r = self.read_sgpr64(src)?.reverse_bits();
                self.write_sgpr64(dst, r)?;
            }
            ("s_abs_i32", [dst, src]) => {
                let r = (self.scalar(src)? as i32).wrapping_abs() as u32;
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_sext_i32_i8", [dst, src]) => {
                let r = self.scalar(src)? as i8 as i32 as u32;
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_sext_i32_i16", [dst, src]) => {
                let r = self.scalar(src)? as i16 as i32 as u32;
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_flbit_i32_b32", [dst, src]) => {
                let x = self.scalar(src)?;
                let r = if x == 0 { u32::MAX } else { x.leading_zeros() };
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_flbit_i32_b64", [dst, src]) => {
                let x = self.read_sgpr64(src)?;
                let r = if x == 0 { u32::MAX } else { x.leading_zeros() };
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_flbit_i32", [dst, src]) => {
                let x = self.scalar(src)? as i32;
                let r = if x == 0 || x == -1 {
                    u32::MAX
                } else if x < 0 {
                    (!x).leading_zeros()
                } else {
                    x.leading_zeros()
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_bitset0_b32" | "s_bitset1_b32", [dst, src]) => {
                let d = reg(dst, S, 1)?;
                let bit = 1u32 << (self.scalar(src)? & 31);
                let cur = self.s[d].read()?;
                let r = if op == "s_bitset0_b32" {
                    cur & !bit
                } else {
                    cur | bit
                };
                self.s[d].write(Word::Ready(r))?;
            }
            ("s_bitset0_b64" | "s_bitset1_b64", [dst, src]) => {
                let bit = 1u64 << (self.scalar(src)? & 63);
                let cur = self.read_sgpr64(dst)?;
                let r = if op == "s_bitset0_b64" {
                    cur & !bit
                } else {
                    cur | bit
                };
                self.write_sgpr64(dst, r)?;
            }
            (
                "s_or_saveexec_b64"
                | "s_xor_saveexec_b64"
                | "s_nand_saveexec_b64"
                | "s_nor_saveexec_b64"
                | "s_xnor_saveexec_b64"
                | "s_orn2_saveexec_b64",
                [dst, src],
            ) => {
                let old = self.exec;
                let x = self.read_sgpr64(src)?;
                self.exec = match op {
                    "s_or_saveexec_b64" => x | old,
                    "s_xor_saveexec_b64" => x ^ old,
                    "s_nand_saveexec_b64" => !(x & old),
                    "s_nor_saveexec_b64" => !(x | old),
                    "s_xnor_saveexec_b64" => !(x ^ old),
                    _ => x | !old,
                };
                self.scc = Some(self.exec != 0);
                self.write_sgpr64(dst, old)?;
            }
            ("s_subb_u32", [dst, a, b]) => {
                let bin = u64::from(self.scc.ok_or("undefined SCC")?);
                let diff = i64::from(self.scalar(a)?) - i64::from(self.scalar(b)?) - bin as i64;
                self.scc = Some(diff < 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(diff as u32))?;
            }
            (
                "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32",
                [dst, a, b],
            ) => {
                let (x, y) = (self.scalar(a)?, self.scalar(b)?);
                let r = match op {
                    "s_andn2_b32" => x & !y,
                    "s_orn2_b32" => x | !y,
                    "s_nand_b32" => !(x & y),
                    "s_nor_b32" => !(x | y),
                    _ => !(x ^ y),
                };
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_nand_b64" | "s_nor_b64" | "s_xnor_b64", [dst, a, b]) => {
                let (x, y) = (self.read_sgpr64(a)?, self.read_sgpr64(b)?);
                let r = match op {
                    "s_nand_b64" => !(x & y),
                    "s_nor_b64" => !(x | y),
                    _ => !(x ^ y),
                };
                self.scc = Some(r != 0);
                self.write_sgpr64(dst, r)?;
            }
            ("s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64", [dst, a, b]) => {
                let x = self.read_sgpr64(a)?;
                let sh = self.scalar(b)? & 63;
                let r = match op {
                    "s_lshl_b64" => x.wrapping_shl(sh),
                    "s_lshr_b64" => x.wrapping_shr(sh),
                    _ => ((x as i64).wrapping_shr(sh)) as u64,
                };
                self.scc = Some(r != 0);
                self.write_sgpr64(dst, r)?;
            }
            ("s_bfe_u32" | "s_bfe_i32", [dst, a, b]) => {
                let x = self.scalar(a)?;
                let spec = self.scalar(b)?;
                let off = spec & 31;
                let w = (spec >> 16) & 127;
                let r = if w == 0 {
                    0
                } else if w >= 32 {
                    if op == "s_bfe_i32" {
                        ((x as i32) >> off) as u32
                    } else {
                        x >> off
                    }
                } else if op == "s_bfe_i32" {
                    let sh = 32 - w;
                    (((x >> off) << sh) as i32 >> sh) as u32
                } else {
                    (x >> off) & ((1u32 << w) - 1)
                };
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_bfe_u64" | "s_bfe_i64", [dst, a, b]) => {
                let x = self.read_sgpr64(a)?;
                let spec = self.scalar(b)?;
                let off = spec & 63;
                let w = (spec >> 16) & 127;
                let r = if w == 0 {
                    0
                } else if w >= 64 {
                    if op == "s_bfe_i64" {
                        ((x as i64) >> off) as u64
                    } else {
                        x >> off
                    }
                } else if op == "s_bfe_i64" {
                    let sh = 64 - w;
                    (((x >> off) << sh) as i64 >> sh) as u64
                } else {
                    (x >> off) & ((1u64 << w) - 1)
                };
                self.scc = Some(r != 0);
                self.write_sgpr64(dst, r)?;
            }
            ("s_bfm_b32", [dst, a, b]) => {
                let w = self.scalar(a)? & 31;
                let off = self.scalar(b)? & 31;
                let r = ((1u32 << w) - 1).wrapping_shl(off);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_absdiff_i32", [dst, a, b]) => {
                let d = (self.scalar(a)? as i32).wrapping_sub(self.scalar(b)? as i32);
                let r = d.wrapping_abs() as u32;
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_mul_hi_i32", [dst, a, b]) => {
                let p = i64::from(self.scalar(a)? as i32) * i64::from(self.scalar(b)? as i32);
                self.s[reg(dst, S, 1)?].write(Word::Ready((p >> 32) as u32))?;
            }
            ("s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16", [dst, a, b]) => {
                let (x, y) = (self.scalar(a)?, self.scalar(b)?);
                let r = match op {
                    "s_pack_ll_b32_b16" => (x & 0xffff) | ((y & 0xffff) << 16),
                    "s_pack_lh_b32_b16" => (x & 0xffff) | (y & 0xffff_0000),
                    _ => (x >> 16) | (y & 0xffff_0000),
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_cmp_eq_u64" | "s_cmp_lg_u64", [a, b]) => {
                let (x, y) = (self.read_sgpr64(a)?, self.read_sgpr64(b)?);
                self.scc = Some(if op == "s_cmp_eq_u64" { x == y } else { x != y });
            }
            ("s_bitcmp0_b32" | "s_bitcmp1_b32", [a, b]) => {
                let bit = (self.scalar(a)? >> (self.scalar(b)? & 31)) & 1;
                self.scc = Some(bit == u32::from(op == "s_bitcmp1_b32"));
            }
            ("s_bitcmp0_b64" | "s_bitcmp1_b64", [a, b]) => {
                let bit = (self.read_sgpr64(a)? >> (self.scalar(b)? & 63)) & 1;
                self.scc = Some(bit == u64::from(op == "s_bitcmp1_b64"));
            }
            ("s_mov_b64", [dst, a]) => self.mov64(dst, a)?,
            ("s_ff1_i32_b32", [dst, src]) => {
                let bits = self.scalar(src)?;
                let res = if bits == 0 {
                    u32::MAX
                } else {
                    bits.trailing_zeros()
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(res))?;
            }
            ("s_bcnt1_i32_b32", [dst, src]) => {
                let res = self.scalar(src)?.count_ones();
                self.scc = Some(res != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(res))?;
            }
            ("s_bcnt1_i32_b64", [dst, src]) => {
                let res = self.read_sgpr64(src)?.count_ones();
                self.scc = Some(res != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(res))?;
            }
            ("s_ff1_i32_b64", [dst, src]) => {
                let bits = self.read_sgpr64(src)?;
                let res = if bits == 0 {
                    u32::MAX
                } else {
                    bits.trailing_zeros()
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(res))?;
            }
            ("s_bfm_b64", [dst, a, b]) => {
                let w = self.scalar(a)? & 63;
                let off = self.scalar(b)? & 63;
                let mask = ((1u64 << w) - 1).wrapping_shl(off);
                self.write_sgpr64(dst, mask)?;
            }
            (
                "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64",
                [dst, a, b],
            ) => {
                let (x, y) = (self.read_sgpr64(a)?, self.read_sgpr64(b)?);
                let res = match op {
                    "s_and_b64" => x & y,
                    "s_or_b64" => x | y,
                    "s_xor_b64" => x ^ y,
                    "s_andn2_b64" => x & !y,
                    _ => x | !y,
                };
                self.scc = Some(res != 0);
                self.write_sgpr64(dst, res)?;
            }
            ("s_and_saveexec_b64" | "s_andn2_saveexec_b64", [dst, src]) => {
                let old = self.exec;
                let x = self.read_sgpr64(src)?;
                self.exec = if op == "s_and_saveexec_b64" {
                    x & old
                } else {
                    x & !old
                };
                self.scc = Some(self.exec != 0);
                self.write_sgpr64(dst, old)?;
            }
            ("s_cselect_b32", [dst, a, b]) => {
                let x = if self.scc.ok_or("undefined SCC")? {
                    self.scalar(a)?
                } else {
                    self.scalar(b)?
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(x))?;
            }
            ("s_cselect_b64", [dst, a, b]) => {
                let x = if self.scc.ok_or("undefined SCC")? {
                    self.read_sgpr64(a)?
                } else {
                    self.read_sgpr64(b)?
                };
                self.write_sgpr64(dst, x)?;
            }
            (
                "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_lt_u32" | "s_cmp_le_u32" | "s_cmp_gt_u32"
                | "s_cmp_ge_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32" | "s_cmp_lt_i32"
                | "s_cmp_le_i32" | "s_cmp_gt_i32" | "s_cmp_ge_i32",
                [a, b],
            ) => {
                let (a, b) = (self.scalar(a)?, self.scalar(b)?);
                let res = match op {
                    "s_cmp_eq_u32" | "s_cmp_eq_i32" => a == b,
                    "s_cmp_lg_u32" | "s_cmp_lg_i32" => a != b,
                    "s_cmp_lt_u32" => a < b,
                    "s_cmp_le_u32" => a <= b,
                    "s_cmp_gt_u32" => a > b,
                    "s_cmp_ge_u32" => a >= b,
                    "s_cmp_lt_i32" => (a as i32) < (b as i32),
                    "s_cmp_le_i32" => (a as i32) <= (b as i32),
                    "s_cmp_gt_i32" => (a as i32) > (b as i32),
                    _ => (a as i32) >= (b as i32),
                };
                self.scc = Some(res);
            }
            ("s_addk_i32", [dst, Op::Int(imm)]) => {
                let (sum, overflow) =
                    (self.scalar(dst)? as i32).overflowing_add(*imm as i16 as i32);
                self.s[reg(dst, S, 1)?].write(Word::Ready(sum as u32))?;
                self.scc = Some(overflow);
            }
            ("s_mov_b32", [dst, a]) => {
                let x = self.scalar(a)?;
                if matches!(dst, Op::Named(name) if name == "m0") {
                    self.m0 = Word::Ready(x)
                } else if matches!(dst, Op::Named(n) if n == "exec_lo") {
                    self.exec = (self.exec & 0xffffffff00000000) | u64::from(x)
                } else if matches!(dst, Op::Named(n) if n == "exec_hi") {
                    self.exec = (self.exec & 0xffffffff) | (u64::from(x) << 32)
                } else if matches!(dst, Op::Named(n) if n == "vcc_lo") {
                    self.vcc[0].write(Word::Ready(x))?;
                } else if matches!(dst, Op::Named(n) if n == "vcc_hi") {
                    self.vcc[1].write(Word::Ready(x))?;
                } else {
                    self.s[reg(dst, S, 1)?].write(Word::Ready(x))?;
                }
            }
            (
                "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_mul_i32" | "s_mul_hi_u32"
                | "s_add_u32" | "s_addc_u32" | "s_add_i32" | "s_sub_i32" | "s_and_b32" | "s_or_b32"
                | "s_xor_b32" | "s_sub_u32" | "s_min_i32" | "s_max_i32" | "s_min_u32" | "s_max_u32"
                | "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32",
                [dst, a, b],
            ) => {
                let (a, b) = (self.scalar(a)?, self.scalar(b)?);
                let x = match op {
                    "s_and_b32" => {
                        self.scc = Some(a & b != 0);
                        a & b
                    }
                    "s_or_b32" => {
                        self.scc = Some(a | b != 0);
                        a | b
                    }
                    "s_xor_b32" => {
                        self.scc = Some(a ^ b != 0);
                        a ^ b
                    }
                    "s_mul_i32" => a.wrapping_mul(b),
                    "s_mul_hi_u32" => ((u64::from(a) * u64::from(b)) >> 32) as u32,
                    "s_lshl_b32" => {
                        let x = a.wrapping_shl(b);
                        self.scc = Some(x != 0);
                        x
                    }
                    "s_lshr_b32" => {
                        let x = a.wrapping_shr(b);
                        self.scc = Some(x != 0);
                        x
                    }
                    "s_ashr_i32" => {
                        let x = (a as i32).wrapping_shr(b) as u32;
                        self.scc = Some(x != 0);
                        x
                    }
                    "s_sub_u32" => {
                        let (x, borrow) = a.overflowing_sub(b);
                        self.scc = Some(borrow);
                        x
                    }
                    "s_add_i32" => {
                        let (x, ovf) = (a as i32).overflowing_add(b as i32);
                        self.scc = Some(ovf);
                        x as u32
                    }
                    "s_sub_i32" => {
                        let (x, ovf) = (a as i32).overflowing_sub(b as i32);
                        self.scc = Some(ovf);
                        x as u32
                    }
                    "s_min_i32" => {
                        let (ai, bi) = (a as i32, b as i32);
                        self.scc = Some(ai < bi);
                        ai.min(bi) as u32
                    }
                    "s_max_i32" => {
                        let (ai, bi) = (a as i32, b as i32);
                        self.scc = Some(ai > bi);
                        ai.max(bi) as u32
                    }
                    "s_min_u32" => {
                        self.scc = Some(a < b);
                        a.min(b)
                    }
                    "s_max_u32" => {
                        self.scc = Some(a > b);
                        a.max(b)
                    }
                    "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32"
                    | "s_lshl4_add_u32" => {
                        let shift = op.as_bytes()[6] - b'0';
                        let sum = (u64::from(a) << shift) + u64::from(b);
                        self.scc = Some(sum >> 32 != 0);
                        sum as u32
                    }
                    _ => {
                        let carry = op == "s_addc_u32" && self.scc.ok_or("undefined SCC")?;
                        let sum = u64::from(a) + u64::from(b) + u64::from(carry);
                        self.scc = Some(sum >> 32 != 0);
                        sum as u32
                    }
                };
                if matches!(dst,Op::Named(n) if n=="m0") {
                    self.m0.write(Word::Ready(x))?;
                } else {
                    self.s[reg(dst, S, 1)?].write(Word::Ready(x))?;
                }
            }
            ("v_readfirstlane_b32", [dst, src]) => {
                let first = self.active().next().unwrap_or(0);
                let x = self.value(src, first)?;
                self.s[reg(dst, S, 1)?].write(Word::Ready(x))?;
            }
            ("v_readlane_b32", [dst, src, lane_op]) => {
                let lane = (self.scalar(lane_op)? & 63) as usize;
                let x = self.value(src, lane)?;
                self.s[reg(dst, S, 1)?].write(Word::Ready(x))?;
            }
            ("v_writelane_b32", [dst, src, lane_op]) => {
                let base_d = reg(dst, V, 1)?;
                let eff_d = match self.gpr_idx {
                    Some((idx, 8)) => base_d + usize::from(idx),
                    None => base_d,
                    _ => return Err("unsupported GPR index mode".into()),
                };
                if eff_d >= 256 {
                    return Err("indexed VGPR out of range".into());
                }
                let x = self.scalar(src)?;
                let lane = (self.scalar(lane_op)? & 63) as usize;
                self.v[eff_d][lane].write(Word::Ready(x))?;
            }
            ("v_accvgpr_write" | "v_accvgpr_write_b32", [dst, src]) => {
                let d = self.acc_index(dst, 1)?;
                for lane in self.active() {
                    self.a[d][lane] = Word::Ready(self.value(src, lane)?)
                }
            }
            ("v_accvgpr_read" | "v_accvgpr_read_b32", [dst, src]) => {
                let d = reg(dst, V, 1)?;
                let a = self.acc_index(src, 1)?;
                for lane in self.active() {
                    self.v[d][lane].write(Word::Ready(self.a[a][lane].read()?))?
                }
            }
            (name, [d, a, b, c]) if name.starts_with("v_mfma_f32_") => {
                let (shape, kind) = name[11..].split_once('_').ok_or("missing MFMA format")?;
                let wide = self.target == mica_isa::Target::Gfx950;
                match (shape, kind) {
                    ("16x16x16", "bf16" | "f16") => self.mfma::<16, 16, 2>(d, a, b, c, kind)?,
                    ("32x32x8", "bf16" | "f16") => self.mfma::<32, 8, 2>(d, a, b, c, kind)?,
                    ("16x16x32", "bf16" | "f16") if wide => {
                        self.mfma::<16, 32, 4>(d, a, b, c, kind)?
                    }
                    ("32x32x16", "bf16" | "f16") if wide => {
                        self.mfma::<32, 16, 4>(d, a, b, c, kind)?
                    }
                    ("16x16x32", "fp8_fp8" | "fp8_bf8" | "bf8_fp8" | "bf8_bf8") => {
                        self.mfma::<16, 32, 2>(d, a, b, c, kind)?
                    }
                    ("32x32x16", "fp8_fp8" | "fp8_bf8" | "bf8_fp8" | "bf8_bf8") => {
                        self.mfma::<32, 16, 2>(d, a, b, c, kind)?
                    }
                    _ => return Err(format!("unsupported MFMA {name}")),
                }
            }
            ("v_mov_b32", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    self.v[d][lane].write(Word::Ready(x))?;
                }
            }
            (
                "v_exp_f32" | "v_rcp_f32" | "v_rsq_f32" | "v_log_f32" | "v_sqrt_f32" | "v_sin_f32"
                | "v_cos_f32" | "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32"
                | "v_cvt_f16_f32" | "v_cvt_u32_f32" | "v_cvt_i32_f32",
                [dst, _],
            ) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let bits = match op {
                        "v_exp_f32" => self.fp.output(x.exp2()).to_bits(),
                        "v_rcp_f32" => self.fp.output(1.0f32 / x).to_bits(),
                        "v_rsq_f32" => self.fp.output(1.0f32 / x.sqrt()).to_bits(),
                        "v_log_f32" => self.fp.output(x.log2()).to_bits(),
                        "v_sqrt_f32" => self.fp.output(x.sqrt()).to_bits(),
                        // AMDGCN v_sin_f32 / v_cos_f32 operate in normalized turns (2*pi*x).
                        "v_sin_f32" => self.fp.output((x * std::f32::consts::TAU).sin()).to_bits(),
                        "v_cos_f32" => self.fp.output((x * std::f32::consts::TAU).cos()).to_bits(),
                        "v_floor_f32" => self.fp.output(x.floor()).to_bits(),
                        "v_ceil_f32" => self.fp.output(x.ceil()).to_bits(),
                        "v_trunc_f32" => self.fp.output(x.trunc()).to_bits(),
                        "v_rndne_f32" => self.fp.output(x.round_ties_even()).to_bits(),
                        "v_cvt_f16_f32" => vector::pack_f16_rne(x),
                        "v_cvt_u32_f32" => {
                            if x.is_nan() || x <= 0.0 {
                                0
                            } else if x >= 4294967296.0 {
                                u32::MAX
                            } else {
                                x as u32
                            }
                        }
                        _ => {
                            if x.is_nan() {
                                0
                            } else if x <= i32::MIN as f32 {
                                i32::MIN as u32
                            } else if x >= 2147483648.0 {
                                i32::MAX as u32
                            } else {
                                x as i32 as u32
                            }
                        }
                    };
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            ("v_cvt_f32_f16", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let mut x = matrix::fp16(self.value(a, lane)? & 0xffff);
                    if i.op_abs & (1 << 1) != 0 {
                        x = x.abs();
                    }
                    if i.op_neg & (1 << 1) != 0 {
                        x = -x;
                    }
                    self.v[d][lane].write(Word::Ready(x.to_bits()))?;
                }
            }
            ("v_add_co_u32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?);
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_vcc(carry)?;
            }
            ("v_add_co_u32", [dst, sdst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?);
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_sgpr64(sdst, carry)?;
            }
            ("v_addc_co_u32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let carry_in = self.read_vcc()?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let c = (carry_in >> lane) & 1;
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?) + c;
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_vcc(carry)?;
            }
            ("v_addc_co_u32", [dst, sdst, a, b, cin]) => {
                let d = reg(dst, V, 1)?;
                let carry_in = self.read_sgpr64(cin)?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let c = (carry_in >> lane) & 1;
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?) + c;
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_sgpr64(sdst, carry)?;
            }
            ("v_cvt_f32_u32" | "v_cvt_f32_i32", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let raw = self.value(a, lane)?;
                    let x = if op == "v_cvt_f32_u32" {
                        f64::from(raw)
                    } else {
                        f64::from(raw as i32)
                    };
                    self.v[d][lane].write(Word::Ready(self.fp.round_sum(x as f32, x, 0.0)))?;
                }
            }
            ("v_ffbl_b32", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let res = if x == 0 { u32::MAX } else { x.trailing_zeros() };
                    self.v[d][lane].write(Word::Ready(res))?;
                }
            }
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let is_hi = op == "v_mbcnt_hi_u32_b32";
                for lane in self.active() {
                    let m = self.value(a, lane)?;
                    let acc = self.value(b, lane)?;
                    let count = if is_hi {
                        if lane < 32 {
                            0
                        } else {
                            let mask = (1u32 << (lane - 32)) - 1;
                            (m & mask).count_ones()
                        }
                    } else if lane < 32 {
                        let mask = (1u32 << lane) - 1;
                        (m & mask).count_ones()
                    } else {
                        m.count_ones()
                    };
                    self.v[d][lane].write(Word::Ready(acc.wrapping_add(count)))?;
                }
            }
            ("v_fma_f32" | "v_max3_f32" | "v_min3_f32" | "v_med3_f32", [dst, _, _, _]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let z = self.f32_src(i, 3, lane)?;
                    let bits = match op {
                        "v_fma_f32" => self.fp.f32_fma(x, y, z),
                        "v_max3_f32" => {
                            let m = f32::from_bits(self.fp.f32_minmax(x, y, true));
                            self.fp.f32_minmax(m, z, true)
                        }
                        "v_min3_f32" => {
                            let m = f32::from_bits(self.fp.f32_minmax(x, y, false));
                            self.fp.f32_minmax(m, z, false)
                        }
                        _ => {
                            // med3(x, y, z) = max(min(max(x, y), z), min(x, y))
                            let hi_xy = f32::from_bits(self.fp.f32_minmax(x, y, true));
                            let lo_xy = f32::from_bits(self.fp.f32_minmax(x, y, false));
                            let t = f32::from_bits(self.fp.f32_minmax(hi_xy, z, false));
                            self.fp.f32_minmax(t, lo_xy, true)
                        }
                    };
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            ("v_fmac_f32", [dst, _, _]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let z = self.fp.input(f32::from_bits(self.v[d][lane].read()?));
                    self.v[d][lane].write(Word::Ready(self.fp.f32_fma(x, y, z)))?;
                }
            }
            ("v_add_f32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let ap = self.value_or_poison(a, lane)?;
                    let bp = self.value_or_poison(b, lane)?;
                    let next = match (ap, bp) {
                        (Err(byte), _) | (_, Err(byte)) => Word::Unpublished(byte),
                        (Ok(ab), Ok(bb)) => {
                            let mut x = self.fp.input(f32::from_bits(ab));
                            if i.op_abs & (1 << 1) != 0 {
                                x = x.abs();
                            }
                            if i.op_neg & (1 << 1) != 0 {
                                x = -x;
                            }
                            let mut y = self.fp.input(f32::from_bits(bb));
                            if i.op_abs & (1 << 2) != 0 {
                                y = y.abs();
                            }
                            if i.op_neg & (1 << 2) != 0 {
                                y = -y;
                            }
                            Word::Ready(self.fp.add(x, y, false))
                        }
                    };
                    self.v[d][lane].write(next)?;
                }
            }
            (
                "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_max_f32" | "v_min_f32",
                [dst, _, _],
            ) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let bits = match op {
                        "v_sub_f32" => self.fp.add(x, y, true),
                        "v_subrev_f32" => self.fp.add(y, x, true),
                        "v_mul_f32" => self.fp.multiply(x, y),
                        "v_max_f32" => self.fp.f32_minmax(x, y, true),
                        _ => self.fp.f32_minmax(x, y, false),
                    };
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            (
                "v_add_u32" | "v_lshlrev_b32" | "v_xor_b32" | "v_or_b32" | "v_mul_u32_u24"
                | "v_sub_u32" | "v_subrev_u32" | "v_and_b32" | "v_lshrrev_b32" | "v_ashrrev_i32"
                | "v_mul_i32_i24" | "v_mul_lo_u32" | "v_mul_hi_u32",
                [dst, a, b],
            ) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let (a, b) = (self.value(a, lane)?, self.value(b, lane)?);
                    let x = match op {
                        "v_add_u32" => a.wrapping_add(b),
                        "v_sub_u32" => a.wrapping_sub(b),
                        "v_subrev_u32" => b.wrapping_sub(a),
                        "v_mul_u32_u24" => (a & 0xffffff).wrapping_mul(b & 0xffffff),
                        "v_lshlrev_b32" => b.wrapping_shl(a),
                        "v_xor_b32" => a ^ b,
                        "v_or_b32" => a | b,
                        "v_and_b32" => a & b,
                        "v_lshrrev_b32" => b.wrapping_shr(a),
                        "v_ashrrev_i32" => ((b as i32).wrapping_shr(a)) as u32,
                        "v_mul_lo_u32" => a.wrapping_mul(b),
                        "v_mul_hi_u32" => ((u64::from(a) * u64::from(b)) >> 32) as u32,
                        _ => {
                            let signed = |v: u32| ((v << 8) as i32) >> 8;
                            signed(a).wrapping_mul(signed(b)) as u32
                        }
                    };
                    self.v[d][lane].write(Word::Ready(x))?;
                }
            }
            _ => return Err("unsupported instruction or operands".into()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            let exec_ds =
                |w: &mut Wave, text: &str, lds: &mut [Option<u32>], report: &mut Report| {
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
}
