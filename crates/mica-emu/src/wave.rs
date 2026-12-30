mod alu_cdna;
mod alu_ext;
mod buf_fmt;
mod buffer;
mod dispatch;
mod ds;
mod ds2;
mod fast;
mod flat;
mod fp;
mod global;
mod matrix;
mod matrix_ext;
mod memory;
mod scalar;
mod scalar_ext;
#[cfg(test)]
mod tests;
mod vector;

use super::{Report, KERNARG, PRIVATE_APERTURE, PRIVATE_APERTURE_HI, SHARED_APERTURE_HI};
pub(crate) use fp::FpMode;
use fp::CANONICAL_NAN;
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

enum VmOp {
    BufferDword(usize, u64, RegFile),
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
            Op::Named(n) if matches!(n.as_str(), "vccz" | "src_vccz") => {
                Ok(u32::from(self.read_vcc()? == 0))
            }
            Op::Named(n) if matches!(n.as_str(), "execz" | "src_execz") => {
                Ok(u32::from(self.exec == 0))
            }
            Op::Named(n) if matches!(n.as_str(), "scc" | "src_scc") => {
                Ok(u32::from(self.scc.ok_or("undefined SCC")?))
            }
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
}
