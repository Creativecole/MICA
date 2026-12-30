//! Bytecode fast-path execution for hot Wave64 instructions.

use super::{LdsWord, ParsedInstruction, RegFile, Report, VmOp, Wave, Word};
use crate::bytecode::{
    BranchKind, FastOp, FastScalarDst, FastScalarSrc, FastVecSrc, MfmaShape, SCmpOp, SaluBinOp,
    ValuBinOp,
};
use crate::mem::MemSpace;

impl Wave {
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
            FastScalarSrc::Vccz => Ok(u32::from(self.read_vcc()? == 0)),
            FastScalarSrc::Execz => Ok(u32::from(self.exec == 0)),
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
            FastVecSrc::Vccz => Ok(u32::from(self.read_vcc()? == 0)),
            FastVecSrc::Execz => Ok(u32::from(self.exec == 0)),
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
    pub(super) fn exec_waitcnt(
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
    pub(crate) fn exec_fast(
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
}
