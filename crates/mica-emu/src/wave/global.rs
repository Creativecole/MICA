//! Scalar base plus per-lane byte offsets, or 64-bit VGPR addresses in virtual device memory.
use super::{reg, Op, ParsedInstruction, RegFile, Report, VmOp, Wave, Word};
use crate::mem::MemSpace;

impl Wave {
    pub(super) fn global(
        &mut self,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        if matches!(
            i.mnemonic.as_str(),
            "global_atomic_add" | "global_atomic_add_f32"
        ) {
            return self.global_atomic(i, buffers, report);
        }
        let [a, b, s] = i.operands.as_slice() else {
            return Err("invalid GLOBAL operands".into());
        };
        let (load, width, bytes) = match i.mnemonic.as_str() {
            "global_load_dword" => (true, 1, 4),
            "global_load_dwordx2" => (true, 2, 8),
            "global_load_dwordx4" => (true, 4, 16),
            "global_store_short" => (false, 1, 2),
            "global_store_dword" => (false, 1, 4),
            "global_store_dwordx2" => (false, 2, 8),
            "global_store_dwordx4" => (false, 4, 16),
            _ => return Err("unsupported GLOBAL access".into()),
        };
        if !load {
            self.begin_store();
        }
        let (addr, data) = if load { (b, a) } else { (a, b) };
        let d = reg(data, RegFile::V, width)?;
        let imm = i.offset_mod().unwrap_or(0);
        if matches!(s, Op::Named(n) if n == "off") {
            let vaddr = reg(addr, RegFile::V, 2)?;
            for lane in self.active() {
                let lo = self.v[vaddr][lane].read()?;
                let hi = self.v[vaddr + 1][lane].read()?;
                let full = u64::from(lo) | (u64::from(hi) << 32);
                let eff = full
                    .checked_add_signed(imm)
                    .ok_or("GLOBAL address overflow")?;
                let index = (eff >> 32).checked_sub(2).ok_or("invalid GLOBAL pointer")?;
                let start = eff as u32 as usize;
                if !buffers.can_access(index as usize, start, bytes) {
                    if buffers.buf_len(index as usize).is_none() {
                        return Err("unmapped GLOBAL buffer".into());
                    }
                    return Err(format!(
                        "lane {lane}: buffer {index} out of bounds at {start}"
                    ));
                }
                if start % bytes.min(4) != 0 {
                    return Err("unaligned GLOBAL access".into());
                }
                if let Some(event) = report.event() {
                    if event.lane == lane {
                        event.global = Some(crate::trace::Global {
                            buffer: index,
                            byte_offset: start as u64,
                            suppressed: false,
                        });
                    }
                }
                if load {
                    let raw = buffers
                        .read_bytes(index as usize, start, bytes)
                        .ok_or_else(|| {
                            format!("lane {lane}: buffer {index} out of bounds at {start}")
                        })?;
                    for (j, word) in raw[..bytes].chunks_exact(4).enumerate() {
                        self.v[d + j][lane]
                            .write(Word::Pending(u32::from_le_bytes(word.try_into().unwrap())))?;
                    }
                    report.loads += u64::from(width);
                } else {
                    for j in 0..usize::from(width) {
                        let lo = j * 4;
                        let hi = (lo + 4).min(bytes);
                        self.store_direct(
                            index as usize,
                            start + lo,
                            self.v[d + j][lane].read()?,
                            hi - lo,
                            buffers,
                        )?;
                    }
                    report.stores += u64::from(width);
                }
            }
            self.vm.push_back(if load {
                VmOp::Load(d..d + usize::from(width), self.exec, RegFile::V)
            } else {
                VmOp::Store
            });
            return Ok(());
        }
        let base = self.pair(reg(s, RegFile::S, 2)?)?;
        let index = (base >> 32)
            .checked_sub(2)
            .ok_or("invalid GLOBAL pointer")?;
        if buffers.buf_len(index as usize).is_none() {
            return Err("unmapped GLOBAL buffer".into());
        }
        for lane in self.active() {
            let off = i64::from(base as u32) + i64::from(self.value(addr, lane)?) + imm;
            let start = usize::try_from(off).map_err(|_| "negative GLOBAL offset")?;
            if start % bytes.min(4) != 0 {
                return Err("unaligned GLOBAL access".into());
            }
            if !buffers.can_access(index as usize, start, bytes) {
                return Err(format!(
                    "lane {lane}: buffer {index} out of bounds at {off}"
                ));
            }
            if let Some(event) = report.event() {
                if event.lane == lane {
                    event.global = Some(crate::trace::Global {
                        buffer: index,
                        byte_offset: start as u64,
                        suppressed: false,
                    });
                }
            }
            if load {
                let raw = buffers
                    .read_bytes(index as usize, start, bytes)
                    .ok_or_else(|| format!("lane {lane}: buffer {index} out of bounds at {off}"))?;
                for (j, word) in raw[..bytes].chunks_exact(4).enumerate() {
                    self.v[d + j][lane]
                        .write(Word::Pending(u32::from_le_bytes(word.try_into().unwrap())))?;
                }
                report.loads += u64::from(width);
            } else {
                for j in 0..usize::from(width) {
                    let lo = j * 4;
                    let hi = (lo + 4).min(bytes);
                    self.store_direct(
                        index as usize,
                        start + lo,
                        self.v[d + j][lane].read()?,
                        hi - lo,
                        buffers,
                    )?;
                }
                report.stores += u64::from(width);
            }
        }
        self.vm.push_back(if load {
            VmOp::Load(d..d + usize::from(width), self.exec, RegFile::V)
        } else {
            VmOp::Store
        });
        Ok(())
    }

    fn global_atomic(
        &mut self,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let (has_dst, addr_op, data_op, saddr_op) = match i.operands.as_slice() {
            [dst, addr, data, s] => (Some(dst), addr, data, s),
            [addr, data, s] => (None, addr, data, s),
            _ => return Err("invalid GLOBAL atomic operands".into()),
        };
        let imm = i.offset_mod().unwrap_or(0);
        let is_f32 = i.mnemonic == "global_atomic_add_f32";
        let use_glc = has_dst.is_some();
        let d_reg = has_dst.map(|d| reg(d, RegFile::V, 1)).transpose()?;
        let data_v = reg(data_op, RegFile::V, 1)?;
        self.begin_store();

        for lane in self.active() {
            let (index, start) = if matches!(saddr_op, Op::Named(n) if n == "off") {
                let va = reg(addr_op, RegFile::V, 2)?;
                let full = u64::from(self.v[va][lane].read()?)
                    | (u64::from(self.v[va + 1][lane].read()?) << 32);
                let eff = full
                    .checked_add_signed(imm)
                    .ok_or("GLOBAL atomic address overflow")?;
                let idx = (eff >> 32)
                    .checked_sub(2)
                    .ok_or("invalid GLOBAL atomic pointer")? as usize;
                (idx, eff as u32 as usize)
            } else {
                let base = self.pair(reg(saddr_op, RegFile::S, 2)?)?;
                let idx = (base >> 32)
                    .checked_sub(2)
                    .ok_or("invalid GLOBAL atomic pointer")? as usize;
                let off = i64::from(base as u32) + i64::from(self.value(addr_op, lane)?) + imm;
                let st = usize::try_from(off).map_err(|_| "negative GLOBAL atomic offset")?;
                (idx, st)
            };
            if start % 4 != 0 || !buffers.can_access(index, start, 4) {
                return Err(format!(
                    "lane {lane}: invalid GLOBAL atomic address in buffer {index} at {start}"
                ));
            }
            let old = buffers
                .read_u32(index, start)
                .ok_or("GLOBAL atomic read out of bounds")?;
            let arg = self.v[data_v][lane].read()?;
            let next = if is_f32 {
                (f32::from_bits(old) + f32::from_bits(arg)).to_bits()
            } else {
                old.wrapping_add(arg)
            };
            self.store_direct(index, start, next, 4, buffers)?;
            if use_glc {
                if let Some(d) = d_reg {
                    self.v[d][lane].write(Word::Pending(old))?;
                }
            }
            report.stores += 1;
        }
        self.vm.push_back(if let Some(d) = d_reg {
            VmOp::Load(d..d + 1, self.exec, RegFile::V)
        } else {
            VmOp::Store
        });
        Ok(())
    }
}
