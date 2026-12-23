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
}
