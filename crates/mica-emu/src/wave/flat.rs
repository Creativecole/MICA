//! `SCRATCH` (per-lane private memory) and `FLAT` (unified aperture routing to Global, LDS, or Scratch).
use super::global::{
    apply_atomic_u32, apply_atomic_u64, atomic_shape, decode_subdword_load, mem_access_spec,
};
use super::{reg, LdsWord, Op, ParsedInstruction, RegFile, Report, VmOp, Wave, Word};
use crate::mem::MemSpace;
use crate::{PRIVATE_APERTURE_HI, SHARED_APERTURE_HI};

impl Wave {
    #[inline]
    fn scratch_read_bytes(
        &self,
        lane: usize,
        start: usize,
        len: usize,
    ) -> Result<[u8; 16], String> {
        let mem = self
            .scratch
            .get(lane)
            .ok_or_else(|| format!("lane {lane}: scratch memory not allocated"))?;
        let end = start.checked_add(len).ok_or("SCRATCH offset overflow")?;
        if end > mem.len() || len > 16 {
            return Err(format!(
                "lane {lane}: SCRATCH out of bounds at {start} (size {})",
                mem.len()
            ));
        }
        let mut out = [0u8; 16];
        out[..len].copy_from_slice(&mem[start..end]);
        // Overlay any deferred scratch writes during alternate replay (only when pending).
        if let Some(pm) = &self.pending {
            pm.overlay_scratch(lane, start, &mut out[..len]);
        }
        Ok(out)
    }

    #[inline]
    fn scratch_write_bytes(
        &mut self,
        lane: usize,
        start: usize,
        value: u32,
        len: usize,
    ) -> Result<(), String> {
        let mem_len = self
            .scratch
            .get(lane)
            .ok_or_else(|| format!("lane {lane}: scratch memory not allocated"))?
            .len();
        let end = start.checked_add(len).ok_or("SCRATCH offset overflow")?;
        if end > mem_len || len > 4 {
            return Err(format!(
                "lane {lane}: SCRATCH out of bounds at {start} (size {mem_len})"
            ));
        }
        let data = value.to_le_bytes();
        if let Some(pm) = &mut self.pending {
            pm.push_scratch_store(lane, start, data, len);
        } else {
            self.scratch[lane][start..end].copy_from_slice(&data[..len]);
        }
        Ok(())
    }

    pub(super) fn scratch(
        &mut self,
        i: &ParsedInstruction,
        report: &mut Report,
    ) -> Result<(), String> {
        let suffix = i
            .mnemonic
            .strip_prefix("scratch_")
            .ok_or("invalid SCRATCH op")?;
        let Some((load, width, bytes, signed, keep_d16, write_hi16)) = mem_access_spec(suffix)
        else {
            return Err(format!("unsupported SCRATCH instruction {}", i.mnemonic));
        };
        let [a, b, s] = i.operands.as_slice() else {
            return Err("invalid SCRATCH operands".into());
        };
        if !load {
            self.begin_store();
        }
        let (addr_op, data_op) = if load { (b, a) } else { (a, b) };
        let (data_file, d) = self.vector_range(data_op, width)?;
        let imm = i.offset_mod().unwrap_or(0);
        let addr_is_off = matches!(addr_op, Op::Named(n) if n == "off");
        let vaddr_reg = if addr_is_off {
            0
        } else {
            reg(addr_op, RegFile::V, 1)?
        };
        let sbase: i64 = if matches!(s, Op::Named(n) if n == "off") {
            0
        } else {
            i64::from(self.scalar(s)?)
        };
        for lane in self.active() {
            let voff: i64 = if addr_is_off {
                0
            } else {
                i64::from(self.v[vaddr_reg][lane].read()?)
            };
            let off = sbase + voff + imm;
            let start = usize::try_from(off).map_err(|_| "negative SCRATCH offset")?;
            if start % bytes.min(4) != 0 {
                return Err(format!("lane {lane}: unaligned SCRATCH access at {start}"));
            }
            if load {
                let raw = self.scratch_read_bytes(lane, start, bytes)?;
                if bytes < 4 {
                    let old = self.vectors(data_file)[d][lane];
                    let val = decode_subdword_load(&raw, bytes, signed, keep_d16, write_hi16, old);
                    self.vectors(data_file)[d][lane].write(Word::Pending(val))?;
                    report.loads += 1;
                } else {
                    for (j, word) in raw[..bytes].chunks_exact(4).enumerate() {
                        self.vectors(data_file)[d + j][lane]
                            .write(Word::Pending(u32::from_le_bytes(word.try_into().unwrap())))?;
                    }
                    report.loads += u64::from(width);
                }
            } else if bytes < 4 {
                let mut val = self.vectors(data_file)[d][lane].read()?;
                if write_hi16 {
                    val >>= 16;
                }
                self.scratch_write_bytes(lane, start, val, bytes)?;
                report.stores += 1;
            } else {
                for j in 0..usize::from(width) {
                    let val = self.vectors(data_file)[d + j][lane].read()?;
                    self.scratch_write_bytes(lane, start + j * 4, val, 4)?;
                }
                report.stores += u64::from(width);
            }
        }
        self.vm.push_back(if load {
            VmOp::Load(d..d + usize::from(width), self.exec, data_file)
        } else {
            VmOp::Store
        });
        Ok(())
    }

    #[inline]
    fn read_lds_byte(&self, byte: usize, lds: &[Option<u32>]) -> Result<LdsWord, String> {
        let word_idx = byte / 4;
        if word_idx >= lds.len() {
            return Err(format!("invalid LDS byte address {byte}"));
        }
        self.check_ds(word_idx, 1)?;
        let word = match self.read_local(word_idx) {
            Some(w) => w,
            None => match lds[word_idx] {
                Some(v) => LdsWord::Value(v),
                None => LdsWord::Unpublished((word_idx * 4) as u32),
            },
        };
        Ok(word)
    }

    #[inline]
    fn lds_rmw_word(
        &mut self,
        word_idx: usize,
        lds: &[Option<u32>],
        byte_off: usize,
        len: usize,
        val: u32,
    ) -> Result<(), String> {
        if word_idx >= lds.len() {
            return Err(format!("invalid LDS address {}", word_idx * 4));
        }
        self.check_ds(word_idx, 1)?;
        let cur = self
            .ds_writes
            .iter()
            .rev()
            .find_map(|&(idx, w)| (idx == word_idx).then_some(w))
            .or_else(|| self.read_local(word_idx))
            .or_else(|| lds[word_idx].map(LdsWord::Value));
        let mut bytes = match cur {
            Some(LdsWord::Value(v)) => v.to_le_bytes(),
            Some(LdsWord::Unpublished(_)) | None => [0u8; 4],
        };
        let src = val.to_le_bytes();
        bytes[byte_off..byte_off + len].copy_from_slice(&src[..len]);
        if let Some(mem) = &mut self.pending {
            mem.record_ds_write(word_idx);
        }
        self.ds_writes
            .push((word_idx, LdsWord::Value(u32::from_le_bytes(bytes))));
        Ok(())
    }

    pub(super) fn flat(
        &mut self,
        i: &ParsedInstruction,
        lds: &[Option<u32>],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let suffix = i.mnemonic.strip_prefix("flat_").ok_or("invalid FLAT op")?;
        if let Some(kind) = suffix.strip_prefix("atomic_") {
            return self.flat_atomic(kind, i, lds, buffers, report);
        }
        let Some((load, width, bytes, signed, keep_d16, write_hi16)) = mem_access_spec(suffix)
        else {
            return Err(format!("unsupported FLAT instruction {}", i.mnemonic));
        };
        let [a, b] = i.operands.as_slice() else {
            return Err("invalid FLAT operands".into());
        };
        let (addr_op, data_op) = if load { (b, a) } else { (a, b) };
        let vaddr = reg(addr_op, RegFile::V, 2)?;
        let (data_file, d) = self.vector_range(data_op, width)?;
        let imm = i.offset_mod().unwrap_or(0);

        let mut vm_mask = 0u64;
        let mut lds_mask = 0u64;
        let mut vm_store_begun = false;
        let mut lds_read_begun = false;

        for lane in self.active() {
            let lo = self.v[vaddr][lane].read()?;
            let hi = self.v[vaddr + 1][lane].read()?;
            let eff = (u64::from(lo) | (u64::from(hi) << 32))
                .checked_add_signed(imm)
                .ok_or("FLAT address overflow")?;
            let hi32 = (eff >> 32) as u32;
            let start = eff as u32 as usize;
            if start % bytes.min(4) != 0 {
                return Err(format!("lane {lane}: unaligned FLAT access at {start}"));
            }
            if hi32 == SHARED_APERTURE_HI {
                lds_mask |= 1u64 << lane;
                let word_idx = start / 4;
                if bytes < 4 {
                    if load {
                        if !lds_read_begun {
                            if let Some(mem) = &mut self.pending {
                                mem.begin_read();
                            }
                            lds_read_begun = true;
                        }
                        if let Some(mem) = &mut self.pending {
                            mem.read(word_idx);
                        }
                        let lw = self.read_lds_byte(start, lds)?;
                        let pending = match lw {
                            LdsWord::Value(w) => {
                                let raw = w.to_le_bytes();
                                let slice = &raw[start % 4..start % 4 + bytes];
                                let old = self.vectors(data_file)[d][lane];
                                Word::Pending(decode_subdword_load(
                                    slice, bytes, signed, keep_d16, write_hi16, old,
                                ))
                            }
                            LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                        };
                        self.vectors(data_file)[d][lane].write(pending)?;
                        report.loads += 1;
                    } else {
                        let mut val = self.vectors(data_file)[d][lane].read()?;
                        if write_hi16 {
                            val >>= 16;
                        }
                        self.lds_rmw_word(word_idx, lds, start % 4, bytes, val)?;
                        report.stores += 1;
                    }
                } else {
                    if word_idx + usize::from(width) > lds.len() {
                        return Err(format!("lane {lane}: invalid FLAT LDS address {start}"));
                    }
                    self.check_ds(word_idx, usize::from(width))?;
                    if load {
                        if !lds_read_begun {
                            if let Some(mem) = &mut self.pending {
                                mem.begin_read();
                            }
                            lds_read_begun = true;
                        }
                        for j in 0..usize::from(width) {
                            if let Some(mem) = &mut self.pending {
                                mem.read(word_idx + j);
                            }
                            let lw = match self.read_local(word_idx + j) {
                                Some(w) => w,
                                None => match lds[word_idx + j] {
                                    Some(v) => LdsWord::Value(v),
                                    None => LdsWord::Unpublished((start + j * 4) as u32),
                                },
                            };
                            let pending = match lw {
                                LdsWord::Value(v) => Word::Pending(v),
                                LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                            };
                            self.vectors(data_file)[d + j][lane].write(pending)?;
                        }
                        report.loads += u64::from(width);
                    } else {
                        for j in 0..usize::from(width) {
                            let val = match self.vectors(data_file)[d + j][lane].read_or_poison()? {
                                Ok(v) => LdsWord::Value(v),
                                Err(orig) => LdsWord::Unpublished(orig),
                            };
                            if let Some(mem) = &mut self.pending {
                                mem.record_ds_write(word_idx + j);
                            }
                            self.ds_writes.push((word_idx + j, val));
                        }
                        report.stores += u64::from(width);
                    }
                }
            } else if hi32 == PRIVATE_APERTURE_HI {
                vm_mask |= 1u64 << lane;
                if !load && !vm_store_begun {
                    self.begin_store();
                    vm_store_begun = true;
                }
                if load {
                    let raw = self.scratch_read_bytes(lane, start, bytes)?;
                    if bytes < 4 {
                        let old = self.vectors(data_file)[d][lane];
                        let val =
                            decode_subdword_load(&raw, bytes, signed, keep_d16, write_hi16, old);
                        self.vectors(data_file)[d][lane].write(Word::Pending(val))?;
                        report.loads += 1;
                    } else {
                        for (j, word) in raw[..bytes].chunks_exact(4).enumerate() {
                            self.vectors(data_file)[d + j][lane].write(Word::Pending(
                                u32::from_le_bytes(word.try_into().unwrap()),
                            ))?;
                        }
                        report.loads += u64::from(width);
                    }
                } else if bytes < 4 {
                    let mut val = self.vectors(data_file)[d][lane].read()?;
                    if write_hi16 {
                        val >>= 16;
                    }
                    self.scratch_write_bytes(lane, start, val, bytes)?;
                    report.stores += 1;
                } else {
                    for j in 0..usize::from(width) {
                        let val = self.vectors(data_file)[d + j][lane].read()?;
                        self.scratch_write_bytes(lane, start + j * 4, val, 4)?;
                    }
                    report.stores += u64::from(width);
                }
            } else if (2..65536).contains(&hi32) {
                let index = (hi32 - 2) as usize;
                if !buffers.can_access(index, start, bytes) {
                    if buffers.buf_len(index).is_none() {
                        return Err("unmapped FLAT global buffer".into());
                    }
                    return Err(format!(
                        "lane {lane}: buffer {index} out of bounds at {start}"
                    ));
                }
                vm_mask |= 1u64 << lane;
                if !load && !vm_store_begun {
                    self.begin_store();
                    vm_store_begun = true;
                }
                if let Some(event) = report.event() {
                    if event.lane == lane {
                        event.global = Some(crate::trace::Global {
                            buffer: index as u64,
                            byte_offset: start as u64,
                            suppressed: false,
                        });
                    }
                }
                if load {
                    let raw = buffers.read_bytes(index, start, bytes).ok_or_else(|| {
                        format!("lane {lane}: buffer {index} out of bounds at {start}")
                    })?;
                    if bytes < 4 {
                        let old = self.vectors(data_file)[d][lane];
                        let val =
                            decode_subdword_load(&raw, bytes, signed, keep_d16, write_hi16, old);
                        self.vectors(data_file)[d][lane].write(Word::Pending(val))?;
                        report.loads += 1;
                    } else {
                        for (j, word) in raw[..bytes].chunks_exact(4).enumerate() {
                            self.vectors(data_file)[d + j][lane].write(Word::Pending(
                                u32::from_le_bytes(word.try_into().unwrap()),
                            ))?;
                        }
                        report.loads += u64::from(width);
                    }
                } else if bytes < 4 {
                    let mut val = self.vectors(data_file)[d][lane].read()?;
                    if write_hi16 {
                        val >>= 16;
                    }
                    self.store_direct(index, start, val, bytes, buffers)?;
                    report.stores += 1;
                } else {
                    for j in 0..usize::from(width) {
                        let val = self.vectors(data_file)[d + j][lane].read()?;
                        self.store_direct(index, start + j * 4, val, 4, buffers)?;
                    }
                    report.stores += u64::from(width);
                }
            } else {
                return Err(format!("lane {lane}: invalid FLAT pointer {eff:#x}"));
            }
        }

        if vm_mask != 0 {
            self.vm.push_back(if load {
                VmOp::Load(d..d + usize::from(width), vm_mask, data_file)
            } else {
                VmOp::Store
            });
        }
        if lds_mask != 0 && load {
            self.ds_reads
                .push_back((d..d + usize::from(width), lds_mask, data_file));
        }
        Ok(())
    }

    fn flat_atomic(
        &mut self,
        kind: &str,
        i: &ParsedInstruction,
        lds: &[Option<u32>],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let (is_64, data_dw, vdst_dw) = atomic_shape(kind)?;
        let (has_dst, addr_op, data_op) = match i.operands.as_slice() {
            [dst, addr, data] => (Some(dst), addr, data),
            [addr, data] => (None, addr, data),
            _ => return Err("invalid FLAT atomic operands".into()),
        };
        let vaddr = reg(addr_op, RegFile::V, 2)?;
        let (data_file, data_v) = self.vector_range(data_op, data_dw)?;
        let d_pair = has_dst.map(|d| self.vector_range(d, vdst_dw)).transpose()?;
        let imm = i.offset_mod().unwrap_or(0);
        let bytes = if is_64 { 8 } else { 4 };

        let mut vm_mask = 0u64;
        let mut lds_mask = 0u64;
        let mut vm_store_begun = false;
        let mut lds_read_begun = false;

        for lane in self.active() {
            let lo = self.v[vaddr][lane].read()?;
            let hi = self.v[vaddr + 1][lane].read()?;
            let eff = (u64::from(lo) | (u64::from(hi) << 32))
                .checked_add_signed(imm)
                .ok_or("FLAT atomic address overflow")?;
            let hi32 = (eff >> 32) as u32;
            let start = eff as u32 as usize;
            if start % bytes != 0 {
                return Err(format!("lane {lane}: unaligned FLAT atomic at {start}"));
            }
            if hi32 == SHARED_APERTURE_HI {
                lds_mask |= 1u64 << lane;
                let idx = start / 4;
                if idx + bytes / 4 > lds.len() {
                    return Err(format!("lane {lane}: invalid FLAT LDS atomic at {start}"));
                }
                self.check_ds(idx, bytes / 4)?;
                let read_word = |w: &Wave, wi: usize| -> Result<u32, String> {
                    let prior = w
                        .ds_writes
                        .iter()
                        .rev()
                        .find_map(|&(k, val)| (k == wi).then_some(val));
                    match prior.or_else(|| w.read_local(wi)) {
                        Some(LdsWord::Value(v)) => Ok(v),
                        Some(LdsWord::Unpublished(orig)) => {
                            Err(format!("lane {lane}: atomic on unpublished LDS {orig}"))
                        }
                        None => lds[wi].ok_or_else(|| {
                            format!("lane {lane}: atomic on unpublished LDS {}", wi * 4)
                        }),
                    }
                };
                if d_pair.is_some() && !lds_read_begun {
                    if let Some(mem) = &mut self.pending {
                        mem.begin_read();
                    }
                    lds_read_begun = true;
                }
                if is_64 {
                    let old_lo = read_word(self, idx)?;
                    let old_hi = read_word(self, idx + 1)?;
                    let old = u64::from(old_lo) | (u64::from(old_hi) << 32);
                    let d0 = u64::from(self.vectors(data_file)[data_v][lane].read()?)
                        | (u64::from(self.vectors(data_file)[data_v + 1][lane].read()?) << 32);
                    let d1 = if data_dw == 4 {
                        u64::from(self.vectors(data_file)[data_v + 2][lane].read()?)
                            | (u64::from(self.vectors(data_file)[data_v + 3][lane].read()?) << 32)
                    } else {
                        0
                    };
                    let next = apply_atomic_u64(kind, old, d0, d1)?;
                    if let Some(mem) = &mut self.pending {
                        if d_pair.is_some() {
                            mem.read(idx);
                            mem.read(idx + 1);
                        }
                        mem.record_ds_write(idx);
                        mem.record_ds_write(idx + 1);
                    }
                    self.ds_writes.push((idx, LdsWord::Value(next as u32)));
                    self.ds_writes
                        .push((idx + 1, LdsWord::Value((next >> 32) as u32)));
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old as u32))?;
                        self.vectors(df)[d + 1][lane].write(Word::Pending((old >> 32) as u32))?;
                    }
                    report.stores += 2;
                } else {
                    let old = read_word(self, idx)?;
                    let d0 = self.vectors(data_file)[data_v][lane].read()?;
                    let d1 = if data_dw == 2 {
                        self.vectors(data_file)[data_v + 1][lane].read()?
                    } else {
                        0
                    };
                    let next = apply_atomic_u32(kind, old, d0, d1, self.fp)?;
                    if let Some(mem) = &mut self.pending {
                        if d_pair.is_some() {
                            mem.read(idx);
                        }
                        mem.record_ds_write(idx);
                    }
                    self.ds_writes.push((idx, LdsWord::Value(next)));
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old))?;
                    }
                    report.stores += 1;
                }
            } else if hi32 == PRIVATE_APERTURE_HI {
                vm_mask |= 1u64 << lane;
                if !vm_store_begun {
                    self.begin_store();
                    vm_store_begun = true;
                }
                if is_64 {
                    let raw = self.scratch_read_bytes(lane, start, 8)?;
                    let old = u64::from_le_bytes(raw[..8].try_into().unwrap());
                    let d0 = u64::from(self.vectors(data_file)[data_v][lane].read()?)
                        | (u64::from(self.vectors(data_file)[data_v + 1][lane].read()?) << 32);
                    let d1 = if data_dw == 4 {
                        u64::from(self.vectors(data_file)[data_v + 2][lane].read()?)
                            | (u64::from(self.vectors(data_file)[data_v + 3][lane].read()?) << 32)
                    } else {
                        0
                    };
                    let next = apply_atomic_u64(kind, old, d0, d1)?;
                    self.scratch_write_bytes(lane, start, next as u32, 4)?;
                    self.scratch_write_bytes(lane, start + 4, (next >> 32) as u32, 4)?;
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old as u32))?;
                        self.vectors(df)[d + 1][lane].write(Word::Pending((old >> 32) as u32))?;
                    }
                    report.stores += 2;
                } else {
                    let raw = self.scratch_read_bytes(lane, start, 4)?;
                    let old = u32::from_le_bytes(raw[..4].try_into().unwrap());
                    let d0 = self.vectors(data_file)[data_v][lane].read()?;
                    let d1 = if data_dw == 2 {
                        self.vectors(data_file)[data_v + 1][lane].read()?
                    } else {
                        0
                    };
                    let next = apply_atomic_u32(kind, old, d0, d1, self.fp)?;
                    self.scratch_write_bytes(lane, start, next, 4)?;
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old))?;
                    }
                    report.stores += 1;
                }
            } else if (2..65536).contains(&hi32) {
                let index = (hi32 - 2) as usize;
                if !buffers.can_access(index, start, bytes) {
                    return Err(format!(
                        "lane {lane}: invalid FLAT atomic address in buffer {index} at {start}"
                    ));
                }
                vm_mask |= 1u64 << lane;
                if !vm_store_begun {
                    self.begin_store();
                    vm_store_begun = true;
                }
                if is_64 {
                    let lo = buffers
                        .read_u32(index, start)
                        .ok_or("FLAT atomic read out of bounds")?;
                    let hi = buffers
                        .read_u32(index, start + 4)
                        .ok_or("FLAT atomic read out of bounds")?;
                    let lo = self
                        .pending
                        .as_ref()
                        .map_or(lo, |pm| pm.read_u32_overlay(index, start, lo));
                    let hi = self
                        .pending
                        .as_ref()
                        .map_or(hi, |pm| pm.read_u32_overlay(index, start + 4, hi));
                    let old = u64::from(lo) | (u64::from(hi) << 32);
                    let d0 = u64::from(self.vectors(data_file)[data_v][lane].read()?)
                        | (u64::from(self.vectors(data_file)[data_v + 1][lane].read()?) << 32);
                    let d1 = if data_dw == 4 {
                        u64::from(self.vectors(data_file)[data_v + 2][lane].read()?)
                            | (u64::from(self.vectors(data_file)[data_v + 3][lane].read()?) << 32)
                    } else {
                        0
                    };
                    let next = apply_atomic_u64(kind, old, d0, d1)?;
                    self.store_direct(index, start, next as u32, 4, buffers)?;
                    self.store_direct(index, start + 4, (next >> 32) as u32, 4, buffers)?;
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old as u32))?;
                        self.vectors(df)[d + 1][lane].write(Word::Pending((old >> 32) as u32))?;
                    }
                    report.stores += 2;
                } else {
                    let old = buffers
                        .read_u32(index, start)
                        .ok_or("FLAT atomic read out of bounds")?;
                    let old = self
                        .pending
                        .as_ref()
                        .map_or(old, |pm| pm.read_u32_overlay(index, start, old));
                    let d0 = self.vectors(data_file)[data_v][lane].read()?;
                    let d1 = if data_dw == 2 {
                        self.vectors(data_file)[data_v + 1][lane].read()?
                    } else {
                        0
                    };
                    let next = apply_atomic_u32(kind, old, d0, d1, self.fp)?;
                    self.store_direct(index, start, next, 4, buffers)?;
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old))?;
                    }
                    report.stores += 1;
                }
            } else {
                return Err(format!("lane {lane}: invalid FLAT atomic pointer {eff:#x}"));
            }
        }
        if vm_mask != 0 {
            self.vm.push_back(if let Some((df, d)) = d_pair {
                VmOp::AtomicLoad(d..d + usize::from(vdst_dw), vm_mask, df)
            } else {
                VmOp::Store
            });
        }
        if lds_mask != 0 {
            if let Some((df, d)) = d_pair {
                self.ds_reads
                    .push_back((d..d + usize::from(vdst_dw), lds_mask, df));
            }
        }
        Ok(())
    }
}
