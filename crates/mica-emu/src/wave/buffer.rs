//! MUBUF global memory loads, stores, LDS DMA, and buffer atomics.

use super::{
    global, reg, LdsWord, ParsedInstruction, ParsedMod, RegFile, Report, VmOp, Wave, Word,
};
use crate::mem::MemSpace;
use crate::trace;

impl Wave {
    // Two full dword MUBUF loads to the same lane retire in issue order.
    // The older load keeps its counter position but must never publish
    // the younger value on a partial wait. Other queues still conflict.
    fn stage_buffer_word(
        &mut self,
        file: RegFile,
        dst: usize,
        lane: usize,
        bits: u32,
        single: bool,
    ) -> Result<(), String> {
        if single && matches!(self.vectors(file)[dst][lane], Word::Pending(_)) {
            let bit = 1u64 << lane;
            for op in self.vm.iter_mut().rev() {
                if let VmOp::BufferDword(d, mask, f) = op {
                    if *d == dst && *f == file && *mask & bit != 0 {
                        *mask &= !bit;
                        self.vectors(file)[dst][lane] = Word::Pending(bits);
                        return Ok(());
                    }
                }
            }
        }
        self.vectors(file)[dst][lane].write(Word::Pending(bits))
    }

    pub(super) fn buffer(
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
        let dma = i.has_lds_mod();
        if dma && !matches!(op, "buffer_load_dword" | "buffer_load_dwordx4") {
            return Err("unsupported VM-to-LDS instruction".into());
        }
        if dma && op == "buffer_load_dwordx4" && self.target != mica_isa::Target::Gfx950 {
            return Err("buffer_load_dwordx4 lds requires gfx950".into());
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
    pub(super) fn buffer_raw(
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
        let dma_dw = usize::from(width);
        if dma {
            if dma_dw == 4 && self.target != mica_isa::Target::Gfx950 {
                return Err("buffer_load_dwordx4 lds requires gfx950".into());
            }
            if imm != 0 {
                return Err("unsupported immediate on VM-to-LDS".into());
            }
            let byte = self.m0.read()? as usize;
            start = byte / 4;
            let align = dma_dw * 4;
            if byte % align != 0 || start + self.lanes * dma_dw > lds_words {
                return Err(format!("invalid M0 LDS destination {byte}"));
            }
            writes.reserve(self.lanes * dma_dw);
        }
        for lane in self.active() {
            let off = self.v[voff][lane]
                .read()?
                .checked_add(imm)
                .and_then(|n| n.checked_add(scalar))
                .ok_or("offset overflow")?;
            if let Some(event) = report.event() {
                if event.lane == lane {
                    event.global = Some(trace::Global {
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
                        Word::Ready(v) => v,
                        // Fresh VGPRs commonly receive a low-half `*_d16` load before `*_d16_hi`.
                        Word::Undefined => 0,
                        Word::Pending(_) | Word::PendingUnpublished(_) => {
                            return Err("read before s_waitcnt".into());
                        }
                        Word::Unpublished(byte) => {
                            return Err(format!("unpublished LDS address {byte}"));
                        }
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
                        writes.push((start + lane * dma_dw + j, LdsWord::Value(0)))
                    } else if let Some((file, d)) = data.filter(|_| load) {
                        self.stage_buffer_word(file, d + j, lane, 0, width == 1)?;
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
                        self.stage_buffer_word(file, d + j, lane, bits, width == 1)?
                    } else {
                        writes.push((start + lane * dma_dw + j, LdsWord::Value(bits)))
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
            let offsets: [u32; 64] = std::array::from_fn(|l| ((start + l * dma_dw) * 4) as u32);
            let op_name = if dma_dw == 4 {
                "buffer_load_dwordx4_lds"
            } else {
                "buffer_load_dword_lds"
            };
            report.record_lds(op_name, &offsets[..self.lanes], dma_dw, self.exec);
        }
        self.vm.push_back(match data {
            None => VmOp::ToLds(writes),
            Some((file, d)) if load && elem_bytes == 4 && width == 1 => {
                VmOp::BufferDword(d, self.exec, file)
            }
            Some((file, d)) if load => VmOp::Load(d..d + usize::from(width), self.exec, file),
            Some(_) => VmOp::Store,
        });
        Ok(())
    }
}
