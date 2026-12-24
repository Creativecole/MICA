//! Extended CDNA 3/4 scalar ALU, hardware status/mode registers (`HW_REG_MODE` etc.),
//! `SMEM` atomics / buffer-store / scratch / memtime, and privileged instruction guards.
use super::global::{apply_atomic_u32, apply_atomic_u64, has_atomic_return_flag};
use super::{reg, ParsedInstruction, ParsedMod, RegFile, Report, Wave, Word};
use crate::mem::MemSpace;
use crate::{PRIVATE_APERTURE_HI, SHARED_APERTURE_HI};

pub(super) fn parse_smem_offset_mod(i: &ParsedInstruction) -> Result<i64, String> {
    for m in &i.mods {
        if let ParsedMod::KeyValue { key, value } = m {
            if key == "offset" {
                let (neg, rest) = if let Some(r) = value.strip_prefix('-') {
                    (true, r)
                } else {
                    (false, value.as_str())
                };
                let mag =
                    if let Some(h) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
                        i64::from_str_radix(h, 16)
                    } else {
                        rest.parse::<i64>()
                    }
                    .map_err(|_| format!("invalid SMEM offset modifier {value}"))?;
                return Ok(if neg { -mag } else { mag });
            }
        }
    }
    Ok(0)
}

fn parse_hwreg(op: &super::Op) -> Result<(u32, u32, u32), String> {
    // Returns (id, offset, size_bits).
    let raw = match op {
        super::Op::Int(v) => *v as u16,
        super::Op::Symbol(s) => {
            let inner = s
                .strip_prefix("hwreg(")
                .and_then(|t| t.strip_suffix(')'))
                .ok_or_else(|| format!("invalid hwreg {s}"))?;
            if let Some(hex) = inner
                .strip_prefix("0x")
                .or_else(|| inner.strip_prefix("0X"))
            {
                u16::from_str_radix(hex, 16).map_err(|_| format!("invalid hwreg {s}"))?
            } else {
                inner
                    .parse::<u16>()
                    .map_err(|_| format!("invalid hwreg {s}"))?
            }
        }
        _ => return Err(format!("invalid hwreg operand {op:?}")),
    };
    let id = u32::from(raw & 0x3f);
    let offset = u32::from((raw >> 6) & 0x1f);
    let size = u32::from(((raw >> 11) & 0x1f) + 1);
    Ok((id, offset, size))
}

impl Wave {
    pub(super) fn sync_mode_from_fp(&mut self) {
        let round = u32::from(self.fp.rounding & 3);
        let denorm = u32::from(self.fp.denorm & 3);
        self.mode_reg = (self.mode_reg & !0x33) | round | (denorm << 4);
    }

    pub(super) fn sync_fp_from_mode(&mut self) {
        self.fp.rounding = (self.mode_reg & 3) as u8;
        self.fp.denorm = ((self.mode_reg >> 4) & 3) as u8;
    }

    fn read_hwreg(&self, id: u32) -> u32 {
        match id {
            1 => self.mode_reg,    // HW_REG_MODE
            2 => self.status_reg,  // HW_REG_STATUS
            3 => self.trapsts_reg, // HW_REG_TRAPSTS
            4 => self.hw_id_reg,   // HW_REG_HW_ID
            15 => (PRIVATE_APERTURE_HI >> 16) | (SHARED_APERTURE_HI & 0xffff_0000), // HW_REG_SH_MEM_BASES (id=15)
            _ => 0,
        }
    }

    fn write_hwreg(&mut self, id: u32, val: u32) {
        match id {
            1 => {
                self.mode_reg = val;
                self.sync_fp_from_mode();
            }
            2 => self.status_reg = val,
            3 => self.trapsts_reg = val,
            _ => {}
        }
    }

    /// Handles remaining `SMEM`, `SOP1`, `SOP2`, `SOPK`, `SOPP`, `SOPC` instructions.
    /// Returns `Ok(true)` if handled, `Ok(false)` otherwise.
    pub(super) fn try_scalar_ext(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<bool, String> {
        use RegFile::S;
        // 1. Privileged instructions (explicitly rejected in user-mode Wave64 execution).
        if matches!(op, "s_rfe_b64" | "s_rfe_restore_b64" | "s_trap") {
            return Err(format!("unsupported instruction: privileged {op}"));
        }

        // 2. Remaining SOPP / cache / wave-control no-ops & halts.
        match (op, i.operands.as_slice()) {
            ("s_icache_inv" | "s_wakeup" | "s_set_valu_coexec_mode", _)
            | (
                "s_incperflevel" | "s_decperflevel" | "s_ttracedata" | "s_setvskip" | "s_sendmsg",
                _,
            ) => return Ok(true),
            ("s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_sendmsghalt", _) => {
                self.halted = true;
                self.retire_vm(0, buffers);
                return Ok(true);
            }
            ("s_sethalt" | "s_setkill", ops) => {
                let imm = ops
                    .first()
                    .map(|o| self.scalar(o))
                    .transpose()?
                    .unwrap_or(1);
                if (imm & 1) != 0 {
                    self.halted = true;
                    self.retire_vm(0, buffers);
                }
                return Ok(true);
            }
            (
                "s_dcache_discard" | "s_dcache_discard_x2" | "s_atc_probe" | "s_atc_probe_buffer",
                _,
            ) => return Ok(true),
            ("s_memtime" | "s_memrealtime", [dst]) => {
                let d = reg(dst, S, 2)?;
                let ts = self.ticks;
                self.s[d].write(Word::Pending(ts as u32))?;
                self.s[d + 1].write(Word::Pending((ts >> 32) as u32))?;
                return Ok(true);
            }
            _ => {}
        }

        // 3. SMEM atomics, buffer store, and scalar scratch.
        if let Some(kind) = op.strip_prefix("s_atomic_") {
            return self
                .exec_smem_atomic(kind, false, i, buffers, report)
                .map(|()| true);
        }
        if let Some(kind) = op.strip_prefix("s_buffer_atomic_") {
            return self
                .exec_smem_atomic(kind, true, i, buffers, report)
                .map(|()| true);
        }
        if let Some(sfx) = op.strip_prefix("s_buffer_store_") {
            let n: u16 = match sfx {
                "dword" => 1,
                "dwordx2" => 2,
                "dwordx4" => 4,
                _ => return Err(format!("unsupported {op}")),
            };
            let [src, rsrc, off] = i.operands.as_slice() else {
                return Err(format!("invalid operands for {op}"));
            };
            let s = reg(src, S, n)?;
            let r = reg(rsrc, S, 4)?;
            let base_lo = self.s[r].read()?;
            let base_hi = self.s[r + 1].read()?;
            let size = self.s[r + 2].read()? as usize;
            let index = u64::from(base_hi & 0xffff)
                .checked_sub(2)
                .ok_or("invalid scalar buffer pointer")? as usize;
            let base_off = match off {
                super::Op::Int(v) => *v,
                _ => i64::from(self.scalar(off)?),
            };
            let eff_off = base_off.wrapping_add(parse_smem_offset_mod(i)?);
            if eff_off < 0 {
                return Err("negative scalar buffer store offset".into());
            }
            let offset = eff_off as usize;
            for j in 0..usize::from(n) {
                let pos = offset + j * 4;
                if pos + 4 <= size {
                    let val = self.s[s + j].read()?;
                    if !buffers.write_bytes(index, base_lo as usize + pos, &val.to_le_bytes()) {
                        return Err("scalar buffer store out of bounds".into());
                    }
                    report.stores += 1;
                }
            }
            return Ok(true);
        }
        if op.starts_with("s_scratch_load_") || op.starts_with("s_scratch_store_") {
            let is_load = op.starts_with("s_scratch_load_");
            let n: u16 = if op.ends_with("x4") {
                4
            } else if op.ends_with("x2") {
                2
            } else {
                1
            };
            let [data_op, base_op, off_op] = i.operands.as_slice() else {
                return Err(format!("invalid operands for {op}"));
            };
            let d = reg(data_op, S, n)?;
            let ptr = self.pair(reg(base_op, S, 2)?)?;
            let base_off = match off_op {
                super::Op::Int(v) => *v,
                _ => i64::from(self.scalar(off_op)?),
            };
            let eff_off = base_off.wrapping_add(parse_smem_offset_mod(i)?);
            let start_i = i64::from(ptr as u32).wrapping_add(eff_off);
            if start_i < 0 {
                return Err(format!("scalar scratch OOB at {start_i}"));
            }
            let start = start_i as usize;
            let mem = self
                .scratch
                .get_mut(0)
                .ok_or("scalar scratch memory not allocated")?;
            if start + usize::from(n) * 4 > mem.len() {
                return Err(format!("scalar scratch OOB at {start}"));
            }
            if is_load {
                for j in 0..usize::from(n) {
                    let v = u32::from_le_bytes(
                        mem[start + j * 4..start + j * 4 + 4].try_into().unwrap(),
                    );
                    self.s[d + j].write(Word::Pending(v))?;
                }
                report.loads += u64::from(n);
            } else {
                for j in 0..usize::from(n) {
                    let v = self.s[d + j].read()?;
                    mem[start + j * 4..start + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                report.stores += u64::from(n);
            }
            return Ok(true);
        }

        // 4. Hardware register ops (SOPK).
        match (op, i.operands.as_slice()) {
            ("s_getreg_b32", [dst, hw_op]) => {
                let (id, off, size) = parse_hwreg(hw_op)?;
                let full = self.read_hwreg(id);
                let mask = if size >= 32 {
                    u32::MAX
                } else {
                    (1u32 << size) - 1
                };
                let val = (full >> off) & mask;
                self.s[reg(dst, S, 1)?].write(Word::Ready(val))?;
                return Ok(true);
            }
            ("s_setreg_b32", [hw_op, src]) => {
                let (id, off, size) = parse_hwreg(hw_op)?;
                let mask = if size >= 32 {
                    u32::MAX
                } else {
                    (1u32 << size) - 1
                };
                let old = self.read_hwreg(id);
                let nv = self.scalar(src)? & mask;
                self.write_hwreg(id, (old & !(mask << off)) | (nv << off));
                return Ok(true);
            }
            ("s_setreg_imm32_b32", [hw_op, super::Op::Int(imm)]) => {
                let (id, off, size) = parse_hwreg(hw_op)?;
                let mask = if size >= 32 {
                    u32::MAX
                } else {
                    (1u32 << size) - 1
                };
                let old = self.read_hwreg(id);
                let nv = (*imm as u32) & mask;
                self.write_hwreg(id, (old & !(mask << off)) | (nv << off));
                return Ok(true);
            }
            // Remaining SOP1 / SOP2
            ("s_cmov_b32", [dst, src]) => {
                if self.scc.ok_or("undefined SCC")? {
                    let v = self.scalar(src)?;
                    self.s[reg(dst, S, 1)?].write(Word::Ready(v))?;
                }
            }
            ("s_cmov_b64", [dst, src]) => {
                if self.scc.ok_or("undefined SCC")? {
                    let v = self.read_sgpr64(src)?;
                    self.write_sgpr64(dst, v)?;
                }
            }
            ("s_wqm_b32", [dst, src]) => {
                let x = self.scalar(src)?;
                let mut r = 0u32;
                for q in 0..8 {
                    let m = 0xfu32 << (q * 4);
                    if (x & m) != 0 {
                        r |= m;
                    }
                }
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_quadmask_b32", [dst, src]) => {
                let x = self.scalar(src)?;
                let mut r = 0u32;
                for q in 0..8 {
                    if (x & (0xfu32 << (q * 4))) != 0 {
                        r |= 1u32 << q;
                    }
                }
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_bcnt0_i32_b32", [dst, src]) => {
                let r = self.scalar(src)?.count_zeros();
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_bcnt0_i32_b64", [dst, src]) => {
                let r = self.read_sgpr64(src)?.count_zeros();
                self.scc = Some(r != 0);
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_ff0_i32_b32", [dst, src]) => {
                let x = self.scalar(src)?;
                let r = if x == u32::MAX {
                    u32::MAX
                } else {
                    (!x).trailing_zeros()
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_ff0_i32_b64", [dst, src]) => {
                let x = self.read_sgpr64(src)?;
                let r = if x == u64::MAX {
                    u32::MAX
                } else {
                    (!x).trailing_zeros()
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_flbit_i32_i64", [dst, src]) => {
                let x = self.read_sgpr64(src)? as i64;
                let r = if x == 0 || x == -1 {
                    u32::MAX
                } else if x < 0 {
                    (!x).leading_zeros()
                } else {
                    x.leading_zeros()
                };
                self.s[reg(dst, S, 1)?].write(Word::Ready(r))?;
            }
            ("s_bitreplicate_b64_b32", [dst, src]) => {
                let x = self.scalar(src)?;
                let mut r = 0u64;
                for b in 0..32u64 {
                    if (x & (1u32 << b)) != 0 {
                        r |= 3u64 << (b * 2);
                    }
                }
                self.write_sgpr64(dst, r)?;
            }
            (
                "s_andn1_saveexec_b64"
                | "s_orn1_saveexec_b64"
                | "s_andn1_wrexec_b64"
                | "s_andn2_wrexec_b64",
                [dst, src],
            ) => {
                let old = self.exec;
                let x = self.read_sgpr64(src)?;
                let next = match op {
                    "s_andn1_saveexec_b64" | "s_andn1_wrexec_b64" => !x & old,
                    "s_orn1_saveexec_b64" => !x | old,
                    _ => x & !old,
                };
                self.exec = next;
                self.scc = Some(next != 0);
                // *_wrexec_b64 writes the NEW exec to dst; *_saveexec_b64 saves the OLD exec.
                let dst_val = if op.ends_with("_wrexec_b64") {
                    next
                } else {
                    old
                };
                self.write_sgpr64(dst, dst_val)?;
            }
            ("s_movrels_b32", [dst, src]) => {
                let base = reg(src, S, 1)?;
                let idx = base + (self.m0.read()? as usize);
                let v = self.s.get(idx).ok_or("s_movrels index OOB")?.read()?;
                self.s[reg(dst, S, 1)?].write(Word::Ready(v))?;
            }
            ("s_movrels_b64", [dst, src]) => {
                let base = reg(src, S, 2)?;
                let idx = base + (self.m0.read()? as usize);
                let lo = self.s.get(idx).ok_or("s_movrels_b64 index OOB")?.read()?;
                let hi = self
                    .s
                    .get(idx + 1)
                    .ok_or("s_movrels_b64 index OOB")?
                    .read()?;
                self.write_sgpr64(dst, u64::from(lo) | (u64::from(hi) << 32))?;
            }
            ("s_movreld_b32", [dst, src]) => {
                let base = reg(dst, S, 1)?;
                let idx = base + (self.m0.read()? as usize);
                let v = self.scalar(src)?;
                self.s
                    .get_mut(idx)
                    .ok_or("s_movreld index OOB")?
                    .write(Word::Ready(v))?;
            }
            ("s_movreld_b64", [dst, src]) => {
                let base = reg(dst, S, 2)?;
                let idx = base + (self.m0.read()? as usize);
                if idx + 1 >= self.s.len() {
                    return Err("s_movreld_b64 index OOB".into());
                }
                let v = self.read_sgpr64(src)?;
                self.s[idx].write(Word::Ready(v as u32))?;
                self.s[idx + 1].write(Word::Ready((v >> 32) as u32))?;
            }
            ("s_set_gpr_idx_idx", [src]) => {
                let idx = (self.scalar(src)? & 0xff) as u8;
                let cur_m0 = match self.m0 {
                    Word::Ready(v) => v,
                    _ => 0,
                };
                self.m0 = Word::Ready((cur_m0 & !0xff) | u32::from(idx));
                if let Some((slot, _)) = &mut self.gpr_idx {
                    *slot = idx;
                }
            }
            ("s_set_gpr_idx_mode", [src]) => {
                let mode = (self.scalar(src)? & 0xf) as u8;
                self.gpr_idx_mode = mode;
                if let Some((_, m)) = &mut self.gpr_idx {
                    *m = mode;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn exec_smem_atomic(
        &mut self,
        kind: &str,
        is_buf: bool,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let is_64 = kind.ends_with("_x2");
        let is_cmp = kind.starts_with("cmpswap");
        let data_dw: u16 = match (is_64, is_cmp) {
            (false, false) => 1,
            (false, true) | (true, false) => 2,
            (true, true) => 4,
        };
        let out_dw: u16 = if is_64 { 2 } else { 1 };
        let use_rtn = has_atomic_return_flag(i);
        let [data_op, base_op, off_op] = i.operands.as_slice() else {
            return Err("invalid SMEM atomic operands".into());
        };
        let d = reg(data_op, RegFile::S, data_dw)?;
        let base_off = match off_op {
            super::Op::Int(v) => *v,
            _ => i64::from(self.scalar(off_op)?),
        };
        let eff_off = base_off.wrapping_add(parse_smem_offset_mod(i)?);
        let bytes = if is_64 { 8 } else { 4 };
        let (index, start, oob) = if is_buf {
            let r = reg(base_op, RegFile::S, 4)?;
            let lo = self.s[r].read()?;
            let hi = self.s[r + 1].read()?;
            let size = self.s[r + 2].read()? as u64;
            let idx = u64::from(hi & 0xffff)
                .checked_sub(2)
                .ok_or("invalid scalar buffer pointer")? as usize;
            let is_oob = eff_off < 0 || (eff_off as u64).saturating_add(bytes as u64) > size;
            (
                idx,
                (lo as usize).wrapping_add(eff_off.max(0) as usize),
                is_oob,
            )
        } else {
            let ptr = self.pair(reg(base_op, RegFile::S, 2)?)?;
            let eff = ptr
                .checked_add_signed(eff_off)
                .ok_or("SMEM atomic address overflow")?;
            let idx = (eff >> 32)
                .checked_sub(2)
                .ok_or("invalid SMEM atomic pointer")? as usize;
            (idx, eff as u32 as usize, false)
        };
        if oob {
            if use_rtn {
                for j in 0..usize::from(out_dw) {
                    self.s[d + j].write(Word::Pending(0))?;
                }
            }
            return Ok(());
        }
        if start % bytes != 0 || !buffers.can_access(index, start, bytes) {
            return Err(format!("invalid SMEM atomic address {start}"));
        }
        if is_64 {
            let old_lo = buffers.read_u32(index, start).ok_or("SMEM atomic OOB")?;
            let old_hi = buffers
                .read_u32(index, start + 4)
                .ok_or("SMEM atomic OOB")?;
            let old = u64::from(old_lo) | (u64::from(old_hi) << 32);
            let d0 = u64::from(self.s[d].read()?) | (u64::from(self.s[d + 1].read()?) << 32);
            let d1 = if data_dw == 4 {
                u64::from(self.s[d + 2].read()?) | (u64::from(self.s[d + 3].read()?) << 32)
            } else {
                0
            };
            let next = apply_atomic_u64(kind, old, d0, d1)?;
            let _ = buffers.write_bytes(index, start, &(next as u32).to_le_bytes());
            let _ = buffers.write_bytes(index, start + 4, &((next >> 32) as u32).to_le_bytes());
            if use_rtn {
                self.s[d].write(Word::Pending(old_lo))?;
                self.s[d + 1].write(Word::Pending(old_hi))?;
            }
            report.stores += 2;
        } else {
            let old = buffers.read_u32(index, start).ok_or("SMEM atomic OOB")?;
            let d0 = self.s[d].read()?;
            let d1 = if data_dw == 2 {
                self.s[d + 1].read()?
            } else {
                0
            };
            let next = apply_atomic_u32(kind, old, d0, d1, self.fp)?;
            let _ = buffers.write_bytes(index, start, &next.to_le_bytes());
            if use_rtn {
                self.s[d].write(Word::Pending(old))?;
            }
            report.stores += 1;
        }
        let _ = out_dw;
        Ok(())
    }
}
