//! Core scalar ALU, SMEM, synchronization, and control-flag instructions.

use super::{reg, scalar_ext, Op, ParsedInstruction, RegFile, Report, VmOp, Wave, Word, KERNARG};
use crate::mem::MemSpace;

impl Wave {
    pub(super) fn step_scalar(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        args: &[u8],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<bool, String> {
        use RegFile::S;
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
                let value = Word::Ready(sum as u32);
                if matches!(dst, Op::Named(n) if n == "m0") {
                    self.m0.write(value)?;
                } else {
                    self.s[reg(dst, S, 1)?].write(value)?;
                }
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
            _ => return Ok(false),
        }
        Ok(true)
    }
}
