//! Scalar base plus per-lane byte offsets, or 64-bit VGPR addresses in virtual device memory.
//! Also provides shared 32-bit and 64-bit atomic RMW ALU helpers reused by `FLAT` and `MUBUF`.
use super::{
    matrix, reg, vector, FpMode, Op, ParsedInstruction, RegFile, Report, VmOp, Wave, Word,
};
use crate::mem::MemSpace;

/// Shared 32-bit atomic RMW operation.
///
/// Note on `cmpswap` operand order:
/// - `GLOBAL` / `FLAT` / `MUBUF` `*_atomic_cmpswap`: `data0` is the NEW value (`src`), `data1` is
///   the COMPARE value (`cmp`).
/// - `DS` `ds_cmpst_*` uses the OPPOSITE order (`data0` = `cmp`, `data1` = `src`); callers from
///   `ds.rs` swap operands before calling here or handle `ds_cmpst_*` explicitly.
pub(super) fn apply_atomic_u32(
    kind: &str,
    cur: u32,
    data0: u32,
    data1: u32,
    fp: FpMode,
) -> Result<u32, String> {
    let out = match kind {
        "swap" => data0,
        "cmpswap" => {
            if cur == data1 {
                data0
            } else {
                cur
            }
        }
        "add" => cur.wrapping_add(data0),
        "sub" => cur.wrapping_sub(data0),
        "rsub" => data0.wrapping_sub(cur),
        "smin" | "min_i32" => (cur as i32).min(data0 as i32) as u32,
        "umin" | "min_u32" => cur.min(data0),
        "smax" | "max_i32" => (cur as i32).max(data0 as i32) as u32,
        "umax" | "max_u32" => cur.max(data0),
        "and" => cur & data0,
        "or" => cur | data0,
        "xor" => cur ^ data0,
        "inc" => {
            if cur >= data0 {
                0
            } else {
                cur.wrapping_add(1)
            }
        }
        "dec" => {
            if cur == 0 || cur > data0 {
                data0
            } else {
                cur.wrapping_sub(1)
            }
        }
        "add_f32" => (f32::from_bits(cur) + f32::from_bits(data0)).to_bits(),
        "min_f32" | "fmin" => fp.f32_minmax(f32::from_bits(cur), f32::from_bits(data0), false),
        "max_f32" | "fmax" => fp.f32_minmax(f32::from_bits(cur), f32::from_bits(data0), true),
        "pk_add_f16" => {
            let lo = matrix::fp16(cur & 0xffff) + matrix::fp16(data0 & 0xffff);
            let hi = matrix::fp16(cur >> 16) + matrix::fp16(data0 >> 16);
            vector::pack_f16_rne(lo) | (vector::pack_f16_rne(hi) << 16)
        }
        "pk_add_bf16" => {
            let lo = matrix::bf16(cur) + matrix::bf16(data0);
            let hi = matrix::bf16(cur >> 16) + matrix::bf16(data0 >> 16);
            vector::pack_bf16(lo) | (vector::pack_bf16(hi) << 16)
        }
        _ => return Err(format!("unsupported 32-bit atomic op {kind}")),
    };
    Ok(out)
}

/// Shared 64-bit atomic RMW operation.
/// Same `cmpswap_x2` order as 32-bit: `data0` is NEW value (`src`), `data1` is COMPARE (`cmp`).
pub(super) fn apply_atomic_u64(
    kind: &str,
    cur: u64,
    data0: u64,
    data1: u64,
) -> Result<u64, String> {
    let out = match kind {
        "swap_x2" | "swap" => data0,
        "cmpswap_x2" | "cmpswap" => {
            if cur == data1 {
                data0
            } else {
                cur
            }
        }
        "add_x2" | "add" => cur.wrapping_add(data0),
        "sub_x2" | "sub" => cur.wrapping_sub(data0),
        "rsub_x2" | "rsub" => data0.wrapping_sub(cur),
        "smin_x2" | "min_i64" => (cur as i64).min(data0 as i64) as u64,
        "umin_x2" | "min_u64" => cur.min(data0),
        "smax_x2" | "max_i64" => (cur as i64).max(data0 as i64) as u64,
        "umax_x2" | "max_u64" => cur.max(data0),
        "and_x2" | "and" => cur & data0,
        "or_x2" | "or" => cur | data0,
        "xor_x2" | "xor" => cur ^ data0,
        "inc_x2" | "inc" => {
            if cur >= data0 {
                0
            } else {
                cur.wrapping_add(1)
            }
        }
        "dec_x2" | "dec" => {
            if cur == 0 || cur > data0 {
                data0
            } else {
                cur.wrapping_sub(1)
            }
        }
        "add_f64" => (f64::from_bits(cur) + f64::from_bits(data0)).to_bits(),
        "min_f64" | "fmin_x2" => {
            let (a, b) = (f64::from_bits(cur), f64::from_bits(data0));
            if a.is_nan() {
                b.to_bits()
            } else if b.is_nan() {
                a.to_bits()
            } else if a == 0.0 && b == 0.0 {
                cur | data0
            } else {
                a.min(b).to_bits()
            }
        }
        "max_f64" | "fmax_x2" => {
            let (a, b) = (f64::from_bits(cur), f64::from_bits(data0));
            if a.is_nan() {
                b.to_bits()
            } else if b.is_nan() {
                a.to_bits()
            } else if a == 0.0 && b == 0.0 {
                cur & data0
            } else {
                a.max(b).to_bits()
            }
        }
        _ => return Err(format!("unsupported 64-bit atomic op {kind}")),
    };
    Ok(out)
}

/// Decodes load/store metadata `(is_load, num_dwords, byte_len, signed, keep_hi16, write_hi16)`.
pub(super) fn mem_access_spec(suffix: &str) -> Option<(bool, u16, usize, bool, bool, bool)> {
    Some(match suffix {
        "load_ubyte" => (true, 1, 1, false, false, false),
        "load_sbyte" => (true, 1, 1, true, false, false),
        "load_ushort" => (true, 1, 2, false, false, false),
        "load_sshort" => (true, 1, 2, true, false, false),
        "load_ubyte_d16" => (true, 1, 1, false, true, false),
        "load_ubyte_d16_hi" => (true, 1, 1, false, true, true),
        "load_sbyte_d16" => (true, 1, 1, true, true, false),
        "load_sbyte_d16_hi" => (true, 1, 1, true, true, true),
        "load_short_d16" => (true, 1, 2, false, true, false),
        "load_short_d16_hi" => (true, 1, 2, false, true, true),
        "load_dword" => (true, 1, 4, false, false, false),
        "load_dwordx2" => (true, 2, 8, false, false, false),
        "load_dwordx3" => (true, 3, 12, false, false, false),
        "load_dwordx4" => (true, 4, 16, false, false, false),
        "store_byte" => (false, 1, 1, false, false, false),
        "store_byte_d16_hi" => (false, 1, 1, false, false, true),
        "store_short" => (false, 1, 2, false, false, false),
        "store_short_d16_hi" => (false, 1, 2, false, false, true),
        "store_dword" => (false, 1, 4, false, false, false),
        "store_dwordx2" => (false, 2, 8, false, false, false),
        "store_dwordx3" => (false, 3, 12, false, false, false),
        "store_dwordx4" => (false, 4, 16, false, false, false),
        _ => return None,
    })
}

/// Returns `(is_64bit, data_dwords, vdst_dwords)` for an atomic suffix after `*_atomic_`.
pub(super) fn atomic_shape(kind: &str) -> Result<(bool, u16, u16), String> {
    match kind {
        "cmpswap" => Ok((false, 2, 1)),
        "cmpswap_x2" => Ok((true, 4, 2)),
        "swap_x2" | "add_x2" | "sub_x2" | "smin_x2" | "umin_x2" | "smax_x2" | "umax_x2"
        | "and_x2" | "or_x2" | "xor_x2" | "inc_x2" | "dec_x2" | "add_f64" | "min_f64"
        | "max_f64" | "fmin_x2" | "fmax_x2" => Ok((true, 2, 2)),
        "swap" | "add" | "sub" | "smin" | "umin" | "smax" | "umax" | "and" | "or" | "xor"
        | "inc" | "dec" | "add_f32" | "fmin" | "fmax" | "pk_add_f16" | "pk_add_bf16" => {
            Ok((false, 1, 1))
        }
        _ => Err(format!("unsupported atomic op {kind}")),
    }
}

pub(super) fn decode_subdword_load(
    raw: &[u8],
    bytes: usize,
    signed: bool,
    keep_d16: bool,
    write_hi16: bool,
    old_word: Word,
) -> u32 {
    let val = match (bytes, signed) {
        (1, false) => u32::from(raw[0]),
        (1, true) => raw[0] as i8 as i32 as u32,
        (2, false) => u32::from(u16::from_le_bytes([raw[0], raw[1]])),
        _ => i16::from_le_bytes([raw[0], raw[1]]) as i32 as u32,
    };
    if !keep_d16 {
        return val;
    }
    let old = match old_word {
        Word::Ready(v) => v,
        _ => 0,
    };
    if write_hi16 {
        (old & 0x0000_ffff) | ((val & 0xffff) << 16)
    } else {
        (old & 0xffff_0000) | (val & 0xffff)
    }
}

pub(super) fn has_atomic_return_flag(i: &ParsedInstruction) -> bool {
    i.mods
        .iter()
        .any(|m| matches!(m, super::ParsedMod::Flag(f) if f == "glc" || f == "sc0"))
}

impl Wave {
    pub(super) fn global(
        &mut self,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let suffix = i
            .mnemonic
            .strip_prefix("global_")
            .ok_or("invalid GLOBAL op")?;
        if let Some(kind) = suffix.strip_prefix("atomic_") {
            return self.global_atomic(kind, i, buffers, report);
        }
        let Some((load, width, bytes, signed, keep_d16, write_hi16)) = mem_access_spec(suffix)
        else {
            return Err(format!("unsupported GLOBAL access {}", i.mnemonic));
        };
        let [a, b, s] = i.operands.as_slice() else {
            return Err("invalid GLOBAL operands".into());
        };
        if !load {
            self.begin_store();
        }
        let (addr, data) = if load { (b, a) } else { (a, b) };
        let (data_file, d) = self.vector_range(data, width)?;
        let imm = i.offset_mod().unwrap_or(0);
        let addr_is_v64 = matches!(s, Op::Named(n) if n == "off");
        let vaddr_reg = if addr_is_v64 {
            reg(addr, RegFile::V, 2)?
        } else {
            0
        };
        let sbase = if !addr_is_v64 {
            let base = self.pair(reg(s, RegFile::S, 2)?)?;
            let idx = (base >> 32)
                .checked_sub(2)
                .ok_or("invalid GLOBAL pointer")?;
            if buffers.buf_len(idx as usize).is_none() {
                return Err("unmapped GLOBAL buffer".into());
            }
            Some((idx, base as u32))
        } else {
            None
        };
        for lane in self.active() {
            let (index, start) = if let Some((idx, base_lo)) = sbase {
                let off = i64::from(base_lo) + i64::from(self.value(addr, lane)?) + imm;
                let st = usize::try_from(off).map_err(|_| "negative GLOBAL offset")?;
                (idx, st)
            } else {
                let lo = self.v[vaddr_reg][lane].read()?;
                let hi = self.v[vaddr_reg + 1][lane].read()?;
                let full = u64::from(lo) | (u64::from(hi) << 32);
                let eff = full
                    .checked_add_signed(imm)
                    .ok_or("GLOBAL address overflow")?;
                let idx = (eff >> 32).checked_sub(2).ok_or("invalid GLOBAL pointer")?;
                (idx, eff as u32 as usize)
            };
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
                self.store_direct(index as usize, start, val, bytes, buffers)?;
                report.stores += 1;
            } else {
                for j in 0..usize::from(width) {
                    let val = self.vectors(data_file)[d + j][lane].read()?;
                    self.store_direct(index as usize, start + j * 4, val, 4, buffers)?;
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

    fn global_atomic(
        &mut self,
        kind: &str,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let (is_64, data_dw, vdst_dw) = atomic_shape(kind)?;
        let (has_dst, addr_op, data_op, saddr_op) = match i.operands.as_slice() {
            [dst, addr, data, s] => (Some(dst), addr, data, s),
            [addr, data, s] => (None, addr, data, s),
            _ => return Err("invalid GLOBAL atomic operands".into()),
        };
        let imm = i.offset_mod().unwrap_or(0);
        let use_rtn = has_dst.is_some();
        let d_pair = has_dst.map(|d| self.vector_range(d, vdst_dw)).transpose()?;
        let (data_file, data_v) = self.vector_range(data_op, data_dw)?;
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
            let bytes = if is_64 { 8 } else { 4 };
            if start % bytes != 0 || !buffers.can_access(index, start, bytes) {
                return Err(format!(
                    "lane {lane}: invalid GLOBAL atomic address in buffer {index} at {start}"
                ));
            }
            if is_64 {
                let lo = buffers
                    .read_u32(index, start)
                    .ok_or("GLOBAL atomic read out of bounds")?;
                let hi = buffers
                    .read_u32(index, start + 4)
                    .ok_or("GLOBAL atomic read out of bounds")?;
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
                if use_rtn {
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old as u32))?;
                        self.vectors(df)[d + 1][lane].write(Word::Pending((old >> 32) as u32))?;
                    }
                }
                report.stores += 2;
            } else {
                let old = buffers
                    .read_u32(index, start)
                    .ok_or("GLOBAL atomic read out of bounds")?;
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
                if use_rtn {
                    if let Some((df, d)) = d_pair {
                        self.vectors(df)[d][lane].write(Word::Pending(old))?;
                    }
                }
                report.stores += 1;
            }
        }
        self.vm.push_back(if let Some((df, d)) = d_pair {
            VmOp::AtomicLoad(d..d + usize::from(vdst_dw), self.exec, df)
        } else {
            VmOp::Store
        });
        Ok(())
    }
}
