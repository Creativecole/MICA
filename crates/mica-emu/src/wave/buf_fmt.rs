//! Format buffer instructions (`MUBUF` `*_format_*`, `MTBUF` `tbuffer_*`),
//! cache-control MUBUF ops, and `GLOBAL`/`SCRATCH` DMA-to-LDS (`*_load_lds_*`).
use super::{reg, LdsWord, Op, ParsedInstruction, ParsedMod, RegFile, Report, VmOp, Wave, Word};
use crate::mem::MemSpace;

fn parse_mtbuf_format(i: &ParsedInstruction) -> (u32, u32) {
    for m in &i.mods {
        if let ParsedMod::KeyValue { key, value } = m {
            if key == "format" {
                let inner = value.trim_start_matches('[').trim_end_matches(']');
                let mut parts = inner.split(',').map(str::trim);
                let dfmt = parts
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                let nfmt = parts
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                return (dfmt, nfmt);
            }
        }
    }
    (0, 0)
}

fn format_byte_size(dfmt: u32) -> usize {
    match dfmt {
        1 => 1,       // 8
        2 | 3 => 2,   // 16, 8_8
        4..=10 => 4,  // 32, 16_16, 10_11_11, 11_11_10, 10_10_10_2, 2_10_10_10, 8_8_8_8
        11 | 12 => 8, // 32_32, 16_16_16_16
        13 => 12,     // 32_32_32
        14 => 16,     // 32_32_32_32
        _ => 4,
    }
}

fn unpack_format_elem(raw: &[u8], comp: usize, dfmt: u32, nfmt: u32) -> u32 {
    let read_u8 = |idx: usize| -> u32 { u32::from(*raw.get(idx).unwrap_or(&0)) };
    let read_u16 = |idx: usize| -> u32 {
        let lo = *raw.get(idx).unwrap_or(&0);
        let hi = *raw.get(idx + 1).unwrap_or(&0);
        u32::from(u16::from_le_bytes([lo, hi]))
    };
    let read_u32 = |idx: usize| -> u32 {
        let mut b = [0u8; 4];
        for (j, slot) in b.iter_mut().enumerate() {
            *slot = *raw.get(idx + j).unwrap_or(&0);
        }
        u32::from_le_bytes(b)
    };
    let norm_u =
        |v: u32, bits: u32| -> u32 { ((v as f32) / (((1u32 << bits) - 1) as f32)).to_bits() };
    let norm_s = |v: u32, bits: u32| -> u32 {
        let sh = 32 - bits;
        let sv = ((v << sh) as i32) >> sh;
        let maxv = ((1i32 << (bits - 1)) - 1) as f32;
        ((sv as f32) / maxv).clamp(-1.0, 1.0).to_bits()
    };
    let (bits, raw_v) = match dfmt {
        1 | 3 | 10 => (8u32, read_u8(comp)),
        2 | 5 | 12 => (16u32, read_u16(comp * 2)),
        _ => (32u32, read_u32(comp * 4)),
    };
    match nfmt {
        0 => norm_u(raw_v, bits),      // UNORM
        1 => norm_s(raw_v, bits),      // SNORM
        2 => (raw_v as f32).to_bits(), // USCALED
        3 => {
            let sh = 32 - bits;
            ((((raw_v << sh) as i32) >> sh) as f32).to_bits() // SSCALED
        }
        4 => raw_v, // UINT
        5 => {
            let sh = 32 - bits;
            (((raw_v << sh) as i32) >> sh) as u32 // SINT
        }
        _ => {
            if bits == 16 {
                super::matrix::fp16(raw_v & 0xffff).to_bits()
            } else {
                raw_v
            }
        }
    }
}

impl Wave {
    pub(super) fn mubuf_or_mtbuf_format(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        if matches!(op, "buffer_inv" | "buffer_wbl2") {
            return Ok(());
        }
        let is_mtbuf = op.starts_with("tbuffer_");
        let is_load = op.contains("_load_");
        let is_d16 = op.contains("_d16_");
        let is_hi = op.ends_with("_hi_x");
        let comps: usize = if op.ends_with("_xyzw") {
            4
        } else if op.ends_with("_xyz") {
            3
        } else if op.ends_with("_xy") {
            2
        } else {
            1
        };
        let vdata_dw: u16 = if is_d16 {
            comps.div_ceil(2) as u16
        } else {
            comps as u16
        };
        let [data_op, vaddr_op, rsrc_op, soff_op] = i.operands.as_slice() else {
            return Err(format!("invalid format buffer operands for {op}"));
        };
        let offen = i.mods.contains(&ParsedMod::Flag("offen".into()));
        let idxen = i.mods.contains(&ParsedMod::Flag("idxen".into()));
        let (dfmt, nfmt) = if is_mtbuf {
            parse_mtbuf_format(i)
        } else {
            (0, 7) // MUBUF format uses descriptor format; default raw 32-bit float/dword
        };
        let elem_bytes = if is_mtbuf && dfmt != 0 {
            format_byte_size(dfmt)
        } else {
            comps * 4
        };
        let (df, d) = self.vector_range(data_op, vdata_dw)?;
        let r = reg(rsrc_op, RegFile::S, 4)?;
        let base_lo = self.s[r].read()?;
        let base_hi = self.s[r + 1].read()?;
        let size = self.s[r + 2].read()?;
        let stride = (base_hi >> 16) & 0x3fff;
        let index = u64::from(base_hi & 0xffff)
            .checked_sub(2)
            .ok_or("invalid buffer pointer")? as usize;
        if buffers.buf_len(index).is_none() {
            return Err("unmapped buffer".into());
        }
        let scalar = self.scalar(soff_op)?;
        let imm = u32::try_from(i.offset_mod().unwrap_or(0)).map_err(|_| "invalid offset")?;
        if !is_load {
            self.begin_store();
        }
        let va_reg = if offen || idxen {
            reg(vaddr_op, RegFile::V, if offen && idxen { 2 } else { 1 })?
        } else {
            0
        };
        for lane in self.active() {
            let (vidx, voff) = match (idxen, offen) {
                (true, true) => (
                    self.v[va_reg][lane].read()?,
                    self.v[va_reg + 1][lane].read()?,
                ),
                (true, false) => (self.v[va_reg][lane].read()?, 0),
                (false, true) => (0, self.v[va_reg][lane].read()?),
                (false, false) => (0, 0),
            };
            let off = vidx
                .wrapping_mul(stride)
                .wrapping_add(voff)
                .wrapping_add(imm)
                .wrapping_add(scalar);
            if off >= size || (off as usize) + elem_bytes > size as usize {
                report.suppressed += 1;
                if is_load {
                    for j in 0..usize::from(vdata_dw) {
                        self.vectors(df)[d + j][lane].write(Word::Pending(0))?;
                    }
                }
                continue;
            }
            let addr = (base_lo as usize) + off as usize;
            if is_load {
                let raw = buffers
                    .read_bytes(index, addr, elem_bytes.min(16))
                    .ok_or("format buffer load OOB")?;
                let mut words = [0u32; 4];
                for (c, slot) in words.iter_mut().enumerate().take(comps) {
                    *slot = if is_mtbuf && dfmt != 0 {
                        unpack_format_elem(&raw[..elem_bytes.min(16)], c, dfmt, nfmt)
                    } else {
                        let b = c * 4;
                        if b + 4 <= elem_bytes.min(16) {
                            u32::from_le_bytes(raw[b..b + 4].try_into().unwrap())
                        } else {
                            0
                        }
                    };
                }
                if is_d16 {
                    for j in 0..usize::from(vdata_dw) {
                        let lo16 = super::vector::pack_f16_rne(f32::from_bits(words[j * 2]));
                        let val = if is_hi {
                            let old = match self.vectors(df)[d + j][lane] {
                                Word::Ready(v) => v,
                                _ => 0,
                            };
                            (old & 0xffff) | ((lo16 & 0xffff) << 16)
                        } else if j * 2 + 1 < comps {
                            let hi16 =
                                super::vector::pack_f16_rne(f32::from_bits(words[j * 2 + 1]));
                            (lo16 & 0xffff) | ((hi16 & 0xffff) << 16)
                        } else {
                            lo16 & 0xffff
                        };
                        self.vectors(df)[d + j][lane].write(Word::Pending(val))?;
                    }
                } else {
                    for (j, &w) in words.iter().enumerate().take(usize::from(vdata_dw)) {
                        self.vectors(df)[d + j][lane].write(Word::Pending(w))?;
                    }
                }
                report.loads += u64::from(vdata_dw);
            } else {
                for j in 0..comps {
                    let word = if is_d16 {
                        let raw_w = self.vectors(df)[d + j / 2][lane].read()?;
                        let h = if is_hi || j % 2 == 1 {
                            raw_w >> 16
                        } else {
                            raw_w & 0xffff
                        };
                        super::matrix::fp16(h).to_bits()
                    } else {
                        self.vectors(df)[d + j][lane].read()?
                    };
                    let b_off = addr + j * 4;
                    if buffers.can_access(index, b_off, 4) {
                        self.store_direct(index, b_off, word, 4, buffers)?;
                    }
                }
                report.stores += u64::from(vdata_dw);
            }
        }
        self.vm.push_back(if is_load {
            VmOp::Load(d..d + usize::from(vdata_dw), self.exec, df)
        } else {
            VmOp::Store
        });
        Ok(())
    }

    pub(super) fn global_or_scratch_load_lds(
        &mut self,
        i: &ParsedInstruction,
        lds_words: usize,
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        let is_scratch = i.mnemonic.starts_with("scratch_load_lds_");
        let suffix = i
            .mnemonic
            .strip_prefix("scratch_load_lds_")
            .or_else(|| i.mnemonic.strip_prefix("global_load_lds_"))
            .ok_or("invalid load_lds mnemonic")?;
        let (bytes, signed): (usize, bool) = match suffix {
            "ubyte" => (1, false),
            "sbyte" => (1, true),
            "ushort" => (2, false),
            "sshort" => (2, true),
            "dword" => (4, false),
            "dwordx3" => (12, false),
            "dwordx4" => (16, false),
            _ => return Err(format!("unsupported load_lds {}", i.mnemonic)),
        };
        let dwords = bytes.div_ceil(4);
        let [addr_op, saddr_op] = i.operands.as_slice() else {
            return Err(format!("invalid {} operands", i.mnemonic));
        };
        let imm = i.offset_mod().unwrap_or(0);
        let m0_byte = self.m0.read()? as usize;
        let base_word = m0_byte / 4;
        if m0_byte % 4 != 0 || base_word + self.lanes * dwords > lds_words {
            return Err(format!("invalid M0 LDS destination {m0_byte}"));
        }
        let mut writes = Vec::with_capacity(self.lanes * dwords);
        let mut offsets = [0u32; 64];
        for lane in self.active() {
            let lds_idx = base_word + lane * dwords;
            offsets[lane] = (lds_idx * 4) as u32;
            let raw = if is_scratch {
                let voff = if matches!(addr_op, Op::Named(n) if n == "off") {
                    0i64
                } else {
                    i64::from(self.v[reg(addr_op, RegFile::V, 1)?][lane].read()?)
                };
                let sbase = if matches!(saddr_op, Op::Named(n) if n == "off") {
                    0i64
                } else {
                    i64::from(self.scalar(saddr_op)?)
                };
                let st =
                    usize::try_from(sbase + voff + imm).map_err(|_| "negative scratch offset")?;
                let mem = self
                    .scratch
                    .get(lane)
                    .ok_or("scratch memory not allocated")?;
                let end = st.checked_add(bytes).ok_or("scratch overflow")?;
                if end > mem.len() {
                    return Err(format!("lane {lane}: scratch_load_lds OOB at {st}"));
                }
                let mut out = [0u8; 16];
                out[..bytes].copy_from_slice(&mem[st..end]);
                if let Some(pm) = &self.pending {
                    pm.overlay_scratch(lane, st, &mut out[..bytes]);
                }
                out
            } else {
                let (idx, st) = if matches!(saddr_op, Op::Named(n) if n == "off") {
                    let va = reg(addr_op, RegFile::V, 2)?;
                    let full = u64::from(self.v[va][lane].read()?)
                        | (u64::from(self.v[va + 1][lane].read()?) << 32);
                    let eff = full
                        .checked_add_signed(imm)
                        .ok_or("global_load_lds overflow")?;
                    (
                        (eff >> 32).checked_sub(2).ok_or("invalid global pointer")? as usize,
                        eff as u32 as usize,
                    )
                } else {
                    let base = self.pair(reg(saddr_op, RegFile::S, 2)?)?;
                    let idx = (base >> 32)
                        .checked_sub(2)
                        .ok_or("invalid global pointer")? as usize;
                    let st = usize::try_from(
                        i64::from(base as u32) + i64::from(self.value(addr_op, lane)?) + imm,
                    )
                    .map_err(|_| "negative global offset")?;
                    (idx, st)
                };
                buffers
                    .read_bytes(idx, st, bytes)
                    .ok_or_else(|| format!("lane {lane}: global_load_lds OOB at {st}"))?
            };
            if bytes < 4 {
                let v = super::global::decode_subdword_load(
                    &raw,
                    bytes,
                    signed,
                    false,
                    false,
                    Word::Undefined,
                );
                writes.push((lds_idx, LdsWord::Value(v)));
                report.loads += 1;
            } else {
                for j in 0..dwords {
                    let w = u32::from_le_bytes(raw[j * 4..j * 4 + 4].try_into().unwrap());
                    writes.push((lds_idx + j, LdsWord::Value(w)));
                }
                report.loads += dwords as u64;
            }
        }
        for &(index, _) in &writes {
            self.check_dma(index)?;
        }
        if let Some(mem) = &mut self.pending {
            mem.record_dma_writes(&writes);
        }
        report.record_lds(
            "buffer_load_dword_lds",
            &offsets[..self.lanes],
            dwords,
            self.exec,
        );
        self.vm.push_back(VmOp::ToLds(writes));
        Ok(())
    }
}
