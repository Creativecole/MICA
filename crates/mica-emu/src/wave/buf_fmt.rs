//! Format buffer instructions (`MUBUF` `*_format_*`, `MTBUF` `tbuffer_*`),
//! cache-control MUBUF ops, and `GLOBAL`/`SCRATCH` DMA-to-LDS (`*_load_lds_*`).
use super::{reg, LdsWord, Op, ParsedInstruction, ParsedMod, RegFile, Report, VmOp, Wave, Word};
use crate::mem::MemSpace;

fn parse_dfmt_sym(s: &str) -> Option<u32> {
    match s {
        "BUF_DATA_FORMAT_INVALID" => Some(0),
        "BUF_DATA_FORMAT_8" => Some(1),
        "BUF_DATA_FORMAT_16" => Some(2),
        "BUF_DATA_FORMAT_8_8" => Some(3),
        "BUF_DATA_FORMAT_32" => Some(4),
        "BUF_DATA_FORMAT_16_16" => Some(5),
        "BUF_DATA_FORMAT_10_11_11" => Some(6),
        "BUF_DATA_FORMAT_11_11_10" => Some(7),
        "BUF_DATA_FORMAT_10_10_10_2" => Some(8),
        "BUF_DATA_FORMAT_2_10_10_10" => Some(9),
        "BUF_DATA_FORMAT_8_8_8_8" => Some(10),
        "BUF_DATA_FORMAT_32_32" => Some(11),
        "BUF_DATA_FORMAT_16_16_16_16" => Some(12),
        "BUF_DATA_FORMAT_32_32_32" => Some(13),
        "BUF_DATA_FORMAT_32_32_32_32" => Some(14),
        _ => s.parse::<u32>().ok().filter(|&n| n <= 15),
    }
}

fn parse_nfmt_sym(s: &str) -> Option<u32> {
    match s {
        "BUF_NUM_FORMAT_UNORM" => Some(0),
        "BUF_NUM_FORMAT_SNORM" => Some(1),
        "BUF_NUM_FORMAT_USCALED" => Some(2),
        "BUF_NUM_FORMAT_SSCALED" => Some(3),
        "BUF_NUM_FORMAT_UINT" => Some(4),
        "BUF_NUM_FORMAT_SINT" => Some(5),
        "BUF_NUM_FORMAT_SNORM_OGL" => Some(6),
        "BUF_NUM_FORMAT_FLOAT" => Some(7),
        _ => s.parse::<u32>().ok().filter(|&n| n <= 7),
    }
}

fn parse_mtbuf_format(i: &ParsedInstruction) -> (u32, u32) {
    for m in &i.mods {
        if let ParsedMod::KeyValue { key, value } = m {
            if key == "format" {
                let inner = value.trim_start_matches('[').trim_end_matches(']');
                let mut parts = inner.split(',').map(str::trim);
                let dfmt = parts.next().and_then(parse_dfmt_sym).unwrap_or(1);
                let nfmt = parts.next().and_then(parse_nfmt_sym).unwrap_or(0);
                return (dfmt, nfmt);
            }
        }
    }
    // LLVM defaults omitted format: to [BUF_DATA_FORMAT_8, BUF_NUM_FORMAT_UNORM].
    (1, 0)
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

fn format_bit_field(dfmt: u32, comp: usize) -> Option<(usize, u32)> {
    // Returns (bit_offset, bit_width) within the packed element.
    match dfmt {
        1 => (comp == 0).then_some((0, 8)),
        2 => (comp == 0).then_some((0, 16)),
        3 => (comp < 2).then_some((comp * 8, 8)),
        4 => (comp == 0).then_some((0, 32)),
        5 => (comp < 2).then_some((comp * 16, 16)),
        6 => match comp {
            0 => Some((0, 10)),
            1 => Some((10, 11)),
            2 => Some((21, 11)),
            _ => None,
        },
        7 => match comp {
            0 => Some((0, 11)),
            1 => Some((11, 11)),
            2 => Some((22, 10)),
            _ => None,
        },
        8 => match comp {
            0 => Some((0, 10)),
            1 => Some((10, 10)),
            2 => Some((20, 10)),
            3 => Some((30, 2)),
            _ => None,
        },
        9 => match comp {
            0 => Some((0, 2)),
            1 => Some((2, 10)),
            2 => Some((12, 10)),
            3 => Some((22, 10)),
            _ => None,
        },
        10 => (comp < 4).then_some((comp * 8, 8)),
        11 => (comp < 2).then_some((comp * 32, 32)),
        12 => (comp < 4).then_some((comp * 16, 16)),
        13 => (comp < 3).then_some((comp * 32, 32)),
        14 => (comp < 4).then_some((comp * 32, 32)),
        _ => None,
    }
}

fn read_bits_le(raw: &[u8], bit_off: usize, width: u32) -> u32 {
    let mut acc = 0u64;
    let start_byte = bit_off / 8;
    let rem = bit_off % 8;
    for i in 0..8 {
        if let Some(&b) = raw.get(start_byte + i) {
            acc |= u64::from(b) << (i * 8);
        }
    }
    let mask = if width >= 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << width) - 1
    };
    ((acc >> rem) & mask) as u32
}

fn write_bits_le(out: &mut [u8], bit_off: usize, width: u32, value: u32) {
    let mask = if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    let v = u64::from(value & mask);
    let start_byte = bit_off / 8;
    let rem = bit_off % 8;
    let shifted = v << rem;
    let clear = !((u64::from(mask)) << rem);
    for i in 0..8 {
        if let Some(slot) = out.get_mut(start_byte + i) {
            let cm = ((clear >> (i * 8)) & 0xff) as u8;
            let bm = ((shifted >> (i * 8)) & 0xff) as u8;
            *slot = (*slot & cm) | bm;
        }
    }
}

fn unpack_format_elem(raw: &[u8], comp: usize, dfmt: u32, nfmt: u32) -> u32 {
    let Some((bit_off, bits)) = format_bit_field(dfmt, comp) else {
        return 0;
    };
    let raw_v = read_bits_le(raw, bit_off, bits);
    let norm_u = |v: u32, b: u32| -> u32 {
        let maxv = ((1u64 << b) - 1) as f32;
        ((v as f32) / maxv).to_bits()
    };
    let norm_s = |v: u32, b: u32| -> u32 {
        let sh = 32 - b;
        let sv = ((v << sh) as i32) >> sh;
        let maxv = ((1i64 << (b - 1)) - 1) as f32;
        ((sv as f32) / maxv).clamp(-1.0, 1.0).to_bits()
    };
    match nfmt {
        0 => norm_u(raw_v, bits),
        1 | 6 => norm_s(raw_v, bits),
        2 => (raw_v as f32).to_bits(),
        3 => {
            let sh = 32 - bits;
            ((((raw_v << sh) as i32) >> sh) as f32).to_bits()
        }
        4 => raw_v,
        5 => {
            let sh = 32 - bits;
            (((raw_v << sh) as i32) >> sh) as u32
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

fn pack_format_elem(out: &mut [u8], comp: usize, val: u32, dfmt: u32, nfmt: u32) {
    let Some((bit_off, bits)) = format_bit_field(dfmt, comp) else {
        return;
    };
    let max_u = ((1u64 << bits) - 1) as f64;
    let max_s = ((1i64 << (bits - 1)) - 1) as f64;
    let min_s = -(1i64 << (bits - 1)) as f64;
    let encoded: u32 = match nfmt {
        0 => {
            let f = f64::from(f32::from_bits(val)).clamp(0.0, 1.0);
            (f * max_u).round() as u32
        }
        1 | 6 => {
            let f = f64::from(f32::from_bits(val)).clamp(-1.0, 1.0);
            (f * max_s).round() as i32 as u32
        }
        2 => {
            let f = f64::from(f32::from_bits(val)).clamp(0.0, max_u);
            f.round() as u32
        }
        3 => {
            let f = f64::from(f32::from_bits(val)).clamp(min_s, max_s);
            f.round() as i32 as u32
        }
        4 => val,
        5 => val,
        _ => {
            if bits == 16 {
                super::vector::pack_f16_rne(f32::from_bits(val))
            } else {
                val
            }
        }
    };
    write_bits_le(out, bit_off, bits, encoded);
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
        let (df, d) = self.vector_range(data_op, vdata_dw)?;
        let r = reg(rsrc_op, RegFile::S, 4)?;
        let base_lo = self.s[r].read()?;
        let base_hi = self.s[r + 1].read()?;
        let num_records = self.s[r + 2].read()?;
        let rsrc3 = self.s[r + 3].read()?;
        let (dfmt, nfmt) = if is_mtbuf {
            parse_mtbuf_format(i)
        } else {
            let d_f = (rsrc3 >> 12) & 0xf;
            let n_f = (rsrc3 >> 16) & 0x7;
            if d_f == 0 && n_f == 0 {
                (0, 7) // Raw descriptor fallback (e.g. rsrc3 == 0x20000).
            } else {
                (d_f, n_f)
            }
        };
        let use_fmt = dfmt != 0;
        let is_int_nfmt = matches!(nfmt, 4 | 5);
        let elem_bytes = if use_fmt {
            format_byte_size(dfmt)
        } else {
            comps * 4
        };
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
            let record_off = u64::from(voff) + u64::from(imm) + u64::from(scalar);
            let (in_bounds, off_u64) = if stride > 0 {
                let s64 = u64::from(stride);
                let ok = u64::from(vidx) < u64::from(num_records)
                    && record_off + (elem_bytes as u64) <= s64;
                (ok, u64::from(vidx) * s64 + record_off)
            } else {
                let ok = record_off + (elem_bytes as u64) <= u64::from(num_records);
                (ok, record_off)
            };
            if !in_bounds {
                report.suppressed += 1;
                if is_load {
                    for j in 0..usize::from(vdata_dw) {
                        let val = if is_d16 && is_hi && j == 0 {
                            let old = match self.vectors(df)[d][lane] {
                                Word::Ready(v) => v,
                                _ => 0,
                            };
                            old & 0xffff
                        } else if is_d16 && j + 1 == usize::from(vdata_dw) && comps % 2 == 1 {
                            let old = match self.vectors(df)[d + j][lane] {
                                Word::Ready(v) => v,
                                _ => 0,
                            };
                            old & 0xffff_0000
                        } else {
                            0
                        };
                        self.vectors(df)[d + j][lane].write(Word::Pending(val))?;
                    }
                }
                continue;
            }
            let addr = (base_lo as usize) + off_u64 as usize;
            if is_load {
                let raw = buffers
                    .read_bytes(index, addr, elem_bytes.min(16))
                    .ok_or("format buffer load OOB")?;
                let mut words = [0u32; 4];
                for (c, slot) in words.iter_mut().enumerate().take(comps) {
                    *slot = if use_fmt {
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
                    let to_16 = |w: u32| -> u32 {
                        if is_int_nfmt {
                            w & 0xffff
                        } else {
                            super::vector::pack_f16_rne(f32::from_bits(w)) & 0xffff
                        }
                    };
                    for j in 0..usize::from(vdata_dw) {
                        let old = match self.vectors(df)[d + j][lane] {
                            Word::Ready(v) => v,
                            _ => 0,
                        };
                        let lo16 = to_16(words[j * 2]);
                        let val = if is_hi {
                            (old & 0xffff) | (lo16 << 16)
                        } else if j * 2 + 1 < comps {
                            let hi16 = to_16(words[j * 2 + 1]);
                            lo16 | (hi16 << 16)
                        } else {
                            (old & 0xffff_0000) | lo16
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
                let mut packed = [0u8; 16];
                let from_16 = |h: u32| -> u32 {
                    if nfmt == 5 {
                        ((h as u16) as i16) as i32 as u32
                    } else if nfmt == 4 {
                        h & 0xffff
                    } else {
                        super::matrix::fp16(h).to_bits()
                    }
                };
                for j in 0..comps {
                    let word = if is_d16 {
                        let raw_w = self.vectors(df)[d + j / 2][lane].read()?;
                        let h = if is_hi || j % 2 == 1 {
                            raw_w >> 16
                        } else {
                            raw_w & 0xffff
                        };
                        from_16(h)
                    } else {
                        self.vectors(df)[d + j][lane].read()?
                    };
                    if use_fmt {
                        pack_format_elem(&mut packed[..elem_bytes.min(16)], j, word, dfmt, nfmt);
                    } else {
                        let b = j * 4;
                        if b + 4 <= elem_bytes.min(16) {
                            packed[b..b + 4].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                }
                let write_len = elem_bytes.min(16);
                if buffers.can_access(index, addr, write_len) {
                    let mut off_b = 0usize;
                    while off_b < write_len {
                        let chunk = (write_len - off_b).min(4);
                        let mut b = [0u8; 4];
                        b[..chunk].copy_from_slice(&packed[off_b..off_b + chunk]);
                        self.store_direct(
                            index,
                            addr + off_b,
                            u32::from_le_bytes(b),
                            chunk,
                            buffers,
                        )?;
                        off_b += chunk;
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
        if m0_byte % 4 != 0 {
            return Err(format!("unaligned M0 LDS destination {m0_byte}"));
        }
        let base_word = m0_byte / 4;
        let mut writes = Vec::with_capacity(self.lanes * dwords);
        let mut offsets = [0u32; 64];
        for lane in self.active() {
            let lds_idx = base_word + lane * dwords;
            if lds_idx + dwords > lds_words {
                return Err(format!("lane {lane}: LDS destination OOB at {lds_idx}"));
            }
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
                if st % bytes.min(4) != 0 {
                    return Err(format!("lane {lane}: unaligned scratch_load_lds at {st}"));
                }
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
                if st % bytes.min(4) != 0 {
                    return Err(format!("lane {lane}: unaligned global_load_lds at {st}"));
                }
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
        report.record_lds(&i.mnemonic, &offsets[..self.lanes], dwords, self.exec);
        self.vm.push_back(VmOp::ToLds(writes));
        Ok(())
    }
}
