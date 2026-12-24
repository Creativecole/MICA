//! `DS` (LDS) loads, stores, sub-dword accesses, cross-lane permute/swizzle, and 32/64-bit atomics.
use super::global::{apply_atomic_u32, apply_atomic_u64, decode_subdword_load};
use super::{reg, LdsWord, ParsedInstruction, ParsedMod, RegFile, Report, Wave, Word};

fn parse_ds_atomic_spec(op: &str) -> Option<(&'static str, bool, bool, bool)> {
    // Returns (alu_kind, is_64bit, has_rtn, has_two_data).
    let rest = op.strip_prefix("ds_")?;
    let (base_maybe_rtn, suffix) = [
        "_u32", "_i32", "_b32", "_f32", "_u64", "_i64", "_b64", "_f64", "_f16", "_bf16",
    ]
    .into_iter()
    .find_map(|sfx| rest.strip_suffix(sfx).map(|b| (b, sfx)))?;
    let (base, rtn) = match base_maybe_rtn.strip_suffix("_rtn") {
        Some(k) => (k, true),
        None => (base_maybe_rtn, false),
    };
    let is_64 = suffix.ends_with("64");
    let (kind, two) = match (base, suffix) {
        ("add", "_u32") | ("add", "_u64") => ("add", false),
        ("sub", "_u32") | ("sub", "_u64") => ("sub", false),
        ("rsub", "_u32") | ("rsub", "_u64") => ("rsub", false),
        ("inc", "_u32") | ("inc", "_u64") => ("inc", false),
        ("dec", "_u32") | ("dec", "_u64") => ("dec", false),
        ("min", "_i32") => ("min_i32", false),
        ("max", "_i32") => ("max_i32", false),
        ("min", "_u32") => ("min_u32", false),
        ("max", "_u32") => ("max_u32", false),
        ("and", "_b32") | ("and", "_b64") => ("and", false),
        ("or", "_b32") | ("or", "_b64") => ("or", false),
        ("xor", "_b32") | ("xor", "_b64") => ("xor", false),
        ("wrxchg", "_b32") | ("wrxchg", "_b64") if rtn => ("swap", false),
        ("cmpst", "_b32") | ("cmpst", "_f32") | ("cmpst", "_b64") | ("cmpst", "_f64") => {
            ("cmpst", true)
        }
        ("mskor", "_b32") | ("mskor", "_b64") => ("mskor", true),
        ("add", "_f32") => ("add_f32", false),
        ("min", "_f32") => ("min_f32", false),
        ("max", "_f32") => ("max_f32", false),
        ("pk_add", "_f16") => ("pk_add_f16", false),
        ("pk_add", "_bf16") => ("pk_add_bf16", false),
        ("min", "_i64") => ("min_i64", false),
        ("max", "_i64") => ("max_i64", false),
        ("min", "_u64") => ("min_u64", false),
        ("max", "_u64") => ("max_u64", false),
        ("add", "_f64") => ("add_f64", false),
        ("min", "_f64") => ("min_f64", false),
        ("max", "_f64") => ("max_f64", false),
        _ => return None,
    };
    Some((kind, is_64, rtn, two))
}

impl Wave {
    pub(super) fn ds(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        use RegFile::V;
        if op == "ds_nop" || op.starts_with("ds_gws_") {
            return Ok(());
        }
        if matches!(
            op,
            "ds_read2_b32"
                | "ds_read2_b64"
                | "ds_write2_b32"
                | "ds_write2_b64"
                | "ds_read2st64_b32"
                | "ds_read2st64_b64"
                | "ds_write2st64_b32"
                | "ds_write2st64_b64"
        ) {
            return self.ds2(op, i, lds, report);
        }
        if matches!(
            op,
            "ds_wrxchg2_rtn_b32"
                | "ds_wrxchg2_rtn_b64"
                | "ds_wrxchg2st64_rtn_b32"
                | "ds_wrxchg2st64_rtn_b64"
        ) {
            return self.ds_wrxchg2(op, i, lds, report);
        }
        if !i
            .mods
            .iter()
            .all(|m| matches!(m, ParsedMod::KeyValue { key, .. } if key == "offset"))
        {
            return Err("unsupported DS modifiers".into());
        }
        let offset = u32::try_from(i.offset_mod().unwrap_or(0)).map_err(|_| "invalid DS offset")?;

        // Special DS ops: addtid, append/consume, wrap/condxchg32, CDNA4 transpose reads.
        match (op, i.operands.as_slice()) {
            ("ds_read_addtid_b32", [d]) => {
                let m0 = self.m0.read()?;
                let (df, dst) = self.vector_range(d, 1)?;
                let mut result = [LdsWord::Value(0); 64];
                let mut offsets = [0u32; 64];
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                }
                for lane in self.active() {
                    let byte = m0.wrapping_add((lane as u32) * 4).wrapping_add(offset);
                    offsets[lane] = byte;
                    let index = (byte / 4) as usize;
                    if byte % 4 != 0 || index >= lds.len() {
                        return Err(format!("lane {lane}: invalid LDS addtid address {byte}"));
                    }
                    self.check_ds(index, 1)?;
                    if let Some(mem) = &mut self.pending {
                        mem.read(index);
                    }
                    result[lane] = match self.read_local(index) {
                        Some(w) => w,
                        None => match lds[index] {
                            Some(v) => LdsWord::Value(v),
                            None => LdsWord::Unpublished(byte),
                        },
                    };
                }
                report.record_lds(op, &offsets[..self.lanes], 1, self.exec);
                for lane in self.active() {
                    let p = match result[lane] {
                        LdsWord::Value(v) => Word::Pending(v),
                        LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                    };
                    self.vectors(df)[dst][lane].write(p)?;
                }
                self.ds_reads.push_back((dst..dst + 1, self.exec, df));
                return Ok(());
            }
            ("ds_write_addtid_b32", [s]) => {
                let m0 = self.m0.read()?;
                let (sf, src) = self.vector_range(s, 1)?;
                let mut offsets = [0u32; 64];
                for lane in self.active() {
                    let byte = m0.wrapping_add((lane as u32) * 4).wrapping_add(offset);
                    offsets[lane] = byte;
                    let index = (byte / 4) as usize;
                    if byte % 4 != 0 || index >= lds.len() {
                        return Err(format!("lane {lane}: invalid LDS addtid address {byte}"));
                    }
                    self.check_ds(index, 1)?;
                    let val = match self.vectors(sf)[src][lane].read_or_poison()? {
                        Ok(v) => LdsWord::Value(v),
                        Err(orig) => LdsWord::Unpublished(orig),
                    };
                    if let Some(mem) = &mut self.pending {
                        mem.record_ds_write(index);
                    }
                    self.ds_writes.push((index, val));
                }
                report.record_lds(op, &offsets[..self.lanes], 1, self.exec);
                return Ok(());
            }
            ("ds_append" | "ds_consume", [d]) => {
                let (df, dst) = self.vector_range(d, 1)?;
                let index = (offset / 4) as usize;
                if offset % 4 != 0 || index >= lds.len() {
                    return Err(format!("invalid LDS {op} address {offset}"));
                }
                self.check_ds(index, 1)?;
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                    mem.read(index);
                }
                let mut cur = match self
                    .ds_writes
                    .iter()
                    .rev()
                    .find_map(|&(k, w)| (k == index).then_some(w))
                    .or_else(|| self.read_local(index))
                    .or_else(|| lds[index].map(LdsWord::Value))
                {
                    Some(LdsWord::Value(v)) => v,
                    _ => return Err(format!("{op} on unpublished LDS at {offset}")),
                };
                for lane in self.active() {
                    let val = if op == "ds_append" {
                        let old = cur;
                        cur = cur.wrapping_add(1);
                        old
                    } else {
                        cur = cur.wrapping_sub(1);
                        cur
                    };
                    self.vectors(df)[dst][lane].write(Word::Pending(val))?;
                }
                if let Some(mem) = &mut self.pending {
                    mem.record_ds_write(index);
                }
                self.ds_writes.push((index, LdsWord::Value(cur)));
                let offsets = [offset; 64];
                report.record_lds(op, &offsets[..self.lanes], 1, self.exec);
                self.ds_reads.push_back((dst..dst + 1, self.exec, df));
                return Ok(());
            }
            ("ds_wrap_rtn_b32", [d, a, s0, s1]) => {
                let (df, dst) = self.vector_range(d, 1)?;
                let addr = reg(a, V, 1)?;
                let (f0, r0) = self.vector_range(s0, 1)?;
                let (f1, r1) = self.vector_range(s1, 1)?;
                let mut old_vals = [0u32; 64];
                let mut offsets = [0u32; 64];
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                }
                for lane in self.active() {
                    let byte = self.v[addr][lane].read()?.wrapping_add(offset);
                    offsets[lane] = byte;
                    let index = (byte / 4) as usize;
                    if byte % 4 != 0 || index >= lds.len() {
                        return Err(format!("lane {lane}: invalid LDS wrap address {byte}"));
                    }
                    self.check_ds(index, 1)?;
                    let cur = self
                        .ds_writes
                        .iter()
                        .rev()
                        .find_map(|&(k, val)| (k == index).then_some(val))
                        .or_else(|| self.read_local(index))
                        .or_else(|| lds[index].map(LdsWord::Value));
                    let old = match cur {
                        Some(LdsWord::Value(v)) => v,
                        _ => return Err(format!("lane {lane}: ds_wrap on unpublished LDS {byte}")),
                    };
                    let d0 = self.vectors(f0)[r0][lane].read()?;
                    let d1 = self.vectors(f1)[r1][lane].read()?;
                    let next = if old >= d0 {
                        old.wrapping_sub(d0)
                    } else {
                        old.wrapping_add(d1)
                    };
                    if let Some(mem) = &mut self.pending {
                        mem.read(index);
                        mem.record_ds_write(index);
                    }
                    self.ds_writes.push((index, LdsWord::Value(next)));
                    old_vals[lane] = old;
                }
                report.record_lds(op, &offsets[..self.lanes], 1, self.exec);
                for lane in self.active() {
                    self.vectors(df)[dst][lane].write(Word::Pending(old_vals[lane]))?;
                }
                self.ds_reads.push_back((dst..dst + 1, self.exec, df));
                return Ok(());
            }
            ("ds_condxchg32_rtn_b64", [d, a, s0]) => {
                let (df, dst) = self.vector_range(d, 2)?;
                let addr = reg(a, V, 1)?;
                let (f0, r0) = self.vector_range(s0, 2)?;
                let mut old_vals = [[0u32; 2]; 64];
                let mut offsets = [0u32; 64];
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                }
                for lane in self.active() {
                    let byte = self.v[addr][lane].read()?.wrapping_add(offset);
                    offsets[lane] = byte;
                    let index = (byte / 4) as usize;
                    if byte % 8 != 0 || index + 2 > lds.len() {
                        return Err(format!("lane {lane}: invalid LDS condxchg address {byte}"));
                    }
                    self.check_ds(index, 2)?;
                    let rd = |w: &Wave, wi: usize| -> Result<u32, String> {
                        let cur = w
                            .ds_writes
                            .iter()
                            .rev()
                            .find_map(|&(k, val)| (k == wi).then_some(val))
                            .or_else(|| w.read_local(wi))
                            .or_else(|| lds[wi].map(LdsWord::Value));
                        match cur {
                            Some(LdsWord::Value(v)) => Ok(v),
                            _ => Err(format!("lane {lane}: condxchg on unpublished LDS")),
                        }
                    };
                    let old_lo = rd(self, index)?;
                    let old_hi = rd(self, index + 1)?;
                    let d0_lo = self.vectors(f0)[r0][lane].read()?;
                    let d0_hi = self.vectors(f0)[r0 + 1][lane].read()?;
                    if old_hi == d0_hi {
                        if let Some(mem) = &mut self.pending {
                            mem.record_ds_write(index);
                            mem.record_ds_write(index + 1);
                        }
                        self.ds_writes.push((index, LdsWord::Value(d0_lo)));
                        self.ds_writes.push((index + 1, LdsWord::Value(d0_hi)));
                    }
                    if let Some(mem) = &mut self.pending {
                        mem.read(index);
                        mem.read(index + 1);
                    }
                    old_vals[lane] = [old_lo, old_hi];
                }
                report.record_lds(op, &offsets[..self.lanes], 2, self.exec);
                for lane in self.active() {
                    self.vectors(df)[dst][lane].write(Word::Pending(old_vals[lane][0]))?;
                    self.vectors(df)[dst + 1][lane].write(Word::Pending(old_vals[lane][1]))?;
                }
                self.ds_reads.push_back((dst..dst + 2, self.exec, df));
                return Ok(());
            }
            (
                "ds_read_b64_tr_b16" | "ds_read_b64_tr_b8" | "ds_read_b64_tr_b4"
                | "ds_read_b96_tr_b6",
                [d, a],
            ) => {
                return self.ds_read_tr(op, d, a, offset, lds, report);
            }
            _ => {}
        }

        // Cross-lane DS operations (no LDS memory access, still tracked on LGKM queue).
        match (op, i.operands.as_slice()) {
            ("ds_bpermute_b32", [d, a, s]) => {
                let addr = reg(a, V, 1)?;
                let (sf, src) = self.vector_range(s, 1)?;
                let (df, dst) = self.vector_range(d, 1)?;
                let mut result = [0u32; 64];
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                }
                for lane in self.active() {
                    let byte = self.v[addr][lane].read()?.wrapping_add(offset);
                    let peer = ((byte >> 2) & 63) as usize;
                    if peer < self.lanes && self.exec & (1 << peer) != 0 {
                        result[lane] = self.vectors(sf)[src][peer].read()?;
                    }
                }
                for lane in self.active() {
                    self.vectors(df)[dst][lane].write(Word::Pending(result[lane]))?;
                }
                self.ds_reads.push_back((dst..dst + 1, self.exec, df));
                return Ok(());
            }
            ("ds_permute_b32", [d, a, s]) => {
                let addr = reg(a, V, 1)?;
                let (sf, src) = self.vector_range(s, 1)?;
                let (df, dst) = self.vector_range(d, 1)?;
                let mut result = [0u32; 64];
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                }
                // Forward scatter: highest active lane wins on colliding destination lane.
                for lane in self.active() {
                    let byte = self.v[addr][lane].read()?.wrapping_add(offset);
                    let dest_lane = ((byte >> 2) & 63) as usize;
                    if dest_lane < self.lanes {
                        result[dest_lane] = self.vectors(sf)[src][lane].read()?;
                    }
                }
                for lane in self.active() {
                    self.vectors(df)[dst][lane].write(Word::Pending(result[lane]))?;
                }
                self.ds_reads.push_back((dst..dst + 1, self.exec, df));
                return Ok(());
            }
            ("ds_swizzle_b32", [d, s]) => {
                let (sf, src) = self.vector_range(s, 1)?;
                let (df, dst) = self.vector_range(d, 1)?;
                let mut result = [0u32; 64];
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                }
                let qd_mode = (offset & 0x8000) != 0;
                for lane in self.active() {
                    let peer = if qd_mode {
                        let quad = lane & !3;
                        let sel = ((offset >> ((lane & 3) * 2)) & 3) as usize;
                        quad | sel
                    } else {
                        let and_m = (offset & 0x1f) as usize;
                        let or_m = ((offset >> 5) & 0x1f) as usize;
                        let xor_m = ((offset >> 10) & 0x1f) as usize;
                        let base = lane & !31;
                        let l = lane & 31;
                        base | (((l & and_m) | or_m) ^ xor_m)
                    };
                    if peer < self.lanes && self.exec & (1 << peer) != 0 {
                        result[lane] = self.vectors(sf)[src][peer].read()?;
                    }
                }
                for lane in self.active() {
                    self.vectors(df)[dst][lane].write(Word::Pending(result[lane]))?;
                }
                self.ds_reads.push_back((dst..dst + 1, self.exec, df));
                return Ok(());
            }
            _ => {}
        }

        // Sub-dword LDS reads/writes.
        let sub_spec = match op {
            "ds_read_u8" => Some((true, 1, false, false, false)),
            "ds_read_i8" => Some((true, 1, true, false, false)),
            "ds_read_u16" => Some((true, 2, false, false, false)),
            "ds_read_i16" => Some((true, 2, true, false, false)),
            "ds_read_u8_d16" => Some((true, 1, false, true, false)),
            "ds_read_u8_d16_hi" => Some((true, 1, false, true, true)),
            "ds_read_i8_d16" => Some((true, 1, true, true, false)),
            "ds_read_i8_d16_hi" => Some((true, 1, true, true, true)),
            "ds_read_u16_d16" => Some((true, 2, false, true, false)),
            "ds_read_u16_d16_hi" => Some((true, 2, false, true, true)),
            "ds_write_b8" => Some((false, 1, false, false, false)),
            "ds_write_b8_d16_hi" => Some((false, 1, false, false, true)),
            "ds_write_b16" => Some((false, 2, false, false, false)),
            "ds_write_b16_d16_hi" => Some((false, 2, false, false, true)),
            _ => None,
        };
        if let Some((is_read, bytes, signed, keep_d16, write_hi16)) = sub_spec {
            let mut offsets = [0u32; 64];
            if is_read {
                let [d, a] = i.operands.as_slice() else {
                    return Err("invalid DS sub-dword read operands".into());
                };
                let addr = reg(a, V, 1)?;
                let (df, dst) = self.vector_range(d, 1)?;
                let mut result = [LdsWord::Value(0); 64];
                if let Some(mem) = &mut self.pending {
                    mem.begin_read();
                }
                for lane in self.active() {
                    let byte = self.v[addr][lane].read()?.wrapping_add(offset);
                    if byte as usize % bytes != 0 {
                        return Err(format!("lane {lane}: unaligned DS address {byte}"));
                    }
                    let index = (byte / 4) as usize;
                    if index >= lds.len() {
                        return Err(format!("lane {lane}: invalid LDS address {byte}"));
                    }
                    self.check_ds(index, 1)?;
                    if let Some(mem) = &mut self.pending {
                        mem.read(index);
                    }
                    offsets[lane] = byte;
                    result[lane] = match self.read_local(index) {
                        Some(w) => w,
                        None => match lds[index] {
                            Some(v) => LdsWord::Value(v),
                            None => LdsWord::Unpublished((index * 4) as u32),
                        },
                    };
                }
                report.record_lds(op, &offsets[..self.lanes], 1, self.exec);
                for lane in self.active() {
                    let pending = match result[lane] {
                        LdsWord::Value(w) => {
                            let raw = w.to_le_bytes();
                            let bo = (offsets[lane] % 4) as usize;
                            let old = self.vectors(df)[dst][lane];
                            Word::Pending(decode_subdword_load(
                                &raw[bo..bo + bytes],
                                bytes,
                                signed,
                                keep_d16,
                                write_hi16,
                                old,
                            ))
                        }
                        LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                    };
                    self.vectors(df)[dst][lane].write(pending)?;
                }
                self.ds_reads.push_back((dst..dst + 1, self.exec, df));
            } else {
                let [a, s] = i.operands.as_slice() else {
                    return Err("invalid DS sub-dword write operands".into());
                };
                let addr = reg(a, V, 1)?;
                let (sf, src) = self.vector_range(s, 1)?;
                for lane in self.active() {
                    let byte = self.v[addr][lane].read()?.wrapping_add(offset);
                    if byte as usize % bytes != 0 {
                        return Err(format!("lane {lane}: unaligned DS address {byte}"));
                    }
                    let index = (byte / 4) as usize;
                    if index >= lds.len() {
                        return Err(format!("lane {lane}: invalid LDS address {byte}"));
                    }
                    self.check_ds(index, 1)?;
                    offsets[lane] = byte;
                    let mut val = self.vectors(sf)[src][lane].read()?;
                    if write_hi16 {
                        val >>= 16;
                    }
                    let prior = self
                        .ds_writes
                        .iter()
                        .rev()
                        .find_map(|&(k, w)| (k == index).then_some(w))
                        .or_else(|| self.read_local(index))
                        .or_else(|| lds[index].map(LdsWord::Value));
                    let mut word_bytes = match prior {
                        Some(LdsWord::Value(v)) => v.to_le_bytes(),
                        Some(LdsWord::Unpublished(_)) | None => [0u8; 4],
                    };
                    let bo = (byte % 4) as usize;
                    let src_b = val.to_le_bytes();
                    word_bytes[bo..bo + bytes].copy_from_slice(&src_b[..bytes]);
                    if let Some(mem) = &mut self.pending {
                        mem.record_ds_write(index);
                    }
                    self.ds_writes
                        .push((index, LdsWord::Value(u32::from_le_bytes(word_bytes))));
                }
                report.record_lds(op, &offsets[..self.lanes], 1, self.exec);
            }
            return Ok(());
        }

        // Standard dword/b64/b96/b128 reads & writes.
        if let Some(width) = match op {
            "ds_read_b32" | "ds_write_b32" => Some(1usize),
            "ds_read_b64" | "ds_write_b64" => Some(2usize),
            "ds_read_b96" | "ds_write_b96" => Some(3usize),
            "ds_read_b128" | "ds_write_b128" => Some(4usize),
            _ => None,
        } {
            let is_read = op.starts_with("ds_read_");
            let mut offsets = [0u32; 64];
            if is_read {
                let [d, a] = i.operands.as_slice() else {
                    return Err("invalid DS read operands".into());
                };
                let addr = reg(a, V, 1)?;
                let (df, dst) = self.vector_range(d, width as u16)?;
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
                    for (j, word) in result[lane].iter_mut().take(width).enumerate() {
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
                report.record_lds(op, &offsets[..self.lanes], width, self.exec);
                for lane in self.active() {
                    for (j, &word) in result[lane].iter().take(width).enumerate() {
                        let pending = match word {
                            LdsWord::Value(bits) => Word::Pending(bits),
                            LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                        };
                        self.vectors(df)[dst + j][lane].write(pending)?;
                    }
                }
                self.ds_reads.push_back((dst..dst + width, self.exec, df));
            } else {
                let [a, s] = i.operands.as_slice() else {
                    return Err("invalid DS write operands".into());
                };
                let addr = reg(a, V, 1)?;
                let (sf, src) = self.vector_range(s, width as u16)?;
                for lane in self.active() {
                    let byte = self.v[addr][lane].read()?.wrapping_add(offset);
                    offsets[lane] = byte;
                    let index = (byte / 4) as usize;
                    if byte % 4 != 0 || index + width > lds.len() {
                        return Err(format!("lane {lane}: invalid LDS address {byte}"));
                    }
                    self.check_ds(index, width)?;
                    for j in 0..width {
                        let val = match self.vectors(sf)[src + j][lane].read_or_poison()? {
                            Ok(v) => LdsWord::Value(v),
                            Err(orig) => LdsWord::Unpublished(orig),
                        };
                        if let Some(mem) = &mut self.pending {
                            mem.record_ds_write(index + j);
                        }
                        self.ds_writes.push((index + j, val));
                    }
                }
                report.record_lds(op, &offsets[..self.lanes], width, self.exec);
            }
            return Ok(());
        }

        // Full 32-bit and 64-bit DS atomics (with optional `_rtn_` return value).
        let Some((kind, is_64, rtn, two_data)) = parse_ds_atomic_spec(op) else {
            return Err(format!("unsupported DS instruction {op}"));
        };
        let width: usize = if is_64 { 2 } else { 1 };
        let (dst_op, addr_op, d0_op, d1_op) = match (rtn, two_data, i.operands.as_slice()) {
            (false, false, [a, s0]) => (None, a, s0, None),
            (true, false, [d, a, s0]) => (Some(d), a, s0, None),
            (false, true, [a, s0, s1]) => (None, a, s0, Some(s1)),
            (true, true, [d, a, s0, s1]) => (Some(d), a, s0, Some(s1)),
            _ => return Err(format!("invalid DS atomic operands for {op}")),
        };
        let addr = reg(addr_op, V, 1)?;
        let (s0f, s0) = self.vector_range(d0_op, width as u16)?;
        let s1_pair = d1_op
            .map(|x| self.vector_range(x, width as u16))
            .transpose()?;
        let dst_pair = dst_op
            .map(|x| self.vector_range(x, width as u16))
            .transpose()?;

        if rtn {
            if let Some(mem) = &mut self.pending {
                mem.begin_read();
            }
        }
        let mut offsets = [0u32; 64];
        let mut old_vals = [[0u32; 2]; 64];
        for lane in self.active() {
            let byte = self.v[addr][lane].read()?.wrapping_add(offset);
            offsets[lane] = byte;
            let index = (byte / 4) as usize;
            if byte % (width * 4) as u32 != 0 || index + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS atomic address {byte}"));
            }
            self.check_ds(index, width)?;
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
            if is_64 {
                let cur_lo = read_word(self, index)?;
                let cur_hi = read_word(self, index + 1)?;
                let cur = u64::from(cur_lo) | (u64::from(cur_hi) << 32);
                let data0 = u64::from(self.vectors(s0f)[s0][lane].read()?)
                    | (u64::from(self.vectors(s0f)[s0 + 1][lane].read()?) << 32);
                let data1 = if let Some((s1f, s1)) = s1_pair {
                    u64::from(self.vectors(s1f)[s1][lane].read()?)
                        | (u64::from(self.vectors(s1f)[s1 + 1][lane].read()?) << 32)
                } else {
                    0
                };
                // AMDGCN DS `ds_cmpst_b64`: data0 = cmp (expected), data1 = src (new).
                // Opposite of GLOBAL/FLAT/MUBUF `*_atomic_cmpswap`!
                let next = match kind {
                    "cmpst" => {
                        if cur == data0 {
                            data1
                        } else {
                            cur
                        }
                    }
                    "mskor" => (cur & !data0) | data1,
                    _ => apply_atomic_u64(kind, cur, data0, data1)?,
                };
                if let Some(mem) = &mut self.pending {
                    if rtn {
                        mem.read(index);
                        mem.read(index + 1);
                    }
                    mem.record_ds_write(index);
                    mem.record_ds_write(index + 1);
                }
                self.ds_writes.push((index, LdsWord::Value(next as u32)));
                self.ds_writes
                    .push((index + 1, LdsWord::Value((next >> 32) as u32)));
                old_vals[lane] = [cur_lo, cur_hi];
            } else {
                let cur = read_word(self, index)?;
                let data0 = self.vectors(s0f)[s0][lane].read()?;
                let data1 = if let Some((s1f, s1)) = s1_pair {
                    self.vectors(s1f)[s1][lane].read()?
                } else {
                    0
                };
                // AMDGCN DS `ds_cmpst_b32`: data0 = cmp (expected), data1 = src (new).
                // Opposite of GLOBAL/FLAT/MUBUF `*_atomic_cmpswap`!
                let next = match kind {
                    "cmpst" => {
                        if cur == data0 {
                            data1
                        } else {
                            cur
                        }
                    }
                    "mskor" => (cur & !data0) | data1,
                    _ => apply_atomic_u32(kind, cur, data0, data1, self.fp)?,
                };
                if let Some(mem) = &mut self.pending {
                    if rtn {
                        mem.read(index);
                    }
                    mem.record_ds_write(index);
                }
                self.ds_writes.push((index, LdsWord::Value(next)));
                old_vals[lane][0] = cur;
            }
        }
        report.record_lds(op, &offsets[..self.lanes], width, self.exec);
        if let Some((df, dst)) = dst_pair {
            for lane in self.active() {
                for (j, &val) in old_vals[lane].iter().enumerate().take(width) {
                    self.vectors(df)[dst + j][lane].write(Word::Pending(val))?;
                }
            }
            self.ds_reads.push_back((dst..dst + width, self.exec, df));
        }
        Ok(())
    }

    fn ds_wrxchg2(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        let mut off0 = 0u32;
        let mut off1 = 0u32;
        for m in &i.mods {
            if let ParsedMod::KeyValue { key, value } = m {
                let v = value
                    .strip_prefix("0x")
                    .or_else(|| value.strip_prefix("0X"))
                    .map_or_else(|| value.parse::<u8>(), |h| u8::from_str_radix(h, 16))
                    .map_err(|_| "invalid wrxchg2 offset")?;
                match key.as_str() {
                    "offset0" => off0 = u32::from(v),
                    "offset1" => off1 = u32::from(v),
                    _ => {}
                }
            }
        }
        let width = if op.ends_with("_b64") { 2usize } else { 1usize };
        let align = (width as u32) * 4;
        let stride = if op.contains("2st64_") {
            align * 64
        } else {
            align
        };
        let [d_op, a_op, s0_op, s1_op] = i.operands.as_slice() else {
            return Err(format!("invalid operands for {op}"));
        };
        let addr = reg(a_op, RegFile::V, 1)?;
        let (df, dst) = self.vector_range(d_op, (width * 2) as u16)?;
        let (f0, r0) = self.vector_range(s0_op, width as u16)?;
        let (f1, r1) = self.vector_range(s1_op, width as u16)?;
        let mut old_vals = [[0u32; 4]; 64];
        let mut offsets0 = [0u32; 64];
        let mut offsets1 = [0u32; 64];
        if let Some(mem) = &mut self.pending {
            mem.begin_read();
        }
        for lane in self.active() {
            let base = self.v[addr][lane].read()?;
            let b0 = base.wrapping_add(off0.wrapping_mul(stride));
            let b1 = base.wrapping_add(off1.wrapping_mul(stride));
            offsets0[lane] = b0;
            offsets1[lane] = b1;
            for (slot, (byte, sf, sr)) in [(0, (b0, f0, r0)), (width, (b1, f1, r1))] {
                let idx = (byte / 4) as usize;
                if byte % align != 0 || idx + width > lds.len() {
                    return Err(format!("lane {lane}: invalid LDS wrxchg2 address {byte}"));
                }
                self.check_ds(idx, width)?;
                for j in 0..width {
                    let cur = self
                        .ds_writes
                        .iter()
                        .rev()
                        .find_map(|&(k, w)| (k == idx + j).then_some(w))
                        .or_else(|| self.read_local(idx + j))
                        .or_else(|| lds[idx + j].map(LdsWord::Value));
                    let old = match cur {
                        Some(LdsWord::Value(v)) => v,
                        _ => return Err(format!("lane {lane}: wrxchg2 on unpublished LDS")),
                    };
                    old_vals[lane][slot + j] = old;
                    let nv = self.vectors(sf)[sr + j][lane].read()?;
                    if let Some(mem) = &mut self.pending {
                        mem.read(idx + j);
                        mem.record_ds_write(idx + j);
                    }
                    self.ds_writes.push((idx + j, LdsWord::Value(nv)));
                }
            }
        }
        report.record_lds2(
            op,
            &offsets0[..self.lanes],
            &offsets1[..self.lanes],
            width,
            self.exec,
        );
        for lane in self.active() {
            for (j, &val) in old_vals[lane].iter().enumerate().take(width * 2) {
                self.vectors(df)[dst + j][lane].write(Word::Pending(val))?;
            }
        }
        self.ds_reads
            .push_back((dst..dst + width * 2, self.exec, df));
        Ok(())
    }

    fn ds_read_tr(
        &mut self,
        op: &str,
        d_op: &super::Op,
        a_op: &super::Op,
        offset: u32,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        let width: usize = if op.contains("b96") { 3 } else { 2 };
        let elem_bits: usize = match op {
            "ds_read_b64_tr_b16" => 16,
            "ds_read_b64_tr_b8" => 8,
            "ds_read_b64_tr_b4" => 4,
            _ => 6,
        };
        let addr = reg(a_op, RegFile::V, 1)?;
        let (df, dst) = self.vector_range(d_op, width as u16)?;
        let mut raw = vec![[0u32; 3]; 64];
        let mut poison = vec![None::<u32>; 64];
        let mut offsets = [0u32; 64];
        if let Some(mem) = &mut self.pending {
            mem.begin_read();
        }
        for lane in self.active() {
            let byte = self.v[addr][lane].read()?.wrapping_add(offset);
            offsets[lane] = byte;
            let idx = (byte / 4) as usize;
            if byte % 4 != 0 || idx + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS transpose address {byte}"));
            }
            self.check_ds(idx, width)?;
            for j in 0..width {
                if let Some(mem) = &mut self.pending {
                    mem.read(idx + j);
                }
                let word = match self.read_local(idx + j) {
                    Some(w) => w,
                    None => match lds[idx + j] {
                        Some(v) => LdsWord::Value(v),
                        None => LdsWord::Unpublished(byte + (j as u32) * 4),
                    },
                };
                match word {
                    LdsWord::Value(v) => raw[lane][j] = v,
                    LdsWord::Unpublished(orig) => {
                        if poison[lane].is_none() {
                            poison[lane] = Some(orig);
                        }
                    }
                }
            }
        }
        report.record_lds(op, &offsets[..self.lanes], width, self.exec);
        let elems_per_lane = (width * 32) / elem_bits;
        let tile = elems_per_lane;
        let mut out = [[0u32; 3]; 64];
        let mut out_poison = [None::<u32>; 64];
        let elem_mask = (1u64 << elem_bits) - 1;
        for (lane, out_lane) in out.iter_mut().enumerate() {
            if (self.exec & (1 << lane)) == 0 || lane >= self.lanes {
                continue;
            }
            let base = (lane / tile) * tile;
            let q = lane % tile;
            for e in 0..tile {
                let peer = base + e;
                if let Some(p) = poison[peer] {
                    out_poison[lane] = Some(p);
                    break;
                }
                let src_bit = q * elem_bits;
                let sw = src_bit / 32;
                let sshift = src_bit % 32;
                let mut val = raw[peer][sw] >> sshift;
                if sshift + elem_bits > 32 && sw + 1 < width {
                    val |= raw[peer][sw + 1] << (32 - sshift);
                }
                val &= elem_mask as u32;
                let dst_bit = e * elem_bits;
                let dw = dst_bit / 32;
                let dshift = dst_bit % 32;
                out_lane[dw] |= val << dshift;
                if dshift + elem_bits > 32 && dw + 1 < width {
                    out_lane[dw + 1] |= val >> (32 - dshift);
                }
            }
        }
        for lane in self.active() {
            if let Some(orig) = out_poison[lane] {
                for j in 0..width {
                    self.vectors(df)[dst + j][lane].write(Word::PendingUnpublished(orig))?;
                }
            } else {
                for (j, &w) in out[lane].iter().enumerate().take(width) {
                    self.vectors(df)[dst + j][lane].write(Word::Pending(w))?;
                }
            }
        }
        self.ds_reads.push_back((dst..dst + width, self.exec, df));
        Ok(())
    }
}
