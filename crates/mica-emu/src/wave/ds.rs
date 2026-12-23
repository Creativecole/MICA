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
        if !i
            .mods
            .iter()
            .all(|m| matches!(m, ParsedMod::KeyValue { key, .. } if key == "offset"))
        {
            return Err("unsupported DS modifiers".into());
        }
        let offset = u32::try_from(i.offset_mod().unwrap_or(0)).map_err(|_| "invalid DS offset")?;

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
}
