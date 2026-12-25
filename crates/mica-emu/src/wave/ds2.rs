//! Dual-address LDS operations (`ds_read2*`, `ds_write2*`, `*2st64*`).

use super::{reg, LdsWord, ParsedInstruction, ParsedMod, RegFile, Report, Wave, Word};

impl Wave {
    pub(super) fn ds2(
        &mut self,
        op: &str,
        i: &ParsedInstruction,
        lds: &[Option<u32>],
        report: &mut Report,
    ) -> Result<(), String> {
        use RegFile::V;
        let mut off0 = 0u32;
        let mut off1 = 0u32;
        let parse_off = |raw: &str, name: &str| -> Result<u32, String> {
            let v = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
                u8::from_str_radix(hex, 16)
            } else {
                raw.parse::<u8>()
            }
            .map_err(|_| format!("invalid DS {name}"))?;
            Ok(u32::from(v))
        };
        for m in &i.mods {
            match m {
                ParsedMod::KeyValue { key, value } if key == "offset0" => {
                    off0 = parse_off(value, "offset0")?;
                }
                ParsedMod::KeyValue { key, value } if key == "offset1" => {
                    off1 = parse_off(value, "offset1")?;
                }
                _ => return Err("unsupported DS2 modifiers".into()),
            }
        }
        let width = if op.ends_with("_b64") { 2usize } else { 1usize };
        let align = (width as u32) * 4;
        let stride = if op.contains("2st64_") {
            align * 64
        } else {
            align
        };
        let (is_read, addr_op, dst_op, data_ops) = match (op, i.operands.as_slice()) {
            ("ds_read2_b32" | "ds_read2_b64" | "ds_read2st64_b32" | "ds_read2st64_b64", [d, a]) => {
                (true, a, Some(d), None)
            }
            (
                "ds_write2_b32" | "ds_write2_b64" | "ds_write2st64_b32" | "ds_write2st64_b64",
                [a, s0, s1],
            ) => (false, a, None, Some((s0, s1))),
            _ => return Err("unsupported DS2 instruction".into()),
        };
        let addr = reg(addr_op, V, 1)?;
        let srcs = match data_ops {
            Some((s0, s1)) => {
                let p0 = self.vector_range(s0, width as u16)?;
                let p1 = self.vector_range(s1, width as u16)?;
                if p0.0 != p1.0 {
                    return Err("DS2 data0 and data1 must use the same register file".into());
                }
                Some((p0, p1))
            }
            None => None,
        };
        if is_read {
            if let Some(mem) = &mut self.pending {
                mem.begin_read();
            }
        }
        let mut offsets0 = [0u32; 64];
        let mut offsets1 = [0u32; 64];
        let mut result = [[LdsWord::Value(0); 4]; 64];
        let mut staged_writes: Vec<(usize, LdsWord)> = Vec::new();
        for lane in self.active() {
            let base = self.v[addr][lane].read()?;
            let b0 = base.wrapping_add(off0.wrapping_mul(stride));
            let b1 = base.wrapping_add(off1.wrapping_mul(stride));
            offsets0[lane] = b0;
            offsets1[lane] = b1;
            let idx0 = (b0 / 4) as usize;
            let idx1 = (b1 / 4) as usize;
            if b0 % align != 0 || idx0 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b0}"));
            }
            if b1 % align != 0 || idx1 + width > lds.len() {
                return Err(format!("lane {lane}: invalid LDS address {b1}"));
            }
            self.check_ds(idx0, width)?;
            self.check_ds(idx1, width)?;
            if let Some(((f0, s0), (f1, s1))) = srcs {
                for j in 0..width {
                    let w0 = match self.vectors(f0)[s0 + j][lane].read_or_poison()? {
                        Ok(v) => LdsWord::Value(v),
                        Err(orig) => LdsWord::Unpublished(orig),
                    };
                    staged_writes.push((idx0 + j, w0));
                }
                for j in 0..width {
                    let w1 = match self.vectors(f1)[s1 + j][lane].read_or_poison()? {
                        Ok(v) => LdsWord::Value(v),
                        Err(orig) => LdsWord::Unpublished(orig),
                    };
                    staged_writes.push((idx1 + j, w1));
                }
            } else {
                for (slot, (idx, byte)) in [(0, (idx0, b0)), (width, (idx1, b1))] {
                    for j in 0..width {
                        if let Some(mem) = &mut self.pending {
                            mem.read(idx + j);
                        }
                        result[lane][slot + j] = match self.read_local(idx + j) {
                            Some(w) => w,
                            None => match lds[idx + j] {
                                Some(v) => LdsWord::Value(v),
                                None => LdsWord::Unpublished(byte + (j as u32) * 4),
                            },
                        };
                    }
                }
            }
        }
        if let Some(mem) = &mut self.pending {
            for &(idx, _) in &staged_writes {
                mem.record_ds_write(idx);
            }
        }
        self.ds_writes.extend(staged_writes);
        report.record_lds2(
            op,
            &offsets0[..self.lanes],
            &offsets1[..self.lanes],
            width,
            self.exec,
        );
        if let Some(d) = dst_op {
            let (file, d) = self.vector_range(d, (width * 2) as u16)?;
            for lane in self.active() {
                for (j, &word) in result[lane].iter().enumerate().take(width * 2) {
                    let pending = match word {
                        LdsWord::Value(bits) => Word::Pending(bits),
                        LdsWord::Unpublished(b) => Word::PendingUnpublished(b),
                    };
                    self.vectors(file)[d + j][lane].write(pending)?;
                }
            }
            self.ds_reads.push_back((d..d + width * 2, self.exec, file));
        }
        Ok(())
    }
}
