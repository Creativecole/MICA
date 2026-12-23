//! Wave masks, packed arithmetic and cross-lane operations.
use super::{matrix, reg, Op, ParsedInstruction, ParsedMod, RegFile, Wave, Word};

fn pack_bf16(x: f32) -> u32 {
    let bits = x.to_bits();
    if x.is_nan() {
        (bits >> 16) | 64
    } else {
        bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16
    }
}

fn pack_f16_rtz(x: f32) -> u32 {
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7bff; // RTZ saturates finite overflow to max finite
    }
    if half_exp <= 0 {
        let shift = 14 - half_exp;
        if shift > 24 {
            return sign;
        }
        return sign | ((mant | 0x0080_0000) >> shift);
    }
    sign | ((half_exp as u32) << 10) | (mant >> 13)
}

pub(super) fn pack_f16_rne(x: f32) -> u32 {
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7c00; // RNE overflows to infinity
    }
    if half_exp <= 0 {
        let shift = 14 - half_exp;
        if shift > 24 {
            return sign;
        }
        let full = 0x0080_0000u32 | mant;
        let q = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let rounded = q + u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | rounded;
    }
    let q = ((half_exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    let rounded = q + u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    sign | rounded
}

fn round_subnormal_fp8(fp8_exp: i32, mant: u32) -> u32 {
    let shift = (21 - fp8_exp) as u32;
    if shift > 24 {
        return 0;
    }
    let full = 0x0080_0000u32 | mant;
    let q = full >> shift;
    let rem = full & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    q + u32::from(rem > half || (rem == half && (q & 1) != 0))
}

fn pack_fp8_fnuz(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return 0x80;
    }
    if exp == 0 {
        return 0x00;
    }
    let fp8_exp = exp - 119;
    if fp8_exp >= 16 {
        return 0x80;
    }
    if fp8_exp > 0 {
        let val = ((fp8_exp as u32) << 23) | mant;
        let rounded = (val + 0x7_ffff + ((mant >> 20) & 1)) >> 20;
        if rounded >= 0x80 {
            0x80
        } else {
            sign | (rounded as u8)
        }
    } else {
        let rounded = round_subnormal_fp8(fp8_exp, mant);
        if rounded == 0 {
            0x00
        } else {
            sign | (rounded as u8)
        }
    }
}

fn pack_fp8_ocp(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if x.is_nan() {
        return 0xff;
    }
    if exp == 255 {
        return sign | 0x7f;
    }
    if exp == 0 {
        return sign;
    }
    let fp8_exp = exp - 120;
    if fp8_exp >= 16 {
        return sign | 0x7f;
    }
    if fp8_exp > 0 {
        let val = ((fp8_exp as u32) << 23) | mant;
        let rounded = (val + 0x7_ffff + ((mant >> 20) & 1)) >> 20;
        if rounded >= 0x7f {
            sign | 0x7f
        } else {
            sign | (rounded as u8)
        }
    } else {
        sign | (round_subnormal_fp8(fp8_exp, mant) as u8)
    }
}

// E5M2 and E5M2FNUZ have different biases and exceptional codes.
fn pack_bf8(x: f32, fnuz: bool) -> u8 {
    let sign = ((x.to_bits() >> 24) & 128) as u8;
    if x.is_nan() {
        return if fnuz { 128 } else { 0xfe };
    }
    let v = x.abs();
    let bias = if fnuz { 16 } else { 15 };
    let e = ((v.to_bits() >> 23) as i32 - 127).max(1 - bias);
    if e > 31 - bias {
        return if fnuz { 128 } else { sign | 124 };
    }
    let step = f32::from_bits(((e + 127 - 2) as u32) << 23);
    let code = ((e + bias - 1) * 4) as u8 + (v / step).round_ties_even() as u8;
    if fnuz {
        match code {
            0 | 128 => code,
            _ => sign | code,
        }
    } else {
        sign | code.min(124)
    }
}

fn dpp_peer(ctrl: u32, lane: usize) -> Option<usize> {
    let row = lane & !15;
    let col = lane & 15;
    match ctrl {
        0x00..=0xff => {
            let quad = lane & !3;
            let slot = lane & 3;
            Some(quad + (((ctrl >> (slot * 2)) & 3) as usize))
        }
        0x101..=0x10f => {
            let n = (ctrl & 15) as usize;
            (col + n < 16).then(|| row + col + n)
        }
        0x111..=0x11f => {
            let n = (ctrl & 15) as usize;
            (col >= n).then(|| row + col - n)
        }
        0x121..=0x12f => {
            let n = (ctrl & 15) as usize;
            Some(row + ((col + 16 - n) & 15))
        }
        0x130 => (lane + 1 < 64).then(|| lane + 1),
        0x134 => Some((lane + 1) & 63),
        0x138 => (lane >= 1).then(|| lane - 1),
        0x13c => Some((lane + 63) & 63),
        0x140 => Some(row + (15 - col)),
        0x141 => Some((lane & !7) + (7 - (lane & 7))),
        0x142 => ((lane / 16) % 2 == 1).then_some((lane / 32) * 32 + 15),
        0x143 => (lane >= 32).then_some(31),
        0x150..=0x15f => Some(row + ((ctrl & 15) as usize)),
        _ => None,
    }
}

impl Wave {
    pub(super) fn active(&self) -> impl Iterator<Item = usize> + use<> {
        let mask = self.exec;
        (0..self.lanes).filter(move |i| mask & (1u64 << i) != 0)
    }

    pub(super) fn read_vcc(&self) -> Result<u64, String> {
        let lo = match self.vcc[0] {
            Word::Ready(v) => v,
            Word::Pending(_) | Word::PendingUnpublished(_) => {
                return Err("read before s_waitcnt".into())
            }
            Word::Unpublished(b) => return Err(format!("unpublished LDS address {b}")),
            Word::Undefined => return Err("undefined VCC".into()),
        };
        let hi = match self.vcc[1] {
            Word::Ready(v) => v,
            Word::Pending(_) | Word::PendingUnpublished(_) => {
                return Err("read before s_waitcnt".into())
            }
            Word::Unpublished(b) => return Err(format!("unpublished LDS address {b}")),
            Word::Undefined => return Err("undefined VCC".into()),
        };
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    pub(super) fn write_vcc(&mut self, bits: u64) -> Result<(), String> {
        self.vcc[0].write(Word::Ready(bits as u32))?;
        self.vcc[1].write(Word::Ready((bits >> 32) as u32))?;
        Ok(())
    }

    pub(crate) fn read_sgpr64(&self, op: &Op) -> Result<u64, String> {
        match op {
            Op::Named(n) if n == "exec" => Ok(self.exec),
            Op::Named(n) if n == "vcc" => self.read_vcc(),
            Op::Int(n) => Ok(*n as u64),
            _ => self.pair(reg(op, RegFile::S, 2)?),
        }
    }

    pub(crate) fn write_sgpr64(&mut self, op: &Op, bits: u64) -> Result<(), String> {
        match op {
            Op::Named(n) if n == "exec" => {
                self.exec = bits;
                Ok(())
            }
            Op::Named(n) if n == "vcc" => self.write_vcc(bits),
            _ => {
                let start = reg(op, RegFile::S, 2)?;
                self.s[start].write(Word::Ready(bits as u32))?;
                self.s[start + 1].write(Word::Ready((bits >> 32) as u32))?;
                Ok(())
            }
        }
    }

    pub(super) fn mov64(&mut self, d: &Op, a: &Op) -> Result<(), String> {
        let bits = self.read_sgpr64(a)?;
        self.write_sgpr64(d, bits)
    }

    pub(super) fn compare(&mut self, op: &str, i: &ParsedInstruction) -> Result<(), String> {
        if i.op_sext != 0 {
            return Err("unsupported sext modifier".into());
        }
        let [dst, _, _] = i.operands.as_slice() else {
            return Err("invalid compare operands".into());
        };
        let is_x = op.starts_with("v_cmpx_");
        let cond = op
            .strip_prefix("v_cmpx_")
            .or_else(|| op.strip_prefix("v_cmp_"))
            .ok_or("unsupported compare")?;
        let is_f32 = cond.ends_with("_f32");
        if !is_f32 && (i.op_abs != 0 || i.op_neg != 0) {
            return Err("unsupported source modifier".into());
        }
        let mut mask = 0u64;
        for lane in self.active() {
            let selected = if is_f32 {
                let x = self.f32_src(i, 1, lane)?;
                let y = self.f32_src(i, 2, lane)?;
                match cond {
                    "eq_f32" => x == y,
                    "lt_f32" => x < y,
                    "le_f32" => x <= y,
                    "gt_f32" => x > y,
                    "ge_f32" => x >= y,
                    "lg_f32" => !x.is_nan() && !y.is_nan() && x != y,
                    "o_f32" => !x.is_nan() && !y.is_nan(),
                    "u_f32" => x.is_nan() || y.is_nan(),
                    "neq_f32" => x != y,
                    _ => return Err("unsupported compare".into()),
                }
            } else {
                let x = self.value(&i.operands[1], lane)?;
                let y = self.value(&i.operands[2], lane)?;
                match cond {
                    "eq_u32" | "eq_i32" => x == y,
                    "ne_u32" | "ne_i32" => x != y,
                    "lt_u32" => x < y,
                    "le_u32" => x <= y,
                    "gt_u32" => x > y,
                    "ge_u32" => x >= y,
                    "lt_i32" => (x as i32) < (y as i32),
                    "le_i32" => (x as i32) <= (y as i32),
                    "gt_i32" => (x as i32) > (y as i32),
                    "ge_i32" => (x as i32) >= (y as i32),
                    _ => return Err("unsupported compare".into()),
                }
            };
            if selected {
                mask |= 1u64 << lane;
            }
        }
        self.write_sgpr64(dst, mask)?;
        if is_x {
            self.exec = mask;
        }
        Ok(())
    }

    pub(super) fn packed(&mut self, op: &str, i: &ParsedInstruction) -> Result<(), String> {
        if i.op_abs != 0 || i.op_neg != 0 || i.op_sext != 0 {
            return Err("unsupported source modifier".into());
        }
        // Validate instruction modifiers up front so EXEC==0 cannot silently hide unsupported mods.
        match op {
            "v_cvt_scalef32_pk_bf16_fp8" => match i.mods.as_slice() {
                [] => {}
                [ParsedMod::KeyValue { key, value }] if key == "op_sel" && value == "[1,0,0]" => {}
                _ => return Err("unsupported scale conversion selector".into()),
            },
            "v_cvt_pk_fp8_f32" | "v_cvt_pk_bf8_f32" => match i.mods.as_slice() {
                [] => {}
                [ParsedMod::KeyValue { key, value }]
                    if key == "op_sel" && matches!(value.as_str(), "[0,0,0]" | "[0,0,1]") => {}
                _ => return Err("unsupported packed FP8/BF8 modifier".into()),
            },
            _ => {
                if !i.mods.is_empty() {
                    return Err(format!("unsupported modifier on {op}"));
                }
            }
        }
        let [dst, a, b, rest @ ..] = i.operands.as_slice() else {
            return Err("invalid vector operands".into());
        };
        let d = reg(dst, RegFile::V, 1)?;
        for lane in self.active() {
            let (x, y) = (self.value(a, lane)?, self.value(b, lane)?);
            let value = match (op, rest) {
                ("v_cndmask_b32", []) => {
                    if self.read_vcc()? & (1 << lane) != 0 {
                        y
                    } else {
                        x
                    }
                }
                ("v_cndmask_b32", [mask_op]) => {
                    if self.read_sgpr64(mask_op)? & (1 << lane) != 0 {
                        y
                    } else {
                        x
                    }
                }
                ("v_mad_u32_u24", [z]) => (x & 0xffffff)
                    .wrapping_mul(y & 0xffffff)
                    .wrapping_add(self.value(z, lane)?),
                ("v_cvt_scalef32_pk_bf16_fp8", []) if self.target == mica_isa::Target::Gfx950 => {
                    let pair = match i.mods.as_slice() {
                        [] => x,
                        [ParsedMod::KeyValue { key, value }]
                            if key == "op_sel" && value == "[1,0,0]" =>
                        {
                            x >> 16
                        }
                        _ => return Err("unsupported scale conversion selector".into()),
                    };
                    let scale = f32::from_bits(y);
                    let convert = |v| pack_bf16(matrix::ocp(v & 255) * scale);
                    convert(pair) | (convert(pair >> 8) << 16)
                }
                ("v_cvt_pk_bf16_f32", []) => {
                    pack_bf16(f32::from_bits(x)) | (pack_bf16(f32::from_bits(y)) << 16)
                }
                ("v_cvt_pk_fp8_f32" | "v_cvt_pk_bf8_f32", []) => {
                    let hi_half = match i.mods.as_slice() {
                        [] => false,
                        [ParsedMod::KeyValue { key, value }] if key == "op_sel" => {
                            match value.as_str() {
                                "[0,0,0]" => false,
                                "[0,0,1]" => true,
                                _ => return Err("unsupported packed FP8/BF8 modifier".into()),
                            }
                        }
                        _ => return Err("unsupported packed FP8/BF8 modifier".into()),
                    };
                    let pack = |value: f32| {
                        if op == "v_cvt_pk_bf8_f32" {
                            pack_bf8(value, self.target == mica_isa::Target::Gfx942)
                        } else {
                            (match self.target {
                                mica_isa::Target::Gfx942 => pack_fp8_fnuz,
                                mica_isa::Target::Gfx950 => pack_fp8_ocp,
                            })(value)
                        }
                    };
                    let b0 = u32::from(pack(f32::from_bits(x)));
                    let b1 = u32::from(pack(f32::from_bits(y)));
                    let old = match self.v[d][lane] {
                        Word::Undefined => 0,
                        other => other.read()?,
                    };
                    if hi_half {
                        (old & 0xffff) | (b0 << 16) | (b1 << 24)
                    } else {
                        (old & 0xffff_0000) | b0 | (b1 << 8)
                    }
                }
                ("v_cvt_pkrtz_f16_f32", []) => {
                    pack_f16_rtz(f32::from_bits(x)) | (pack_f16_rtz(f32::from_bits(y)) << 16)
                }
                ("v_pk_add_f16", []) => {
                    let lo = matrix::fp16(x & 0xffff) + matrix::fp16(y & 0xffff);
                    let hi = matrix::fp16(x >> 16) + matrix::fp16(y >> 16);
                    pack_f16_rne(lo) | (pack_f16_rne(hi) << 16)
                }
                ("v_pk_mul_f16", []) => {
                    let lo = matrix::fp16(x & 0xffff) * matrix::fp16(y & 0xffff);
                    let hi = matrix::fp16(x >> 16) * matrix::fp16(y >> 16);
                    pack_f16_rne(lo) | (pack_f16_rne(hi) << 16)
                }
                ("v_pk_fma_f16", [z]) => {
                    let c = self.value(z, lane)?;
                    let lo = matrix::fp16(x & 0xffff)
                        .mul_add(matrix::fp16(y & 0xffff), matrix::fp16(c & 0xffff));
                    let hi =
                        matrix::fp16(x >> 16).mul_add(matrix::fp16(y >> 16), matrix::fp16(c >> 16));
                    pack_f16_rne(lo) | (pack_f16_rne(hi) << 16)
                }
                ("v_bfi_b32", [z]) => (x & y) | (!x & self.value(z, lane)?),
                ("v_bfe_i32", [z]) => {
                    let off = y & 31;
                    let w = self.value(z, lane)? & 31;
                    if w == 0 {
                        0
                    } else {
                        let sh = 32 - w;
                        (((x >> off) << sh) as i32 >> sh) as u32
                    }
                }
                ("v_dot2_f32_bf16", [z]) => {
                    let acc = f32::from_bits(self.value(z, lane)?);
                    let lo = matrix::bf16(x).mul_add(matrix::bf16(y), acc);
                    matrix::bf16(x >> 16)
                        .mul_add(matrix::bf16(y >> 16), lo)
                        .to_bits()
                }
                ("v_add3_u32", [z]) => x.wrapping_add(y).wrapping_add(self.value(z, lane)?),
                ("v_lshl_add_u32", [z]) => x.wrapping_shl(y).wrapping_add(self.value(z, lane)?),
                ("v_lshl_or_b32", [z]) => x.wrapping_shl(y) | self.value(z, lane)?,
                ("v_and_or_b32", [z]) => (x & y) | self.value(z, lane)?,
                ("v_bfe_u32", [z]) => {
                    let off = y & 31;
                    let width = self.value(z, lane)? & 31;
                    if width == 0 {
                        0
                    } else if off + width < 32 {
                        (x >> off) & ((1u32 << width) - 1)
                    } else {
                        x >> off
                    }
                }
                ("v_perm_b32", [z]) => {
                    let sel = self.value(z, lane)?;
                    let bytes = [
                        (y) as u8,
                        (y >> 8) as u8,
                        (y >> 16) as u8,
                        (y >> 24) as u8,
                        (x) as u8,
                        (x >> 8) as u8,
                        (x >> 16) as u8,
                        (x >> 24) as u8,
                    ];
                    let mut out = 0u32;
                    for slot in 0..4 {
                        let code = (sel >> (slot * 8)) & 0xff;
                        let byte = match code {
                            0..=7 => bytes[code as usize],
                            8 => {
                                if y & 0x80 != 0 {
                                    0xff
                                } else {
                                    0
                                }
                            }
                            9 => {
                                if y & 0x8000 != 0 {
                                    0xff
                                } else {
                                    0
                                }
                            }
                            10 => {
                                if y & 0x80_0000 != 0 {
                                    0xff
                                } else {
                                    0
                                }
                            }
                            11 => {
                                if y & 0x8000_0000 != 0 {
                                    0xff
                                } else {
                                    0
                                }
                            }
                            12 => 0,
                            _ => 0xff,
                        };
                        out |= u32::from(byte) << (slot * 8);
                    }
                    out
                }
                _ => return Err("unsupported vector operation".into()),
            };
            self.v[d][lane].write(Word::Ready(value))?;
        }
        Ok(())
    }

    pub(super) fn dpp(&mut self, op: &str, i: &ParsedInstruction) -> Result<(), String> {
        if i.op_sext != 0 {
            return Err("unsupported sext modifier".into());
        }
        let is_fp = matches!(op, "v_add_f32_dpp" | "v_max_f32_dpp" | "v_mul_f32_dpp");
        if !is_fp && (i.op_abs != 0 || i.op_neg != 0) {
            return Err("unsupported source modifier".into());
        }
        let dpp = i.dpp_control().ok_or("unsupported DPP")?;
        let (dst, a, b) = match (op, i.operands.as_slice()) {
            ("v_mov_b32_dpp", [d, a]) => (d, a, None),
            ("v_add_f32_dpp" | "v_max_f32_dpp" | "v_mul_f32_dpp" | "v_or_b32_dpp", [d, a, b]) => {
                (d, a, Some(b))
            }
            _ => return Err("invalid DPP operands".into()),
        };
        let d = reg(dst, RegFile::V, 1)?;
        // Snapshot source before any writes in case dst aliases src0.
        let source = self.v[reg(a, RegFile::V, 1)?];
        let apply_f32_mods = |bits: u32, idx: usize| -> f32 {
            let mut v = self.fp.input(f32::from_bits(bits));
            if i.op_abs & (1 << idx) != 0 {
                v = v.abs();
            }
            if i.op_neg & (1 << idx) != 0 {
                v = -v;
            }
            v
        };
        for lane in self.active() {
            if dpp.row_mask & (1 << (lane / 16)) == 0
                || dpp.bank_mask & (1 << ((lane % 16) / 4)) == 0
            {
                continue;
            }
            let peer = dpp_peer(dpp.ctrl, lane);
            let raw_a = match peer {
                Some(p) if p < self.lanes && (self.exec & (1 << p)) != 0 => source[p].read()?,
                None if dpp.bound_ctrl => 0,
                Some(_) if dpp.fi || dpp.bound_ctrl => 0,
                _ => continue,
            };
            let result = match (op, b) {
                ("v_mov_b32_dpp", None) => raw_a,
                ("v_or_b32_dpp", Some(b)) => raw_a | self.value(b, lane)?,
                ("v_add_f32_dpp", Some(_)) => {
                    let x = apply_f32_mods(raw_a, 1);
                    let y = self.f32_src(i, 2, lane)?;
                    self.fp.add(x, y, false)
                }
                ("v_mul_f32_dpp", Some(_)) => {
                    let x = apply_f32_mods(raw_a, 1);
                    let y = self.f32_src(i, 2, lane)?;
                    self.fp.multiply(x, y)
                }
                ("v_max_f32_dpp", Some(_)) => {
                    let x = apply_f32_mods(raw_a, 1);
                    let y = self.f32_src(i, 2, lane)?;
                    self.fp.f32_minmax(x, y, true)
                }
                _ => return Err("unsupported DPP".into()),
            };
            self.v[d][lane].write(Word::Ready(result))?;
        }
        Ok(())
    }
}

impl Wave {
    pub(super) fn sdwa(&mut self, op: &str, i: &ParsedInstruction) -> Result<(), String> {
        let [d, a, b] = i.operands.as_slice() else {
            return Err("invalid SDWA operands".into());
        };
        let mut fields = [(0, 32); 3];
        for m in &i.mods {
            let super::ParsedMod::KeyValue { key, value } = m else {
                return Err("unsupported SDWA flag".into());
            };
            let index = match key.as_str() {
                "dst_sel" => 0,
                "src0_sel" => 1,
                "src1_sel" => 2,
                "dst_unused" if value == "UNUSED_PAD" => continue,
                _ => return Err("unsupported SDWA modifier".into()),
            };
            fields[index] = match value.as_str() {
                "DWORD" => (0, 32),
                "WORD_0" => (0, 16),
                "WORD_1" => (16, 16),
                "BYTE_0" => (0, 8),
                "BYTE_1" => (8, 8),
                "BYTE_2" => (16, 8),
                "BYTE_3" => (24, 8),
                _ => return Err("invalid SDWA field".into()),
            };
        }
        let extract = |v: u32, j: usize| {
            let (lo, n) = fields[j];
            let top = (v >> lo) << (32 - n);
            if i.op_sext & (1 << j) != 0 {
                ((top as i32) >> (32 - n)) as u32
            } else {
                top >> (32 - n)
            }
        };
        let mut mask = 0;
        for lane in self.active() {
            let x = extract(self.value(a, lane)?, 1);
            let y = extract(self.value(b, lane)?, 2);
            let z = match op {
                "v_cmp_le_i32" | "v_cmp_eq_u32" => {
                    let yes = if op == "v_cmp_le_i32" {
                        (x as i32) <= (y as i32)
                    } else {
                        x == y
                    };
                    mask |= u64::from(yes) << lane;
                    continue;
                }
                "v_lshlrev_b32" => y.wrapping_shl(x),
                "v_ashrrev_i16" => ((y as i16) >> (x & 15)) as u16 as u32,
                "v_mul_i32_i24" => ((x as i32) << 8 >> 8).wrapping_mul((y as i32) << 8 >> 8) as u32,
                "v_or_b32" => x | y,
                _ => return Err("unsupported SDWA operation".into()),
            };
            let (lo, n) = fields[0];
            self.v[reg(d, RegFile::V, 1)?][lane]
                .write(Word::Ready((z & (u32::MAX >> (32 - n))) << lo))?;
        }
        if op.starts_with("v_cmp_") {
            self.write_sgpr64(d, mask)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf8_roundtrip_and_midpoint_ties() {
        for fnuz in [false, true] {
            let decode = if fnuz {
                matrix::bf8_fnuz
            } else {
                matrix::bf8_ocp
            };
            for bits in 0..256u32 {
                let x = decode(bits);
                let expected = if x.is_nan() {
                    if fnuz {
                        128
                    } else {
                        254
                    }
                } else {
                    bits as u8
                };
                assert_eq!(pack_bf8(x, fnuz), expected);
                if bits < if fnuz { 127 } else { 123 } {
                    let mid = (x + decode(bits + 1)) * 0.5;
                    assert_eq!(pack_bf8(mid, fnuz), (bits + bits % 2) as u8);
                }
            }
        }
    }
}
