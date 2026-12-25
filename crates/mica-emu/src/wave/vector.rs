//! Wave masks, packed arithmetic and cross-lane operations.
use super::{matrix, reg, Op, ParsedInstruction, ParsedMod, RegFile, Wave, Word};

pub(super) fn pack_bf16(x: f32) -> u32 {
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

pub(super) fn pack_fp8_fnuz(x: f32) -> u8 {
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

pub(super) fn pack_fp8_ocp(x: f32) -> u8 {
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
pub(super) fn pack_bf8(x: f32, fnuz: bool) -> u8 {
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
            Op::Named(n) if n == "flat_scratch" => Ok(self.flat_scratch_base),
            Op::Named(n) if matches!(n.as_str(), "shared_base" | "src_shared_base") => {
                Ok(crate::SHARED_APERTURE)
            }
            Op::Named(n) if matches!(n.as_str(), "private_base" | "src_private_base") => {
                Ok(crate::PRIVATE_APERTURE)
            }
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
            Op::Named(n) if n == "flat_scratch" => {
                self.flat_scratch_base = bits;
                Ok(())
            }
            Op::Named(n) if n == "null" => Ok(()),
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

    pub(super) fn read_v64(&self, op: &Op, lane: usize) -> Result<u64, String> {
        match op {
            Op::Reg {
                file: RegFile::V, ..
            } => {
                let r = reg(op, RegFile::V, 2)?;
                Ok(u64::from(self.v[r][lane].read()?)
                    | (u64::from(self.v[r + 1][lane].read()?) << 32))
            }
            Op::Reg {
                file: RegFile::S, ..
            } => self.pair(reg(op, RegFile::S, 2)?),
            Op::Named(n) => self
                .read_sgpr64(op)
                .map_err(|_| format!("invalid 64-bit op {n}")),
            Op::Int(v) => Ok(*v as u64),
            Op::Float(s) => s
                .parse::<f64>()
                .map(f64::to_bits)
                .map_err(|e| e.to_string()),
            _ => Err(format!("invalid 64-bit operand {op:?}")),
        }
    }

    pub(super) fn write_v64(&mut self, op: &Op, lane: usize, bits: u64) -> Result<(), String> {
        let r = reg(op, RegFile::V, 2)?;
        self.v[r][lane].write(Word::Ready(bits as u32))?;
        self.v[r + 1][lane].write(Word::Ready((bits >> 32) as u32))?;
        Ok(())
    }

    pub(super) fn f64_src(
        &self,
        i: &ParsedInstruction,
        idx: usize,
        lane: usize,
    ) -> Result<f64, String> {
        let mut v = f64::from_bits(self.read_v64(&i.operands[idx], lane)?);
        if i.op_abs & (1 << idx) != 0 {
            v = v.abs();
        }
        if i.op_neg & (1 << idx) != 0 {
            v = -v;
        }
        Ok(v)
    }

    fn read_f16_bits(&self, op: &Op, lane: usize) -> Result<u32, String> {
        if let Op::Float(s) = op {
            let v: f32 = s
                .parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())?;
            return Ok(pack_f16_rne(v) & 0xffff);
        }
        Ok(self.value(op, lane)? & 0xffff)
    }

    pub(super) fn read_pk_f32(&self, op: &Op, lane: usize) -> Result<(f32, f32), String> {
        if let Op::Float(s) = op {
            let v: f32 = s
                .parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())?;
            return Ok((v, v));
        }
        let bits = self.read_v64(op, lane)?;
        Ok((
            f32::from_bits(bits as u32),
            f32::from_bits((bits >> 32) as u32),
        ))
    }

    pub(super) fn f16_src(
        &self,
        i: &ParsedInstruction,
        idx: usize,
        lane: usize,
    ) -> Result<f32, String> {
        let mut v = matrix::fp16(self.read_f16_bits(&i.operands[idx], lane)?);
        if i.op_abs & (1 << idx) != 0 {
            v = v.abs();
        }
        if i.op_neg & (1 << idx) != 0 {
            v = -v;
        }
        Ok(v)
    }

    fn fp_class_mask_f16(raw: u16) -> u32 {
        let sign = (raw >> 15) != 0;
        let exp = (raw >> 10) & 0x1f;
        let mant = raw & 0x3ff;
        if exp == 0x1f {
            if mant == 0 {
                if sign {
                    1 << 2 // -inf
                } else {
                    1 << 9 // +inf
                }
            } else if (mant & 0x200) == 0 {
                1 << 0 // signaling NaN
            } else {
                1 << 1 // quiet NaN
            }
        } else if exp == 0 {
            if mant == 0 {
                if sign {
                    1 << 5 // -0
                } else {
                    1 << 6 // +0
                }
            } else if sign {
                1 << 4 // -subnormal
            } else {
                1 << 7 // +subnormal
            }
        } else if sign {
            1 << 3 // -normal
        } else {
            1 << 8 // +normal
        }
    }

    fn fp_class_mask_f64(v: f64) -> u32 {
        let bits = v.to_bits();
        let sign = (bits >> 63) != 0;
        let exp = (bits >> 52) & 0x7ff;
        let mant = bits & ((1u64 << 52) - 1);
        if v.is_nan() {
            if (mant & (1u64 << 51)) == 0 {
                1 << 0 // signaling NaN
            } else {
                1 << 1 // quiet NaN
            }
        } else if v.is_infinite() {
            if sign {
                1 << 2
            } else {
                1 << 9
            }
        } else if v == 0.0 {
            if sign {
                1 << 5
            } else {
                1 << 6
            }
        } else if exp == 0 {
            if sign {
                1 << 4
            } else {
                1 << 7
            }
        } else if sign {
            1 << 3
        } else {
            1 << 8
        }
    }

    pub(super) fn fp_class_mask_f32(v: f32) -> u32 {
        let bits = v.to_bits();
        let sign = (bits >> 31) != 0;
        let exp = (bits >> 23) & 0xff;
        let mant = bits & 0x7f_ffff;
        if v.is_nan() {
            if (mant & 0x40_0000) == 0 {
                1 << 0
            } else {
                1 << 1
            }
        } else if v.is_infinite() {
            if sign {
                1 << 2
            } else {
                1 << 9
            }
        } else if v == 0.0 {
            if sign {
                1 << 5
            } else {
                1 << 6
            }
        } else if exp == 0 {
            if sign {
                1 << 4
            } else {
                1 << 7
            }
        } else if sign {
            1 << 3
        } else {
            1 << 8
        }
    }

    fn cmp_f64_pred(cond: &str, x: f64, y: f64) -> Result<bool, String> {
        Ok(match cond {
            "f" => false,
            "t" | "tru" => true,
            "eq" => x == y,
            "lt" => x < y,
            "le" => x <= y,
            "gt" => x > y,
            "ge" => x >= y,
            "lg" => !x.is_nan() && !y.is_nan() && x != y,
            "o" => !x.is_nan() && !y.is_nan(),
            "u" => x.is_nan() || y.is_nan(),
            "neq" => x != y,
            "nge" => x.is_nan() || y.is_nan() || x < y,
            "ngt" => x.is_nan() || y.is_nan() || x <= y,
            "nle" => x.is_nan() || y.is_nan() || x > y,
            "nlt" => x.is_nan() || y.is_nan() || x >= y,
            "nlg" => x.is_nan() || y.is_nan() || x == y,
            _ => return Err(format!("unsupported float compare predicate {cond}")),
        })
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
        let is_fp = cond.ends_with("_f32")
            || cond.ends_with("_f64")
            || cond.ends_with("_f16")
            || cond == "class_f32"
            || cond == "class_f64"
            || cond == "class_f16";
        if !is_fp && (i.op_abs != 0 || i.op_neg != 0) {
            return Err("unsupported source modifier".into());
        }
        let mut mask = 0u64;
        for lane in self.active() {
            let selected = if cond == "class_f32" {
                let x = self.f32_src(i, 1, lane)?;
                let m = self.value(&i.operands[2], lane)?;
                (Self::fp_class_mask_f32(x) & m) != 0
            } else if cond == "class_f16" {
                let mut raw = self.read_f16_bits(&i.operands[1], lane)? as u16;
                if i.op_abs & (1 << 1) != 0 {
                    raw &= 0x7fff;
                }
                if i.op_neg & (1 << 1) != 0 {
                    raw ^= 0x8000;
                }
                let m = self.value(&i.operands[2], lane)?;
                (Self::fp_class_mask_f16(raw) & m) != 0
            } else if cond == "class_f64" {
                let x = self.f64_src(i, 1, lane)?;
                let m = self.value(&i.operands[2], lane)?;
                (Self::fp_class_mask_f64(x) & m) != 0
            } else if let Some(pred) = cond.strip_suffix("_f32") {
                let x = f64::from(self.f32_src(i, 1, lane)?);
                let y = f64::from(self.f32_src(i, 2, lane)?);
                Self::cmp_f64_pred(pred, x, y)?
            } else if let Some(pred) = cond.strip_suffix("_f64") {
                let x = self.f64_src(i, 1, lane)?;
                let y = self.f64_src(i, 2, lane)?;
                Self::cmp_f64_pred(pred, x, y)?
            } else if let Some(pred) = cond.strip_suffix("_f16") {
                let x = f64::from(self.f16_src(i, 1, lane)?);
                let y = f64::from(self.f16_src(i, 2, lane)?);
                Self::cmp_f64_pred(pred, x, y)?
            } else if let Some(pred) = cond.strip_suffix("_u64") {
                let x = self.read_v64(&i.operands[1], lane)?;
                let y = self.read_v64(&i.operands[2], lane)?;
                match pred {
                    "eq" => x == y,
                    "ne" => x != y,
                    "lt" => x < y,
                    "le" => x <= y,
                    "gt" => x > y,
                    "ge" => x >= y,
                    "f" => false,
                    "t" => true,
                    _ => return Err("unsupported compare".into()),
                }
            } else if let Some(pred) = cond.strip_suffix("_i64") {
                let x = self.read_v64(&i.operands[1], lane)? as i64;
                let y = self.read_v64(&i.operands[2], lane)? as i64;
                match pred {
                    "eq" => x == y,
                    "ne" => x != y,
                    "lt" => x < y,
                    "le" => x <= y,
                    "gt" => x > y,
                    "ge" => x >= y,
                    "f" => false,
                    "t" => true,
                    _ => return Err("unsupported compare".into()),
                }
            } else if let Some(pred) = cond.strip_suffix("_u16") {
                let x = self.value(&i.operands[1], lane)? as u16;
                let y = self.value(&i.operands[2], lane)? as u16;
                match pred {
                    "eq" => x == y,
                    "ne" => x != y,
                    "lt" => x < y,
                    "le" => x <= y,
                    "gt" => x > y,
                    "ge" => x >= y,
                    "f" => false,
                    "t" => true,
                    _ => return Err("unsupported compare".into()),
                }
            } else if let Some(pred) = cond.strip_suffix("_i16") {
                let x = self.value(&i.operands[1], lane)? as i16;
                let y = self.value(&i.operands[2], lane)? as i16;
                match pred {
                    "eq" => x == y,
                    "ne" => x != y,
                    "lt" => x < y,
                    "le" => x <= y,
                    "gt" => x > y,
                    "ge" => x >= y,
                    "f" => false,
                    "t" => true,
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
                    "f_u32" | "f_i32" => false,
                    "t_u32" | "t_i32" => true,
                    _ => return Err(format!("unsupported compare {op}")),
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
                                if bytes[1] & 0x80 != 0 {
                                    0xff
                                } else {
                                    0
                                }
                            }
                            9 => {
                                if bytes[3] & 0x80 != 0 {
                                    0xff
                                } else {
                                    0
                                }
                            }
                            10 => {
                                if bytes[5] & 0x80 != 0 {
                                    0xff
                                } else {
                                    0
                                }
                            }
                            11 => {
                                if bytes[7] & 0x80 != 0 {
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

    pub(super) fn dpp(&mut self, base: &str, i: &ParsedInstruction) -> Result<(), String> {
        if i.op_sext != 0 {
            return Err("unsupported sext modifier".into());
        }
        let is_fp = base.ends_with("_f32") || base.ends_with("_f16");
        if !is_fp && (i.op_abs != 0 || i.op_neg != 0) {
            return Err("unsupported source modifier".into());
        }
        let dpp = i.dpp_control().ok_or("unsupported DPP")?;
        let (dst, a, b, c) = match i.operands.as_slice() {
            [d, a] => (d, a, None, None),
            [d, a, b] => (d, a, Some(b), None),
            [d, a, b, c] => (d, a, Some(b), Some(c)),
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
        let apply_f16_mods = |bits: u32, idx: usize| -> f32 {
            let mut v = matrix::fp16(bits & 0xffff);
            if i.op_abs & (1 << idx) != 0 {
                v = v.abs();
            }
            if i.op_neg & (1 << idx) != 0 {
                v = -v;
            }
            v
        };
        let mut carry_out = 0u64;
        let carry_in = if matches!(base, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32") {
            self.read_vcc()?
        } else {
            0
        };
        let write_carry = matches!(
            base,
            "v_add_co_u32"
                | "v_sub_co_u32"
                | "v_subrev_co_u32"
                | "v_addc_co_u32"
                | "v_subb_co_u32"
                | "v_subbrev_co_u32"
        );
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
            let result = match (base, b) {
                // VOP1 DPP
                ("v_mov_b32", None) => raw_a,
                ("v_not_b32", None) => !raw_a,
                ("v_bfrev_b32", None) => raw_a.reverse_bits(),
                ("v_floor_f32", None) => self.fp.output(apply_f32_mods(raw_a, 1).floor()).to_bits(),
                ("v_ceil_f32", None) => self.fp.output(apply_f32_mods(raw_a, 1).ceil()).to_bits(),
                ("v_trunc_f32", None) => self.fp.output(apply_f32_mods(raw_a, 1).trunc()).to_bits(),
                ("v_rndne_f32", None) => self
                    .fp
                    .output(apply_f32_mods(raw_a, 1).round_ties_even())
                    .to_bits(),
                ("v_exp_f32", None) => self.fp.output(apply_f32_mods(raw_a, 1).exp2()).to_bits(),
                ("v_log_f32", None) => self.fp.output(apply_f32_mods(raw_a, 1).log2()).to_bits(),
                ("v_rcp_f32", None) => self.fp.output(1.0 / apply_f32_mods(raw_a, 1)).to_bits(),
                ("v_rsq_f32", None) => self
                    .fp
                    .output(1.0 / apply_f32_mods(raw_a, 1).sqrt())
                    .to_bits(),
                ("v_sqrt_f32", None) => self.fp.output(apply_f32_mods(raw_a, 1).sqrt()).to_bits(),
                ("v_sin_f32", None) => self
                    .fp
                    .output((apply_f32_mods(raw_a, 1) * std::f32::consts::TAU).sin())
                    .to_bits(),
                ("v_cos_f32", None) => self
                    .fp
                    .output((apply_f32_mods(raw_a, 1) * std::f32::consts::TAU).cos())
                    .to_bits(),
                ("v_cvt_f32_i32", None) => (raw_a as i32 as f32).to_bits(),
                ("v_cvt_f32_u32", None) => (raw_a as f32).to_bits(),
                ("v_cvt_i32_f32", None) => {
                    let x = apply_f32_mods(raw_a, 1);
                    if x.is_nan() {
                        0
                    } else if x <= i32::MIN as f32 {
                        i32::MIN as u32
                    } else if x >= 2147483648.0 {
                        i32::MAX as u32
                    } else {
                        x as i32 as u32
                    }
                }
                ("v_cvt_u32_f32", None) => {
                    let x = apply_f32_mods(raw_a, 1);
                    if x.is_nan() || x <= 0.0 {
                        0
                    } else if x >= 4294967296.0 {
                        u32::MAX
                    } else {
                        x as u32
                    }
                }
                ("v_cvt_f16_f32", None) => pack_f16_rne(apply_f32_mods(raw_a, 1)),
                ("v_cvt_f32_f16", None) => apply_f16_mods(raw_a, 1).to_bits(),
                // VOP2 DPP
                ("v_add_f32", Some(_)) => {
                    self.fp
                        .add(apply_f32_mods(raw_a, 1), self.f32_src(i, 2, lane)?, false)
                }
                ("v_sub_f32", Some(_)) => {
                    self.fp
                        .add(apply_f32_mods(raw_a, 1), self.f32_src(i, 2, lane)?, true)
                }
                ("v_subrev_f32", Some(_)) => {
                    self.fp
                        .add(self.f32_src(i, 2, lane)?, apply_f32_mods(raw_a, 1), true)
                }
                ("v_mul_f32", Some(_)) => self
                    .fp
                    .multiply(apply_f32_mods(raw_a, 1), self.f32_src(i, 2, lane)?),
                ("v_mul_legacy_f32", Some(_)) => {
                    let x = apply_f32_mods(raw_a, 1);
                    let y = self.f32_src(i, 2, lane)?;
                    if x == 0.0 || y == 0.0 {
                        0
                    } else {
                        self.fp.multiply(x, y)
                    }
                }
                ("v_max_f32", Some(_)) => {
                    self.fp
                        .f32_minmax(apply_f32_mods(raw_a, 1), self.f32_src(i, 2, lane)?, true)
                }
                ("v_min_f32", Some(_)) => {
                    self.fp
                        .f32_minmax(apply_f32_mods(raw_a, 1), self.f32_src(i, 2, lane)?, false)
                }
                ("v_fmac_f32" | "v_mac_f32", Some(_)) => {
                    let x = apply_f32_mods(raw_a, 1);
                    let y = self.f32_src(i, 2, lane)?;
                    let z = self.fp.input(f32::from_bits(self.v[d][lane].read()?));
                    self.fp.f32_fma(x, y, z)
                }
                ("v_add_u32", Some(b)) => raw_a.wrapping_add(self.value(b, lane)?),
                ("v_sub_u32", Some(b)) => raw_a.wrapping_sub(self.value(b, lane)?),
                ("v_subrev_u32", Some(b)) => self.value(b, lane)?.wrapping_sub(raw_a),
                ("v_add_co_u32", Some(b)) => {
                    let sum = u64::from(raw_a) + u64::from(self.value(b, lane)?);
                    if sum >> 32 != 0 {
                        carry_out |= 1u64 << lane;
                    }
                    sum as u32
                }
                ("v_sub_co_u32", Some(b)) => {
                    let (res, borrow) = raw_a.overflowing_sub(self.value(b, lane)?);
                    if borrow {
                        carry_out |= 1u64 << lane;
                    }
                    res
                }
                ("v_subrev_co_u32", Some(b)) => {
                    let (res, borrow) = self.value(b, lane)?.overflowing_sub(raw_a);
                    if borrow {
                        carry_out |= 1u64 << lane;
                    }
                    res
                }
                ("v_addc_co_u32", Some(b)) => {
                    let cin = (carry_in >> lane) & 1;
                    let sum = u64::from(raw_a) + u64::from(self.value(b, lane)?) + cin;
                    if sum >> 32 != 0 {
                        carry_out |= 1u64 << lane;
                    }
                    sum as u32
                }
                ("v_subb_co_u32", Some(b)) => {
                    let bin = ((carry_in >> lane) & 1) as u32;
                    let y = self.value(b, lane)?;
                    let diff = i64::from(raw_a) - i64::from(y) - i64::from(bin);
                    if diff < 0 {
                        carry_out |= 1u64 << lane;
                    }
                    diff as u32
                }
                ("v_subbrev_co_u32", Some(b)) => {
                    let bin = ((carry_in >> lane) & 1) as u32;
                    let y = self.value(b, lane)?;
                    let diff = i64::from(y) - i64::from(raw_a) - i64::from(bin);
                    if diff < 0 {
                        carry_out |= 1u64 << lane;
                    }
                    diff as u32
                }
                ("v_min_u32", Some(b)) => raw_a.min(self.value(b, lane)?),
                ("v_max_u32", Some(b)) => raw_a.max(self.value(b, lane)?),
                ("v_min_i32", Some(b)) => (raw_a as i32).min(self.value(b, lane)? as i32) as u32,
                ("v_max_i32", Some(b)) => (raw_a as i32).max(self.value(b, lane)? as i32) as u32,
                ("v_and_b32", Some(b)) => raw_a & self.value(b, lane)?,
                ("v_or_b32", Some(b)) => raw_a | self.value(b, lane)?,
                ("v_xor_b32", Some(b)) => raw_a ^ self.value(b, lane)?,
                ("v_lshlrev_b32", Some(b)) => self.value(b, lane)?.wrapping_shl(raw_a),
                ("v_lshrrev_b32", Some(b)) => self.value(b, lane)?.wrapping_shr(raw_a),
                ("v_ashrrev_i32", Some(b)) => {
                    (self.value(b, lane)? as i32).wrapping_shr(raw_a) as u32
                }
                ("v_mul_u32_u24", Some(b)) => {
                    (raw_a & 0xffffff).wrapping_mul(self.value(b, lane)? & 0xffffff)
                }
                ("v_mul_i32_i24", Some(b)) => {
                    let s = |v: u32| ((v << 8) as i32) >> 8;
                    s(raw_a).wrapping_mul(s(self.value(b, lane)?)) as u32
                }
                ("v_add_f16", Some(_)) => {
                    pack_f16_rne(apply_f16_mods(raw_a, 1) + self.f16_src(i, 2, lane)?)
                }
                ("v_sub_f16", Some(_)) => {
                    pack_f16_rne(apply_f16_mods(raw_a, 1) - self.f16_src(i, 2, lane)?)
                }
                ("v_mul_f16", Some(_)) => {
                    pack_f16_rne(apply_f16_mods(raw_a, 1) * self.f16_src(i, 2, lane)?)
                }
                ("v_min_f16", Some(_)) => pack_f16_rne(f32::from_bits(self.fp.f32_minmax(
                    apply_f16_mods(raw_a, 1),
                    self.f16_src(i, 2, lane)?,
                    false,
                ))),
                ("v_max_f16", Some(_)) => pack_f16_rne(f32::from_bits(self.fp.f32_minmax(
                    apply_f16_mods(raw_a, 1),
                    self.f16_src(i, 2, lane)?,
                    true,
                ))),
                ("v_add_u16", Some(b)) => {
                    u32::from((raw_a as u16).wrapping_add(self.value(b, lane)? as u16))
                }
                ("v_sub_u16", Some(b)) => {
                    u32::from((raw_a as u16).wrapping_sub(self.value(b, lane)? as u16))
                }
                ("v_mul_lo_u16", Some(b)) => {
                    u32::from((raw_a as u16).wrapping_mul(self.value(b, lane)? as u16))
                }
                ("v_cndmask_b32", Some(b)) => {
                    let m = match c {
                        Some(mo) => self.read_sgpr64(mo)?,
                        None => self.read_vcc()?,
                    };
                    if (m & (1 << lane)) != 0 {
                        self.value(b, lane)?
                    } else {
                        raw_a
                    }
                }
                _ => return Err(format!("unsupported DPP op {base}")),
            };
            self.v[d][lane].write(Word::Ready(result))?;
        }
        if write_carry {
            self.write_vcc(carry_out)?;
        }
        Ok(())
    }
}

impl Wave {
    pub(super) fn sdwa(&mut self, op: &str, i: &ParsedInstruction) -> Result<(), String> {
        let is_cmp = op.starts_with("v_cmp_") || op.starts_with("v_cmpx_");
        let is_fp = op.ends_with("_f32") || op.ends_with("_f16");
        if !is_fp && (i.op_abs != 0 || i.op_neg != 0) {
            return Err("unsupported SDWA source modifier".into());
        }
        let (d, a, b) = match i.operands.as_slice() {
            [d, a] => (d, a, None),
            [d, a, b] => (d, a, Some(b)),
            _ => return Err("invalid SDWA operands".into()),
        };
        let mut fields = [(0u32, 32u32); 3];
        let mut unused_mode = 0u8; // 0=PAD, 1=SEXT, 2=PRESERVE
        let mut clamp = false;
        for m in &i.mods {
            match m {
                ParsedMod::Flag(f) if f == "clamp" => {
                    clamp = true;
                }
                ParsedMod::KeyValue { key, value } => {
                    if key == "dst_unused" {
                        unused_mode = match value.as_str() {
                            "UNUSED_PAD" => 0,
                            "UNUSED_SEXT" => 1,
                            "UNUSED_PRESERVE" => 2,
                            _ => return Err("unsupported SDWA dst_unused".into()),
                        };
                        continue;
                    }
                    let index = match key.as_str() {
                        "dst_sel" => 0,
                        "src0_sel" => 1,
                        "src1_sel" => 2,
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
                _ => return Err("unsupported SDWA flag".into()),
            }
        }
        let extract = |v: u32, j: usize| -> u32 {
            let (lo, n) = fields[j];
            let top = (v >> lo) << (32 - n);
            if i.op_sext & (1 << j) != 0 {
                ((top as i32) >> (32 - n)) as u32
            } else {
                top >> (32 - n)
            }
        };
        let as_f32 = |v: u32, idx: usize| -> f32 {
            let mut x = self.fp.input(f32::from_bits(v));
            if i.op_abs & (1 << idx) != 0 {
                x = x.abs();
            }
            if i.op_neg & (1 << idx) != 0 {
                x = -x;
            }
            x
        };
        let mut mask = 0u64;
        for lane in self.active() {
            let x = extract(self.value(a, lane)?, 1);
            let y = match b {
                Some(bo) => extract(self.value(bo, lane)?, 2),
                None => 0,
            };
            if is_cmp {
                let cond = op
                    .strip_prefix("v_cmpx_")
                    .or_else(|| op.strip_prefix("v_cmp_"))
                    .unwrap();
                let yes = if let Some(pred) = cond.strip_suffix("_f32") {
                    Self::cmp_f64_pred(pred, f64::from(as_f32(x, 1)), f64::from(as_f32(y, 2)))?
                } else if let Some(pred) = cond.strip_suffix("_f16") {
                    let xf = matrix::fp16(x & 0xffff);
                    let yf = matrix::fp16(y & 0xffff);
                    let xf = if i.op_abs & 2 != 0 { xf.abs() } else { xf };
                    let xf = if i.op_neg & 2 != 0 { -xf } else { xf };
                    let yf = if i.op_abs & 4 != 0 { yf.abs() } else { yf };
                    let yf = if i.op_neg & 4 != 0 { -yf } else { yf };
                    Self::cmp_f64_pred(pred, f64::from(xf), f64::from(yf))?
                } else {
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
                        "eq_u16" | "eq_i16" => (x as u16) == (y as u16),
                        "ne_u16" | "ne_i16" => (x as u16) != (y as u16),
                        "lt_u16" => (x as u16) < (y as u16),
                        "le_u16" => (x as u16) <= (y as u16),
                        "gt_u16" => (x as u16) > (y as u16),
                        "ge_u16" => (x as u16) >= (y as u16),
                        "lt_i16" => (x as i16) < (y as i16),
                        "le_i16" => (x as i16) <= (y as i16),
                        "gt_i16" => (x as i16) > (y as i16),
                        "ge_i16" => (x as i16) >= (y as i16),
                        _ => return Err(format!("unsupported SDWA compare {op}")),
                    }
                };
                mask |= u64::from(yes) << lane;
                continue;
            }
            let mut z = match (op, b) {
                // VOP1 SDWA
                ("v_mov_b32", None) => x,
                ("v_not_b32", None) => !x,
                ("v_cvt_f32_i32", None) => (x as i32 as f32).to_bits(),
                ("v_cvt_f32_u32", None) => (x as f32).to_bits(),
                ("v_cvt_i32_f32", None) => as_f32(x, 1) as i32 as u32,
                ("v_cvt_u32_f32", None) => as_f32(x, 1).max(0.0) as u32,
                ("v_cvt_f16_f32", None) => pack_f16_rne(as_f32(x, 1)),
                ("v_cvt_f32_f16", None) => matrix::fp16(x & 0xffff).to_bits(),
                // VOP2 SDWA
                ("v_add_u32", Some(_)) => x.wrapping_add(y),
                ("v_sub_u32", Some(_)) => x.wrapping_sub(y),
                ("v_subrev_u32", Some(_)) => y.wrapping_sub(x),
                ("v_add_f32", Some(_)) => self.fp.add(as_f32(x, 1), as_f32(y, 2), false),
                ("v_sub_f32", Some(_)) => self.fp.add(as_f32(x, 1), as_f32(y, 2), true),
                ("v_subrev_f32", Some(_)) => self.fp.add(as_f32(y, 2), as_f32(x, 1), true),
                ("v_mul_f32", Some(_)) => self.fp.multiply(as_f32(x, 1), as_f32(y, 2)),
                ("v_min_f32", Some(_)) => self.fp.f32_minmax(as_f32(x, 1), as_f32(y, 2), false),
                ("v_max_f32", Some(_)) => self.fp.f32_minmax(as_f32(x, 1), as_f32(y, 2), true),
                ("v_and_b32", Some(_)) => x & y,
                ("v_or_b32", Some(_)) => x | y,
                ("v_xor_b32", Some(_)) => x ^ y,
                ("v_lshlrev_b32", Some(_)) => y.wrapping_shl(x),
                ("v_lshrrev_b32", Some(_)) => y.wrapping_shr(x),
                ("v_ashrrev_i32", Some(_)) => (y as i32).wrapping_shr(x) as u32,
                ("v_lshlrev_b16", Some(_)) => u32::from((y as u16).wrapping_shl(x & 15)),
                ("v_lshrrev_b16", Some(_)) => u32::from((y as u16).wrapping_shr(x & 15)),
                ("v_ashrrev_i16", Some(_)) => ((y as i16) >> (x & 15)) as u16 as u32,
                ("v_mul_i32_i24", Some(_)) => {
                    ((x as i32) << 8 >> 8).wrapping_mul((y as i32) << 8 >> 8) as u32
                }
                ("v_mul_u32_u24", Some(_)) => (x & 0xffffff).wrapping_mul(y & 0xffffff),
                ("v_mul_lo_u16", Some(_)) => u32::from((x as u16).wrapping_mul(y as u16)),
                ("v_add_u16", Some(_)) => u32::from((x as u16).wrapping_add(y as u16)),
                ("v_sub_u16", Some(_)) => u32::from((x as u16).wrapping_sub(y as u16)),
                ("v_min_u32", Some(_)) => x.min(y),
                ("v_max_u32", Some(_)) => x.max(y),
                ("v_min_i32", Some(_)) => (x as i32).min(y as i32) as u32,
                ("v_max_i32", Some(_)) => (x as i32).max(y as i32) as u32,
                _ => return Err(format!("unsupported SDWA operation {op}")),
            };
            if clamp && op.ends_with("_f32") {
                let f = f32::from_bits(z);
                z = if f.is_nan() || f < 0.0 {
                    0.0f32.to_bits()
                } else if f > 1.0 {
                    1.0f32.to_bits()
                } else {
                    z
                };
            }
            let (lo, n) = fields[0];
            let field_mask = if n == 32 {
                u32::MAX
            } else {
                ((1u32 << n) - 1) << lo
            };
            let placed = (z << lo) & field_mask;
            let vd = reg(d, RegFile::V, 1)?;
            let out = match unused_mode {
                1 if n < 32 => {
                    // UNUSED_SEXT: replicate MSB of dst field into upper bits above field.
                    let sign_bit = (placed >> (lo + n - 1)) & 1;
                    let upper_mask = if lo + n >= 32 {
                        0
                    } else {
                        u32::MAX << (lo + n)
                    };
                    if sign_bit != 0 {
                        placed | upper_mask
                    } else {
                        placed
                    }
                }
                2 => {
                    let old = match self.v[vd][lane] {
                        Word::Ready(v) => v,
                        _ => 0,
                    };
                    (old & !field_mask) | placed
                }
                _ => placed,
            };
            self.v[vd][lane].write(Word::Ready(out))?;
        }
        if is_cmp {
            self.write_sgpr64(d, mask)?;
            if op.starts_with("v_cmpx_") {
                self.exec = mask;
            }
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
