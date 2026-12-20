//! Wave64 matrix fragments and functional FP32 accumulation.
use super::{reg, Op, RegFile, Wave, Word};

pub(super) fn bf16(x: u32) -> f32 {
    f32::from_bits(x << 16)
}

pub(super) fn fp16(x: u32) -> f32 {
    let sign = (x & 0x8000) << 16;
    let mant = x & 1023;
    match (x >> 10) & 31 {
        0 => f32::from_bits(sign | ((mant as f32) * (1.0 / 16777216.0)).to_bits()),
        31 => f32::from_bits(
            sign | 0x7f80_0000
                | if mant != 0 {
                    0x0040_0000 | (mant << 13)
                } else {
                    0
                },
        ),
        e => f32::from_bits(sign | ((e + 112) << 23) | (mant << 13)),
    }
}

fn e4m3(x: u32, bias: u32) -> f32 {
    let exp = (x >> 3) & 15;
    let mant = x & 7;
    let magnitude = if exp == 0 {
        (mant as f32) * f32::from_bits((127 - 2 - bias) << 23)
    } else {
        f32::from_bits(((127 + exp - bias) << 23) | (mant << 20))
    };
    if x & 128 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

pub(super) fn fnuz(x: u32) -> f32 {
    if x == 128 {
        f32::NAN
    } else {
        e4m3(x, 8)
    }
}

pub(super) fn ocp(x: u32) -> f32 {
    if x & 127 == 127 {
        f32::NAN
    } else {
        e4m3(x, 7)
    }
}

impl Wave {
    fn fragment<const N: usize, const K: usize, const WORDS: usize>(
        &self,
        op: &Op,
        decode: fn(u32) -> f32,
    ) -> Result<[[f32; K]; N], String> {
        let (file, start) = self.vector_range(op, WORDS as u16)?;
        let src = if file == RegFile::A { &self.a } else { &self.v };
        let mut rows = [[0.0; K]; N];
        let per_lane = K * N / 64;
        let bits = WORDS * 32 / per_lane;
        // Lane N*g+j supplies group g of row j of A or column j of B.
        for (j, row) in rows.iter_mut().enumerate() {
            for (g, chunk) in row.chunks_exact_mut(per_lane).enumerate() {
                for (r, packed) in chunk.chunks_exact_mut(per_lane / WORDS).enumerate() {
                    let word = src[start + r][N * g + j].read()?;
                    for (i, element) in packed.iter_mut().enumerate() {
                        *element = decode((word >> (bits * i)) & ((1 << bits) - 1));
                    }
                }
            }
        }
        Ok(rows)
    }

    pub(super) fn acc_index(&self, op: &Op, width: u16) -> Result<usize, String> {
        let index = reg(op, RegFile::A, width)?;
        if index + usize::from(width) > self.a.len() {
            return Err("AGPR outside descriptor allocation".into());
        }
        Ok(index)
    }

    pub(super) fn mfma<const N: usize, const K: usize, const WORDS: usize>(
        &mut self,
        d: &Op,
        a: &Op,
        b: &Op,
        c: &Op,
        decode: fn(u32) -> f32,
    ) -> Result<(), String> {
        if self.lanes != 64 || self.exec != u64::MAX {
            return Err("MFMA requires a full Wave64".into());
        }
        let width = N * N / 64;
        let (file, dst) = self.vector_range(d, width as u16)?;
        let acc = if matches!(c, Op::Int(0)) {
            None
        } else {
            Some(self.vector_range(c, width as u16)?)
        };
        let left = self.fragment::<N, K, WORDS>(a, decode)?;
        let right = self.fragment::<N, K, WORDS>(b, decode)?;
        self.accumulate(file, dst, acc, &left, &right)
    }

    pub(super) fn scaled(&mut self, i: &super::ParsedInstruction) -> Result<(), String> {
        if self.target != mica_isa::Target::Gfx950 || self.lanes != 64 || self.exec != u64::MAX {
            return Err("scaled MFMA requires a full gfx950 wave".into());
        }
        let [d, a, b, c, sa, sb] = i.operands.as_slice() else {
            return Err("invalid scaled MFMA operands".into());
        };
        let mut formats = [0usize; 2];
        for m in &i.mods {
            let super::ParsedMod::KeyValue { key, value } = m else {
                return Err("unsupported scale flag".into());
            };
            let side = match key.as_str() {
                "cbsz" => 0,
                "blgp" => 1,
                _ => return Err("only scale byte zero is supported".into()),
            };
            formats[side] = value.parse().map_err(|_| "invalid scale format")?;
        }
        macro_rules! run {
            ($n:literal,$k:literal) => {{
                let width = $n * $n / 64;
                let (file, dst) = self.vector_range(d, width)?;
                let acc = if matches!(c, Op::Int(0)) {
                    None
                } else {
                    Some(self.vector_range(c, width)?)
                };
                let left = self.mx::<$n, $k>(a, sa, formats[0])?;
                let right = self.mx::<$n, $k>(b, sb, formats[1])?;
                self.accumulate(file, dst, acc, &left, &right)
            }};
        }
        match i.mnemonic.as_str() {
            "v_mfma_scale_f32_16x16x128_f8f6f4" => run!(16, 128),
            "v_mfma_scale_f32_32x32x64_f8f6f4" => run!(32, 64),
            _ => Err("unknown scaled MFMA".into()),
        }
    }

    fn mx<const N: usize, const K: usize>(
        &self,
        op: &Op,
        scale: &Op,
        fmt: usize,
    ) -> Result<[[f32; K]; N], String> {
        // A lane contains a block of 32 values and one E8M0 exponent.
        let (bits, mant, bias) = match fmt {
            0 => (8, 3, 7),
            1 => (8, 2, 15),
            2 => (6, 3, 1),
            3 => (6, 2, 3),
            4 => (4, 1, 1),
            _ => return Err("reserved MX format".into()),
        };
        let (file, start) = self.vector_range(op, bits as u16)?;
        let src = if file == RegFile::A { &self.a } else { &self.v };
        let mut rows = [[0.; K]; N];
        for (j, row) in rows.iter_mut().enumerate() {
            for (g, chunk) in row.chunks_exact_mut(32).enumerate() {
                let lane = N * g + j;
                let e = self.value(scale, lane)? & 255;
                let factor = match e {
                    255 => f32::NAN,
                    0 => f32::from_bits(1 << 22),
                    _ => f32::from_bits(e << 23),
                };
                let mut packed = 0u64;
                let mut available = 0;
                let mut words = src[start..].iter();
                for x in chunk {
                    if available < bits {
                        packed |= u64::from(words.next().ok_or("short MX block")?[lane].read()?)
                            << available;
                        available += 32;
                    }
                    let v = packed as u32 & ((1 << bits) - 1);
                    packed >>= bits;
                    available -= bits;
                    let sign = (v >> (bits - 1)) << 31;
                    let exp = (v & ((1 << (bits - 1)) - 1)) >> mant;
                    let frac = v & ((1 << mant) - 1);
                    let value = match fmt {
                        0 => ocp(v),
                        1 => fp16(v << 8),
                        _ => {
                            let unit = f32::from_bits((127 + exp.max(1) - bias - mant) << 23);
                            let mag = (frac + if exp == 0 { 0 } else { 1 << mant }) as f32 * unit;
                            f32::from_bits(sign | mag.to_bits())
                        }
                    };
                    *x = factor * value;
                }
            }
        }
        Ok(rows)
    }

    fn accumulate<const N: usize, const K: usize>(
        &mut self,
        file: RegFile,
        dst: usize,
        acc: Option<(RegFile, usize)>,
        left: &[[f32; K]; N],
        right: &[[f32; K]; N],
    ) -> Result<(), String> {
        let width = N * N / 64;
        // Snapshot C before any writes in case the accumulator ranges overlap.
        let mut result = [[Word::Undefined; 64]; 16];
        for (r, reg) in result.iter_mut().take(width).enumerate() {
            for (lane, slot) in reg.iter_mut().enumerate() {
                let row = &left[(r / 4) * (256 / N) + 4 * (lane / N) + r % 4];
                let col = &right[lane % N];
                let mut sum = if let Some((src, index)) = acc {
                    f32::from_bits(self.vectors(src)[index + r][lane].read()?)
                } else {
                    0.0
                };
                // Functional FP32 reduction. Hardware grouping and rounding can differ.
                for (&x, &y) in row.iter().zip(col) {
                    sum = x.mul_add(y, sum);
                }
                *slot = Word::Ready(sum.to_bits());
            }
        }
        for (to, from) in self.vectors(file)[dst..dst + width]
            .iter_mut()
            .flatten()
            .zip(result.iter().flatten())
        {
            to.write(*from)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_expansion_preserves_all_bits() {
        for lo in 0..=u16::MAX {
            assert_eq!(bf16(u32::from(lo)).to_bits(), u32::from(lo) << 16);
        }
    }

    #[test]
    fn binary16_matches_arithmetic_definition() {
        for bits in 0..=65535 {
            let actual = fp16(bits);
            let sign = if bits < 32768 { 1.0 } else { -1.0 };
            let exponent = (bits / 1024 % 32) as i32;
            let fraction = (bits % 1024) as f32 / 1024.0;
            if exponent == 31 && fraction != 0.0 {
                assert!(actual.is_nan());
                continue;
            }
            let expected = sign
                * match exponent {
                    0 => fraction * 2f32.powi(-14),
                    31 => f32::INFINITY,
                    e => (1.0 + fraction) * 2f32.powi(e - 15),
                };
            assert_eq!(actual.to_bits(), expected.to_bits(), "{bits:#06x}");
        }
    }

    #[test]
    fn special_encodings() {
        assert_eq!(fp16(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp16(1), 2f32.powi(-24));
        assert_eq!(fp16(0x7bff), 65504.);
        assert_eq!(fp16(0xfc00), f32::NEG_INFINITY);
        assert!(fp16(0x7e00).is_nan());
        assert_eq!(fnuz(1), 2f32.powi(-10));
        assert_eq!(ocp(1), 2f32.powi(-9));
        assert!(fnuz(128).is_nan());
        assert_eq!(ocp(128).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fnuz(127), 240.);
        assert_eq!(ocp(254), -448.);
        assert!(ocp(255).is_nan());
    }
}
