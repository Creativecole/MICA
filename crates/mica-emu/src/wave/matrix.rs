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

pub(super) fn bf8_fnuz(x: u32) -> f32 {
    if x == 128 {
        f32::NAN
    } else {
        let e = (x >> 2) & 31;
        let m = (x & 3) + if e == 0 { 0 } else { 4 };
        let v = (m as f32) * f32::from_bits((127 + e.max(1) - 18) << 23);
        if x & 128 != 0 {
            -v
        } else {
            v
        }
    }
}

pub(super) fn bf8_ocp(x: u32) -> f32 {
    fp16(x << 8)
}

// Keep scaled values wider than FP32 until the product is formed. In
// particular opposite MX scales can cancel even when one operand exceeds FP32.
#[derive(Clone, Copy, Default)]
struct Term {
    value: f64,
    exponent: i32,
}

fn power(e: i32) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}
fn exponent(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 2047) as i32 - 1023
}

impl Term {
    fn new(value: f32, least: i32, scale: i32) -> Self {
        let v = f64::from(value) * power(scale);
        Self {
            value: v,
            exponent: exponent(v).max(least + scale),
        }
    }
}

#[derive(Clone, Copy)]
enum Reduction {
    Aligned,
    Grouped,
    Mx,
}

// Independent floating-point implementation of the group models described
// in thin-target's Summation (rumisle/thin, ccfe796). These are CPU models.
fn dot(a: &[Term], b: &[Term], mut c: f32, group: usize, mode: Reduction) -> u32 {
    for (xs, ys) in a.chunks_exact(group).zip(b.chunks_exact(group)) {
        let mut peak = i32::MIN;
        let mut products = [0.0; 16];
        for (p, (x, y)) in products.iter_mut().zip(xs.iter().zip(ys)) {
            *p = x.value * y.value;
            if !p.is_finite() {
                c += *p as f32;
            }
            if *p != 0.0 {
                peak = peak.max(x.exponent + y.exponent);
            }
        }
        if !c.is_finite() || peak == i32::MIN {
            continue;
        }
        let unit = power(
            peak - if matches!(mode, Reduction::Mx) {
                13
            } else {
                24
            },
        );
        let subtotal = products[..group]
            .iter()
            .map(|p| (p / unit).trunc())
            .sum::<f64>()
            * unit;
        let acc = f64::from(c);
        let align = |x: f64, q: f64| (x / q).floor() * q;
        c = match mode {
            Reduction::Mx => c + subtotal as f32,
            Reduction::Grouped => (align(acc, unit) + subtotal) as f32,
            Reduction::Aligned => {
                let e = (peak + 1).max(exponent(acc).max(-126) - 1);
                (align(acc, power(e - 25)) + align(subtotal, power(e - 30))) as f32
            }
        };
        if c == 0.0 && subtotal == -acc {
            c = 0.0;
        }
    }
    if c.is_nan() {
        super::CANONICAL_NAN
    } else {
        c.to_bits()
    }
}

impl Wave {
    fn fragment<const N: usize, const K: usize, const WORDS: usize>(
        &self,
        op: &Op,
        decode: fn(u32) -> f32,
        least: i32,
    ) -> Result<[[Term; K]; N], String> {
        let (file, start) = self.vector_range(op, WORDS as u16)?;
        let src = if file == RegFile::A { &self.a } else { &self.v };
        let mut rows = [[Term::default(); K]; N];
        let per_lane = K * N / 64;
        let bits = WORDS * 32 / per_lane;
        // Lane N*g+j supplies group g of row j of A or column j of B.
        for (j, row) in rows.iter_mut().enumerate() {
            for (g, chunk) in row.chunks_exact_mut(per_lane).enumerate() {
                for (r, packed) in chunk.chunks_exact_mut(per_lane / WORDS).enumerate() {
                    let word = src[start + r][N * g + j].read()?;
                    for (i, element) in packed.iter_mut().enumerate() {
                        *element =
                            Term::new(decode((word >> (bits * i)) & ((1 << bits) - 1)), least, 0);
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
        kind: &str,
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
        let aligned = self.target == mica_isa::Target::Gfx942;
        let decode = |operand: &Op, name: &str| -> Result<_, String> {
            let (f, min_exp): (fn(u32) -> f32, i32) = match name {
                "f16" => (fp16, -14),
                "bf16" => (bf16, -126),
                "fp8" if aligned => (fnuz, -7),
                "fp8" => (ocp, -6),
                "bf8" if aligned => (bf8_fnuz, -15),
                "bf8" => (bf8_ocp, -14),
                _ => return Err("invalid MFMA format".into()),
            };
            self.fragment::<N, K, WORDS>(operand, f, if aligned { min_exp } else { -512 })
        };
        let (fa, fb) = kind.split_once('_').unwrap_or((kind, kind));
        let left = decode(a, fa)?;
        let right = decode(b, fb)?;
        let mode = if aligned {
            Reduction::Aligned
        } else {
            Reduction::Grouped
        };
        self.accumulate(
            file,
            dst,
            acc,
            &left,
            &right,
            (if kind.contains('8') { 16 } else { 8 }, mode),
        )
    }

    pub(super) fn scaled(&mut self, i: &super::ParsedInstruction) -> Result<(), String> {
        if self.target != mica_isa::Target::Gfx950 || self.lanes != 64 || self.exec != u64::MAX {
            return Err("scaled MFMA requires a full gfx950 wave".into());
        }
        let (d, a, b, c, scales) = match i.operands.as_slice() {
            [d, a, b, c] if !i.mnemonic.starts_with("v_mfma_scale_") => (d, a, b, c, [None, None]),
            [d, a, b, c, sa, sb] if i.mnemonic.starts_with("v_mfma_scale_") => {
                (d, a, b, c, [Some(sa), Some(sb)])
            }
            _ => return Err("invalid MX operands".into()),
        };
        let mut formats = [0usize; 2];
        let mut selectors = [0; 2];
        for m in &i.mods {
            let super::ParsedMod::KeyValue { key, value } = m else {
                return Err("unsupported scale flag".into());
            };
            match key.as_str() {
                "cbsz" | "blgp" => {
                    formats[usize::from(key == "blgp")] =
                        value.parse().map_err(|_| "invalid MX format")?
                }
                "op_sel" | "op_sel_hi" if scales[0].is_some() => {
                    let [b'[', x, b',', y, b',', b'0', b']'] = *value.as_bytes() else {
                        return Err("invalid MX selector".into());
                    };
                    for (sel, bit) in selectors.iter_mut().zip([x, y]) {
                        if !matches!(bit, b'0' | b'1') {
                            return Err("invalid MX selector".into());
                        }
                        *sel |= usize::from(bit - b'0') << usize::from(key == "op_sel_hi");
                    }
                }
                _ => return Err("unsupported MX modifier".into()),
            }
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
                let left = self.mx::<$n, $k>(a, scales[0], selectors[0], formats[0])?;
                let right = self.mx::<$n, $k>(b, scales[1], selectors[1], formats[1])?;
                self.accumulate(file, dst, acc, &left, &right, (8, Reduction::Mx))
            }};
        }
        match i.mnemonic.as_str() {
            "v_mfma_scale_f32_16x16x128_f8f6f4" | "v_mfma_f32_16x16x128_f8f6f4" => run!(16, 128),
            "v_mfma_scale_f32_32x32x64_f8f6f4" | "v_mfma_f32_32x32x64_f8f6f4" => run!(32, 64),
            _ => Err("unknown scaled MFMA".into()),
        }
    }

    fn mx<const N: usize, const K: usize>(
        &self,
        op: &Op,
        scale: Option<&Op>,
        selector: usize,
        fmt: usize,
    ) -> Result<[[Term; K]; N], String> {
        // E8M0 scales follow logical 32-element blocks, independently of data lanes.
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
        let mut rows = [[Term::default(); K]; N];
        for (j, row) in rows.iter_mut().enumerate() {
            for (g, chunk) in row.chunks_exact_mut(32).enumerate() {
                let e = match scale {
                    Some(reg) => (self.value(reg, N * g + j)? >> (selector * 8)) & 255,
                    None => 127,
                };
                for (index, x) in chunk.iter_mut().enumerate() {
                    let k = g * 32 + index;
                    // Eight-register inputs interleave two 128-bit halves.
                    let (lane, bit) = if bits == 8 {
                        (
                            N * ((k % (K / 2)) / 16) + j,
                            128 * (k / (K / 2)) + 8 * (k % 16),
                        )
                    } else {
                        (N * g + j, index * bits)
                    };
                    let r = start + bit / 32;
                    let shift = bit % 32;
                    let mut v = src[r][lane].read()? >> shift;
                    if shift + bits > 32 {
                        v |= src[r + 1][lane].read()? << (32 - shift);
                    }
                    v &= (1 << bits) - 1;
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
                    *x = Term::new(
                        if e == 255 { f32::NAN } else { value },
                        1 - bias as i32,
                        e as i32 - 127,
                    );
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
        left: &[[Term; K]; N],
        right: &[[Term; K]; N],
        reduction: (usize, Reduction),
    ) -> Result<(), String> {
        let width = N * N / 64;
        // Snapshot C before any writes in case the accumulator ranges overlap.
        let mut result = [[Word::Undefined; 64]; 16];
        for (r, reg) in result.iter_mut().take(width).enumerate() {
            for (lane, slot) in reg.iter_mut().enumerate() {
                let row = &left[(r / 4) * (256 / N) + 4 * (lane / N) + r % 4];
                let col = &right[lane % N];
                let sum = if let Some((src, index)) = acc {
                    f32::from_bits(self.vectors(src)[index + r][lane].read()?)
                } else {
                    0.0
                };
                *slot = Word::Ready(dot(row, col, sum, reduction.0, reduction.1));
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
    fn scaled_products_do_not_overflow_before_reduction() {
        let a = [Term::new(4.0, 0, 127); 8];
        let b = [Term::new(0.5, 0, -127); 8];
        assert_eq!(dot(&a, &b, 0.0, 8, Reduction::Mx), 16f32.to_bits());
    }

    #[test]
    fn invalid_matrix_products_return_canonical_nan() {
        let mut a = [Term::new(f32::INFINITY, 0, 0); 8];
        let mut b = [Term::new(0.0, 0, 0); 8];
        for mode in [Reduction::Mx, Reduction::Aligned, Reduction::Grouped] {
            b.fill(Term::new(0.0, 0, 0));
            a.fill(Term::new(f32::INFINITY, 0, 0));
            assert_eq!(dot(&a, &b, 0.0, 8, mode), super::super::CANONICAL_NAN);
            b.fill(Term::new(1.0, 0, 0));
            a[0] = Term::new(f32::NEG_INFINITY, 0, 0);
            assert_eq!(dot(&a, &b, 0.0, 8, mode), super::super::CANONICAL_NAN);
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
