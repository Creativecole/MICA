//! IEEE-754 FP32 rounding, denorm flush, NaN canonicalization, and FMA helpers.

#[derive(Default, Clone, Copy)]
pub(crate) struct FpMode {
    pub(crate) denorm: u8,
    pub(crate) rounding: u8,
}

impl FpMode {
    pub(super) fn input(self, v: f32) -> f32 {
        if self.denorm & 1 != 0 {
            v
        } else {
            flush(v)
        }
    }
    pub(super) fn output(self, v: f32) -> f32 {
        if self.denorm & 2 != 0 {
            v
        } else {
            flush(v)
        }
    }
}

fn flush(v: f32) -> f32 {
    if v.is_subnormal() {
        0.0f32.copysign(v)
    } else {
        v
    }
}

pub(super) const CANONICAL_NAN: u32 = 0xffc0_0000;

fn is_snan(v: f32) -> bool {
    v.is_nan() && (v.to_bits() & 0x0040_0000) == 0
}

fn quiet_nan(v: f32) -> u32 {
    v.to_bits() | 0x0040_0000
}

impl FpMode {
    // A binary32 product fits exactly in binary64. TwoSum recovers the
    // residual when a tiny addend is lost even at binary64 precision.
    pub(super) fn round_sum(self, nearest: f32, a: f64, b: f64) -> u32 {
        if self.rounding == 0 || !a.is_finite() || !b.is_finite() {
            return self.output(nearest).to_bits();
        }
        let sum = a + b;
        if sum == 0.0 {
            let negative = if a.is_sign_negative() == b.is_sign_negative() {
                a.is_sign_negative()
            } else {
                self.rounding == 2
            };
            return u32::from(negative) << 31;
        }
        let delta = if f64::from(nearest) == sum {
            let part = sum - a;
            (a - (sum - part)) + (b - part)
        } else {
            sum - f64::from(nearest)
        };
        let toward_positive = match self.rounding {
            1 => true,
            2 => false,
            _ => sum < 0.0,
        };
        let rounded = if delta != 0.0 && (delta > 0.0) == toward_positive {
            let bits = nearest.to_bits();
            f32::from_bits(if nearest.is_sign_negative() == toward_positive {
                bits - 1
            } else {
                bits + 1
            })
        } else {
            nearest
        };
        self.output(rounded).to_bits()
    }
    pub(super) fn add(self, x: f32, y: f32, subtract: bool) -> u32 {
        let b = if subtract { -y } else { y };
        let out = x + b;
        if out.is_nan() {
            self.f32_binop(x, y, out)
        } else {
            self.round_sum(out, x.into(), b.into())
        }
    }
    pub(super) fn multiply(self, x: f32, y: f32) -> u32 {
        let out = x * y;
        if out.is_nan() {
            self.f32_binop(x, y, out)
        } else {
            let product = f64::from(x) * f64::from(y);
            self.round_sum(out, product, 0.0f64.copysign(product))
        }
    }
    pub(super) fn f32_binop(self, x: f32, y: f32, out: f32) -> u32 {
        if !out.is_nan() {
            self.output(out).to_bits()
        } else if x.is_nan() {
            quiet_nan(x)
        } else if y.is_nan() {
            quiet_nan(y)
        } else {
            CANONICAL_NAN
        }
    }

    pub(super) fn f32_fma(self, x: f32, y: f32, z: f32) -> u32 {
        let out = x.mul_add(y, z);
        if !out.is_nan() {
            self.round_sum(out, f64::from(x) * f64::from(y), z.into())
        } else if x.is_nan() {
            quiet_nan(x)
        } else if y.is_nan() {
            quiet_nan(y)
        } else if z.is_nan() {
            quiet_nan(z)
        } else {
            CANONICAL_NAN
        }
    }

    pub(super) fn f32_minmax(self, x: f32, y: f32, is_max: bool) -> u32 {
        if is_snan(x) {
            quiet_nan(x)
        } else if is_snan(y) {
            quiet_nan(y)
        } else if x.is_nan() && y.is_nan() {
            quiet_nan(x)
        } else if x.is_nan() {
            self.output(y).to_bits()
        } else if y.is_nan() {
            self.output(x).to_bits()
        } else {
            self.output(if x == 0.0 && y == 0.0 {
                f32::from_bits(if is_max {
                    x.to_bits() & y.to_bits()
                } else {
                    x.to_bits() | y.to_bits()
                })
            } else if is_max {
                x.max(y)
            } else {
                x.min(y)
            })
            .to_bits()
        }
    }

    pub(super) fn apply_f32_out_mods(self, bits: u32, scale: f32, clamp: bool) -> u32 {
        if scale == 1.0 && !clamp {
            return bits;
        }
        let mut v = f32::from_bits(bits);
        if scale != 1.0 {
            v = self.output(v * scale);
        }
        if clamp {
            v = if v.is_nan() || v <= 0.0 {
                0.0
            } else if v >= 1.0 {
                1.0
            } else {
                v
            };
        }
        v.to_bits()
    }
}

/// Parses FP32 VOP3 output modifiers (`clamp`, `mul:2`, `mul:4`, `div:2`).
/// Returns `None` if any modifier is unrecognized.
pub(super) fn f32_out_mods(mods: &[mica_isa::asm::ParsedMod]) -> Option<(f32, bool)> {
    use mica_isa::asm::ParsedMod;
    let mut scale = 1.0f32;
    let mut clamp = false;
    for m in mods {
        match m {
            ParsedMod::Flag(f) if f == "clamp" => clamp = true,
            ParsedMod::KeyValue { key, value } if key == "mul" && value == "2" => scale = 2.0,
            ParsedMod::KeyValue { key, value } if key == "mul" && value == "4" => scale = 4.0,
            ParsedMod::KeyValue { key, value } if key == "div" && value == "2" => scale = 0.5,
            _ => return None,
        }
    }
    Some((scale, clamp))
}
