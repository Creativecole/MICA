//! Extended ALU operations for Tier A: full `VOP3SD`, FP64 arithmetic/conversions,
//! 16-bit scalar & `VOP3P` packed ops, and high-frequency 32-bit bit/math/division helpers.
//!
//! Intentionally omits `v_frexp_exp_i32_f32` because `tests/test_emu.py` uses it as an
//! unsupported-instruction diagnostic fixture.
use super::{matrix, reg, vector, ParsedInstruction, ParsedMod, RegFile, Wave, Word};

fn parse_sel3(i: &ParsedInstruction, key: &str, default: [u8; 3]) -> [u8; 3] {
    for m in &i.mods {
        if let ParsedMod::KeyValue { key: k, value } = m {
            if k == key {
                let inner = value.trim_start_matches('[').trim_end_matches(']');
                let mut out = default;
                for (idx, part) in inner.split(',').enumerate().take(3) {
                    if let Ok(v) = part.trim().parse::<u8>() {
                        out[idx] = v & 1;
                    }
                }
                return out;
            }
        }
    }
    default
}

fn has_clamp(i: &ParsedInstruction) -> bool {
    i.mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "clamp"))
}

fn clamp_f32(v: f32, do_clamp: bool) -> f32 {
    if !do_clamp {
        return v;
    }
    if v.is_nan() || v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn clamp_f64(v: f64, do_clamp: bool) -> f64 {
    if !do_clamp {
        return v;
    }
    if v.is_nan() || v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn f64_minmax(x: f64, y: f64, is_max: bool) -> f64 {
    if x.is_nan() && y.is_nan() {
        f64::from_bits(x.to_bits() | (1u64 << 51))
    } else if x.is_nan() {
        y
    } else if y.is_nan() {
        x
    } else if x == 0.0 && y == 0.0 {
        f64::from_bits(if is_max {
            x.to_bits() & y.to_bits()
        } else {
            x.to_bits() | y.to_bits()
        })
    } else if is_max {
        x.max(y)
    } else {
        x.min(y)
    }
}

impl Wave {
    /// Returns `Ok(true)` if `op` was handled by extended ALU, `Ok(false)` otherwise.
    pub(super) fn try_alu_ext(&mut self, op: &str, i: &ParsedInstruction) -> Result<bool, String> {
        let do_clamp = has_clamp(i);
        match (op, i.operands.as_slice()) {
            // --- VOP3SD / carry-borrow ---
            ("v_sub_co_u32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let mut borrow = 0u64;
                for lane in self.active() {
                    let (r, br) = self.value(a, lane)?.overflowing_sub(self.value(b, lane)?);
                    if br {
                        borrow |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(r))?;
                }
                self.write_vcc(borrow)?;
            }
            ("v_sub_co_u32", [dst, sdst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let mut borrow = 0u64;
                for lane in self.active() {
                    let (r, br) = self.value(a, lane)?.overflowing_sub(self.value(b, lane)?);
                    if br {
                        borrow |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(r))?;
                }
                self.write_sgpr64(sdst, borrow)?;
            }
            ("v_subrev_co_u32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let mut borrow = 0u64;
                for lane in self.active() {
                    let (r, br) = self.value(b, lane)?.overflowing_sub(self.value(a, lane)?);
                    if br {
                        borrow |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(r))?;
                }
                self.write_vcc(borrow)?;
            }
            ("v_subrev_co_u32", [dst, sdst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let mut borrow = 0u64;
                for lane in self.active() {
                    let (r, br) = self.value(b, lane)?.overflowing_sub(self.value(a, lane)?);
                    if br {
                        borrow |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(r))?;
                }
                self.write_sgpr64(sdst, borrow)?;
            }
            ("v_subb_co_u32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let bin = self.read_vcc()?;
                let mut bout = 0u64;
                for lane in self.active() {
                    let bi = ((bin >> lane) & 1) as i64;
                    let diff =
                        i64::from(self.value(a, lane)?) - i64::from(self.value(b, lane)?) - bi;
                    if diff < 0 {
                        bout |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(diff as u32))?;
                }
                self.write_vcc(bout)?;
            }
            ("v_subb_co_u32", [dst, sdst, a, b, bin_op]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let bin = self.read_sgpr64(bin_op)?;
                let mut bout = 0u64;
                for lane in self.active() {
                    let bi = ((bin >> lane) & 1) as i64;
                    let diff =
                        i64::from(self.value(a, lane)?) - i64::from(self.value(b, lane)?) - bi;
                    if diff < 0 {
                        bout |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(diff as u32))?;
                }
                self.write_sgpr64(sdst, bout)?;
            }
            ("v_subbrev_co_u32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let bin = self.read_vcc()?;
                let mut bout = 0u64;
                for lane in self.active() {
                    let bi = ((bin >> lane) & 1) as i64;
                    let diff =
                        i64::from(self.value(b, lane)?) - i64::from(self.value(a, lane)?) - bi;
                    if diff < 0 {
                        bout |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(diff as u32))?;
                }
                self.write_vcc(bout)?;
            }
            ("v_subbrev_co_u32", [dst, sdst, a, b, bin_op]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let bin = self.read_sgpr64(bin_op)?;
                let mut bout = 0u64;
                for lane in self.active() {
                    let bi = ((bin >> lane) & 1) as i64;
                    let diff =
                        i64::from(self.value(b, lane)?) - i64::from(self.value(a, lane)?) - bi;
                    if diff < 0 {
                        bout |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(diff as u32))?;
                }
                self.write_sgpr64(sdst, bout)?;
            }
            ("v_mad_u64_u32", [dst, sdst, a, b, c]) => {
                let mut carry = 0u64;
                for lane in self.active() {
                    let p = u128::from(self.value(a, lane)?) * u128::from(self.value(b, lane)?)
                        + u128::from(self.read_v64(c, lane)?);
                    if (p >> 64) != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.write_v64(dst, lane, p as u64)?;
                }
                self.write_sgpr64(sdst, carry)?;
            }
            ("v_mad_i64_i32", [dst, sdst, a, b, c]) => {
                let mut ovf = 0u64;
                for lane in self.active() {
                    let ai = i128::from(self.value(a, lane)? as i32);
                    let bi = i128::from(self.value(b, lane)? as i32);
                    let ci = i128::from(self.read_v64(c, lane)? as i64);
                    let p = ai * bi + ci;
                    let res = p as u64;
                    if i128::from(res as i64) != p {
                        ovf |= 1u64 << lane;
                    }
                    self.write_v64(dst, lane, res)?;
                }
                self.write_sgpr64(sdst, ovf)?;
            }
            ("v_div_scale_f32", [dst, sdst, a, b, c]) => {
                // AMDGCN v_div_scale_f32: scales numerator/denominator to avoid intermediate overflow/underflow.
                // `a` is selected output operand (num or den), `b` is den, `c` is num.
                let mut vcc_out = 0u64;
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let s0 = f32::from_bits(self.value(a, lane)?);
                    let den = f32::from_bits(self.value(b, lane)?);
                    let num = f32::from_bits(self.value(c, lane)?);
                    let abs_den = den.abs();
                    let abs_num = num.abs();
                    let exp_d = ((abs_den.to_bits() >> 23) & 0xff) as i32;
                    let exp_n = ((abs_num.to_bits() >> 23) & 0xff) as i32;
                    let mut out = s0;
                    if abs_den.is_finite() && abs_num.is_finite() && den != 0.0 {
                        if abs_num.is_subnormal() && abs_den.is_subnormal() {
                            out = s0 * 2.0f32.powi(64);
                        } else if exp_n - exp_d >= 96 {
                            // Numerator/denominator ratio near overflow.
                            out = s0 * 2.0f32.powi(-64);
                            vcc_out |= 1u64 << lane;
                        } else if exp_d >= 229 {
                            out = s0 * 2.0f32.powi(-32);
                            if s0.to_bits() == num.to_bits() {
                                vcc_out |= 1u64 << lane;
                            }
                        } else if exp_d <= 24 {
                            out = s0 * 2.0f32.powi(64);
                            if s0.to_bits() == den.to_bits() {
                                vcc_out |= 1u64 << lane;
                            }
                        }
                    }
                    self.v[d][lane].write(Word::Ready(out.to_bits()))?;
                }
                self.write_sgpr64(sdst, vcc_out)?;
            }
            ("v_div_scale_f64", [dst, sdst, a, b, c]) => {
                let mut vcc_out = 0u64;
                for lane in self.active() {
                    let s0 = f64::from_bits(self.read_v64(a, lane)?);
                    let den = f64::from_bits(self.read_v64(b, lane)?);
                    let num = f64::from_bits(self.read_v64(c, lane)?);
                    let exp_d = ((den.abs().to_bits() >> 52) & 0x7ff) as i32;
                    let exp_n = ((num.abs().to_bits() >> 52) & 0x7ff) as i32;
                    let mut out = s0;
                    if den.is_finite() && num.is_finite() && den != 0.0 {
                        if num.abs().is_subnormal() && den.abs().is_subnormal() {
                            out = s0 * 2.0f64.powi(128);
                        } else if exp_n - exp_d >= 768 {
                            out = s0 * 2.0f64.powi(-128);
                            vcc_out |= 1u64 << lane;
                        } else if exp_d >= 1984 {
                            out = s0 * 2.0f64.powi(-64);
                            if s0.to_bits() == num.to_bits() {
                                vcc_out |= 1u64 << lane;
                            }
                        } else if exp_d <= 53 {
                            out = s0 * 2.0f64.powi(128);
                            if s0.to_bits() == den.to_bits() {
                                vcc_out |= 1u64 << lane;
                            }
                        }
                    }
                    self.write_v64(dst, lane, out.to_bits())?;
                }
                self.write_sgpr64(sdst, vcc_out)?;
            }
            ("v_div_fmas_f32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let vcc = self.read_vcc()?;
                for lane in self.active() {
                    let x = f32::from_bits(self.value(a, lane)?);
                    let y = f32::from_bits(self.value(b, lane)?);
                    let z = f32::from_bits(self.value(c, lane)?);
                    let scale = if (vcc & (1 << lane)) != 0 {
                        2.0f32.powi(64)
                    } else {
                        1.0
                    };
                    let res = x.mul_add(y, z) * scale;
                    self.v[d][lane].write(Word::Ready(clamp_f32(res, do_clamp).to_bits()))?;
                }
            }
            ("v_div_fixup_f32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let quot = f32::from_bits(self.value(a, lane)?);
                    let den = f32::from_bits(self.value(b, lane)?);
                    let num = f32::from_bits(self.value(c, lane)?);
                    let res = if den.is_nan()
                        || num.is_nan()
                        || (den == 0.0 && num == 0.0)
                        || (den.is_infinite() && num.is_infinite())
                    {
                        f32::NAN
                    } else if den == 0.0 || num.is_infinite() {
                        if num.is_sign_negative() ^ den.is_sign_negative() {
                            f32::NEG_INFINITY
                        } else {
                            f32::INFINITY
                        }
                    } else if den.is_infinite() || num == 0.0 {
                        0.0f32.copysign(if num.is_sign_negative() ^ den.is_sign_negative() {
                            -1.0
                        } else {
                            1.0
                        })
                    } else {
                        quot
                    };
                    self.v[d][lane].write(Word::Ready(clamp_f32(res, do_clamp).to_bits()))?;
                }
            }
            // --- FP64 & 64-bit vector ops ---
            ("v_mov_b64", [dst, a]) => {
                for lane in self.active() {
                    let bits = self.read_v64(a, lane)?;
                    self.write_v64(dst, lane, bits)?;
                }
            }
            (
                "v_add_f64" | "v_mul_f64" | "v_min_f64" | "v_max_f64" | "v_ldexp_f64",
                [dst, _, _],
            ) => {
                for lane in self.active() {
                    let x = f64::from_bits(self.read_v64(&i.operands[1], lane)?);
                    let x = if i.op_abs & 2 != 0 { x.abs() } else { x };
                    let x = if i.op_neg & 2 != 0 { -x } else { x };
                    let res = if op == "v_ldexp_f64" {
                        let exp = self.value(&i.operands[2], lane)? as i32;
                        x * 2.0f64.powi(exp)
                    } else {
                        let y = f64::from_bits(self.read_v64(&i.operands[2], lane)?);
                        let y = if i.op_abs & 4 != 0 { y.abs() } else { y };
                        let y = if i.op_neg & 4 != 0 { -y } else { y };
                        match op {
                            "v_add_f64" => x + y,
                            "v_mul_f64" => x * y,
                            "v_min_f64" => f64_minmax(x, y, false),
                            _ => f64_minmax(x, y, true),
                        }
                    };
                    self.write_v64(dst, lane, clamp_f64(res, do_clamp).to_bits())?;
                }
            }
            ("v_fma_f64", [dst, _, _, _]) => {
                for lane in self.active() {
                    let mut x = f64::from_bits(self.read_v64(&i.operands[1], lane)?);
                    let mut y = f64::from_bits(self.read_v64(&i.operands[2], lane)?);
                    let mut z = f64::from_bits(self.read_v64(&i.operands[3], lane)?);
                    if i.op_abs & 2 != 0 {
                        x = x.abs();
                    }
                    if i.op_neg & 2 != 0 {
                        x = -x;
                    }
                    if i.op_abs & 4 != 0 {
                        y = y.abs();
                    }
                    if i.op_neg & 4 != 0 {
                        y = -y;
                    }
                    if i.op_abs & 8 != 0 {
                        z = z.abs();
                    }
                    if i.op_neg & 8 != 0 {
                        z = -z;
                    }
                    self.write_v64(dst, lane, clamp_f64(x.mul_add(y, z), do_clamp).to_bits())?;
                }
            }
            ("v_div_fmas_f64", [dst, a, b, c]) => {
                let vcc = self.read_vcc()?;
                for lane in self.active() {
                    let x = f64::from_bits(self.read_v64(a, lane)?);
                    let y = f64::from_bits(self.read_v64(b, lane)?);
                    let z = f64::from_bits(self.read_v64(c, lane)?);
                    let scale = if (vcc & (1 << lane)) != 0 {
                        2.0f64.powi(128)
                    } else {
                        1.0
                    };
                    self.write_v64(
                        dst,
                        lane,
                        clamp_f64(x.mul_add(y, z) * scale, do_clamp).to_bits(),
                    )?;
                }
            }
            ("v_div_fixup_f64", [dst, a, b, c]) => {
                for lane in self.active() {
                    let quot = f64::from_bits(self.read_v64(a, lane)?);
                    let den = f64::from_bits(self.read_v64(b, lane)?);
                    let num = f64::from_bits(self.read_v64(c, lane)?);
                    let res = if den.is_nan()
                        || num.is_nan()
                        || (den == 0.0 && num == 0.0)
                        || (den.is_infinite() && num.is_infinite())
                    {
                        f64::NAN
                    } else if den == 0.0 || num.is_infinite() {
                        if num.is_sign_negative() ^ den.is_sign_negative() {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        }
                    } else if den.is_infinite() || num == 0.0 {
                        0.0f64.copysign(if num.is_sign_negative() ^ den.is_sign_negative() {
                            -1.0
                        } else {
                            1.0
                        })
                    } else {
                        quot
                    };
                    self.write_v64(dst, lane, clamp_f64(res, do_clamp).to_bits())?;
                }
            }
            (
                "v_rcp_f64" | "v_rsq_f64" | "v_sqrt_f64" | "v_floor_f64" | "v_ceil_f64"
                | "v_trunc_f64" | "v_rndne_f64" | "v_fract_f64" | "v_frexp_mant_f64",
                [dst, _],
            ) => {
                for lane in self.active() {
                    let mut x = f64::from_bits(self.read_v64(&i.operands[1], lane)?);
                    if i.op_abs & 2 != 0 {
                        x = x.abs();
                    }
                    if i.op_neg & 2 != 0 {
                        x = -x;
                    }
                    let res = match op {
                        "v_rcp_f64" => 1.0 / x,
                        "v_rsq_f64" => 1.0 / x.sqrt(),
                        "v_sqrt_f64" => x.sqrt(),
                        "v_floor_f64" => x.floor(),
                        "v_ceil_f64" => x.ceil(),
                        "v_trunc_f64" => x.trunc(),
                        "v_rndne_f64" => x.round_ties_even(),
                        "v_fract_f64" => x - x.floor(),
                        _ => {
                            if !x.is_finite() || x == 0.0 {
                                x
                            } else {
                                let exp = ((x.abs().to_bits() >> 52) & 0x7ff) as i32 - 1022;
                                x * 2.0f64.powi(-exp)
                            }
                        }
                    };
                    self.write_v64(dst, lane, clamp_f64(res, do_clamp).to_bits())?;
                }
            }
            ("v_frexp_exp_i32_f64", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = f64::from_bits(self.read_v64(a, lane)?);
                    let exp = if !x.is_finite() || x == 0.0 {
                        0i32
                    } else {
                        ((x.abs().to_bits() >> 52) & 0x7ff) as i32 - 1022
                    };
                    self.v[d][lane].write(Word::Ready(exp as u32))?;
                }
            }
            ("v_cvt_f64_f32", [dst, a]) => {
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let _ = a;
                    self.write_v64(dst, lane, f64::from(x).to_bits())?;
                }
            }
            ("v_cvt_f32_f64", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let mut x = f64::from_bits(self.read_v64(a, lane)?);
                    if i.op_abs & 2 != 0 {
                        x = x.abs();
                    }
                    if i.op_neg & 2 != 0 {
                        x = -x;
                    }
                    self.v[d][lane].write(Word::Ready(clamp_f32(x as f32, do_clamp).to_bits()))?;
                }
            }
            ("v_cvt_f64_i32", [dst, a]) => {
                for lane in self.active() {
                    let x = self.value(a, lane)? as i32;
                    self.write_v64(dst, lane, f64::from(x).to_bits())?;
                }
            }
            ("v_cvt_f64_u32", [dst, a]) => {
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    self.write_v64(dst, lane, f64::from(x).to_bits())?;
                }
            }
            ("v_cvt_i32_f64", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = f64::from_bits(self.read_v64(a, lane)?);
                    let r = if x.is_nan() {
                        0
                    } else if x <= i32::MIN as f64 {
                        i32::MIN as u32
                    } else if x >= i32::MAX as f64 {
                        i32::MAX as u32
                    } else {
                        x as i32 as u32
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_cvt_u32_f64", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = f64::from_bits(self.read_v64(a, lane)?);
                    let r = if x.is_nan() || x <= 0.0 {
                        0
                    } else if x >= u32::MAX as f64 {
                        u32::MAX
                    } else {
                        x as u32
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64", [dst, a, b]) => {
                for lane in self.active() {
                    let sh = self.value(a, lane)? & 63;
                    let v = self.read_v64(b, lane)?;
                    let r = match op {
                        "v_lshlrev_b64" => v.wrapping_shl(sh),
                        "v_lshrrev_b64" => v.wrapping_shr(sh),
                        _ => ((v as i64).wrapping_shr(sh)) as u64,
                    };
                    self.write_v64(dst, lane, r)?;
                }
            }
            // --- High-frequency 32-bit VALU / bit / math ---
            ("v_not_b32", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = !self.value(a, lane)?;
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_bfrev_b32", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = self.value(a, lane)?.reverse_bits();
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_bcnt_u32_b32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = self
                        .value(a, lane)?
                        .count_ones()
                        .wrapping_add(self.value(b, lane)?);
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_ffbh_u32", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let r = if x == 0 { u32::MAX } else { x.leading_zeros() };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_ffbh_i32", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)? as i32;
                    let r = if x == 0 || x == -1 {
                        u32::MAX
                    } else if x < 0 {
                        (!x).leading_zeros()
                    } else {
                        x.leading_zeros()
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_alignbit_b32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let hi = u64::from(self.value(a, lane)?);
                    let lo = u64::from(self.value(b, lane)?);
                    let sh = self.value(c, lane)? & 31;
                    let r = (((hi << 32) | lo) >> sh) as u32;
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_alignbyte_b32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let hi = u64::from(self.value(a, lane)?);
                    let lo = u64::from(self.value(b, lane)?);
                    let sh = (self.value(c, lane)? & 3) * 8;
                    let r = (((hi << 32) | lo) >> sh) as u32;
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_xad_u32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = (self.value(a, lane)? ^ self.value(b, lane)?)
                        .wrapping_add(self.value(c, lane)?);
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_add_lshl_u32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = self
                        .value(a, lane)?
                        .wrapping_add(self.value(b, lane)?)
                        .wrapping_shl(self.value(c, lane)?);
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_or3_b32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = self.value(a, lane)? | self.value(b, lane)? | self.value(c, lane)?;
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            (
                "v_min_i32" | "v_max_i32" | "v_min_u32" | "v_max_u32" | "v_mul_hi_i32"
                | "v_ldexp_f32" | "v_mul_legacy_f32",
                [dst, a, b],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = match op {
                        "v_min_i32" => {
                            (self.value(a, lane)? as i32).min(self.value(b, lane)? as i32) as u32
                        }
                        "v_max_i32" => {
                            (self.value(a, lane)? as i32).max(self.value(b, lane)? as i32) as u32
                        }
                        "v_min_u32" => self.value(a, lane)?.min(self.value(b, lane)?),
                        "v_max_u32" => self.value(a, lane)?.max(self.value(b, lane)?),
                        "v_mul_hi_i32" => {
                            ((i64::from(self.value(a, lane)? as i32)
                                * i64::from(self.value(b, lane)? as i32))
                                >> 32) as u32
                        }
                        "v_ldexp_f32" => {
                            let x = self.f32_src(i, 1, lane)?;
                            let e = self.value(b, lane)? as i32;
                            clamp_f32(x * 2.0f32.powi(e), do_clamp).to_bits()
                        }
                        "v_mul_legacy_f32" => {
                            let x = self.f32_src(i, 1, lane)?;
                            let y = self.f32_src(i, 2, lane)?;
                            if x == 0.0 || y == 0.0 {
                                0
                            } else {
                                self.fp.multiply(x, y)
                            }
                        }
                        _ => unreachable!(),
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_mac_f32", [dst, _, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let z = self.fp.input(f32::from_bits(self.v[d][lane].read()?));
                    let bits = self.fp.f32_fma(x, y, z);
                    self.v[d][lane].write(Word::Ready(
                        clamp_f32(f32::from_bits(bits), do_clamp).to_bits(),
                    ))?;
                }
            }
            ("v_mad_i32_i24", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let sx = |v: u32| ((v << 8) as i32) >> 8;
                for lane in self.active() {
                    let p = sx(self.value(a, lane)?).wrapping_mul(sx(self.value(b, lane)?));
                    let r = p.wrapping_add(self.value(c, lane)? as i32) as u32;
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_mad_u16", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = (self.value(a, lane)? & 0xffff)
                        .wrapping_mul(self.value(b, lane)? & 0xffff)
                        .wrapping_add(self.value(c, lane)? & 0xffff)
                        & 0xffff;
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_mad_i16", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)? as i16 as i32;
                    let y = self.value(b, lane)? as i16 as i32;
                    let z = self.value(c, lane)? as i16 as i32;
                    self.v[d][lane].write(Word::Ready(
                        (x.wrapping_mul(y).wrapping_add(z) as i16) as u16 as u32,
                    ))?;
                }
            }
            (
                "v_min3_i32" | "v_max3_i32" | "v_med3_i32" | "v_min3_u32" | "v_max3_u32"
                | "v_med3_u32",
                [dst, a, b, c],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let r = if op.ends_with("_i32") {
                        let (xi, yi, zi) = (x as i32, y as i32, z as i32);
                        match op {
                            "v_min3_i32" => xi.min(yi).min(zi) as u32,
                            "v_max3_i32" => xi.max(yi).max(zi) as u32,
                            _ => xi.max(yi).min(zi).max(xi.min(yi)) as u32,
                        }
                    } else {
                        match op {
                            "v_min3_u32" => x.min(y).min(z),
                            "v_max3_u32" => x.max(y).max(z),
                            _ => x.max(y).min(z).max(x.min(y)),
                        }
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_lerp_u8", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let mut out = 0u32;
                    for sh in [0, 8, 16, 24] {
                        let b0 = (x >> sh) & 0xff;
                        let b1 = (y >> sh) & 0xff;
                        let b2 = (z >> sh) & 1;
                        out |= ((b0 + b1 + b2) >> 1) << sh;
                    }
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            ("v_sad_u8", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, mut acc) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    for sh in [0, 8, 16, 24] {
                        let b0 = ((x >> sh) & 0xff) as i32;
                        let b1 = ((y >> sh) & 0xff) as i32;
                        acc = acc.wrapping_add((b0 - b1).unsigned_abs());
                    }
                    self.v[d][lane].write(Word::Ready(acc))?;
                }
            }
            ("v_fract_f32" | "v_frexp_mant_f32", [dst, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let res = if op == "v_fract_f32" {
                        x - x.floor()
                    } else if !x.is_finite() || x == 0.0 {
                        x
                    } else {
                        let exp = ((x.abs().to_bits() >> 23) & 0xff) as i32 - 126;
                        x * 2.0f32.powi(-exp)
                    };
                    self.v[d][lane].write(Word::Ready(clamp_f32(res, do_clamp).to_bits()))?;
                }
            }
            (
                "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3",
                [dst, a],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                let shift = (op.as_bytes()[op.len() - 1] - b'0') * 8;
                for lane in self.active() {
                    let byte = (self.value(a, lane)? >> shift) & 0xff;
                    self.v[d][lane].write(Word::Ready((byte as f32).to_bits()))?;
                }
            }
            ("v_cvt_off_f32_i4", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let nib = ((self.value(a, lane)? & 0xf) as i8) << 4 >> 4;
                    self.v[d][lane].write(Word::Ready((f32::from(nib) / 16.0).to_bits()))?;
                }
            }
            // --- Scalar 16-bit & VOP3P packed 16-bit ---
            (
                "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_min_f16"
                | "v_max_f16" | "v_add_u16" | "v_sub_u16" | "v_subrev_u16" | "v_mul_lo_u16"
                | "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16",
                [dst, a, b],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let y = self.value(b, lane)?;
                    let r = match op {
                        "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_min_f16"
                        | "v_max_f16" => {
                            let mut xf = matrix::fp16(x & 0xffff);
                            let mut yf = matrix::fp16(y & 0xffff);
                            if i.op_abs & 2 != 0 {
                                xf = xf.abs();
                            }
                            if i.op_neg & 2 != 0 {
                                xf = -xf;
                            }
                            if i.op_abs & 4 != 0 {
                                yf = yf.abs();
                            }
                            if i.op_neg & 4 != 0 {
                                yf = -yf;
                            }
                            let z = match op {
                                "v_add_f16" => xf + yf,
                                "v_sub_f16" => xf - yf,
                                "v_subrev_f16" => yf - xf,
                                "v_mul_f16" => xf * yf,
                                "v_min_f16" => f32::from_bits(self.fp.f32_minmax(xf, yf, false)),
                                _ => f32::from_bits(self.fp.f32_minmax(xf, yf, true)),
                            };
                            vector::pack_f16_rne(clamp_f32(z, do_clamp))
                        }
                        "v_add_u16" => u32::from((x as u16).wrapping_add(y as u16)),
                        "v_sub_u16" => u32::from((x as u16).wrapping_sub(y as u16)),
                        "v_subrev_u16" => u32::from((y as u16).wrapping_sub(x as u16)),
                        "v_mul_lo_u16" => u32::from((x as u16).wrapping_mul(y as u16)),
                        "v_lshlrev_b16" => u32::from((y as u16).wrapping_shl(x & 15)),
                        "v_lshrrev_b16" => u32::from((y as u16).wrapping_shr(x & 15)),
                        _ => ((y as i16) >> (x & 15)) as u16 as u32,
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_fma_f16", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let mut x = matrix::fp16(self.value(a, lane)? & 0xffff);
                    let mut y = matrix::fp16(self.value(b, lane)? & 0xffff);
                    let mut z = matrix::fp16(self.value(c, lane)? & 0xffff);
                    if i.op_abs & 2 != 0 {
                        x = x.abs();
                    }
                    if i.op_neg & 2 != 0 {
                        x = -x;
                    }
                    if i.op_abs & 4 != 0 {
                        y = y.abs();
                    }
                    if i.op_neg & 4 != 0 {
                        y = -y;
                    }
                    if i.op_abs & 8 != 0 {
                        z = z.abs();
                    }
                    if i.op_neg & 8 != 0 {
                        z = -z;
                    }
                    let r = vector::pack_f16_rne(clamp_f32(x.mul_add(y, z), do_clamp));
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            (
                "v_pk_min_f16" | "v_pk_max_f16" | "v_pk_add_i16" | "v_pk_add_u16" | "v_pk_sub_i16"
                | "v_pk_sub_u16" | "v_pk_mul_lo_u16" | "v_pk_min_i16" | "v_pk_max_i16"
                | "v_pk_min_u16" | "v_pk_max_u16" | "v_pk_lshlrev_b16" | "v_pk_lshrrev_b16"
                | "v_pk_ashrrev_i16",
                [dst, a, b],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                let op_sel = parse_sel3(i, "op_sel", [0, 0, 0]);
                let op_sel_hi = parse_sel3(i, "op_sel_hi", [1, 1, 1]);
                let neg_lo = parse_sel3(i, "neg_lo", [0, 0, 0]);
                let neg_hi = parse_sel3(i, "neg_hi", [0, 0, 0]);
                let pick = |w: u32, sel: u8| if sel != 0 { w >> 16 } else { w & 0xffff };
                for lane in self.active() {
                    let xv = self.value(a, lane)?;
                    let yv = self.value(b, lane)?;
                    let mut out = 0u32;
                    for lane16 in 0..2usize {
                        let sel = if lane16 == 0 { op_sel } else { op_sel_hi };
                        let neg = if lane16 == 0 { neg_lo } else { neg_hi };
                        let xh = pick(xv, sel[0]);
                        let yh = pick(yv, sel[1]);
                        let res16 = match op {
                            "v_pk_min_f16" | "v_pk_max_f16" => {
                                let mut xf = matrix::fp16(xh);
                                let mut yf = matrix::fp16(yh);
                                if neg[0] != 0 {
                                    xf = -xf;
                                }
                                if neg[1] != 0 {
                                    yf = -yf;
                                }
                                let z = f32::from_bits(self.fp.f32_minmax(
                                    xf,
                                    yf,
                                    op == "v_pk_max_f16",
                                ));
                                vector::pack_f16_rne(clamp_f32(z, do_clamp))
                            }
                            "v_pk_add_i16" | "v_pk_add_u16" => {
                                u32::from((xh as u16).wrapping_add(yh as u16))
                            }
                            "v_pk_sub_i16" | "v_pk_sub_u16" => {
                                u32::from((xh as u16).wrapping_sub(yh as u16))
                            }
                            "v_pk_mul_lo_u16" => u32::from((xh as u16).wrapping_mul(yh as u16)),
                            "v_pk_min_i16" => ((xh as i16).min(yh as i16) as u16) as u32,
                            "v_pk_max_i16" => ((xh as i16).max(yh as i16) as u16) as u32,
                            "v_pk_min_u16" => u32::from((xh as u16).min(yh as u16)),
                            "v_pk_max_u16" => u32::from((xh as u16).max(yh as u16)),
                            "v_pk_lshlrev_b16" => u32::from((yh as u16).wrapping_shl(xh & 15)),
                            "v_pk_lshrrev_b16" => u32::from((yh as u16).wrapping_shr(xh & 15)),
                            _ => (((yh as i16) >> (xh & 15)) as u16) as u32,
                        };
                        out |= (res16 & 0xffff) << (lane16 * 16);
                    }
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
