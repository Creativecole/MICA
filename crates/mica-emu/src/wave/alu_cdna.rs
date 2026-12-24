//! Remaining CDNA 3/4 VALU, dot, mixed-precision FMA, FP16, SAD/cube, and
//! MX FP8/BF8/FP6/BF6/FP4 scaled & stochastic conversion instructions.
use super::{
    matrix, matrix_ext, reg, vector, Op, ParsedInstruction, ParsedMod, RegFile, Wave, Word,
};

fn parse_sel_bits(i: &ParsedInstruction, key: &str, len: usize, default: [u8; 4]) -> [u8; 4] {
    for m in &i.mods {
        if let ParsedMod::KeyValue { key: k, value } = m {
            if k == key {
                let inner = value.trim_start_matches('[').trim_end_matches(']');
                let mut out = default;
                for (idx, part) in inner.split(',').enumerate().take(len) {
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

fn clamp_unit(v: f32, clamp: bool) -> f32 {
    if !clamp {
        v
    } else if v.is_nan() || v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn sr_round_f32_to_bits(val: f32, rand: u32, shift: u32) -> f32 {
    if !val.is_finite() {
        return val;
    }
    let bits = val.to_bits();
    let mask = (1u32 << shift) - 1;
    let inc = rand & mask;
    let added = (bits & 0x7fff_ffff).wrapping_add(inc) & !mask;
    f32::from_bits((bits & 0x8000_0000) | added)
}

fn pack_fp8_or_bf8_with_sr(val: f32, is_bf8: bool, is_gfx942: bool, rand: Option<u32>) -> u32 {
    // E4M3 (FP8) has 3 mantissa bits (shift = 23 - 3 = 20); E5M2 (BF8) has 2 (shift = 21).
    let v = if let Some(r) = rand {
        sr_round_f32_to_bits(val, r, if is_bf8 { 21 } else { 20 })
    } else {
        val
    };
    if is_bf8 {
        u32::from(vector::pack_bf8(v, is_gfx942))
    } else if is_gfx942 {
        u32::from(vector::pack_fp8_fnuz(v))
    } else {
        u32::from(vector::pack_fp8_ocp(v))
    }
}

#[inline]
fn mx_scale_f32(scale_bits: u32) -> f32 {
    // CDNA 4 MX scale factor uses only the IEEE-754 f32 exponent field: 2^(exp - 127).
    let exp = (scale_bits >> 23) & 0xff;
    if exp == 0 {
        0.0
    } else {
        f32::from_bits(exp << 23)
    }
}

fn decode_fp8_or_bf8(byte: u32, is_bf8: bool, is_gfx942: bool) -> f32 {
    if is_bf8 {
        if is_gfx942 {
            matrix::bf8_fnuz(byte & 0xff)
        } else {
            matrix::bf8_ocp(byte & 0xff)
        }
    } else if is_gfx942 {
        matrix::fnuz(byte & 0xff)
    } else {
        matrix::ocp(byte & 0xff)
    }
}

fn read_bit_field(words: &[u32], elem_idx: usize, bits: usize) -> u32 {
    let bit_off = elem_idx * bits;
    let w = bit_off / 32;
    let sh = bit_off % 32;
    let mut v = words.get(w).copied().unwrap_or(0) >> sh;
    if sh + bits > 32 {
        v |= words.get(w + 1).copied().unwrap_or(0) << (32 - sh);
    }
    v & ((1u32 << bits) - 1)
}

fn write_bit_field(words: &mut [u32], elem_idx: usize, bits: usize, val: u32) {
    let bit_off = elem_idx * bits;
    let w = bit_off / 32;
    let sh = bit_off % 32;
    let mask = (1u32 << bits) - 1;
    let masked = val & mask;
    if let Some(slot) = words.get_mut(w) {
        *slot = (*slot & !(mask << sh)) | (masked << sh);
    }
    if sh + bits > 32 {
        if let Some(slot) = words.get_mut(w + 1) {
            *slot = (*slot & !(mask >> (32 - sh))) | (masked >> (32 - sh));
        }
    }
}

impl Wave {
    pub(super) fn try_alu_cdna(&mut self, op: &str, i: &ParsedInstruction) -> Result<bool, String> {
        // 1. CDNA 4 MX scaled / stochastic / packed conversions (`v_cvt_scalef32_*`, `v_cvt_sr_*`).
        if op.starts_with("v_cvt_scalef32_") {
            self.exec_scalef32_cvt(op, i)?;
            return Ok(true);
        }
        if op.starts_with("v_cvt_sr_") {
            self.exec_sr_cvt(op, i)?;
            return Ok(true);
        }

        let do_clamp = has_clamp(i);
        let ops = i.operands.as_slice();
        match (op, ops) {
            ("v_nop" | "v_clrexcp", []) => {}
            ("v_swap_b32", [a, b]) => {
                let va = reg(a, RegFile::V, 1)?;
                let vb = reg(b, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.v[va][lane].read()?;
                    let y = self.v[vb][lane].read()?;
                    self.v[va][lane].write(Word::Ready(y))?;
                    self.v[vb][lane].write(Word::Ready(x))?;
                }
            }
            ("v_accvgpr_mov_b32", [dst, src]) => {
                let d = self.acc_index(dst, 1)?;
                let s = self.acc_index(src, 1)?;
                for lane in self.active() {
                    let val = self.a[s][lane].read()?;
                    self.a[d][lane].write(Word::Ready(val))?;
                }
            }
            ("v_permlane16_swap_b32" | "v_permlane32_swap_b32", [dst, src]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let s = reg(src, RegFile::V, 1)?;
                let half = if op == "v_permlane32_swap_b32" {
                    32
                } else {
                    16
                };
                let bound_ctrl = i.mods.iter().any(|m| {
                    matches!(m, ParsedMod::KeyValue { key, value } if key == "bound_ctrl" && value == "1")
                });
                let old_d = self.v[d];
                let old_s = self.v[s];
                // CDNA 4 swaps only odd half of vdst with even half of vsrc;
                // even half of vdst and odd half of vsrc are preserved untouched.
                for lane in self.active() {
                    let peer = lane ^ half;
                    let peer_active = peer < self.lanes && (self.exec & (1 << peer)) != 0;
                    if (lane & half) != 0 {
                        if peer_active {
                            self.v[d][lane].write(Word::Ready(old_s[peer].read()?))?;
                        } else if bound_ctrl {
                            self.v[d][lane].write(Word::Ready(0))?;
                        }
                    } else if peer_active {
                        self.v[s][lane].write(Word::Ready(old_d[peer].read()?))?;
                    } else if bound_ctrl {
                        self.v[s][lane].write(Word::Ready(0))?;
                    }
                }
            }
            ("v_prng_b32", [dst, src]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let mut x = self.value(src, lane)?;
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    self.v[d][lane].write(Word::Ready(x))?;
                }
            }
            ("v_screen_partition_4se_b32", [dst, src]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let v = self.value(src, lane)?;
                    self.v[d][lane].write(Word::Ready(v & 3))?;
                }
            }
            ("v_bitop3_b32" | "v_bitop3_b16", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let mut imm8 = 0u8;
                for m in &i.mods {
                    if let ParsedMod::KeyValue { key, value } = m {
                        if key == "bitop3" {
                            imm8 = value
                                .strip_prefix("0x")
                                .or_else(|| value.strip_prefix("0X"))
                                .map_or_else(|| value.parse::<u8>(), |h| u8::from_str_radix(h, 16))
                                .unwrap_or(0);
                        }
                    }
                }
                let is_b16 = op == "v_bitop3_b16";
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let bits = if is_b16 { 16 } else { 32 };
                    let mut res = 0u32;
                    for bit in 0..bits {
                        let idx =
                            (((x >> bit) & 1) << 2) | (((y >> bit) & 1) << 1) | ((z >> bit) & 1);
                        if ((imm8 >> idx) & 1) != 0 {
                            res |= 1u32 << bit;
                        }
                    }
                    self.v[d][lane].write(Word::Ready(res))?;
                }
            }
            // --- Literal FMA / MAD ---
            ("v_fmamk_f32", [dst, a, op2, op3]) => {
                let d = reg(dst, RegFile::V, 1)?;
                // gfx942 emits [vdst, src0, simm32, vsrc1]; gfx950 emits [vdst, src0, vsrc1, lit].
                let (b, lit) = if matches!(
                    op2,
                    Op::Reg {
                        file: RegFile::V,
                        ..
                    }
                ) {
                    (op2, op3)
                } else {
                    (op3, op2)
                };
                for lane in self.active() {
                    let x = f32::from_bits(self.value(a, lane)?);
                    let y = f32::from_bits(self.value(b, lane)?);
                    let k = f32::from_bits(self.value(lit, lane)?);
                    self.v[d][lane].write(Word::Ready(x.mul_add(k, y).to_bits()))?;
                }
            }
            ("v_fmaak_f32", [dst, a, b, lit]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = f32::from_bits(self.value(a, lane)?);
                    let y = f32::from_bits(self.value(b, lane)?);
                    let k = f32::from_bits(self.value(lit, lane)?);
                    self.v[d][lane].write(Word::Ready(x.mul_add(y, k).to_bits()))?;
                }
            }
            ("v_madmk_f16", [dst, a, op2, op3]) => {
                let d = reg(dst, RegFile::V, 1)?;
                // gfx942 emits [vdst, src0, simm32, vsrc1]; gfx950 emits [vdst, src0, vsrc1, lit].
                let (b, lit) = if matches!(
                    op2,
                    Op::Reg {
                        file: RegFile::V,
                        ..
                    }
                ) {
                    (op2, op3)
                } else {
                    (op3, op2)
                };
                for lane in self.active() {
                    let x = matrix::fp16(self.value(a, lane)? & 0xffff);
                    let y = matrix::fp16(self.value(b, lane)? & 0xffff);
                    let k = matrix::fp16(self.value(lit, lane)? & 0xffff);
                    self.v[d][lane].write(Word::Ready(vector::pack_f16_rne(x.mul_add(k, y))))?;
                }
            }
            ("v_madak_f16", [dst, _, _, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.f16_src(i, 1, lane)?;
                    let y = self.f16_src(i, 2, lane)?;
                    let k = self.f16_src(i, 3, lane)?;
                    self.v[d][lane].write(Word::Ready(vector::pack_f16_rne(x.mul_add(y, k))))?;
                }
            }
            ("v_fmac_f64", [dst, _, _]) => {
                for lane in self.active() {
                    let x = self.f64_src(i, 1, lane)?;
                    let y = self.f64_src(i, 2, lane)?;
                    let z = f64::from_bits(self.read_v64(dst, lane)?);
                    self.write_v64(dst, lane, x.mul_add(y, z).to_bits())?;
                }
            }
            // --- Remaining FP32 / FP64 ---
            ("v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32", [dst, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let v = if op == "v_cvt_flr_i32_f32" {
                        x.floor()
                    } else {
                        (x + 0.5).floor()
                    };
                    let r = if v.is_nan() {
                        0
                    } else if v <= i32::MIN as f32 {
                        i32::MIN as u32
                    } else if v >= 2147483648.0 {
                        i32::MAX as u32
                    } else {
                        v as i32 as u32
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_rcp_iflag_f32" | "v_exp_legacy_f32" | "v_log_legacy_f32", [dst, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let v = match op {
                        "v_rcp_iflag_f32" => 1.0 / x,
                        "v_exp_legacy_f32" => x.exp2(),
                        _ => x.log2(),
                    };
                    self.v[d][lane].write(Word::Ready(clamp_unit(v, do_clamp).to_bits()))?;
                }
            }
            ("v_frexp_exp_i32_f32", [dst, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let bits = x.abs().to_bits();
                    let raw_exp = (bits >> 23) & 0xff;
                    let mant = bits & 0x007f_ffff;
                    let exp = if raw_exp == 0xff || (raw_exp == 0 && mant == 0) {
                        0i32
                    } else if raw_exp == 0 {
                        // Subnormal: normalize leading 1 bit to produce -148..=-126.
                        let lz = mant.leading_zeros() as i32 - 9;
                        -126 - lz
                    } else {
                        raw_exp as i32 - 126
                    };
                    self.v[d][lane].write(Word::Ready(exp as u32))?;
                }
            }
            ("v_minimum3_f32" | "v_maximum3_f32", [dst, _, _, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let is_max = op == "v_maximum3_f32";
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let z = self.f32_src(i, 3, lane)?;
                    let m = if x.is_nan() || y.is_nan() || z.is_nan() {
                        f32::NAN
                    } else if is_max {
                        x.max(y).max(z)
                    } else {
                        x.min(y).min(z)
                    };
                    self.v[d][lane].write(Word::Ready(clamp_unit(m, do_clamp).to_bits()))?;
                }
            }
            ("v_trig_preop_f64", [dst, a, b]) => {
                // First 256 bits of 2/pi (big-endian bit stream) for Payne-Hanek window extraction.
                // 2/pi = 0.a2f9836e_4e441529_fc2757d1_f534ddc0_db629599_3c439041_fe5163ab_debbc561...
                const TWO_OVER_PI_WORDS: [u64; 4] = [
                    0xa2f9_836e_4e44_1529,
                    0xfc27_57d1_f534_ddc0,
                    0xdb62_9599_3c43_9041,
                    0xfe51_63ab_debb_c561,
                ];
                for lane in self.active() {
                    let x = f64::from_bits(self.read_v64(a, lane)?);
                    let shift = self.value(b, lane)? as i32;
                    let res = if !x.is_finite() || x == 0.0 {
                        0.0
                    } else {
                        let bit_pos = shift.clamp(0, 192) as usize;
                        let w = bit_pos / 64;
                        let rem = bit_pos % 64;
                        let hi = TWO_OVER_PI_WORDS.get(w).copied().unwrap_or(0);
                        let lo = TWO_OVER_PI_WORDS.get(w + 1).copied().unwrap_or(0);
                        let chunk = if rem == 0 {
                            hi
                        } else {
                            (hi << rem) | (lo >> (64 - rem))
                        };
                        let mant53 = (chunk >> 11) as f64;
                        let scale_exp =
                            ((x.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023 - shift - 53;
                        mant53 * 2.0f64.powi(scale_exp.clamp(-1022, 1023))
                    };
                    self.write_v64(dst, lane, res.to_bits())?;
                }
            }
            // --- Unscaled BF16 / FP8 / BF8 / packed converts ---
            ("v_cvt_f32_bf16", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = matrix::bf16(self.value(a, lane)? & 0xffff);
                    self.v[d][lane].write(Word::Ready(x.to_bits()))?;
                }
            }
            ("v_cvt_f32_fp8" | "v_cvt_f32_bf8", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let is_bf8 = op.ends_with("_bf8");
                let is_g942 = self.target == mica_isa::Target::Gfx942;
                for lane in self.active() {
                    let v = decode_fp8_or_bf8(self.value(a, lane)?, is_bf8, is_g942);
                    self.v[d][lane].write(Word::Ready(v.to_bits()))?;
                }
            }
            ("v_cvt_pk_f32_fp8" | "v_cvt_pk_f32_bf8", [dst, a]) => {
                let is_bf8 = op.ends_with("_bf8");
                let is_g942 = self.target == mica_isa::Target::Gfx942;
                let op_sel = parse_sel_bits(i, "op_sel", 4, [0, 0, 0, 0]);
                let sh = if op_sel[0] != 0 { 16 } else { 0 };
                for lane in self.active() {
                    let x = self.value(a, lane)? >> sh;
                    let f0 = decode_fp8_or_bf8(x, is_bf8, is_g942);
                    let f1 = decode_fp8_or_bf8(x >> 8, is_bf8, is_g942);
                    let pair = u64::from(f0.to_bits()) | (u64::from(f1.to_bits()) << 32);
                    self.write_v64(dst, lane, pair)?;
                }
            }
            ("v_cvt_pk_f16_f32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = f32::from_bits(self.value(a, lane)?);
                    let y = f32::from_bits(self.value(b, lane)?);
                    let lo = vector::pack_f16_rne(x);
                    let hi = vector::pack_f16_rne(y);
                    self.v[d][lane].write(Word::Ready((lo & 0xffff) | ((hi & 0xffff) << 16)))?;
                }
            }
            ("v_cvt_pk_i16_i32" | "v_cvt_pk_u16_u32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let y = self.value(b, lane)?;
                    let (lo, hi) = if op == "v_cvt_pk_i16_i32" {
                        (
                            (x as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u32,
                            (y as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u32,
                        )
                    } else {
                        (x.min(u16::MAX as u32), y.min(u16::MAX as u32))
                    };
                    self.v[d][lane].write(Word::Ready(lo | (hi << 16)))?;
                }
            }
            ("v_cvt_pk_u8_f32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = f32::from_bits(self.value(a, lane)?).clamp(0.0, 255.0) as u32;
                    let idx = self.value(b, lane)? & 3;
                    let old = self.value(c, lane)?;
                    let mask = 0xffu32 << (idx * 8);
                    self.v[d][lane].write(Word::Ready((old & !mask) | (x << (idx * 8))))?;
                }
            }
            ("v_cvt_pkaccum_u8_f32", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = f32::from_bits(self.value(a, lane)?).clamp(0.0, 255.0) as u32;
                    let idx = self.value(b, lane)? & 3;
                    let old = match self.v[d][lane] {
                        Word::Ready(v) => v,
                        _ => 0,
                    };
                    let mask = 0xffu32 << (idx * 8);
                    self.v[d][lane].write(Word::Ready((old & !mask) | (x << (idx * 8))))?;
                }
            }
            (
                "v_cvt_pknorm_i16_f32"
                | "v_cvt_pknorm_u16_f32"
                | "v_cvt_pknorm_i16_f16"
                | "v_cvt_pknorm_u16_f16",
                [dst, a, b],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                let is_f16 = op.ends_with("_f16");
                let is_signed = op.contains("_i16_");
                for lane in self.active() {
                    let x = if is_f16 {
                        matrix::fp16(self.value(a, lane)? & 0xffff)
                    } else {
                        f32::from_bits(self.value(a, lane)?)
                    };
                    let y = if is_f16 {
                        matrix::fp16(self.value(b, lane)? & 0xffff)
                    } else {
                        f32::from_bits(self.value(b, lane)?)
                    };
                    let cvt = |v: f32| -> u32 {
                        if v.is_nan() {
                            0
                        } else if is_signed {
                            (v.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16 as u16 as u32
                        } else {
                            (v.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16 as u32
                        }
                    };
                    self.v[d][lane].write(Word::Ready(cvt(x) | (cvt(y) << 16)))?;
                }
            }
            ("v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = matrix::fp16(self.value(a, lane)? & 0xffff);
                    let r = if x.is_nan() {
                        0
                    } else if op == "v_cvt_norm_i16_f16" {
                        (x.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16 as u16 as u32
                    } else {
                        (x.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16 as u32
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            // --- FP16 unary / binary / ternary ---
            (
                "v_ceil_f16"
                | "v_floor_f16"
                | "v_trunc_f16"
                | "v_rndne_f16"
                | "v_fract_f16"
                | "v_sqrt_f16"
                | "v_rcp_f16"
                | "v_rsq_f16"
                | "v_exp_f16"
                | "v_log_f16"
                | "v_sin_f16"
                | "v_cos_f16"
                | "v_frexp_mant_f16"
                | "v_frexp_exp_i16_f16"
                | "v_cvt_f16_i16"
                | "v_cvt_f16_u16"
                | "v_cvt_i16_f16"
                | "v_cvt_u16_f16",
                [dst, a],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let raw = self.value(a, lane)?;
                    let mut x = matrix::fp16(raw & 0xffff);
                    if i.op_abs & 2 != 0 {
                        x = x.abs();
                    }
                    if i.op_neg & 2 != 0 {
                        x = -x;
                    }
                    let r = match op {
                        "v_ceil_f16" => vector::pack_f16_rne(clamp_unit(x.ceil(), do_clamp)),
                        "v_floor_f16" => vector::pack_f16_rne(clamp_unit(x.floor(), do_clamp)),
                        "v_trunc_f16" => vector::pack_f16_rne(clamp_unit(x.trunc(), do_clamp)),
                        "v_rndne_f16" => {
                            vector::pack_f16_rne(clamp_unit(x.round_ties_even(), do_clamp))
                        }
                        "v_fract_f16" => vector::pack_f16_rne(clamp_unit(x - x.floor(), do_clamp)),
                        "v_sqrt_f16" => vector::pack_f16_rne(clamp_unit(x.sqrt(), do_clamp)),
                        "v_rcp_f16" => vector::pack_f16_rne(clamp_unit(1.0 / x, do_clamp)),
                        "v_rsq_f16" => vector::pack_f16_rne(clamp_unit(1.0 / x.sqrt(), do_clamp)),
                        "v_exp_f16" => vector::pack_f16_rne(clamp_unit(x.exp2(), do_clamp)),
                        "v_log_f16" => vector::pack_f16_rne(clamp_unit(x.log2(), do_clamp)),
                        "v_sin_f16" => vector::pack_f16_rne(clamp_unit(
                            (x * std::f32::consts::TAU).sin(),
                            do_clamp,
                        )),
                        "v_cos_f16" => vector::pack_f16_rne(clamp_unit(
                            (x * std::f32::consts::TAU).cos(),
                            do_clamp,
                        )),
                        "v_frexp_mant_f16" => {
                            let m = if !x.is_finite() || x == 0.0 {
                                x
                            } else {
                                x * 2.0f32.powi(-(((x.abs().to_bits() >> 23) & 0xff) as i32 - 126))
                            };
                            vector::pack_f16_rne(m)
                        }
                        "v_frexp_exp_i16_f16" => {
                            if !x.is_finite() || x == 0.0 {
                                0
                            } else {
                                ((((x.abs().to_bits() >> 23) & 0xff) as i32 - 126) as i16 as u16)
                                    as u32
                            }
                        }
                        "v_cvt_f16_i16" => vector::pack_f16_rne(f32::from(raw as i16)),
                        "v_cvt_f16_u16" => vector::pack_f16_rne(f32::from(raw as u16)),
                        "v_cvt_i16_f16" => {
                            x.clamp(i16::MIN as f32, i16::MAX as f32) as i16 as u16 as u32
                        }
                        _ => x.clamp(0.0, u16::MAX as f32) as u16 as u32,
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_ldexp_f16" | "v_mac_f16" | "v_pack_b32_f16", [dst, _, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let r = match op {
                        "v_ldexp_f16" => {
                            let x = self.f16_src(i, 1, lane)?;
                            let y = self.value(&i.operands[2], lane)?;
                            vector::pack_f16_rne(clamp_unit(
                                x * 2.0f32.powi(y as i16 as i32),
                                do_clamp,
                            ))
                        }
                        "v_mac_f16" => {
                            let x = self.f16_src(i, 1, lane)?;
                            let y = self.f16_src(i, 2, lane)?;
                            let z = matrix::fp16(self.v[d][lane].read()? & 0xffff);
                            vector::pack_f16_rne(clamp_unit(x.mul_add(y, z), do_clamp))
                        }
                        _ => {
                            let x = vector::pack_f16_rne(self.f16_src(i, 1, lane)?);
                            let y = vector::pack_f16_rne(self.f16_src(i, 2, lane)?);
                            (x & 0xffff) | ((y & 0xffff) << 16)
                        }
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            (
                "v_mad_f16"
                | "v_mad_legacy_f16"
                | "v_fma_legacy_f16"
                | "v_div_fixup_f16"
                | "v_div_fixup_legacy_f16"
                | "v_min3_f16"
                | "v_max3_f16"
                | "v_med3_f16",
                [dst, _, _, _],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.f16_src(i, 1, lane)?;
                    let y = self.f16_src(i, 2, lane)?;
                    let z = self.f16_src(i, 3, lane)?;
                    let v = match op {
                        "v_min3_f16" => x.min(y).min(z),
                        "v_max3_f16" => x.max(y).max(z),
                        "v_med3_f16" => x.max(y).min(z).max(x.min(y)),
                        "v_div_fixup_f16" | "v_div_fixup_legacy_f16" => {
                            let sign = y.is_sign_negative() ^ z.is_sign_negative();
                            let s_inf = if sign {
                                f32::NEG_INFINITY
                            } else {
                                f32::INFINITY
                            };
                            let s_zero = if sign { -0.0 } else { 0.0 };
                            if y.is_nan()
                                || z.is_nan()
                                || (y == 0.0 && z == 0.0)
                                || (y.is_infinite() && z.is_infinite())
                            {
                                f32::NAN
                            } else if z.is_infinite() || y == 0.0 {
                                s_inf
                            } else if y.is_infinite() || z == 0.0 {
                                s_zero
                            } else {
                                x
                            }
                        }
                        _ => x.mul_add(y, z),
                    };
                    self.v[d][lane]
                        .write(Word::Ready(vector::pack_f16_rne(clamp_unit(v, do_clamp))))?;
                }
            }
            // --- 16/32/64-bit integer ops ---
            (
                "v_add_i16" | "v_sub_i16" | "v_add_i32" | "v_sub_i32" | "v_min_i16" | "v_max_i16"
                | "v_min_u16" | "v_max_u16" | "v_mul_hi_i32_i24" | "v_mul_hi_u32_u24"
                | "v_xnor_b32" | "v_bfm_b32",
                [dst, a, b],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let y = self.value(b, lane)?;
                    let r = match op {
                        "v_add_i16" => u32::from((x as i16).wrapping_add(y as i16) as u16),
                        "v_sub_i16" => u32::from((x as i16).wrapping_sub(y as i16) as u16),
                        "v_add_i32" => (x as i32).wrapping_add(y as i32) as u32,
                        "v_sub_i32" => (x as i32).wrapping_sub(y as i32) as u32,
                        "v_min_i16" => u32::from((x as i16).min(y as i16) as u16),
                        "v_max_i16" => u32::from((x as i16).max(y as i16) as u16),
                        "v_min_u16" => u32::from((x as u16).min(y as u16)),
                        "v_max_u16" => u32::from((x as u16).max(y as u16)),
                        "v_mul_hi_i32_i24" => {
                            let sx = |v: u32| i64::from(((v << 8) as i32) >> 8);
                            ((sx(x) * sx(y)) >> 32) as u32
                        }
                        "v_mul_hi_u32_u24" => {
                            ((u64::from(x & 0xffffff) * u64::from(y & 0xffffff)) >> 32) as u32
                        }
                        "v_xnor_b32" => !(x ^ y),
                        _ => ((1u32 << (x & 31)) - 1).wrapping_shl(y & 31),
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_ashr_pk_i8_i32" | "v_ashr_pk_u8_i32", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let op_sel = parse_sel_bits(i, "op_sel", 4, [0, 0, 0, 0]);
                let dst_hi = op_sel[3] != 0;
                for lane in self.active() {
                    let x = self.value(a, lane)? as i32;
                    let y = self.value(b, lane)? as i32;
                    let sh = self.value(c, lane)? & 31;
                    let (b0, b1) = if op == "v_ashr_pk_i8_i32" {
                        (
                            (x >> sh).clamp(-128, 127) as i8 as u8 as u32,
                            (y >> sh).clamp(-128, 127) as i8 as u8 as u32,
                        )
                    } else {
                        (
                            (x >> sh).clamp(0, 255) as u32,
                            (y >> sh).clamp(0, 255) as u32,
                        )
                    };
                    let old = match self.v[d][lane] {
                        Word::Ready(v) => v,
                        _ => 0,
                    };
                    let out = if dst_hi {
                        (old & 0xffff) | (b0 << 16) | (b1 << 24)
                    } else {
                        (old & 0xffff_0000) | b0 | (b1 << 8)
                    };
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            ("v_sat_pk_u8_i16", [dst, a]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let lo = ((x & 0xffff) as i16).clamp(0, 255) as u32;
                    let hi = ((x >> 16) as i16).clamp(0, 255) as u32;
                    self.v[d][lane].write(Word::Ready(lo | (hi << 8)))?;
                }
            }
            (
                "v_min3_i16" | "v_max3_i16" | "v_med3_i16" | "v_min3_u16" | "v_max3_u16"
                | "v_med3_u16" | "v_mad_i32_i16" | "v_mad_u32_u16" | "v_mad_legacy_i16"
                | "v_mad_legacy_u16",
                [dst, a, b, c],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let r = match op {
                        "v_min3_i16" => u32::from((x as i16).min(y as i16).min(z as i16) as u16),
                        "v_max3_i16" => u32::from((x as i16).max(y as i16).max(z as i16) as u16),
                        "v_med3_i16" => {
                            let (xi, yi, zi) = (x as i16, y as i16, z as i16);
                            u32::from(xi.max(yi).min(zi).max(xi.min(yi)) as u16)
                        }
                        "v_min3_u16" => u32::from((x as u16).min(y as u16).min(z as u16)),
                        "v_max3_u16" => u32::from((x as u16).max(y as u16).max(z as u16)),
                        "v_med3_u16" => {
                            let (xu, yu, zu) = (x as u16, y as u16, z as u16);
                            u32::from(xu.max(yu).min(zu).max(xu.min(yu)))
                        }
                        "v_mad_i32_i16" => {
                            ((x as i16 as i32) * (y as i16 as i32)).wrapping_add(z as i32) as u32
                        }
                        "v_mad_u32_u16" => ((x & 0xffff) * (y & 0xffff)).wrapping_add(z),
                        "v_mad_legacy_i16" => ((x as i16 as i32) * (y as i16 as i32))
                            .wrapping_add(z as i16 as i32)
                            as i16 as u16 as u32,
                        _ => ((x & 0xffff) * (y & 0xffff)).wrapping_add(z & 0xffff) & 0xffff,
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_lshl_add_u64", [dst, a, b, c]) => {
                for lane in self.active() {
                    let x = self.read_v64(a, lane)?;
                    // CDNA ISA masks shift count to 3 bits (0..7).
                    let sh = self.value(b, lane)? & 7;
                    let z = self.read_v64(c, lane)?;
                    self.write_v64(dst, lane, x.wrapping_shl(sh).wrapping_add(z))?;
                }
            }
            // --- VOP3P packed f32 / i16 / f16 / mov ---
            ("v_pk_mov_b32", [dst, a, b]) => {
                let op_sel = parse_sel_bits(i, "op_sel", 3, [0, 0, 0, 0]);
                let op_sel_hi = parse_sel_bits(i, "op_sel_hi", 3, [1, 1, 1, 0]);
                for lane in self.active() {
                    let x = self.read_v64(a, lane)?;
                    let y = self.read_v64(b, lane)?;
                    let lo = if op_sel[0] != 0 {
                        (x >> 32) as u32
                    } else {
                        x as u32
                    };
                    let hi = if op_sel_hi[1] != 0 {
                        (y >> 32) as u32
                    } else {
                        y as u32
                    };
                    self.write_v64(dst, lane, u64::from(lo) | (u64::from(hi) << 32))?;
                }
            }
            ("v_pk_fmac_f16", [dst, a, b]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let y = self.value(b, lane)?;
                    let c = self.v[d][lane].read()?;
                    let lo = matrix::fp16(x & 0xffff)
                        .mul_add(matrix::fp16(y & 0xffff), matrix::fp16(c & 0xffff));
                    let hi =
                        matrix::fp16(x >> 16).mul_add(matrix::fp16(y >> 16), matrix::fp16(c >> 16));
                    self.v[d][lane].write(Word::Ready(
                        vector::pack_f16_rne(lo) | (vector::pack_f16_rne(hi) << 16),
                    ))?;
                }
            }
            ("v_pk_mad_i16" | "v_pk_mad_u16", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let mut out = 0u32;
                    for sh in [0, 16] {
                        let r = if op == "v_pk_mad_i16" {
                            (((x >> sh) as i16)
                                .wrapping_mul((y >> sh) as i16)
                                .wrapping_add((z >> sh) as i16) as u16)
                                as u32
                        } else {
                            u32::from(
                                ((x >> sh) as u16)
                                    .wrapping_mul((y >> sh) as u16)
                                    .wrapping_add((z >> sh) as u16),
                            )
                        };
                        out |= r << sh;
                    }
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            ("v_pk_minimum3_f16" | "v_pk_maximum3_f16", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                let is_max = op == "v_pk_maximum3_f16";
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let mut out = 0u32;
                    for sh in [0, 16] {
                        let (xf, yf, zf) = (
                            matrix::fp16((x >> sh) & 0xffff),
                            matrix::fp16((y >> sh) & 0xffff),
                            matrix::fp16((z >> sh) & 0xffff),
                        );
                        let m = if xf.is_nan() || yf.is_nan() || zf.is_nan() {
                            f32::NAN
                        } else if is_max {
                            xf.max(yf).max(zf)
                        } else {
                            xf.min(yf).min(zf)
                        };
                        out |= (vector::pack_f16_rne(m) & 0xffff) << sh;
                    }
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            ("v_pk_add_f32" | "v_pk_mul_f32", [dst, a, b]) => {
                let neg_lo = parse_sel_bits(i, "neg_lo", 3, [0, 0, 0, 0]);
                let neg_hi = parse_sel_bits(i, "neg_hi", 3, [0, 0, 0, 0]);
                let op_sel = parse_sel_bits(i, "op_sel", 3, [0, 0, 0, 0]);
                let op_sel_hi = parse_sel_bits(i, "op_sel_hi", 3, [1, 1, 1, 0]);
                for lane in self.active() {
                    let (x0, x1) = self.read_pk_f32(a, lane)?;
                    let (y0, y1) = self.read_pk_f32(b, lane)?;
                    let pick = |p: (f32, f32), sel: u8, neg: u8| {
                        let f = if sel != 0 { p.1 } else { p.0 };
                        if neg != 0 {
                            -f
                        } else {
                            f
                        }
                    };
                    let a0 = pick((x0, x1), op_sel[0], neg_lo[0]);
                    let b0 = pick((y0, y1), op_sel[1], neg_lo[1]);
                    let a1 = pick((x0, x1), op_sel_hi[0], neg_hi[0]);
                    let b1 = pick((y0, y1), op_sel_hi[1], neg_hi[1]);
                    let (r0, r1) = if op == "v_pk_add_f32" {
                        (clamp_unit(a0 + b0, do_clamp), clamp_unit(a1 + b1, do_clamp))
                    } else {
                        (clamp_unit(a0 * b0, do_clamp), clamp_unit(a1 * b1, do_clamp))
                    };
                    self.write_v64(
                        dst,
                        lane,
                        u64::from(r0.to_bits()) | (u64::from(r1.to_bits()) << 32),
                    )?;
                }
            }
            ("v_pk_fma_f32", [dst, a, b, c]) => {
                let neg_lo = parse_sel_bits(i, "neg_lo", 3, [0, 0, 0, 0]);
                let neg_hi = parse_sel_bits(i, "neg_hi", 3, [0, 0, 0, 0]);
                let op_sel = parse_sel_bits(i, "op_sel", 3, [0, 0, 0, 0]);
                let op_sel_hi = parse_sel_bits(i, "op_sel_hi", 3, [1, 1, 1, 0]);
                for lane in self.active() {
                    let x = self.read_pk_f32(a, lane)?;
                    let y = self.read_pk_f32(b, lane)?;
                    let z = self.read_pk_f32(c, lane)?;
                    let pick = |p: (f32, f32), sel: u8, neg: u8| {
                        let f = if sel != 0 { p.1 } else { p.0 };
                        if neg != 0 {
                            -f
                        } else {
                            f
                        }
                    };
                    let r0 = clamp_unit(
                        pick(x, op_sel[0], neg_lo[0])
                            .mul_add(pick(y, op_sel[1], neg_lo[1]), pick(z, op_sel[2], neg_lo[2])),
                        do_clamp,
                    );
                    let r1 = clamp_unit(
                        pick(x, op_sel_hi[0], neg_hi[0]).mul_add(
                            pick(y, op_sel_hi[1], neg_hi[1]),
                            pick(z, op_sel_hi[2], neg_hi[2]),
                        ),
                        do_clamp,
                    );
                    self.write_v64(
                        dst,
                        lane,
                        u64::from(r0.to_bits()) | (u64::from(r1.to_bits()) << 32),
                    )?;
                }
            }
            // --- Dot & mixed-precision FMA ---
            (
                "v_dot2_f32_f16" | "v_dot2_i32_i16" | "v_dot2_u32_u16" | "v_dot4_i32_i8"
                | "v_dot4_u32_u8" | "v_dot8_i32_i4" | "v_dot8_u32_u4",
                [dst, a, b, c],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let r = match op {
                        "v_dot2_f32_f16" => {
                            let acc = f32::from_bits(z);
                            let t = matrix::fp16(x & 0xffff).mul_add(matrix::fp16(y & 0xffff), acc);
                            matrix::fp16(x >> 16)
                                .mul_add(matrix::fp16(y >> 16), t)
                                .to_bits()
                        }
                        "v_dot2_i32_i16" => (z as i32)
                            .wrapping_add((x as i16 as i32).wrapping_mul(y as i16 as i32))
                            .wrapping_add(
                                ((x >> 16) as i16 as i32).wrapping_mul((y >> 16) as i16 as i32),
                            ) as u32,
                        "v_dot2_u32_u16" => z
                            .wrapping_add((x & 0xffff) * (y & 0xffff))
                            .wrapping_add((x >> 16) * (y >> 16)),
                        "v_dot4_i32_i8" => {
                            let mut acc = z as i32;
                            for sh in [0, 8, 16, 24] {
                                acc = acc.wrapping_add(
                                    ((x >> sh) as u8 as i8 as i32)
                                        .wrapping_mul((y >> sh) as u8 as i8 as i32),
                                );
                            }
                            acc as u32
                        }
                        "v_dot4_u32_u8" => {
                            let mut acc = z;
                            for sh in [0, 8, 16, 24] {
                                acc = acc.wrapping_add(((x >> sh) & 0xff) * ((y >> sh) & 0xff));
                            }
                            acc
                        }
                        "v_dot8_i32_i4" => {
                            let mut acc = z as i32;
                            for idx in 0..8 {
                                let a4 = (((x >> (idx * 4)) & 0xf) as i8) << 4 >> 4;
                                let b4 = (((y >> (idx * 4)) & 0xf) as i8) << 4 >> 4;
                                acc = acc.wrapping_add(i32::from(a4) * i32::from(b4));
                            }
                            acc as u32
                        }
                        _ => {
                            let mut acc = z;
                            for idx in 0..8 {
                                acc = acc.wrapping_add(
                                    ((x >> (idx * 4)) & 0xf) * ((y >> (idx * 4)) & 0xf),
                                );
                            }
                            acc
                        }
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            (
                "v_dot2c_f32_bf16" | "v_dot2c_f32_f16" | "v_dot2c_i32_i16" | "v_dot4c_i32_i8"
                | "v_dot8c_i32_i4",
                [dst, a, b],
            ) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, z) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.v[d][lane].read()?,
                    );
                    let r = match op {
                        "v_dot2c_f32_bf16" => matrix::bf16(x >> 16)
                            .mul_add(
                                matrix::bf16(y >> 16),
                                matrix::bf16(x).mul_add(matrix::bf16(y), f32::from_bits(z)),
                            )
                            .to_bits(),
                        "v_dot2c_f32_f16" => matrix::fp16(x >> 16)
                            .mul_add(
                                matrix::fp16(y >> 16),
                                matrix::fp16(x & 0xffff)
                                    .mul_add(matrix::fp16(y & 0xffff), f32::from_bits(z)),
                            )
                            .to_bits(),
                        "v_dot2c_i32_i16" => (z as i32)
                            .wrapping_add((x as i16 as i32) * (y as i16 as i32))
                            .wrapping_add(((x >> 16) as i16 as i32) * ((y >> 16) as i16 as i32))
                            as u32,
                        "v_dot4c_i32_i8" => {
                            let mut acc = z as i32;
                            for sh in [0, 8, 16, 24] {
                                acc = acc.wrapping_add(
                                    ((x >> sh) as u8 as i8 as i32) * ((y >> sh) as u8 as i8 as i32),
                                );
                            }
                            acc as u32
                        }
                        _ => {
                            let mut acc = z as i32;
                            for idx in 0..8 {
                                let a4 = (((x >> (idx * 4)) & 0xf) as i8) << 4 >> 4;
                                let b4 = (((y >> (idx * 4)) & 0xf) as i8) << 4 >> 4;
                                acc = acc.wrapping_add(i32::from(a4) * i32::from(b4));
                            }
                            acc as u32
                        }
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_mad_mix_f32" | "v_mad_mixlo_f16" | "v_mad_mixhi_f16", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                // Decoder omits op_sel_hi on VOP3P when all three bits are 1 ([1,1,1]).
                let op_sel_hi = parse_sel_bits(i, "op_sel_hi", 3, [1, 1, 1, 0]);
                let op_sel = parse_sel_bits(i, "op_sel", 3, [0, 0, 0, 0]);
                let neg_lo = parse_sel_bits(i, "neg_lo", 3, [0, 0, 0, 0]);
                let neg_hi = parse_sel_bits(i, "neg_hi", 3, [0, 0, 0, 0]);
                for lane in self.active() {
                    let read_mix = |val: u32, idx: usize| {
                        let mut f = if op_sel_hi[idx] != 0 {
                            let h = if op_sel[idx] != 0 {
                                val >> 16
                            } else {
                                val & 0xffff
                            };
                            matrix::fp16(h)
                        } else {
                            f32::from_bits(val)
                        };
                        if neg_hi[idx] != 0 {
                            f = f.abs();
                        }
                        if neg_lo[idx] != 0 {
                            f = -f;
                        }
                        f
                    };
                    let res = read_mix(self.value(a, lane)?, 0).mul_add(
                        read_mix(self.value(b, lane)?, 1),
                        read_mix(self.value(c, lane)?, 2),
                    );
                    let out = match op {
                        "v_mad_mix_f32" => clamp_unit(res, do_clamp).to_bits(),
                        "v_mad_mixlo_f16" => {
                            let old = match self.v[d][lane] {
                                Word::Ready(v) => v,
                                _ => 0,
                            };
                            (old & 0xffff_0000)
                                | (vector::pack_f16_rne(clamp_unit(res, do_clamp)) & 0xffff)
                        }
                        _ => {
                            let old = match self.v[d][lane] {
                                Word::Ready(v) => v,
                                _ => 0,
                            };
                            (old & 0x0000_ffff)
                                | ((vector::pack_f16_rne(clamp_unit(res, do_clamp)) & 0xffff) << 16)
                        }
                    };
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            // --- SAD / Cube ---
            ("v_sad_u16" | "v_sad_u32" | "v_sad_hi_u8" | "v_msad_u8", [dst, a, b, c]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, mut acc) = (
                        self.value(a, lane)?,
                        self.value(b, lane)?,
                        self.value(c, lane)?,
                    );
                    let r = match op {
                        "v_sad_u16" => acc
                            .wrapping_add(((x as u16) as i32 - (y as u16) as i32).unsigned_abs())
                            .wrapping_add(
                                (((x >> 16) as u16) as i32 - ((y >> 16) as u16) as i32)
                                    .unsigned_abs(),
                            ),
                        "v_sad_u32" => {
                            acc.wrapping_add((i64::from(x) - i64::from(y)).unsigned_abs() as u32)
                        }
                        "v_sad_hi_u8" => {
                            for sh in [0, 8, 16, 24] {
                                acc = acc.wrapping_add(
                                    (((x >> sh) & 0xff) as i32 - ((y >> sh) & 0xff) as i32)
                                        .unsigned_abs()
                                        << 16,
                                );
                            }
                            acc
                        }
                        _ => {
                            // AMD ISA masks bytes where src1 (y) is zero.
                            for sh in [0, 8, 16, 24] {
                                let b1 = (y >> sh) & 0xff;
                                if b1 != 0 {
                                    acc = acc.wrapping_add(
                                        (((x >> sh) & 0xff) as i32 - b1 as i32).unsigned_abs(),
                                    );
                                }
                            }
                            acc
                        }
                    };
                    self.v[d][lane].write(Word::Ready(r))?;
                }
            }
            ("v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" | "v_mqsad_u32_u8", [dst, a, b, c]) => {
                let is_u32 = op == "v_mqsad_u32_u8";
                let is_mask = op.starts_with("v_mqsad_");
                for lane in self.active() {
                    let src = self.read_v64(a, lane)?;
                    let pat = self.value(b, lane)?;
                    if is_u32 {
                        let (df, d) = self.vector_range(dst, 4)?;
                        let (cf, cr) = self.vector_range(c, 4)?;
                        for k in 0..4usize {
                            let mut sum = self.vectors(cf)[cr + k][lane].read()?;
                            for j in 0..4usize {
                                let sb = ((src >> ((k + j) * 8)) & 0xff) as i32;
                                let pb = ((pat >> (j * 8)) & 0xff) as i32;
                                if !is_mask || pb != 0 {
                                    sum = sum.wrapping_add((sb - pb).unsigned_abs());
                                }
                            }
                            self.vectors(df)[d + k][lane].write(Word::Ready(sum))?;
                        }
                    } else {
                        let cv = self.read_v64(c, lane)?;
                        let mut out = 0u64;
                        for k in 0..4usize {
                            let mut sum = ((cv >> (k * 16)) & 0xffff) as u32;
                            for j in 0..4usize {
                                let sb = ((src >> ((k + j) * 8)) & 0xff) as i32;
                                let pb = ((pat >> (j * 8)) & 0xff) as i32;
                                if !is_mask || pb != 0 {
                                    sum = sum.wrapping_add((sb - pb).unsigned_abs());
                                }
                            }
                            out |= u64::from(sum.min(0xffff)) << (k * 16);
                        }
                        self.write_v64(dst, lane, out)?;
                    }
                }
            }
            ("v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32", [dst, _, _, _]) => {
                let d = reg(dst, RegFile::V, 1)?;
                for lane in self.active() {
                    let (x, y, z) = (
                        self.f32_src(i, 1, lane)?,
                        self.f32_src(i, 2, lane)?,
                        self.f32_src(i, 3, lane)?,
                    );
                    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
                    let (id, sc, tc, ma) = if az >= ax && az >= ay {
                        if z < 0.0 {
                            (5.0, -x, -y, 2.0 * z)
                        } else {
                            (4.0, x, -y, 2.0 * z)
                        }
                    } else if ay >= ax {
                        if y < 0.0 {
                            (3.0, x, -z, 2.0 * y)
                        } else {
                            (2.0, x, z, 2.0 * y)
                        }
                    } else if x < 0.0 {
                        (1.0, z, -y, 2.0 * x)
                    } else {
                        (0.0, -z, -y, 2.0 * x)
                    };
                    let r = match op {
                        "v_cubeid_f32" => id,
                        "v_cubesc_f32" => sc,
                        "v_cubetc_f32" => tc,
                        _ => ma,
                    };
                    self.v[d][lane].write(Word::Ready(r.to_bits()))?;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn exec_sr_cvt(&mut self, op: &str, i: &ParsedInstruction) -> Result<(), String> {
        let [dst, _, rand_op] = i.operands.as_slice() else {
            return Err(format!("invalid operands for {op}"));
        };
        let d = reg(dst, RegFile::V, 1)?;
        let is_g942 = self.target == mica_isa::Target::Gfx942;
        let op_sel = parse_sel_bits(i, "op_sel", 4, [0, 0, 0, 0]);
        let dst_byte = ((op_sel[3] << 1) | op_sel[2]) as usize;
        let dst_hi = op_sel[3] != 0;
        for lane in self.active() {
            let x = self.f32_src(i, 1, lane)?;
            let r = self.value(rand_op, lane)?;
            let old = match self.v[d][lane] {
                Word::Ready(v) => v,
                _ => 0,
            };
            let out = match op {
                "v_cvt_sr_bf16_f32" => {
                    let h = vector::pack_bf16(sr_round_f32_to_bits(x, r, 16)) & 0xffff;
                    if dst_hi {
                        (old & 0xffff) | (h << 16)
                    } else {
                        (old & 0xffff_0000) | h
                    }
                }
                "v_cvt_sr_f16_f32" => {
                    let h = vector::pack_f16_rne(sr_round_f32_to_bits(x, r, 13)) & 0xffff;
                    if dst_hi {
                        (old & 0xffff) | (h << 16)
                    } else {
                        (old & 0xffff_0000) | h
                    }
                }
                "v_cvt_sr_fp8_f32" => {
                    let b = pack_fp8_or_bf8_with_sr(x, false, is_g942, Some(r)) & 0xff;
                    let sh = (dst_byte & 3) * 8;
                    (old & !(0xffu32 << sh)) | (b << sh)
                }
                "v_cvt_sr_bf8_f32" => {
                    let b = pack_fp8_or_bf8_with_sr(x, true, is_g942, Some(r)) & 0xff;
                    let sh = (dst_byte & 3) * 8;
                    (old & !(0xffu32 << sh)) | (b << sh)
                }
                _ => return Err(format!("unsupported SR cvt {op}")),
            };
            self.v[d][lane].write(Word::Ready(out))?;
        }
        Ok(())
    }

    fn exec_scalef32_cvt(&mut self, op: &str, i: &ParsedInstruction) -> Result<(), String> {
        let is_sr = op.contains("_sr_");
        let is_g942 = self.target == mica_isa::Target::Gfx942;
        let body = op.strip_prefix("v_cvt_scalef32_").unwrap();
        let op_sel = parse_sel_bits(i, "op_sel", 4, [0, 0, 0, 0]);
        let dst_hi = op_sel[3] != 0;
        let dst_byte = ((op_sel[3] << 1) | op_sel[2]) as usize & 3;

        let small_fmt = if body.contains("fp4") {
            "fp4"
        } else if body.contains("bf6") {
            "bf6"
        } else if body.contains("fp6") {
            "fp6"
        } else if body.contains("bf8") {
            "bf8"
        } else {
            "fp8"
        };
        let is_pk32 = body.contains("pk32") || body.contains("2xpk16");

        let read_src_f32 =
            |w: &Wave, o: &super::Op, lane: usize, hi: bool| -> Result<f32, String> {
                Ok(if body.ends_with("_f16") {
                    let raw = w.value(o, lane)?;
                    matrix::fp16((if hi { raw >> 16 } else { raw }) & 0xffff)
                } else if body.ends_with("_bf16") {
                    let raw = w.value(o, lane)?;
                    matrix::bf16((if hi { raw >> 16 } else { raw }) & 0xffff)
                } else {
                    f32::from_bits(w.value(o, lane)?)
                })
            };
        let pack_wide = |v: f32| -> u32 {
            if body.starts_with("f16_")
                || body.starts_with("pk_f16_")
                || body.starts_with("pk32_f16_")
            {
                vector::pack_f16_rne(v)
            } else if body.starts_with("bf16_")
                || body.starts_with("pk_bf16_")
                || body.starts_with("pk32_bf16_")
            {
                vector::pack_bf16(v)
            } else {
                v.to_bits()
            }
        };

        let is_target_small = body.starts_with("fp4")
            || body.starts_with("pk_fp4")
            || body.starts_with("pk32_fp6")
            || body.starts_with("pk32_bf6")
            || body.starts_with("2xpk16_")
            || body.starts_with("pk_fp8")
            || body.starts_with("pk_bf8")
            || body.starts_with("sr_");

        if is_pk32 {
            let is_bf6 = small_fmt == "bf6";
            if is_target_small {
                let (df, d) = self.vector_range(&i.operands[0], 6)?;
                let scale_op = i.operands.last().unwrap();
                let is_2x16 = body.starts_with("2xpk16_");
                let is_f32_src = body.ends_with("_f32");
                let is_bf16_src = body.ends_with("_bf16");
                for lane in self.active() {
                    let scale = mx_scale_f32(self.value(scale_op, lane)?);
                    let rand = if is_sr {
                        self.value(&i.operands[2], lane)?
                    } else {
                        0
                    };
                    let mut packed = [0u32; 6];
                    for idx in 0..32usize {
                        let v = if is_2x16 {
                            let s_op = if idx < 16 {
                                &i.operands[1]
                            } else {
                                &i.operands[2]
                            };
                            let base = reg(s_op, RegFile::V, 16)?;
                            f32::from_bits(self.v[base + (idx % 16)][lane].read()?)
                        } else if is_f32_src {
                            let base = reg(&i.operands[1], RegFile::V, 32)?;
                            f32::from_bits(self.v[base + idx][lane].read()?)
                        } else {
                            let base = reg(&i.operands[1], RegFile::V, 16)?;
                            let word = self.v[base + idx / 2][lane].read()?;
                            let half = (word >> ((idx % 2) * 16)) & 0xffff;
                            if is_bf16_src {
                                matrix::bf16(half)
                            } else {
                                matrix::fp16(half)
                            }
                        };
                        let scaled = if is_sr {
                            let sr_shift = if is_bf6 { 21 } else { 20 };
                            sr_round_f32_to_bits(v * scale, rand.rotate_right(idx as u32), sr_shift)
                        } else {
                            v * scale
                        };
                        let code = matrix_ext::fp6_encode_rne(scaled, is_bf6);
                        write_bit_field(&mut packed, idx, 6, code);
                    }
                    for (j, &w) in packed.iter().enumerate() {
                        self.vectors(df)[d + j][lane].write(Word::Ready(w))?;
                    }
                }
            } else {
                let out_dw = if body.starts_with("pk32_f32_") {
                    32u16
                } else {
                    16u16
                };
                let (df, d) = self.vector_range(&i.operands[0], out_dw)?;
                let (sf, sr) = self.vector_range(&i.operands[1], 6)?;
                let scale_op = &i.operands[2];
                for lane in self.active() {
                    let scale = mx_scale_f32(self.value(scale_op, lane)?);
                    let mut raw = [0u32; 6];
                    for (j, slot) in raw.iter_mut().enumerate() {
                        *slot = self.vectors(sf)[sr + j][lane].read()?;
                    }
                    if out_dw == 32 {
                        for idx in 0..32usize {
                            let code = read_bit_field(&raw, idx, 6);
                            let v = (if is_bf6 {
                                matrix_ext::bf6_decode(code)
                            } else {
                                matrix_ext::fp6_decode(code)
                            }) * scale;
                            self.vectors(df)[d + idx][lane].write(Word::Ready(v.to_bits()))?;
                        }
                    } else {
                        for idx in 0..16usize {
                            let c0 = read_bit_field(&raw, idx * 2, 6);
                            let c1 = read_bit_field(&raw, idx * 2 + 1, 6);
                            let v0 = (if is_bf6 {
                                matrix_ext::bf6_decode(c0)
                            } else {
                                matrix_ext::fp6_decode(c0)
                            }) * scale;
                            let v1 = (if is_bf6 {
                                matrix_ext::bf6_decode(c1)
                            } else {
                                matrix_ext::fp6_decode(c1)
                            }) * scale;
                            let p = (pack_wide(v0) & 0xffff) | ((pack_wide(v1) & 0xffff) << 16);
                            self.vectors(df)[d + idx][lane].write(Word::Ready(p))?;
                        }
                    }
                }
            }
            return Ok(());
        }

        // Scalar or 2-element packed FP4 / FP8 / BF8 scaled conversion.
        match i.operands.as_slice() {
            [dst, src, scale_op] if !is_target_small => {
                let is_pk = body.starts_with("pk_");
                let is_pair_f32 = body.starts_with("pk_f32_");
                let out_dw = if is_pair_f32 { 2u16 } else { 1u16 };
                let (df, d) = self.vector_range(dst, out_dw)?;
                for lane in self.active() {
                    let s = self.value(src, lane)?;
                    let scale = mx_scale_f32(self.value(scale_op, lane)?);
                    let dec = |code: u32| -> f32 {
                        let base = match small_fmt {
                            "fp4" => matrix_ext::fp4_decode(code & 0xf),
                            "bf8" => decode_fp8_or_bf8(code, true, is_g942),
                            _ => decode_fp8_or_bf8(code, false, is_g942),
                        };
                        base * scale
                    };
                    if is_pair_f32 {
                        let shift = if small_fmt == "fp4" { 4 } else { 8 };
                        let src_s = if small_fmt == "fp4" {
                            s >> (usize::from(op_sel[0]) * 8)
                        } else if op_sel[0] != 0 {
                            s >> 16
                        } else {
                            s
                        };
                        let v0 = dec(src_s).to_bits();
                        let v1 = dec(src_s >> shift).to_bits();
                        self.vectors(df)[d][lane].write(Word::Ready(v0))?;
                        self.vectors(df)[d + 1][lane].write(Word::Ready(v1))?;
                    } else if is_pk {
                        let shift = if small_fmt == "fp4" { 4 } else { 8 };
                        let src_s = if op_sel[0] != 0 { s >> 16 } else { s };
                        let p0 = pack_wide(dec(src_s)) & 0xffff;
                        let p1 = pack_wide(dec(src_s >> shift)) & 0xffff;
                        self.vectors(df)[d][lane].write(Word::Ready(p0 | (p1 << 16)))?;
                    } else {
                        let byte_sel = ((op_sel[1] << 1) | op_sel[0]) as usize & 3;
                        let v = dec(s >> (byte_sel * 8));
                        self.vectors(df)[d][lane].write(Word::Ready(pack_wide(v)))?;
                    }
                }
            }
            [dst, src0, src1, scale_op] if is_target_small && !is_sr => {
                let d = reg(dst, RegFile::V, 1)?;
                let is_bf8 = small_fmt == "bf8";
                for lane in self.active() {
                    let x = read_src_f32(self, src0, lane, op_sel[0] != 0)?;
                    let y = read_src_f32(self, src1, lane, op_sel[1] != 0)?;
                    let scale = mx_scale_f32(self.value(scale_op, lane)?);
                    let old = match self.v[d][lane] {
                        Word::Ready(v) => v,
                        _ => 0,
                    };
                    let out = if small_fmt == "fp4" {
                        let c0 = matrix_ext::fp4_encode_rne(x * scale);
                        let c1 = matrix_ext::fp4_encode_rne(y * scale);
                        let sh = dst_byte * 8;
                        let mask = 0xffu32 << sh;
                        (old & !mask) | ((c0 | (c1 << 4)) << sh)
                    } else {
                        let c0 = pack_fp8_or_bf8_with_sr(x * scale, is_bf8, is_g942, None);
                        let c1 = pack_fp8_or_bf8_with_sr(y * scale, is_bf8, is_g942, None);
                        if dst_hi {
                            (old & 0xffff) | (c0 << 16) | (c1 << 24)
                        } else {
                            (old & 0xffff_0000) | c0 | (c1 << 8)
                        }
                    };
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            [dst, src0, rand_op, scale_op] if is_sr => {
                let d = reg(dst, RegFile::V, 1)?;
                let is_bf8 = small_fmt == "bf8";
                for lane in self.active() {
                    let rand = self.value(rand_op, lane)?;
                    let scale = mx_scale_f32(self.value(scale_op, lane)?);
                    let old = match self.v[d][lane] {
                        Word::Ready(v) => v,
                        _ => 0,
                    };
                    let out = if small_fmt == "fp4" {
                        // v_cvt_scalef32_sr_pk_fp4_f32 uses 2-dword src0; _{f16,bf16} packs 2 halves in 1 dword.
                        let (x, y) = if body.ends_with("_f32") {
                            let sr = reg(src0, RegFile::V, 2)?;
                            (
                                f32::from_bits(self.v[sr][lane].read()?),
                                f32::from_bits(self.v[sr + 1][lane].read()?),
                            )
                        } else {
                            (
                                read_src_f32(self, src0, lane, false)?,
                                read_src_f32(self, src0, lane, true)?,
                            )
                        };
                        // OCP FP4 E2M1 has 1 mantissa bit => SR shift = 23 - 1 = 22.
                        let c0 =
                            matrix_ext::fp4_encode_rne(sr_round_f32_to_bits(x * scale, rand, 22));
                        let c1 = matrix_ext::fp4_encode_rne(sr_round_f32_to_bits(
                            y * scale,
                            rand >> 16,
                            22,
                        ));
                        let sh = dst_byte * 8;
                        (old & !(0xffu32 << sh)) | ((c0 | (c1 << 4)) << sh)
                    } else {
                        let x = read_src_f32(self, src0, lane, op_sel[0] != 0)?;
                        let b =
                            pack_fp8_or_bf8_with_sr(x * scale, is_bf8, is_g942, Some(rand)) & 0xff;
                        let sh = dst_byte * 8;
                        (old & !(0xffu32 << sh)) | (b << sh)
                    };
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            [dst, src, scale_op] if is_target_small => {
                let d = reg(dst, RegFile::V, 1)?;
                let is_bf8 = small_fmt == "bf8";
                for lane in self.active() {
                    let s = self.value(src, lane)?;
                    let scale = mx_scale_f32(self.value(scale_op, lane)?);
                    let (x, y) = if body.ends_with("_bf16") {
                        (matrix::bf16(s & 0xffff), matrix::bf16(s >> 16))
                    } else if body.ends_with("_f16") {
                        (matrix::fp16(s & 0xffff), matrix::fp16(s >> 16))
                    } else {
                        (f32::from_bits(s), 0.0)
                    };
                    let old = match self.v[d][lane] {
                        Word::Ready(v) => v,
                        _ => 0,
                    };
                    let out = if small_fmt == "fp4" {
                        let c0 = matrix_ext::fp4_encode_rne(x * scale);
                        let c1 = matrix_ext::fp4_encode_rne(y * scale);
                        let sh = dst_byte * 8;
                        (old & !(0xffu32 << sh)) | ((c0 | (c1 << 4)) << sh)
                    } else {
                        let c0 = pack_fp8_or_bf8_with_sr(x * scale, is_bf8, is_g942, None);
                        let c1 = pack_fp8_or_bf8_with_sr(y * scale, is_bf8, is_g942, None);
                        if dst_hi {
                            (old & 0xffff) | (c0 << 16) | (c1 << 24)
                        } else {
                            (old & 0xffff_0000) | c0 | (c1 << 8)
                        }
                    };
                    self.v[d][lane].write(Word::Ready(out))?;
                }
            }
            _ => return Err(format!("unsupported scalef32 operand layout for {op}")),
        }
        Ok(())
    }
}
