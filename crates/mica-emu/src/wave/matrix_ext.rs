//! Extended CDNA 3/4 MFMA (FP32, XF32/TF32, FP64, INT8, multi-block BF16/F16)
//! and 2:4 structured sparse `v_smfmac_*` execution, plus FP4/FP6/BF6/TF32 helpers.
use super::{matrix, Op, ParsedInstruction, ParsedMod, RegFile, Wave, Word};

/// Round FP32 to 19-bit XF32 (TF32: 1 sign + 8 exp + 10 mantissa) with RNE.
#[inline]
pub(super) fn tf32_rne(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let round_bit = 1u32 << 12;
    let lsb = (bits >> 13) & 1;
    let rounded = bits.wrapping_add((round_bit - 1) + lsb) & !0x1fff;
    f32::from_bits(rounded)
}

/// Decode 4-bit OCP E2M1 (FP4) value.
#[inline]
pub(super) fn fp4_decode(v: u32) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = LUT[(v & 7) as usize];
    if (v & 8) != 0 {
        -mag
    } else {
        mag
    }
}

/// Decode 6-bit OCP E2M3 (FP6) value.
#[inline]
pub(super) fn fp6_decode(v: u32) -> f32 {
    let sign = (v >> 5) & 1;
    let exp = (v >> 3) & 3;
    let mant = v & 7;
    let mag = if exp == 0 {
        (mant as f32) * 0.125
    } else {
        ((8 + mant) as f32) * f32::from_bits((127 + exp - 4) << 23)
    };
    if sign != 0 {
        -mag
    } else {
        mag
    }
}

/// Decode 6-bit OCP E3M2 (BF6) value.
#[inline]
pub(super) fn bf6_decode(v: u32) -> f32 {
    let sign = (v >> 5) & 1;
    let exp = (v >> 2) & 7;
    let mant = v & 3;
    let mag = if exp == 0 {
        (mant as f32) * 0.0625
    } else {
        ((4 + mant) as f32) * f32::from_bits((127 + exp - 5) << 23)
    };
    if sign != 0 {
        -mag
    } else {
        mag
    }
}

/// Encode f32 to 4-bit OCP E2M1 (FP4) via RNE with saturation at +-6.0.
#[inline]
pub(super) fn fp4_encode_rne(x: f32) -> u32 {
    let sign = u32::from(x.is_sign_negative()) << 3;
    let a = x.abs();
    if a.is_nan() || a > 5.0 {
        return sign | 7;
    }
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut best = 0u32;
    let mut best_d = f32::INFINITY;
    for (idx, &v) in LUT.iter().enumerate() {
        let d = (a - v).abs();
        if d < best_d || (d == best_d && (idx & 1) == 0) {
            best_d = d;
            best = idx as u32;
        }
    }
    sign | best
}

/// Encode f32 to 6-bit FP6 (E2M3) or BF6 (E3M2) via nearest-even lookup (32 magnitudes).
#[inline]
pub(super) fn fp6_encode_rne(x: f32, is_bf6: bool) -> u32 {
    let sign = u32::from(x.is_sign_negative()) << 5;
    let a = x.abs();
    if a.is_nan() || a.is_infinite() {
        return sign | 31;
    }
    let mut best = 0u32;
    let mut best_d = f32::INFINITY;
    for code in 0..32u32 {
        let v = if is_bf6 {
            bf6_decode(code)
        } else {
            fp6_decode(code)
        };
        let d = (a - v).abs();
        if d < best_d || (d == best_d && (code & 1) == 0) {
            best_d = d;
            best = code;
        }
    }
    sign | best
}

fn bcast_b_lane(lane: usize, blgp: usize) -> usize {
    match blgp {
        1 => lane & 31,
        2 => (lane & 31) | 32,
        3 => (lane + 16) & 63,
        4..=7 => (lane & 15) | ((blgp - 4) * 16),
        _ => lane,
    }
}

fn parse_mfma_mod(i: &ParsedInstruction, key: &str) -> usize {
    for m in &i.mods {
        if let ParsedMod::KeyValue { key: k, value } = m {
            if k == key {
                return value.parse().unwrap_or(0);
            }
        }
    }
    0
}

impl Wave {
    #[inline]
    fn read_reg_lane(&self, file: RegFile, r: usize, lane: usize) -> Result<u32, String> {
        if file == RegFile::A {
            self.a[r][lane].read()
        } else {
            self.v[r][lane].read()
        }
    }

    #[inline]
    fn read_acc_word(&self, op: &Op, idx: usize, lane: usize, width: u16) -> Result<u32, String> {
        match op {
            Op::Int(0) => Ok(0),
            Op::Float(s) => s
                .parse::<f32>()
                .map(f32::to_bits)
                .map_err(|e| e.to_string()),
            _ => {
                let (f, r) = self.vector_range(op, width)?;
                self.read_reg_lane(f, r + idx, lane)
            }
        }
    }

    #[inline]
    fn read_acc_f64(
        &self,
        op: &Op,
        dw_idx: usize,
        lane: usize,
        width_dwords: u16,
    ) -> Result<f64, String> {
        match op {
            Op::Int(0) => Ok(0.0),
            Op::Float(s) => s.parse::<f64>().map_err(|e| e.to_string()),
            _ => {
                let (f, r) = self.vector_range(op, width_dwords)?;
                let lo = self.read_reg_lane(f, r + dw_idx, lane)?;
                let hi = self.read_reg_lane(f, r + dw_idx + 1, lane)?;
                Ok(f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)))
            }
        }
    }

    fn write_mfma_out(
        &mut self,
        file: RegFile,
        dst: usize,
        width: usize,
        vals: &[[u32; 64]],
    ) -> Result<(), String> {
        for (j, row) in vals.iter().enumerate().take(width) {
            for (lane, &bits) in row.iter().enumerate() {
                self.vectors(file)[dst + j][lane].write(Word::Ready(bits))?;
            }
        }
        Ok(())
    }

    /// Execute extended dense `v_mfma_*` or sparse `v_smfmac_*`.
    /// Returns `Ok(true)` if handled, `Ok(false)` to let `matrix.rs` or caller handle it.
    pub(super) fn try_matrix_ext(
        &mut self,
        name: &str,
        i: &ParsedInstruction,
    ) -> Result<bool, String> {
        if let Some(rest) = name.strip_prefix("v_smfmac_") {
            self.exec_smfmac(rest, i)?;
            return Ok(true);
        }
        if !name.starts_with("v_mfma_") {
            return Ok(false);
        }
        let [d, a, b, c] = i.operands.as_slice() else {
            return Ok(false);
        };
        let cbsz = parse_mfma_mod(i, "cbsz");
        let abid = parse_mfma_mod(i, "abid");
        let blgp = parse_mfma_mod(i, "blgp");
        match name {
            // FP32 & XF32 dense
            "v_mfma_f32_4x4x1_16b_f32" => {
                self.mfma_f32_blocks(4, 16, 1, false, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_16x16x1_4b_f32" => {
                self.mfma_f32_blocks(16, 4, 1, false, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_16x16x4_f32" => {
                self.mfma_f32_blocks(16, 1, 4, false, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_32x32x1_2b_f32" => {
                self.mfma_f32_blocks(32, 2, 1, false, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_32x32x2_f32" => {
                self.mfma_f32_blocks(32, 1, 2, false, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_16x16x8_xf32" => {
                self.mfma_f32_blocks(16, 1, 8, true, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_32x32x4_xf32" => {
                self.mfma_f32_blocks(32, 1, 4, true, d, a, b, c, cbsz, abid, blgp)?
            }
            // Multi-block BF16 / F16
            "v_mfma_f32_4x4x4_16b_bf16" => {
                self.mfma_f16_blocks(4, 16, 4, true, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_4x4x4_16b_f16" => {
                self.mfma_f16_blocks(4, 16, 4, false, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_16x16x4_4b_bf16" => {
                self.mfma_f16_blocks(16, 4, 4, true, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_16x16x4_4b_f16" => {
                self.mfma_f16_blocks(16, 4, 4, false, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_32x32x4_2b_bf16" => {
                self.mfma_f16_blocks(32, 2, 4, true, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_f32_32x32x4_2b_f16" => {
                self.mfma_f16_blocks(32, 2, 4, false, d, a, b, c, cbsz, abid, blgp)?
            }
            // FP64
            "v_mfma_f64_16x16x4_f64" => self.mfma_f64(16, 1, d, a, b, c)?,
            "v_mfma_f64_4x4x4_4b_f64" => self.mfma_f64(4, 4, d, a, b, c)?,
            // INT8 -> INT32
            "v_mfma_i32_4x4x4_16b_i8" => self.mfma_i8(4, 16, 4, 1, d, a, b, c, cbsz, abid, blgp)?,
            "v_mfma_i32_16x16x4_4b_i8" => {
                self.mfma_i8(16, 4, 4, 1, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_i32_16x16x32_i8" => self.mfma_i8(16, 1, 32, 2, d, a, b, c, cbsz, abid, blgp)?,
            "v_mfma_i32_16x16x64_i8" => self.mfma_i8(16, 1, 64, 4, d, a, b, c, cbsz, abid, blgp)?,
            "v_mfma_i32_32x32x4_2b_i8" => {
                self.mfma_i8(32, 2, 4, 1, d, a, b, c, cbsz, abid, blgp)?
            }
            "v_mfma_i32_32x32x16_i8" => self.mfma_i8(32, 1, 16, 2, d, a, b, c, cbsz, abid, blgp)?,
            "v_mfma_i32_32x32x32_i8" => self.mfma_i8(32, 1, 32, 4, d, a, b, c, cbsz, abid, blgp)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn require_full_wave(&self) -> Result<(), String> {
        if self.lanes != 64 || self.exec != u64::MAX {
            return Err("MFMA requires a full Wave64".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn mfma_f32_blocks(
        &mut self,
        n: usize,
        blocks: usize,
        k: usize,
        xf32: bool,
        d: &Op,
        a: &Op,
        b: &Op,
        c: &Op,
        cbsz: usize,
        abid: usize,
        blgp: usize,
    ) -> Result<(), String> {
        self.require_full_wave()?;
        let width = (n * n * blocks) / 64;
        let in_dw = if xf32 { 2u16 } else { 1u16 };
        let (df, dst) = self.vector_range(d, width as u16)?;
        let (af, ar) = self.vector_range(a, in_dw)?;
        let (bf, br) = self.vector_range(b, in_dw)?;
        let lanes_per_blk = 64 / blocks;
        let k_groups = lanes_per_blk / n;
        let elems_per_lane = k / k_groups;
        let bcast_a = |blk: usize| -> usize {
            if cbsz == 0 {
                blk
            } else {
                let shift = cbsz.min(4);
                (blk & !((1 << shift) - 1)) | (abid & ((1 << shift) - 1))
            }
        };
        let bcast_b = |blk: usize| -> usize {
            match blgp {
                1 => blk & !1,
                2 => (blk & !1) | 1,
                3 => blk ^ 1,
                4 => 0,
                _ => blk,
            }
        };
        let mut out = vec![[0u32; 64]; width];
        for blk in 0..blocks {
            let ba = bcast_a(blk).min(blocks - 1);
            let mut a_mat = vec![vec![0.0f32; k]; n];
            let mut b_mat = vec![vec![0.0f32; k]; n];
            for row in 0..n {
                for g in 0..k_groups {
                    let la = ba * lanes_per_blk + g * n + row;
                    let lb = bcast_b_lane(blk * lanes_per_blk + g * n + row, blgp);
                    for e in 0..elems_per_lane {
                        let kk = g * elems_per_lane + e;
                        let mut av = f32::from_bits(self.read_reg_lane(af, ar + e, la)?);
                        let mut bv = f32::from_bits(self.read_reg_lane(bf, br + e, lb)?);
                        if xf32 {
                            av = tf32_rne(av);
                            bv = tf32_rne(bv);
                        }
                        a_mat[row][kk] = av;
                        b_mat[row][kk] = bv;
                    }
                }
            }
            if n == 4 {
                for lane in 0..lanes_per_blk {
                    let g_lane = blk * lanes_per_blk + lane;
                    let col = lane % n;
                    for j in 0..width {
                        let row = j % n;
                        let mut acc =
                            f32::from_bits(self.read_acc_word(c, j, g_lane, width as u16)?);
                        for kk in 0..k {
                            acc = a_mat[row][kk].mul_add(b_mat[col][kk], acc);
                        }
                        out[j][g_lane] = acc.to_bits();
                    }
                }
            } else {
                let per_blk_dw = (n * n) / 64;
                let out_groups = 64 / n;
                for g_lane in 0..64usize {
                    let col = g_lane % n;
                    let row_group = g_lane / n;
                    for j in 0..per_blk_dw {
                        let row = (j / 4) * 4 * out_groups + row_group * 4 + (j % 4);
                        let reg_idx = blk * per_blk_dw + j;
                        let mut acc =
                            f32::from_bits(self.read_acc_word(c, reg_idx, g_lane, width as u16)?);
                        for kk in 0..k {
                            acc = a_mat[row % n][kk].mul_add(b_mat[col][kk], acc);
                        }
                        out[reg_idx][g_lane] = acc.to_bits();
                    }
                }
            }
        }
        let _ = bcast_b;
        self.write_mfma_out(df, dst, width, &out)
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn mfma_f16_blocks(
        &mut self,
        n: usize,
        blocks: usize,
        k: usize,
        is_bf16: bool,
        d: &Op,
        a: &Op,
        b: &Op,
        c: &Op,
        cbsz: usize,
        abid: usize,
        blgp: usize,
    ) -> Result<(), String> {
        self.require_full_wave()?;
        let width = (n * n * blocks) / 64;
        let (df, dst) = self.vector_range(d, width as u16)?;
        let (af, ar) = self.vector_range(a, 2)?;
        let (bf, br) = self.vector_range(b, 2)?;
        let lanes_per_blk = 64 / blocks;
        let dec = if is_bf16 { matrix::bf16 } else { matrix::fp16 };
        let bcast_a = |blk: usize| -> usize {
            if cbsz == 0 {
                blk
            } else {
                let s = cbsz.min(4);
                (blk & !((1 << s) - 1)) | (abid & ((1 << s) - 1))
            }
        };
        let bcast_b = |blk: usize| -> usize {
            match blgp {
                1 => blk & !1,
                2 => (blk & !1) | 1,
                3 => blk ^ 1,
                4 => 0,
                _ => blk,
            }
        };
        let mut out = vec![[0u32; 64]; width];
        for blk in 0..blocks {
            let ba = bcast_a(blk).min(blocks - 1);
            let mut a_mat = vec![vec![0.0f32; k]; n];
            let mut b_mat = vec![vec![0.0f32; k]; n];
            for row in 0..n {
                let la = ba * lanes_per_blk + row;
                let lb = bcast_b_lane(blk * lanes_per_blk + row, blgp);
                for kk in 0..k {
                    let aw = self.read_reg_lane(af, ar + kk / 2, la)?;
                    let bw = self.read_reg_lane(bf, br + kk / 2, lb)?;
                    let sh = (kk % 2) * 16;
                    a_mat[row][kk] = dec((aw >> sh) & 0xffff);
                    b_mat[row][kk] = dec((bw >> sh) & 0xffff);
                }
            }
            if n == 4 {
                for lane in 0..lanes_per_blk {
                    let g_lane = blk * lanes_per_blk + lane;
                    let col = lane % n;
                    for j in 0..width {
                        let row = j % n;
                        let mut acc =
                            f32::from_bits(self.read_acc_word(c, j, g_lane, width as u16)?);
                        for kk in 0..k {
                            acc = a_mat[row][kk].mul_add(b_mat[col][kk], acc);
                        }
                        out[j][g_lane] = acc.to_bits();
                    }
                }
            } else {
                let per_blk_dw = (n * n) / 64;
                let out_groups = 64 / n;
                for g_lane in 0..64usize {
                    let col = g_lane % n;
                    let row_group = g_lane / n;
                    for j in 0..per_blk_dw {
                        let row = ((j / 4) * 4 * out_groups + row_group * 4 + (j % 4)) % n;
                        let reg_idx = blk * per_blk_dw + j;
                        let mut acc =
                            f32::from_bits(self.read_acc_word(c, reg_idx, g_lane, width as u16)?);
                        for kk in 0..k {
                            acc = a_mat[row][kk].mul_add(b_mat[col][kk], acc);
                        }
                        out[reg_idx][g_lane] = acc.to_bits();
                    }
                }
            }
        }
        let _ = bcast_b;
        self.write_mfma_out(df, dst, width, &out)
    }

    fn mfma_f64(
        &mut self,
        n: usize,
        blocks: usize,
        d: &Op,
        a: &Op,
        b: &Op,
        c: &Op,
    ) -> Result<(), String> {
        self.require_full_wave()?;
        let width_dwords = (n * n * blocks * 2) / 64;
        let elems_per_lane = width_dwords / 2;
        let (df, dst) = self.vector_range(d, width_dwords as u16)?;
        let (af, ar) = self.vector_range(a, 2)?;
        let (bf, br) = self.vector_range(b, 2)?;
        let lanes_per_blk = 64 / blocks;
        let k = 4usize;
        let k_groups = lanes_per_blk / n;
        let mut out = vec![[0u32; 64]; width_dwords];
        for blk in 0..blocks {
            let mut a_mat = vec![vec![0.0f64; k]; n];
            let mut b_mat = vec![vec![0.0f64; k]; n];
            for row in 0..n {
                for g in 0..k_groups {
                    let la = blk * lanes_per_blk + g * n + row;
                    let lb = blk * lanes_per_blk + g * n + row;
                    let alo = self.read_reg_lane(af, ar, la)?;
                    let ahi = self.read_reg_lane(af, ar + 1, la)?;
                    let blo = self.read_reg_lane(bf, br, lb)?;
                    let bhi = self.read_reg_lane(bf, br + 1, lb)?;
                    a_mat[row][g] = f64::from_bits(u64::from(alo) | (u64::from(ahi) << 32));
                    b_mat[row][g] = f64::from_bits(u64::from(blo) | (u64::from(bhi) << 32));
                }
            }
            if n == 4 {
                for lane in 0..lanes_per_blk {
                    let g_lane = blk * lanes_per_blk + lane;
                    let col = lane % n;
                    let row = lane / n;
                    let mut acc = self.read_acc_f64(c, 0, g_lane, width_dwords as u16)?;
                    for kk in 0..k {
                        acc = a_mat[row][kk].mul_add(b_mat[col][kk], acc);
                    }
                    let bits = acc.to_bits();
                    out[0][g_lane] = bits as u32;
                    out[1][g_lane] = (bits >> 32) as u32;
                }
            } else {
                let per_blk_e = elems_per_lane / blocks.max(1);
                for lane in 0..lanes_per_blk {
                    let col = lane % n;
                    let g_lane = blk * lanes_per_blk + lane;
                    for j in 0..per_blk_e {
                        let row = (j * k_groups + (lane / n)) % n;
                        let dw_idx = (blk * per_blk_e + j) * 2;
                        let mut acc = self.read_acc_f64(c, dw_idx, g_lane, width_dwords as u16)?;
                        for kk in 0..k {
                            acc = a_mat[row][kk].mul_add(b_mat[col][kk], acc);
                        }
                        let bits = acc.to_bits();
                        out[dw_idx][g_lane] = bits as u32;
                        out[dw_idx + 1][g_lane] = (bits >> 32) as u32;
                    }
                }
            }
        }
        self.write_mfma_out(df, dst, width_dwords, &out)
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn mfma_i8(
        &mut self,
        n: usize,
        blocks: usize,
        k: usize,
        in_dw: u16,
        d: &Op,
        a: &Op,
        b: &Op,
        c: &Op,
        cbsz: usize,
        abid: usize,
        blgp: usize,
    ) -> Result<(), String> {
        self.require_full_wave()?;
        let width = (n * n * blocks) / 64;
        let (df, dst) = self.vector_range(d, width as u16)?;
        let (af, ar) = self.vector_range(a, in_dw)?;
        let (bf, br) = self.vector_range(b, in_dw)?;
        let lanes_per_blk = 64 / blocks;
        let k_groups = lanes_per_blk / n;
        let elems_per_lane = usize::from(in_dw) * 4;
        let bcast_a = |blk: usize| -> usize {
            if cbsz == 0 {
                blk
            } else {
                let s = cbsz.min(4);
                (blk & !((1 << s) - 1)) | (abid & ((1 << s) - 1))
            }
        };
        let bcast_b = |blk: usize| -> usize {
            match blgp {
                1 => blk & !1,
                2 => (blk & !1) | 1,
                3 => blk ^ 1,
                4 => 0,
                _ => blk,
            }
        };
        let mut out = vec![[0u32; 64]; width];
        for blk in 0..blocks {
            let ba = bcast_a(blk).min(blocks - 1);
            let mut a_mat = vec![vec![0i32; k]; n];
            let mut b_mat = vec![vec![0i32; k]; n];
            for row in 0..n {
                for g in 0..k_groups {
                    let la = ba * lanes_per_blk + g * n + row;
                    let lb = bcast_b_lane(blk * lanes_per_blk + g * n + row, blgp);
                    for e in 0..elems_per_lane {
                        let kk = g * elems_per_lane + e;
                        if kk >= k {
                            continue;
                        }
                        let aw = self.read_reg_lane(af, ar + e / 4, la)?;
                        let bw = self.read_reg_lane(bf, br + e / 4, lb)?;
                        a_mat[row][kk] = ((aw >> ((e % 4) * 8)) as u8 as i8) as i32;
                        b_mat[row][kk] = ((bw >> ((e % 4) * 8)) as u8 as i8) as i32;
                    }
                }
            }
            if n == 4 {
                for lane in 0..lanes_per_blk {
                    let g_lane = blk * lanes_per_blk + lane;
                    let col = lane % n;
                    for j in 0..width {
                        let row = j % n;
                        let mut acc = self.read_acc_word(c, j, g_lane, width as u16)? as i32;
                        for kk in 0..k {
                            acc = acc.wrapping_add(a_mat[row][kk].wrapping_mul(b_mat[col][kk]));
                        }
                        out[j][g_lane] = acc as u32;
                    }
                }
            } else {
                let per_blk_dw = (n * n) / 64;
                let out_groups = 64 / n;
                for g_lane in 0..64usize {
                    let col = g_lane % n;
                    let row_group = g_lane / n;
                    for j in 0..per_blk_dw {
                        let row = ((j / 4) * 4 * out_groups + row_group * 4 + (j % 4)) % n;
                        let reg_idx = blk * per_blk_dw + j;
                        let mut acc = self.read_acc_word(c, reg_idx, g_lane, width as u16)? as i32;
                        for kk in 0..k {
                            acc = acc.wrapping_add(a_mat[row][kk].wrapping_mul(b_mat[col][kk]));
                        }
                        out[reg_idx][g_lane] = acc as u32;
                    }
                }
            }
        }
        let _ = bcast_b;
        self.write_mfma_out(df, dst, width, &out)
    }

    fn exec_smfmac(&mut self, rest: &str, i: &ParsedInstruction) -> Result<(), String> {
        self.require_full_wave()?;
        // Operands: [vdst (also C accumulator!), src0 (compressed A), src1 (dense B), src2 (idx VGPR)]
        let [d, a, b, idx_op] = i.operands.as_slice() else {
            return Err("invalid v_smfmac operands".into());
        };
        let is_i32 = rest.starts_with("i32_");
        let body = rest
            .strip_prefix("f32_")
            .or_else(|| rest.strip_prefix("i32_"))
            .ok_or("unsupported v_smfmac type")?;
        let (shape, kind) = body.split_once('_').ok_or("invalid v_smfmac shape")?;
        let (n, k): (usize, usize) = match shape {
            "16x16x32" => (16, 32),
            "16x16x64" => (16, 64),
            "16x16x128" => (16, 128),
            "32x32x16" => (32, 16),
            "32x32x32" => (32, 32),
            "32x32x64" => (32, 64),
            _ => return Err(format!("unsupported v_smfmac shape {shape}")),
        };
        let width = (n * n) / 64;
        let a_dw = match (kind, n, k) {
            ("bf16" | "f16", 16, 32) | ("bf16" | "f16", 32, 16) => 2u16,
            ("bf16" | "f16", 16, 64) | ("bf16" | "f16", 32, 32) => 4u16,
            ("i8", 16, 64) | ("i8", 32, 32) => 2u16,
            ("i8", 16, 128) | ("i8", 32, 64) => 4u16,
            (_, 16, 64) | (_, 32, 32) => 2u16,
            _ => 4u16,
        };
        let b_dw = a_dw * 2;
        let (df, dst) = self.vector_range(d, width as u16)?;
        let (af, ar) = self.vector_range(a, a_dw)?;
        let (bf, br) = self.vector_range(b, b_dw)?;
        let (idxf, idxr) = self.vector_range(idx_op, 1)?;
        let cbsz = parse_mfma_mod(i, "cbsz");
        let abid = parse_mfma_mod(i, "abid");
        let k_groups = 64 / n;
        let a_per_lane = k / (2 * k_groups);
        let b_per_lane = k / k_groups;
        let pairs_per_lane = (a_per_lane / 2).max(1);
        let bits_per_lane = pairs_per_lane * 4;
        // CDNA 3/4: cbsz != 0 selects index set 0; cbsz == 0 selects set via abid.
        let idx_shift_base = if cbsz != 0 || bits_per_lane >= 32 {
            0
        } else {
            (abid * bits_per_lane) & 31
        };
        let aligned = self.target == mica_isa::Target::Gfx942;

        let dec_elem = |word: u32, pos: usize, fmt: &str| -> f32 {
            match fmt {
                "bf16" => matrix::bf16((word >> ((pos % 2) * 16)) & 0xffff),
                "f16" => matrix::fp16((word >> ((pos % 2) * 16)) & 0xffff),
                "fp8" if aligned => matrix::fnuz((word >> ((pos % 4) * 8)) & 0xff),
                "fp8" => matrix::ocp((word >> ((pos % 4) * 8)) & 0xff),
                "bf8" if aligned => matrix::bf8_fnuz((word >> ((pos % 4) * 8)) & 0xff),
                "bf8" => matrix::bf8_ocp((word >> ((pos % 4) * 8)) & 0xff),
                _ => ((word >> ((pos % 4) * 8)) as u8 as i8) as f32,
            }
        };
        let (fa, fb) = kind.split_once('_').unwrap_or((kind, kind));
        let is_16bit = matches!(fa, "bf16" | "f16");
        let pack_div = if is_16bit { 2 } else { 4 };
        let mut a_comp = vec![vec![0.0f32; k / 2]; n];
        let mut b_dense = vec![vec![0.0f32; k]; n];
        let mut idxs = vec![0u32; 64];
        for (lane, slot) in idxs.iter_mut().enumerate().take(64) {
            *slot = self.read_reg_lane(idxf, idxr, lane)?;
        }
        for row in 0..n {
            for g in 0..k_groups {
                let l = g * n + row;
                for e in 0..a_per_lane {
                    let aw = self.read_reg_lane(af, ar + e / pack_div, l)?;
                    a_comp[row][g * a_per_lane + e] = dec_elem(aw, e, fa);
                }
                for e in 0..b_per_lane {
                    let bw = self.read_reg_lane(bf, br + e / pack_div, l)?;
                    b_dense[row][g * b_per_lane + e] = dec_elem(bw, e, fb);
                }
            }
        }
        let mut out = vec![[0u32; 64]; width];
        for (j, out_row) in out.iter_mut().enumerate().take(width) {
            for (lane, cell) in out_row.iter_mut().enumerate() {
                let col = lane % n;
                let row_group = lane / n;
                let row = ((j / 4) * 4 * k_groups + row_group * 4 + (j % 4)) % n;
                let cur = self.read_reg_lane(df, dst + j, lane)?;
                if is_i32 {
                    let mut acc = cur as i32;
                    for grp in 0..(k / 4) {
                        let g_idx_lane = (grp / pairs_per_lane) * n + row;
                        let local_grp = grp % pairs_per_lane;
                        let meta = idxs[g_idx_lane % 64];
                        let pair = (meta >> ((idx_shift_base + local_grp * 4) & 28)) & 0xf;
                        let i0 = (pair & 3) as usize;
                        let i1 = ((pair >> 2) & 3) as usize;
                        let a0 = a_comp[row][grp * 2] as i32;
                        let a1 = a_comp[row][grp * 2 + 1] as i32;
                        let b0 = b_dense[col][grp * 4 + i0] as i32;
                        let b1 = b_dense[col][grp * 4 + i1] as i32;
                        acc =
                            acc.wrapping_add(a0.wrapping_mul(b0).wrapping_add(a1.wrapping_mul(b1)));
                    }
                    *cell = acc as u32;
                } else {
                    let mut acc = f32::from_bits(cur);
                    for grp in 0..(k / 4) {
                        let g_idx_lane = (grp / pairs_per_lane) * n + row;
                        let local_grp = grp % pairs_per_lane;
                        let meta = idxs[g_idx_lane % 64];
                        let pair = (meta >> ((idx_shift_base + local_grp * 4) & 28)) & 0xf;
                        let i0 = (pair & 3) as usize;
                        let i1 = ((pair >> 2) & 3) as usize;
                        acc = a_comp[row][grp * 2].mul_add(b_dense[col][grp * 4 + i0], acc);
                        acc = a_comp[row][grp * 2 + 1].mul_add(b_dense[col][grp * 4 + i1], acc);
                    }
                    *cell = acc.to_bits();
                }
            }
        }
        self.write_mfma_out(df, dst, width, &out)
    }
}
