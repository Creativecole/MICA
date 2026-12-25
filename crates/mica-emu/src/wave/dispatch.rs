//! Top-level slow-path instruction dispatch and core vector ALU instructions.

use super::{matrix, reg, vector, ParsedInstruction, ParsedMod, RegFile, Report, Wave, Word};
use crate::mem::MemSpace;

impl Wave {
    pub(crate) fn step(
        &mut self,
        i: &ParsedInstruction,
        args: &[u8],
        lds: &[Option<u32>],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        use RegFile::{S, V};
        let op = i
            .mnemonic
            .strip_suffix("_e64")
            .or_else(|| i.mnemonic.strip_suffix("_e32"))
            .unwrap_or(i.mnemonic.as_str());
        if self.fp.rounding != 0
            && (op.starts_with("v_mfma_")
                || matches!(
                    op,
                    "v_dot2_f32_bf16"
                        | "v_exp_f32"
                        | "v_rcp_f32"
                        | "v_rsq_f32"
                        | "v_log_f32"
                        | "v_cvt_pk_bf16_f32"
                        | "v_cvt_pk_fp8_f32"
                        | "v_cvt_pk_bf8_f32"
                        | "v_cvt_scalef32_pk_bf16_fp8"
                ))
        {
            return Err(format!("unsupported FP32 rounding mode for {op}"));
        }
        if self.gpr_idx.is_none() {
            if let Some(base) = op.strip_suffix("_sdwa") {
                return self.sdwa(base, i);
            }
        }
        if self.gpr_idx.is_none()
            && i.op_abs == 0
            && i.op_neg == 0
            && op.starts_with("v_mfma_")
            && op.ends_with("_f8f6f4")
            && i.op_sext == 0
        {
            return self.scaled(i);
        }
        if i.op_sext != 0 {
            return Err("unsupported sext modifier".into());
        }
        if self.gpr_idx.is_some()
            && !matches!(
                op,
                "s_set_gpr_idx_off"
                    | "s_set_gpr_idx_idx"
                    | "s_set_gpr_idx_mode"
                    | "v_writelane_b32"
            )
        {
            return Err("unsupported GPR indexing on instruction".into());
        }
        self.ticks = self.ticks.wrapping_add(1);
        if op.starts_with("global_load_lds_") || op.starts_with("scratch_load_lds_") {
            return self.global_or_scratch_load_lds(i, lds.len(), buffers, report);
        }
        if op.starts_with("scratch_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.scratch(i, report);
        }
        if op.starts_with("flat_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.flat(i, lds, buffers, report);
        }
        if op.starts_with("global_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.global(i, buffers, report);
        }
        if let Some(base) = op.strip_suffix("_dpp") {
            return self.dpp(base, i);
        }
        if matches!(
            op,
            "v_mad_u32_u24"
                | "v_cndmask_b32"
                | "v_cvt_scalef32_pk_bf16_fp8"
                | "v_dot2_f32_bf16"
                | "v_cvt_pk_bf16_f32"
                | "v_cvt_pk_bf8_f32"
                | "v_cvt_pk_fp8_f32"
                | "v_cvt_pkrtz_f16_f32"
                | "v_add3_u32"
                | "v_lshl_add_u32"
                | "v_lshl_or_b32"
                | "v_and_or_b32"
                | "v_bfe_u32"
                | "v_bfe_i32"
                | "v_bfi_b32"
                | "v_pk_add_f16"
                | "v_pk_mul_f16"
                | "v_pk_fma_f16"
                | "v_perm_b32"
        ) {
            return self.packed(op, i);
        }
        if op.starts_with("buffer_load_format_")
            || op.starts_with("buffer_store_format_")
            || op.starts_with("tbuffer_")
            || matches!(op, "buffer_inv" | "buffer_wbl2")
        {
            return self.mubuf_or_mtbuf_format(op, i, buffers, report);
        }
        if op.starts_with("buffer_load_")
            || op.starts_with("buffer_store_")
            || op.starts_with("buffer_atomic_")
        {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.buffer(op, i, lds.len(), buffers, report);
        }
        if op.starts_with("ds_") {
            if i.op_abs != 0 || i.op_neg != 0 {
                return Err("unsupported source modifier".into());
            }
            return self.ds(op, i, lds, report);
        }
        let is_smem_op = op.starts_with("s_load_")
            || op.starts_with("s_buffer_load_")
            || op.starts_with("s_store_")
            || op.starts_with("s_buffer_store_")
            || op.starts_with("s_scratch_")
            || op.starts_with("s_atomic_")
            || op.starts_with("s_buffer_atomic_")
            || op.starts_with("s_dcache_")
            || op.starts_with("s_atc_");
        let is_mfma_or_smfmac = op.starts_with("v_mfma_") || op.starts_with("v_smfmac_");
        let is_alu_ext_mod_ok = if is_mfma_or_smfmac {
            i.mods.iter().all(|m| {
                matches!(m, ParsedMod::KeyValue { key, .. }
                    if matches!(key.as_str(), "cbsz" | "abid" | "blgp" | "op_sel" | "op_sel_hi"))
            })
        } else if op.starts_with("v_pk_")
            || op.starts_with("v_cvt_scalef32_")
            || op.starts_with("v_cvt_sr_")
            || op.starts_with("v_cvt_pk")
            || op.starts_with("v_mad_mix")
            || op.starts_with("v_bitop3_")
            || op.starts_with("v_permlane")
            || op.starts_with("v_dot")
        {
            i.mods.iter().all(|m| match m {
                ParsedMod::Flag(f) => f == "clamp",
                ParsedMod::KeyValue { key, .. } => matches!(
                    key.as_str(),
                    "op_sel" | "op_sel_hi" | "neg_lo" | "neg_hi" | "bound_ctrl" | "bitop3"
                ),
                _ => false,
            })
        } else if op.starts_with("v_") && op.ends_with("_f32") {
            super::fp::f32_out_mods(&i.mods).is_some()
        } else {
            (op.starts_with("v_")
                && (op.ends_with("_f64") || op.ends_with("_f16") || op.ends_with("_bf16")))
                && i.mods
                    .iter()
                    .all(|m| matches!(m, ParsedMod::Flag(f) if f == "clamp"))
        };
        let (omod_scale, do_clamp) = if op.starts_with("v_") && op.ends_with("_f32") {
            super::fp::f32_out_mods(&i.mods).unwrap_or((1.0, false))
        } else {
            (1.0, false)
        };
        if op != "s_waitcnt" && !i.mods.is_empty() {
            let smem_ok = is_smem_op
                && i.mods.iter().all(|m| {
                    matches!(m, ParsedMod::Flag(f) if matches!(f.as_str(), "glc" | "sc0" | "sc1" | "slc" | "nt"))
                        || matches!(m, ParsedMod::KeyValue { key, .. } if key == "offset")
                });
            if !smem_ok && !is_alu_ext_mod_ok {
                return Err("unsupported modifier".into());
            }
        }
        if op.starts_with("v_cmp_") || op.starts_with("v_cmpx_") {
            return self.compare(op, i);
        }
        if self.try_matrix_ext(op, i)? {
            return Ok(());
        }
        if self.try_alu_ext(op, i)? {
            return Ok(());
        }
        if self.try_alu_cdna(op, i)? {
            return Ok(());
        }
        if self.try_scalar_ext(op, i, buffers, report)? {
            return Ok(());
        }
        let allow_fp_mods = matches!(
            op,
            "v_exp_f32"
                | "v_rcp_f32"
                | "v_rsq_f32"
                | "v_log_f32"
                | "v_cvt_u32_f32"
                | "v_cvt_i32_f32"
                | "v_cvt_f32_f16"
                | "v_add_f32"
                | "v_sub_f32"
                | "v_subrev_f32"
                | "v_mul_f32"
                | "v_max_f32"
                | "v_min_f32"
                | "v_fma_f32"
                | "v_fmac_f32"
                | "v_max3_f32"
                | "v_min3_f32"
                | "v_med3_f32"
                | "v_floor_f32"
                | "v_ceil_f32"
                | "v_trunc_f32"
                | "v_rndne_f32"
                | "v_sqrt_f32"
                | "v_sin_f32"
                | "v_cos_f32"
                | "v_cvt_f16_f32"
        );
        if !allow_fp_mods && (i.op_abs != 0 || i.op_neg != 0) {
            return Err("unsupported source modifier".into());
        }
        if self.step_scalar(op, i, args, buffers, report)? {
            return Ok(());
        }
        match (op, i.operands.as_slice()) {
            ("v_readfirstlane_b32", [dst, src]) => {
                let first = self.active().next().unwrap_or(0);
                let x = self.value(src, first)?;
                self.s[reg(dst, S, 1)?].write(Word::Ready(x))?;
            }
            ("v_readlane_b32", [dst, src, lane_op]) => {
                let lane = (self.scalar(lane_op)? & 63) as usize;
                let x = self.value(src, lane)?;
                self.s[reg(dst, S, 1)?].write(Word::Ready(x))?;
            }
            ("v_writelane_b32", [dst, src, lane_op]) => {
                let base_d = reg(dst, V, 1)?;
                let eff_d = match self.gpr_idx {
                    Some((idx, 8)) => base_d + usize::from(idx),
                    None => base_d,
                    _ => return Err("unsupported GPR index mode".into()),
                };
                if eff_d >= 256 {
                    return Err("indexed VGPR out of range".into());
                }
                let x = self.scalar(src)?;
                let lane = (self.scalar(lane_op)? & 63) as usize;
                self.v[eff_d][lane].write(Word::Ready(x))?;
            }
            ("v_accvgpr_write" | "v_accvgpr_write_b32", [dst, src]) => {
                let d = self.acc_index(dst, 1)?;
                for lane in self.active() {
                    self.a[d][lane] = Word::Ready(self.value(src, lane)?)
                }
            }
            ("v_accvgpr_read" | "v_accvgpr_read_b32", [dst, src]) => {
                let d = reg(dst, V, 1)?;
                let a = self.acc_index(src, 1)?;
                for lane in self.active() {
                    self.v[d][lane].write(Word::Ready(self.a[a][lane].read()?))?
                }
            }
            (name, [d, a, b, c]) if name.starts_with("v_mfma_f32_") => {
                let (shape, kind) = name[11..].split_once('_').ok_or("missing MFMA format")?;
                let wide = self.target == mica_isa::Target::Gfx950;
                match (shape, kind) {
                    ("16x16x16", "bf16" | "f16") => self.mfma::<16, 16, 2>(d, a, b, c, kind)?,
                    ("32x32x8", "bf16" | "f16") => self.mfma::<32, 8, 2>(d, a, b, c, kind)?,
                    ("16x16x32", "bf16" | "f16") if wide => {
                        self.mfma::<16, 32, 4>(d, a, b, c, kind)?
                    }
                    ("32x32x16", "bf16" | "f16") if wide => {
                        self.mfma::<32, 16, 4>(d, a, b, c, kind)?
                    }
                    ("16x16x32", "fp8_fp8" | "fp8_bf8" | "bf8_fp8" | "bf8_bf8") => {
                        self.mfma::<16, 32, 2>(d, a, b, c, kind)?
                    }
                    ("32x32x16", "fp8_fp8" | "fp8_bf8" | "bf8_fp8" | "bf8_bf8") => {
                        self.mfma::<32, 16, 2>(d, a, b, c, kind)?
                    }
                    _ => return Err(format!("unsupported MFMA {name}")),
                }
            }
            ("v_mov_b32", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    self.v[d][lane].write(Word::Ready(x))?;
                }
            }
            (
                "v_exp_f32" | "v_rcp_f32" | "v_rsq_f32" | "v_log_f32" | "v_sqrt_f32" | "v_sin_f32"
                | "v_cos_f32" | "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32"
                | "v_cvt_f16_f32" | "v_cvt_u32_f32" | "v_cvt_i32_f32",
                [dst, _],
            ) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let bits = match op {
                        "v_exp_f32" => self.fp.output(x.exp2()).to_bits(),
                        "v_rcp_f32" => self.fp.output(1.0f32 / x).to_bits(),
                        "v_rsq_f32" => self.fp.output(1.0f32 / x.sqrt()).to_bits(),
                        "v_log_f32" => self.fp.output(x.log2()).to_bits(),
                        "v_sqrt_f32" => self.fp.output(x.sqrt()).to_bits(),
                        // AMDGCN v_sin_f32 / v_cos_f32 operate in normalized turns (2*pi*x).
                        "v_sin_f32" => self.fp.output((x * std::f32::consts::TAU).sin()).to_bits(),
                        "v_cos_f32" => self.fp.output((x * std::f32::consts::TAU).cos()).to_bits(),
                        "v_floor_f32" => self.fp.output(x.floor()).to_bits(),
                        "v_ceil_f32" => self.fp.output(x.ceil()).to_bits(),
                        "v_trunc_f32" => self.fp.output(x.trunc()).to_bits(),
                        "v_rndne_f32" => self.fp.output(x.round_ties_even()).to_bits(),
                        "v_cvt_f16_f32" => {
                            let mod_bits =
                                self.fp
                                    .apply_f32_out_mods(x.to_bits(), omod_scale, do_clamp);
                            vector::pack_f16_rne(f32::from_bits(mod_bits))
                        }
                        "v_cvt_u32_f32" => {
                            if x.is_nan() || x <= 0.0 {
                                0
                            } else if x >= 4294967296.0 {
                                u32::MAX
                            } else {
                                x as u32
                            }
                        }
                        _ => {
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
                    };
                    let bits = if matches!(op, "v_cvt_f16_f32" | "v_cvt_u32_f32" | "v_cvt_i32_f32")
                    {
                        bits
                    } else {
                        self.fp.apply_f32_out_mods(bits, omod_scale, do_clamp)
                    };
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            ("v_cvt_f32_f16", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let mut x = matrix::fp16(self.value(a, lane)? & 0xffff);
                    if i.op_abs & (1 << 1) != 0 {
                        x = x.abs();
                    }
                    if i.op_neg & (1 << 1) != 0 {
                        x = -x;
                    }
                    let bits = self
                        .fp
                        .apply_f32_out_mods(x.to_bits(), omod_scale, do_clamp);
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            ("v_add_co_u32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?);
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_vcc(carry)?;
            }
            ("v_add_co_u32", [dst, sdst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?);
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_sgpr64(sdst, carry)?;
            }
            ("v_addc_co_u32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let carry_in = self.read_vcc()?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let c = (carry_in >> lane) & 1;
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?) + c;
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_vcc(carry)?;
            }
            ("v_addc_co_u32", [dst, sdst, a, b, cin]) => {
                let d = reg(dst, V, 1)?;
                let carry_in = self.read_sgpr64(cin)?;
                let mut carry = 0u64;
                for lane in self.active() {
                    let c = (carry_in >> lane) & 1;
                    let sum = u64::from(self.value(a, lane)?) + u64::from(self.value(b, lane)?) + c;
                    if sum >> 32 != 0 {
                        carry |= 1u64 << lane;
                    }
                    self.v[d][lane].write(Word::Ready(sum as u32))?;
                }
                self.write_sgpr64(sdst, carry)?;
            }
            ("v_cvt_f32_u32" | "v_cvt_f32_i32", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let raw = self.value(a, lane)?;
                    let x = if op == "v_cvt_f32_u32" {
                        f64::from(raw)
                    } else {
                        f64::from(raw as i32)
                    };
                    let raw = self.fp.round_sum(x as f32, x, 0.0);
                    let bits = self.fp.apply_f32_out_mods(raw, omod_scale, do_clamp);
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            ("v_ffbl_b32", [dst, a]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.value(a, lane)?;
                    let res = if x == 0 { u32::MAX } else { x.trailing_zeros() };
                    self.v[d][lane].write(Word::Ready(res))?;
                }
            }
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                let is_hi = op == "v_mbcnt_hi_u32_b32";
                for lane in self.active() {
                    let m = self.value(a, lane)?;
                    let acc = self.value(b, lane)?;
                    let count = if is_hi {
                        if lane < 32 {
                            0
                        } else {
                            let mask = (1u32 << (lane - 32)) - 1;
                            (m & mask).count_ones()
                        }
                    } else if lane < 32 {
                        let mask = (1u32 << lane) - 1;
                        (m & mask).count_ones()
                    } else {
                        m.count_ones()
                    };
                    self.v[d][lane].write(Word::Ready(acc.wrapping_add(count)))?;
                }
            }
            ("v_fma_f32" | "v_max3_f32" | "v_min3_f32" | "v_med3_f32", [dst, _, _, _]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let z = self.f32_src(i, 3, lane)?;
                    let bits = match op {
                        "v_fma_f32" => self.fp.f32_fma(x, y, z),
                        "v_max3_f32" => {
                            let m = f32::from_bits(self.fp.f32_minmax(x, y, true));
                            self.fp.f32_minmax(m, z, true)
                        }
                        "v_min3_f32" => {
                            let m = f32::from_bits(self.fp.f32_minmax(x, y, false));
                            self.fp.f32_minmax(m, z, false)
                        }
                        _ => {
                            // med3(x, y, z) = max(min(max(x, y), z), min(x, y))
                            let hi_xy = f32::from_bits(self.fp.f32_minmax(x, y, true));
                            let lo_xy = f32::from_bits(self.fp.f32_minmax(x, y, false));
                            let t = f32::from_bits(self.fp.f32_minmax(hi_xy, z, false));
                            self.fp.f32_minmax(t, lo_xy, true)
                        }
                    };
                    let bits = self.fp.apply_f32_out_mods(bits, omod_scale, do_clamp);
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            ("v_fmac_f32", [dst, _, _]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let z = self.fp.input(f32::from_bits(self.v[d][lane].read()?));
                    let bits =
                        self.fp
                            .apply_f32_out_mods(self.fp.f32_fma(x, y, z), omod_scale, do_clamp);
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            ("v_add_f32", [dst, a, b]) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let ap = self.value_or_poison(a, lane)?;
                    let bp = self.value_or_poison(b, lane)?;
                    let next = match (ap, bp) {
                        (Err(byte), _) | (_, Err(byte)) => Word::Unpublished(byte),
                        (Ok(ab), Ok(bb)) => {
                            let mut x = self.fp.input(f32::from_bits(ab));
                            if i.op_abs & (1 << 1) != 0 {
                                x = x.abs();
                            }
                            if i.op_neg & (1 << 1) != 0 {
                                x = -x;
                            }
                            let mut y = self.fp.input(f32::from_bits(bb));
                            if i.op_abs & (1 << 2) != 0 {
                                y = y.abs();
                            }
                            if i.op_neg & (1 << 2) != 0 {
                                y = -y;
                            }
                            let bits = self.fp.apply_f32_out_mods(
                                self.fp.add(x, y, false),
                                omod_scale,
                                do_clamp,
                            );
                            Word::Ready(bits)
                        }
                    };
                    self.v[d][lane].write(next)?;
                }
            }
            (
                "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_max_f32" | "v_min_f32",
                [dst, _, _],
            ) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let x = self.f32_src(i, 1, lane)?;
                    let y = self.f32_src(i, 2, lane)?;
                    let bits = match op {
                        "v_sub_f32" => self.fp.add(x, y, true),
                        "v_subrev_f32" => self.fp.add(y, x, true),
                        "v_mul_f32" => self.fp.multiply(x, y),
                        "v_max_f32" => self.fp.f32_minmax(x, y, true),
                        _ => self.fp.f32_minmax(x, y, false),
                    };
                    let bits = self.fp.apply_f32_out_mods(bits, omod_scale, do_clamp);
                    self.v[d][lane].write(Word::Ready(bits))?;
                }
            }
            (
                "v_add_u32" | "v_lshlrev_b32" | "v_xor_b32" | "v_or_b32" | "v_mul_u32_u24"
                | "v_sub_u32" | "v_subrev_u32" | "v_and_b32" | "v_lshrrev_b32" | "v_ashrrev_i32"
                | "v_mul_i32_i24" | "v_mul_lo_u32" | "v_mul_hi_u32",
                [dst, a, b],
            ) => {
                let d = reg(dst, V, 1)?;
                for lane in self.active() {
                    let (a, b) = (self.value(a, lane)?, self.value(b, lane)?);
                    let x = match op {
                        "v_add_u32" => a.wrapping_add(b),
                        "v_sub_u32" => a.wrapping_sub(b),
                        "v_subrev_u32" => b.wrapping_sub(a),
                        "v_mul_u32_u24" => (a & 0xffffff).wrapping_mul(b & 0xffffff),
                        "v_lshlrev_b32" => b.wrapping_shl(a),
                        "v_xor_b32" => a ^ b,
                        "v_or_b32" => a | b,
                        "v_and_b32" => a & b,
                        "v_lshrrev_b32" => b.wrapping_shr(a),
                        "v_ashrrev_i32" => ((b as i32).wrapping_shr(a)) as u32,
                        "v_mul_lo_u32" => a.wrapping_mul(b),
                        "v_mul_hi_u32" => ((u64::from(a) * u64::from(b)) >> 32) as u32,
                        _ => {
                            let signed = |v: u32| ((v << 8) as i32) >> 8;
                            signed(a).wrapping_mul(signed(b)) as u32
                        }
                    };
                    self.v[d][lane].write(Word::Ready(x))?;
                }
            }
            _ => return Err("unsupported instruction or operands".into()),
        }
        Ok(())
    }
}
