//! CFG-based physical register pressure and CDNA3/4 occupancy estimation.

use mica_isa::{asm::RegFile as AsmRegFile, Target};
use serde::{Deserialize, Serialize};

use crate::{flow, rewrite::dep};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RegBits {
    s: [u64; 2],
    v: [u64; 4],
    a: [u64; 4],
}

impl RegBits {
    pub(crate) fn set(&mut self, file: AsmRegFile, idx: u16) {
        let i = usize::from(idx);
        match file {
            AsmRegFile::S if i < 128 => self.s[i / 64] |= 1u64 << (i % 64),
            AsmRegFile::V if i < 256 => self.v[i / 64] |= 1u64 << (i % 64),
            AsmRegFile::A if i < 256 => self.a[i / 64] |= 1u64 << (i % 64),
            _ => {}
        }
    }

    pub(crate) fn has(self, file: AsmRegFile, idx: u16) -> bool {
        let i = usize::from(idx);
        match file {
            AsmRegFile::S if i < 128 => (self.s[i / 64] & (1u64 << (i % 64))) != 0,
            AsmRegFile::V if i < 256 => (self.v[i / 64] & (1u64 << (i % 64))) != 0,
            AsmRegFile::A if i < 256 => (self.a[i / 64] & (1u64 << (i % 64))) != 0,
            _ => false,
        }
    }

    pub(crate) fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, b) in self.s.iter_mut().zip(&other.s) {
            let next = *a | *b;
            changed |= next != *a;
            *a = next;
        }
        for (a, b) in self.v.iter_mut().zip(&other.v) {
            let next = *a | *b;
            changed |= next != *a;
            *a = next;
        }
        for (a, b) in self.a.iter_mut().zip(&other.a) {
            let next = *a | *b;
            changed |= next != *a;
            *a = next;
        }
        changed
    }

    pub(crate) fn transfer(def: &Self, use_: &Self, live_out: &Self) -> Self {
        let mut out = *use_;
        for i in 0..2 {
            out.s[i] |= live_out.s[i] & !def.s[i];
        }
        for i in 0..4 {
            out.v[i] |= live_out.v[i] & !def.v[i];
            out.a[i] |= live_out.a[i] & !def.a[i];
        }
        out
    }

    fn count_s(self) -> usize {
        self.s.iter().map(|w| w.count_ones() as usize).sum()
    }

    fn count_v(self) -> usize {
        self.v.iter().map(|w| w.count_ones() as usize).sum()
    }

    fn count_a(self) -> usize {
        self.a.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Physical register pressure and occupancy estimate for a decoded kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterPressureReport {
    /// Peak simultaneously live VGPRs across reachable instructions.
    pub peak_live_vgprs: usize,
    /// Peak simultaneously live AGPRs across reachable instructions.
    pub peak_live_agprs: usize,
    /// Peak simultaneously live SGPRs across reachable instructions.
    pub peak_live_sgprs: usize,
    /// Instruction index attaining `peak_live_vgprs`.
    pub peak_vgpr_instr: usize,
    /// Highest referenced VGPR index + 1 (0 if unused).
    pub max_vgpr_index: usize,
    /// Highest referenced AGPR index + 1 (0 if unused).
    pub max_agpr_index: usize,
    /// Highest referenced SGPR index + 1 (0 if unused).
    pub max_sgpr_index: usize,
    /// Allocated unified VGPR+AGPR count from the ELF kernel descriptor.
    pub allocated_unified_vgprs: Option<u32>,
    /// Architected VGPR split (`accum_offset`) from the ELF kernel descriptor.
    pub vgpr_split: Option<u32>,
    /// Architected AGPR count from the ELF kernel descriptor.
    pub agpr_count: Option<u32>,
    /// Allocated SGPR count from the ELF kernel descriptor.
    pub allocated_sgprs: Option<u32>,
    /// Static LDS bytes per workgroup from the ELF kernel descriptor.
    pub lds_bytes: Option<u32>,
    /// Estimated maximum resident waves per SIMD (1..=8 on CDNA3/4).
    pub estimated_waves_per_simd: u32,
    /// Limiting hardware resource (`"vgpr"`, `"sgpr"`, `"lds"`, or `"wave_limit"`).
    pub occupancy_limiter: String,
}

fn round_up(val: u32, granule: u32) -> u32 {
    if val == 0 {
        0
    } else {
        val.div_ceil(granule) * granule
    }
}

fn estimate_occupancy(
    target: Target,
    unified_vgprs: u32,
    sgprs: u32,
    lds_bytes: u32,
    wgsize: Option<u32>,
) -> (u32, String) {
    let spec = target.spec();
    let wave_cap = spec.max_waves_per_simd;
    let vgpr_cap = spec
        .unified_vgpr_per_simd
        .checked_div(round_up(unified_vgprs, spec.vgpr_granule))
        .map_or(wave_cap, |v| v.min(wave_cap));
    let sgpr_cap = 800u32
        .checked_div(round_up(sgprs, spec.sgpr_granule))
        .map_or(wave_cap, |v| v.min(wave_cap));
    let lds_cap = if lds_bytes == 0 {
        wave_cap
    } else {
        let alloc_lds = round_up(lds_bytes, 512);
        spec.lds_bytes_per_cu
            .checked_div(alloc_lds)
            .map_or(0, |wg_per_cu| {
                let waves_per_wg = wgsize.unwrap_or(256).div_ceil(spec.wave_size).max(1);
                let active_waves = wg_per_cu * waves_per_wg;
                if active_waves == 0 {
                    0
                } else {
                    (active_waves / spec.simds_per_cu).max(1).min(wave_cap)
                }
            })
    };
    let best = vgpr_cap.min(sgpr_cap).min(lds_cap).min(wave_cap);
    let limiter = if best == wave_cap {
        "wave_limit"
    } else if vgpr_cap == best {
        "vgpr"
    } else if sgpr_cap == best {
        "sgpr"
    } else {
        "lds"
    };
    (best, limiter.to_owned())
}

/// Computes backward CFG liveness pressure and an occupancy estimate from AMDGCN assembly.
pub fn analyze_register_pressure(
    asm_text: &str,
    target: Target,
) -> Result<RegisterPressureReport, String> {
    let f = flow::flow(asm_text)?;
    Ok(analyze_register_pressure_flow(&f, target))
}

/// Backward liveness result plus per-instruction `live_out` for fast $O(|R|)$ local pressure checks.
pub(crate) struct FlowLiveness {
    pub(crate) report: RegisterPressureReport,
    pub(crate) instr_live_out: Vec<RegBits>,
}

/// Checks whether permuting a straight-line dependency-preserving region keeps peak live
/// VGPR/SGPR within `(max_vgprs, max_sgprs)` in $O(|R|)$ without rebuilding the CFG.
pub(crate) fn region_peak_within(
    live_out_after: RegBits,
    rws: &[dep::FullRw],
    order: &[usize],
    max_vgprs: usize,
    max_sgprs: usize,
) -> bool {
    let mut live_out = live_out_after;
    for &orig_idx in order.iter().rev() {
        let rw = &rws[orig_idx];
        let (def, use_) = reg_sets(rw);
        let live_in = RegBits::transfer(&def, &use_, &live_out);
        let mut live_at = live_in;
        live_at.union_with(&def);
        if live_at.count_v() > max_vgprs || live_at.count_s() > max_sgprs {
            return false;
        }
        live_out = live_in;
    }
    true
}

/// Computes backward CFG liveness pressure directly from an already-constructed `Flow`.
pub(crate) fn analyze_register_pressure_flow(
    f: &flow::Flow,
    target: Target,
) -> RegisterPressureReport {
    analyze_flow_liveness(f, target).report
}

/// Computes block-level backward CFG liveness pressure and retains per-instruction `live_out`.
pub(crate) fn analyze_flow_liveness(f: &flow::Flow, target: Target) -> FlowLiveness {
    let n = f.instrs.len();
    let mut defs = vec![RegBits::default(); n];
    let mut uses = vec![RegBits::default(); n];
    let mut max_v = 0usize;
    let mut max_a = 0usize;
    let mut max_s = 0usize;

    for (i, ins) in f.instrs.iter().enumerate() {
        let rw = dep::full_rw(ins);
        for r in &rw.writes {
            defs[i].set(r.file, r.idx);
            match r.file {
                AsmRegFile::V => max_v = max_v.max(usize::from(r.idx) + 1),
                AsmRegFile::A => max_a = max_a.max(usize::from(r.idx) + 1),
                AsmRegFile::S => max_s = max_s.max(usize::from(r.idx) + 1),
            }
        }
        for r in &rw.reads {
            uses[i].set(r.file, r.idx);
            match r.file {
                AsmRegFile::V => max_v = max_v.max(usize::from(r.idx) + 1),
                AsmRegFile::A => max_a = max_a.max(usize::from(r.idx) + 1),
                AsmRegFile::S => max_s = max_s.max(usize::from(r.idx) + 1),
            }
        }
    }

    let bcfg = f.block_cfg();
    let nb = bcfg.blocks.len();
    let mut b_use = vec![RegBits::default(); nb];
    let mut b_def = vec![RegBits::default(); nb];
    for (bid, block) in bcfg.blocks.iter().enumerate() {
        let mut u = RegBits::default();
        let mut d = RegBits::default();
        for i in (block.start..block.end).rev() {
            u = RegBits::transfer(&defs[i], &uses[i], &u);
            d.union_with(&defs[i]);
        }
        b_use[bid] = u;
        b_def[bid] = d;
    }

    let mut b_in = vec![RegBits::default(); nb];
    let mut b_out = vec![RegBits::default(); nb];
    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters <= nb.saturating_add(64) {
        changed = false;
        iters += 1;
        for &bid in bcfg.rpo.iter().rev() {
            let mut out = RegBits::default();
            for &succ in &bcfg.blocks[bid].succs {
                out.union_with(&b_in[succ]);
            }
            let next_in = RegBits::transfer(&b_def[bid], &b_use[bid], &out);
            if out != b_out[bid] || next_in != b_in[bid] {
                b_out[bid] = out;
                b_in[bid] = next_in;
                changed = true;
            }
        }
    }

    let mut instr_live_out = vec![RegBits::default(); n];
    let mut peak_v = 0usize;
    let mut peak_a = 0usize;
    let mut peak_s = 0usize;
    let mut peak_v_instr = 0usize;
    for &bid in &bcfg.rpo {
        let block = &bcfg.blocks[bid];
        let mut live_out = b_out[bid];
        for i in (block.start..block.end).rev() {
            instr_live_out[i] = live_out;
            let live_in = RegBits::transfer(&defs[i], &uses[i], &live_out);
            let mut live_at = live_in;
            live_at.union_with(&defs[i]);
            let v = live_at.count_v();
            if v > peak_v || (v == peak_v && v > 0 && i < peak_v_instr) {
                peak_v = v;
                peak_v_instr = i;
            }
            peak_a = peak_a.max(live_at.count_a());
            peak_s = peak_s.max(live_at.count_s());
            live_out = live_in;
        }
    }

    let spec = target.spec();
    let est_unified = round_up((max_v + max_a) as u32, spec.vgpr_granule);
    let est_sgprs = round_up(max_s as u32, spec.sgpr_granule);
    let (waves, limiter) = estimate_occupancy(target, est_unified, est_sgprs, 0, None);

    let report = RegisterPressureReport {
        peak_live_vgprs: peak_v,
        peak_live_agprs: peak_a,
        peak_live_sgprs: peak_s,
        peak_vgpr_instr: peak_v_instr,
        max_vgpr_index: max_v,
        max_agpr_index: max_a,
        max_sgpr_index: max_s,
        allocated_unified_vgprs: None,
        vgpr_split: None,
        agpr_count: None,
        allocated_sgprs: None,
        lds_bytes: None,
        estimated_waves_per_simd: waves,
        occupancy_limiter: limiter,
    };
    FlowLiveness {
        report,
        instr_live_out,
    }
}

/// Refines occupancy with allocated register counts and static LDS bytes from an ELF descriptor.
#[allow(clippy::too_many_arguments)]
pub fn enrich_occupancy(
    report: &mut RegisterPressureReport,
    target: Target,
    unified_vgprs: u32,
    vgpr_split: u32,
    agpr_count: u32,
    sgprs: u32,
    lds_bytes: u32,
    wgsize: Option<u32>,
) {
    report.allocated_unified_vgprs = Some(unified_vgprs);
    report.vgpr_split = Some(vgpr_split);
    report.agpr_count = Some(agpr_count);
    report.allocated_sgprs = Some(sgprs);
    report.lds_bytes = Some(lds_bytes);
    let (waves, limiter) = estimate_occupancy(target, unified_vgprs, sgprs, lds_bytes, wgsize);
    report.estimated_waves_per_simd = waves;
    report.occupancy_limiter = limiter;
}

fn reg_sets(rw: &dep::FullRw) -> (RegBits, RegBits) {
    let mut def = RegBits::default();
    let mut use_ = RegBits::default();
    for r in &rw.writes {
        def.set(r.file, r.idx);
    }
    for r in &rw.reads {
        use_.set(r.file, r.idx);
    }
    (def, use_)
}

// A legal permutation preserves live-in and live-out at the region boundaries.
pub(super) fn refresh_region(live: &mut [RegBits], rws: &[dep::FullRw], order: &[usize]) {
    let mut out = live[live.len() - 1];
    for (slot, &idx) in live.iter_mut().zip(order).rev() {
        *slot = out;
        let (def, uses) = reg_sets(&rws[idx]);
        out = RegBits::transfer(&def, &uses, &out);
    }
}
