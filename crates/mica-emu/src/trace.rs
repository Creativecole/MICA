//! Counts follow the phase model in mica.layout.analyze_lds_banks.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Select one wave and a register lane. Statistics still cover the entire launch.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceConfig {
    pub(crate) group: (u32, u32),
    #[serde(default)]
    pub(crate) group_z: u32,
    pub(crate) wave: usize,
    pub(crate) lane: usize,
    pub(crate) limit: usize,
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}

#[derive(Default, Serialize)]
pub(crate) struct Trace {
    pub events: Vec<Event>,
    pub truncated: bool,
}

#[derive(Default, Serialize)]
pub(crate) struct Event {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hazard: Option<(&'static str, u32)>,
    pub group: (u32, u32),
    #[serde(skip_serializing_if = "is_zero")]
    pub group_z: u32,
    pub wave: usize,
    pub lane: usize,
    pub pc: usize,
    pub next_pc: Option<usize>,
    pub instruction: String,
    pub exec: String,
    pub vcc: Option<String>,
    pub scc: Option<bool>,
    pub vm_pending: usize,
    pub changes: BTreeMap<String, (&'static str, u32)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub global: Option<Global>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lds: Option<Access>,
}

#[derive(Serialize)]
pub(crate) struct Global {
    pub buffer: u64,
    pub byte_offset: u64,
    pub suppressed: bool,
}

#[derive(Serialize)]
pub(crate) struct Access {
    byte_offsets: Vec<Option<u32>>,
    access_bytes: usize,
    phase_ways: Vec<usize>,
}

#[derive(Default, Serialize)]
struct Counts {
    issues: u64,
    phases: u64,
    conflicted_phases: u64,
    max_way_conflict: usize,
    ways: BTreeMap<usize, u64>,
}

#[derive(Default, Serialize)]
struct Site {
    mnemonic: String,
    #[serde(flatten)]
    counts: Counts,
}

#[derive(Clone)]
pub(crate) struct HotCounts {
    issues: u64,
    phases: u64,
    conflicted_phases: u64,
    max_way_conflict: usize,
    ways: [u64; 65],
}

impl Default for HotCounts {
    fn default() -> Self {
        Self {
            issues: 0,
            phases: 0,
            conflicted_phases: 0,
            max_way_conflict: 0,
            ways: [0u64; 65],
        }
    }
}

impl HotCounts {
    #[inline]
    fn add(&mut self, ways: &[usize]) {
        self.issues += 1;
        for &n in ways {
            if n == 0 {
                continue;
            }
            self.phases += 1;
            self.conflicted_phases += u64::from(n > 1);
            if n > self.max_way_conflict {
                self.max_way_conflict = n;
            }
            if n < self.ways.len() {
                self.ways[n] += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.issues += other.issues;
        self.phases += other.phases;
        self.conflicted_phases += other.conflicted_phases;
        if other.max_way_conflict > self.max_way_conflict {
            self.max_way_conflict = other.max_way_conflict;
        }
        for (dst, src) in self.ways.iter_mut().zip(&other.ways) {
            *dst += *src;
        }
    }

    fn to_counts(&self) -> Counts {
        let mut ways = BTreeMap::new();
        for (n, &cnt) in self.ways.iter().enumerate() {
            if cnt > 0 {
                ways.insert(n, cnt);
            }
        }
        Counts {
            issues: self.issues,
            phases: self.phases,
            conflicted_phases: self.conflicted_phases,
            max_way_conflict: self.max_way_conflict,
            ways,
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct HotSite {
    pc: usize,
    mnemonic: &'static str,
    counts: HotCounts,
}

#[derive(Default, Serialize)]
pub(crate) struct Banks {
    pub banks: usize,
    #[serde(flatten)]
    totals: Counts,
    by_pc: BTreeMap<usize, Site>,
    #[serde(skip)]
    hot_totals: HotCounts,
    #[serde(skip)]
    by_pc_hot: Vec<Option<HotSite>>,
}

impl Banks {
    pub(crate) fn init_hot(&mut self, num_instrs: usize) {
        self.by_pc_hot = vec![None; num_instrs];
    }

    pub(crate) fn merge_hot(&mut self, other: &Self) {
        self.hot_totals.merge(&other.hot_totals);
        if self.by_pc_hot.len() < other.by_pc_hot.len() {
            self.by_pc_hot.resize(other.by_pc_hot.len(), None);
        }
        for (dst, src) in self.by_pc_hot.iter_mut().zip(&other.by_pc_hot) {
            if let Some(s) = src {
                match dst {
                    Some(d) => d.counts.merge(&s.counts),
                    None => *dst = Some(s.clone()),
                }
            }
        }
    }

    pub(crate) fn finalize(&mut self) {
        if self.hot_totals.issues == 0 && self.by_pc_hot.is_empty() {
            return;
        }
        self.totals = self.hot_totals.to_counts();
        self.by_pc.clear();
        for site in self.by_pc_hot.iter().flatten() {
            self.by_pc.insert(
                site.pc,
                Site {
                    mnemonic: site.mnemonic.to_owned(),
                    counts: site.counts.to_counts(),
                },
            );
        }
    }
}

// Sorting dwords makes broadcasts adjacent. Each phase touches at most 64 dwords.
#[inline]
fn phases_stack(offsets: &[u32], width: usize, banks: usize, mask: u64) -> ([usize; 16], usize) {
    let chunk_len = banks / width;
    let mut out = [0usize; 16];
    let mut phase_count = 0usize;
    for (phase, chunk) in offsets.chunks(chunk_len).enumerate() {
        let mut words = [0u32; 64];
        let mut n = 0;
        let base_lane = phase * chunk_len;
        for (lane, &addr) in chunk.iter().enumerate() {
            if mask & (1u64 << (base_lane + lane)) == 0 {
                continue;
            }
            let w0 = addr / 4;
            for j in 0..width {
                words[n] = w0 + j as u32;
                n += 1;
            }
        }
        let used = &mut words[..n];
        used.sort_unstable();
        let mut counts = [0u8; 64];
        let mut worst = 0usize;
        let mut prev = u32::MAX;
        for (i, &word) in used.iter().enumerate() {
            if i > 0 && word == prev {
                continue;
            }
            prev = word;
            let bank = (word as usize) % banks;
            counts[bank] += 1;
            let c = usize::from(counts[bank]);
            if c > worst {
                worst = c;
            }
        }
        out[phase_count] = worst;
        phase_count += 1;
    }
    (out, phase_count)
}

#[cfg(test)]
fn phases(offsets: &[u32], width: usize, banks: usize, mask: u64) -> Vec<usize> {
    let (arr, len) = phases_stack(offsets, width, banks, mask);
    arr[..len].to_vec()
}

fn static_lds_name(op: &str) -> &'static str {
    match op {
        "ds_read_b32" => "ds_read_b32",
        "ds_read_b64" => "ds_read_b64",
        "ds_read_b96" => "ds_read_b96",
        "ds_read_b128" => "ds_read_b128",
        "ds_read_u8" | "ds_read_i8" | "ds_read_u8_d16" | "ds_read_u8_d16_hi" | "ds_read_i8_d16"
        | "ds_read_i8_d16_hi" => "ds_read_b8",
        "ds_read_u16" | "ds_read_i16" | "ds_read_u16_d16" | "ds_read_u16_d16_hi" => "ds_read_b16",
        "ds_write_b32" => "ds_write_b32",
        "ds_write_b64" => "ds_write_b64",
        "ds_write_b96" => "ds_write_b96",
        "ds_write_b128" => "ds_write_b128",
        "ds_write_b8" | "ds_write_b8_d16_hi" => "ds_write_b8",
        "ds_write_b16" | "ds_write_b16_d16_hi" => "ds_write_b16",
        "ds_read2_b32" => "ds_read2_b32",
        "ds_read2_b64" => "ds_read2_b64",
        "ds_write2_b32" => "ds_write2_b32",
        "ds_write2_b64" => "ds_write2_b64",
        "ds_read2st64_b32" => "ds_read2st64_b32",
        "ds_read2st64_b64" => "ds_read2st64_b64",
        "ds_write2st64_b32" => "ds_write2st64_b32",
        "ds_write2st64_b64" => "ds_write2st64_b64",
        "ds_add_u32" => "ds_add_u32",
        "ds_add_f32" => "ds_add_f32",
        "ds_min_f32" => "ds_min_f32",
        "ds_max_f32" => "ds_max_f32",
        "ds_add_u64" => "ds_add_u64",
        "ds_add_f64" => "ds_add_f64",
        "ds_min_i32" | "ds_min_u32" | "ds_max_i32" | "ds_max_u32" => "ds_minmax_i32",
        "ds_cmpst_b32" | "ds_cmpst_rtn_b32" | "ds_cmpst_b64" | "ds_cmpst_rtn_b64" => "ds_cmpst",
        "buffer_load_dword_lds" => "buffer_load_dword_lds",
        _ if op.starts_with("ds_") => "ds_atomic_or_other",
        _ => "ds_other",
    }
}

impl super::Report {
    pub(crate) fn event(&mut self) -> Option<&mut Event> {
        if self.recording {
            self.trace.as_mut()?.events.last_mut()
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn record_lds(&mut self, op: &str, offsets: &[u32], width: usize, mask: u64) {
        let (ways_arr, ways_len) = phases_stack(offsets, width, self.lds.banks, mask);
        let ways = &ways_arr[..ways_len];
        self.lds.hot_totals.add(ways);
        if let Some(slot) = self.lds.by_pc_hot.get_mut(self.pc_idx) {
            let site = slot.get_or_insert_with(|| HotSite {
                pc: self.pc,
                mnemonic: static_lds_name(op),
                counts: HotCounts::default(),
            });
            site.counts.add(ways);
        }
        if let Some(event) = self.event() {
            event.lds = Some(Access {
                byte_offsets: offsets
                    .iter()
                    .enumerate()
                    .map(|(lane, &addr)| (mask & (1 << lane) != 0).then_some(addr))
                    .collect(),
                access_bytes: width * 4,
                phase_ways: ways.to_vec(),
            });
        }
    }

    #[inline]
    pub(crate) fn record_lds2(
        &mut self,
        op: &str,
        offsets0: &[u32],
        offsets1: &[u32],
        width: usize,
        mask: u64,
    ) {
        // Combine slot 0 and slot 1 into per-phase bank-conflict counts and a single issue entry.
        let n = offsets0.len().min(offsets1.len());
        let banks = self.lds.banks;
        let mut ways_arr = [0usize; 4];
        let mut ways_len = 0usize;
        for chunk in (0..n).step_by(banks) {
            let end = (chunk + banks).min(n);
            let mut words = [0u32; 256];
            let mut wn = 0usize;
            for lane in chunk..end {
                if mask & (1u64 << lane) == 0 {
                    continue;
                }
                let b0 = offsets0[lane] / 4;
                let b1 = offsets1[lane] / 4;
                for w in 0..width {
                    words[wn] = b0.wrapping_add(w as u32);
                    wn += 1;
                }
                for w in 0..width {
                    words[wn] = b1.wrapping_add(w as u32);
                    wn += 1;
                }
            }
            let used = &mut words[..wn];
            used.sort_unstable();
            let mut counts = [0u8; 64];
            let mut worst = 0usize;
            let mut prev = u32::MAX;
            for (i, &word) in used.iter().enumerate() {
                if i > 0 && word == prev {
                    continue;
                }
                prev = word;
                let bank = (word as usize) % banks;
                counts[bank] += 1;
                let c = usize::from(counts[bank]);
                if c > worst {
                    worst = c;
                }
            }
            ways_arr[ways_len] = worst;
            ways_len += 1;
        }
        let combined_ways = &ways_arr[..ways_len];
        self.lds.hot_totals.add(combined_ways);
        if let Some(slot) = self.lds.by_pc_hot.get_mut(self.pc_idx) {
            let site = slot.get_or_insert_with(|| HotSite {
                pc: self.pc,
                mnemonic: static_lds_name(op),
                counts: HotCounts::default(),
            });
            site.counts.add(combined_ways);
        }
        if let Some(event) = self.event() {
            event.lds = Some(Access {
                byte_offsets: offsets0[..n]
                    .iter()
                    .enumerate()
                    .map(|(lane, &addr)| (mask & (1 << lane) != 0).then_some(addr))
                    .collect(),
                access_bytes: width * 8,
                phase_ways: combined_ways.to_vec(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broadcast_stride_and_partial_wave() {
        assert_eq!(phases(&[8; 64], 1, 32, u64::MAX), [1, 1]);
        assert_eq!(phases(&[0; 64], 1, 32, 1 << 63), [0, 1]);
        let stride: Vec<_> = (0..64).map(|i| 128 * i).collect();
        assert_eq!(phases(&stride, 2, 32, u64::MAX), [16; 4]);
        assert_eq!(phases(&stride, 2, 64, u64::MAX), [16; 2]);
        assert_eq!(phases(&stride[..33], 1, 32, u64::MAX), [32, 1]);
    }
}
