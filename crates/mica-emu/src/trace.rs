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

impl Counts {
    fn add(&mut self, ways: &[usize]) {
        self.issues += 1;
        for &n in ways {
            if n == 0 {
                continue;
            }
            self.phases += 1;
            self.conflicted_phases += u64::from(n > 1);
            self.max_way_conflict = self.max_way_conflict.max(n);
            *self.ways.entry(n).or_default() += 1;
        }
    }
}

#[derive(Default, Serialize)]
struct Site {
    mnemonic: String,
    #[serde(flatten)]
    counts: Counts,
}

#[derive(Default, Serialize)]
pub(crate) struct Banks {
    pub banks: usize,
    #[serde(flatten)]
    totals: Counts,
    by_pc: BTreeMap<usize, Site>,
}

// Sorting dwords makes broadcasts adjacent. Each phase touches at most 64 dwords.
fn phases(offsets: &[u32], width: usize, banks: usize, mask: u64) -> Vec<usize> {
    offsets
        .chunks(banks / width)
        .enumerate()
        .map(|(phase, chunk)| {
            let mut words = [0u32; 64];
            let mut n = 0;
            for (lane, &addr) in chunk.iter().enumerate() {
                if mask & (1 << (phase * (banks / width) + lane)) == 0 {
                    continue;
                }
                for j in 0..width {
                    words[n] = addr / 4 + j as u32;
                    n += 1;
                }
            }
            let used = &mut words[..n];
            used.sort_unstable();
            let mut counts = [0usize; 64];
            let mut worst = 0;
            for (i, &word) in used.iter().enumerate() {
                if i > 0 && word == used[i - 1] {
                    continue;
                }
                let bank = word as usize % banks;
                counts[bank] += 1;
                worst = worst.max(counts[bank]);
            }
            worst
        })
        .collect()
}

impl super::Report {
    pub(crate) fn event(&mut self) -> Option<&mut Event> {
        if self.recording {
            self.trace.as_mut()?.events.last_mut()
        } else {
            None
        }
    }

    pub(crate) fn record_lds(&mut self, op: &str, offsets: &[u32], width: usize, mask: u64) {
        let ways = phases(offsets, width, self.lds.banks, mask);
        self.lds.totals.add(&ways);
        let site = self.lds.by_pc.entry(self.pc).or_insert_with(|| Site {
            mnemonic: op.to_owned(),
            ..Site::default()
        });
        site.counts.add(&ways);
        if let Some(event) = self.event() {
            event.lds = Some(Access {
                byte_offsets: offsets
                    .iter()
                    .enumerate()
                    .map(|(lane, &addr)| (mask & (1 << lane) != 0).then_some(addr))
                    .collect(),
                access_bytes: width * 4,
                phase_ways: ways,
            });
        }
    }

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
        let mut combined_ways = Vec::new();
        for chunk in (0..n).step_by(self.lds.banks) {
            let end = (chunk + self.lds.banks).min(n);
            let mut words = Vec::with_capacity((end - chunk) * width * 2);
            for lane in chunk..end {
                if mask & (1u64 << lane) == 0 {
                    continue;
                }
                for &base in &[offsets0[lane], offsets1[lane]] {
                    for w in 0..width {
                        words.push(base.wrapping_add((w * 4) as u32) / 4);
                    }
                }
            }
            words.sort_unstable();
            let mut counts = [0usize; 64];
            let mut worst = 0;
            for (i, &word) in words.iter().enumerate() {
                if i > 0 && word == words[i - 1] {
                    continue;
                }
                let bank = word as usize % self.lds.banks;
                counts[bank] += 1;
                worst = worst.max(counts[bank]);
            }
            combined_ways.push(worst);
        }
        self.lds.totals.add(&combined_ways);
        let site = self.lds.by_pc.entry(self.pc).or_insert_with(|| Site {
            mnemonic: op.to_owned(),
            ..Site::default()
        });
        site.counts.add(&combined_ways);
        if let Some(event) = self.event() {
            event.lds = Some(Access {
                byte_offsets: offsets0[..n]
                    .iter()
                    .enumerate()
                    .map(|(lane, &addr)| (mask & (1 << lane) != 0).then_some(addr))
                    .collect(),
                access_bytes: width * 8,
                phase_ways: combined_ways,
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
