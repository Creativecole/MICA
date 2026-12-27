//! Wave64 LDS arbitration. Geometry follows TileCert 6dfdb31, AmdLdsModel.lean.
//! Equal dwords coalesce for counter purposes. This does not establish race freedom.
use crate::Target;

/// Arbitration parameters for a single offset of an LDS instruction.
#[derive(Clone, Copy, Debug)]
pub struct LdsGeometry {
    /// Effective bank count on the selected port.
    banks: usize,
    /// Number of lanes grouped into one phase.
    lanes: usize,
    /// Service cycles before conflicts incur excess latency.
    baseline: usize,
    words: usize,
    quad_read: bool,
}

impl LdsGeometry {
    /// Effective bank count for one phase.
    pub fn banks(self) -> usize {
        self.banks
    }

    /// Service cycles without a conflict.
    pub fn baseline(self) -> usize {
        self.baseline
    }

    /// Phase slots in an entire wave, including inactive slots.
    pub fn phase_count(self) -> usize {
        64usize.div_ceil(self.lanes)
    }

    /// A dual-offset instruction makes two independent requests on the narrow port.
    pub fn new(physical_banks: usize, op: &str, words: usize) -> Self {
        let words = words.clamp(1, 4);
        // Retain the contiguous estimate for DMA and atomics outside the DS calibration.
        if !op.starts_with("ds_read") && !op.starts_with("ds_write") {
            let banks = if physical_banks == 64 { 64 } else { 32 };
            return Self {
                banks,
                lanes: banks / words,
                baseline: 1,
                words,
                quad_read: false,
            };
        }
        let read = op.starts_with("ds_read") && !op.starts_with("ds_read2");
        let wide = physical_banks == 64 && read && words > 1;
        let lanes = match (wide, words) {
            (_, 1) | (true, 2 | 3) => 32,
            (false, 2) | (true, 4) => 16,
            _ => 8,
        };
        Self {
            banks: if wide { 64 } else { 32 },
            lanes,
            baseline: if wide && words == 3 { 2 } else { 1 },
            words,
            quad_read: read && words == 4,
        }
    }

    fn lane(self, phase: usize, slot: usize) -> usize {
        if !self.quad_read {
            return phase * self.lanes + slot;
        }
        // B128 reads group quads by parity on CDNA4 and pair q with q XOR 5 on CDNA3.
        let quad = if self.banks == 64 {
            (phase / 2) * 8 + [[0, 3, 5, 6], [1, 2, 4, 7]][phase % 2][slot / 4]
        } else {
            (phase / 4) * 8 + ((phase % 4) ^ ((slot / 4) * 5))
        };
        quad * 4 + slot % 4
    }

    /// Zero denotes an inactive phase. Active phases report one plus excess cycles.
    pub fn phases(self, offsets: &[u32], mask: u64) -> [usize; 8] {
        let mut ways = [0; 8];
        for (phase, way) in ways.iter_mut().enumerate().take(self.phase_count()) {
            let mut words = [0u32; 96];
            let mut n = 0;
            for slot in 0..self.lanes {
                let lane = self.lane(phase, slot);
                if lane >= 64 || lane >= offsets.len() || mask & (1 << lane) == 0 {
                    continue;
                }
                for j in 0..self.words {
                    words[n] = offsets[lane] / 4 + j as u32;
                    n += 1;
                }
            }
            if n == 0 {
                continue;
            }
            words[..n].sort_unstable();
            let mut counts = [0usize; 64];
            let mut peak = 0;
            for (i, &word) in words[..n].iter().enumerate() {
                if i == 0 || words[i - 1] != word {
                    let count = &mut counts[word as usize % self.banks];
                    *count += 1;
                    peak = peak.max(*count);
                }
            }
            *way = 1 + peak.saturating_sub(self.baseline);
        }
        ways
    }
}

/// Serializable phase counts for one Wave64 instruction.
#[derive(serde::Serialize)]
pub struct LdsAnalysis {
    banks: usize,
    phase_lanes: usize,
    baseline_cycles: usize,
    access_bytes: usize,
    phase_details: Vec<usize>,
}

/// Analyze one Wave64 request. Masked lanes keep their positions in each phase.
pub fn analyze(
    target: Target,
    op: &str,
    offsets: &[Option<u32>],
    second: Option<&[Option<u32>]>,
) -> Result<LdsAnalysis, String> {
    let dual = op.starts_with("ds_read2") || op.starts_with("ds_write2");
    let bytes: usize = match op {
        "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => 1,
        "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => 2,
        "ds_read_b32" | "ds_write_b32" | "ds_read2_b32" | "ds_write2_b32" | "ds_read2st64_b32"
        | "ds_write2st64_b32" => 4,
        "ds_read_b64" | "ds_write_b64" | "ds_read2_b64" | "ds_write2_b64" | "ds_read2st64_b64"
        | "ds_write2st64_b64" => 8,
        "ds_read_b64_tr_b16" | "ds_read_b64_tr_b8" | "ds_read_b64_tr_b4"
            if target == Target::Gfx950 =>
        {
            8
        }
        "ds_read_b96" | "ds_write_b96" => 12,
        "ds_read_b128" | "ds_write_b128" => 16,
        _ => return Err(format!("unsupported LDS instruction {op}")),
    };
    if dual != second.is_some()
        || offsets.is_empty()
        || offsets.len() > 64
        || second.is_some_and(|s| {
            s.len() != offsets.len()
                || s.iter()
                    .zip(offsets)
                    .any(|(a, b)| a.is_some() != b.is_some())
        })
    {
        return Err("expected 1..64 lanes and matching offsets and masks for dual requests".into());
    }
    let geometry = LdsGeometry::new(target.spec().lds_banks as usize, op, bytes.div_ceil(4));
    let mut phase_details = Vec::new();
    for request in std::iter::once(offsets).chain(second) {
        let mut addresses = [0; 64];
        let mut mask = 0;
        for (lane, &addr) in request.iter().enumerate() {
            if let Some(a) = addr {
                if a % (bytes.min(4) as u32) != 0 {
                    return Err("misaligned LDS address".into());
                }
                mask |= 1 << lane;
                addresses[lane] = a;
            }
        }
        phase_details
            .extend_from_slice(&geometry.phases(&addresses, mask)[..geometry.phase_count()]);
    }
    Ok(LdsAnalysis {
        banks: geometry.banks,
        phase_lanes: geometry.lanes,
        baseline_cycles: geometry.baseline,
        access_bytes: bytes,
        phase_details,
    })
}
