//! Functional Wave64 interpreter for MICA kernels.
//! Device addresses are virtual. No kernel can dereference a host pointer.

mod bytecode;
mod mem;
mod program;
mod runner;
mod trace;
mod wave;
pub use trace::TraceConfig;

use serde::Serialize;
use std::collections::BTreeMap;

pub(crate) const KERNARG: u64 = 1 << 32;
pub(crate) const DISPATCH_PTR: u64 = 0x0000_0000_8000_0000;
pub(crate) const SHARED_APERTURE_HI: u32 = 0x0001_0000;
pub(crate) const SHARED_APERTURE: u64 = (SHARED_APERTURE_HI as u64) << 32;
pub(crate) const PRIVATE_APERTURE_HI: u32 = 0x0002_0000;
pub(crate) const PRIVATE_APERTURE: u64 = (PRIVATE_APERTURE_HI as u64) << 32;

/// Dynamic counts across all waves. Memory counts are per lane.
#[derive(Default, Serialize)]
pub struct Report {
    lds: trace::Banks,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) trace: Option<trace::Trace>,
    #[serde(skip)]
    pub(crate) pc: usize,
    #[serde(skip)]
    pub(crate) pc_idx: usize,
    #[serde(skip)]
    pub(crate) recording: bool,
    #[serde(skip)]
    pub(crate) op_counts: Vec<u64>,
    /// Number of launched wavefronts, including partial waves.
    pub waves: u64,
    /// Completed workgroup barrier generations.
    pub barriers: u64,
    /// Instruction issue counts, one per wave.
    pub instructions: BTreeMap<String, u64>,
    /// Dword reads from global memory.
    pub loads: u64,
    /// Per-lane writes to global memory, including short stores.
    pub stores: u64,
    /// Lane accesses suppressed by buffer bounds.
    pub suppressed: u64,
}

impl Report {
    pub(crate) fn new_hot(lds_banks: usize, num_instrs: usize, num_mnems: usize) -> Self {
        let mut r = Self::default();
        r.lds.banks = lds_banks;
        r.lds.init_hot(num_instrs);
        r.op_counts = vec![0u64; num_mnems];
        r
    }

    pub(crate) fn merge_hot(&mut self, other: &Self) {
        self.waves += other.waves;
        self.barriers += other.barriers;
        self.loads += other.loads;
        self.stores += other.stores;
        self.suppressed += other.suppressed;
        if self.op_counts.len() < other.op_counts.len() {
            self.op_counts.resize(other.op_counts.len(), 0);
        }
        for (dst, src) in self.op_counts.iter_mut().zip(&other.op_counts) {
            *dst += *src;
        }
        self.lds.merge_hot(&other.lds);
    }

    pub(crate) fn finalize(&mut self, mnemonics: &[String]) {
        self.instructions.clear();
        for (id, &cnt) in self.op_counts.iter().enumerate() {
            if cnt > 0 {
                self.instructions.insert(mnemonics[id].clone(), cnt);
            }
        }
        self.lds.finalize();
    }
}

/// Run a native MICA image over a grid of 1-D workgroups.
/// Arguments are (is_pointer, buffer index or raw scalar bits).
pub fn emulate(
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: &[(bool, u32)],
    buffers: &mut [Vec<u8>],
) -> Result<Report, String> {
    emulate_with_trace(image, symbol, groups, args, buffers, None)
}

/// Execute with optional bounded instruction tracing.
pub fn emulate_with_trace(
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: &[(bool, u32)],
    buffers: &mut [Vec<u8>],
    config: Option<TraceConfig>,
) -> Result<Report, String> {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    runner::execute(image, symbol, groups, args, buffers, config, false, cpus)
}

/// Optionally replay the launch against private buffers in the opposite wave order.
/// Commit only if both memory schedules produce identical bytes.
pub fn emulate_checked(
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: &[(bool, u32)],
    buffers: &mut [Vec<u8>],
    config: Option<TraceConfig>,
    check_async: bool,
) -> Result<Report, String> {
    if !check_async {
        return emulate_with_trace(image, symbol, groups, args, buffers, config);
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let half_cpus = (cpus / 2).max(1);
    let mut baseline = buffers.to_vec();
    let mut alternate = baseline.clone();
    let (res_b, res_a) = std::thread::scope(|s| {
        let h_b = s.spawn(|| {
            runner::execute(
                image,
                symbol,
                groups,
                args,
                &mut baseline,
                config,
                false,
                half_cpus,
            )
        });
        let r_a = runner::execute(
            image,
            symbol,
            groups,
            args,
            &mut alternate,
            None,
            true,
            half_cpus,
        );
        let r_b = h_b.join().expect("baseline emulator thread panicked");
        (r_b, r_a)
    });
    let report = res_b?;
    res_a?;
    for (i, (a, b)) in baseline.iter().zip(alternate).enumerate() {
        if let Some(byte) = a.iter().zip(&b).position(|(x, y)| x != y) {
            return Err(format!("async replay differs at buffer {i} byte {byte}"));
        }
    }
    buffers.swap_with_slice(&mut baseline);
    Ok(report)
}
