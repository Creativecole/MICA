//! Multi-wavefront scoreboard and pipeline performance simulator for AMDGCN binaries.
//!
//! Models resident wavefront occupancy per SIMD, round-robin issue across 9 execution pipes,
//! register-level RAW/WAW scoreboards, `s_waitcnt` queue retirement, L2/HBM VMEM latency tiers,
//! barriers, `s_nop` wait states, and static LDS bank-conflict overhead. Absolute cycles are
//! uncalibrated until measured against physical MI300X/MI350X counters.

use std::collections::{HashMap, VecDeque};

use mica_isa::{
    asm::{ParsedOperand, RegFile as AsmRegFile},
    lookup_op, OpClass, Target,
};
use serde::{Deserialize, Serialize};

use crate::{
    flow,
    rewrite::{
        dep,
        latency::{op_profile, ExecPipe},
        lds::analyze_flow_lds_conflicts_with_ops,
        pressure::RegisterPressureReport,
    },
};

/// Configuration knobs for the uncalibrated multi-wavefront performance simulator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerfConfig {
    /// Maximum iterations executed per detected loop backedge per wave.
    pub loop_iters: u32,
    /// Optional override for resident wavefronts per SIMD (`1..=8`).
    pub waves_override: Option<u32>,
    /// Nominal latency (shader clocks) for an L2-hit VMEM load or DMA.
    pub vmem_l2_hit_cycles: u32,
    /// Nominal latency (shader clocks) for an HBM-miss VMEM load or DMA.
    pub vmem_hbm_miss_cycles: u32,
    /// Deterministic L2 hit-rate percentage (`0..=100`) across issued VMEM loads.
    pub vmem_hit_rate_pct: u8,
    /// Nominal latency for a read-only kernarg `s_load_*`.
    pub smem_kernarg_cycles: u32,
    /// Nominal latency for a non-kernarg scalar memory operation.
    pub smem_global_cycles: u32,
    /// Safety cap on simulated instructions issued per wavefront.
    pub max_steps_per_wave: usize,
}

impl Default for PerfConfig {
    fn default() -> Self {
        Self {
            loop_iters: 8,
            waves_override: None,
            vmem_l2_hit_cycles: 120,
            vmem_hbm_miss_cycles: 320,
            vmem_hit_rate_pct: 75,
            smem_kernarg_cycles: 40,
            smem_global_cycles: 120,
            max_steps_per_wave: 200_000,
        }
    }
}

/// Attributed stall cycles across all modeled hazard and memory classes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StallBreakdown {
    /// Cycles spent waiting on `vmcnt` thresholds.
    pub vmem_wait_cycles: u64,
    /// Cycles spent waiting on `lgkmcnt` thresholds.
    pub lgkm_wait_cycles: u64,
    /// Cycles spent waiting on VALU/SALU register RAW/WAW scoreboard readiness.
    pub valu_raw_cycles: u64,
    /// Cycles spent waiting on MFMA scoreboard readiness or MFMA pipe occupancy.
    pub mfma_stall_cycles: u64,
    /// Exposed delay from bank conflicts on an LGKM wait or a busy LDS pipe.
    pub lds_bank_conflict_cycles: u64,
    /// Cycles spent idling at `s_barrier` waiting for peer waves.
    pub barrier_wait_cycles: u64,
    /// Cycles spent retiring explicit `s_nop` wait states.
    pub nop_stall_cycles: u64,
    /// Cycles spent blocked on shared non-MFMA execution-pipe occupancy.
    pub pipe_contention_cycles: u64,
}

/// Aggregate busy issue cycles per modeled execution pipe.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipeUtilization {
    /// Vector ALU pipe busy cycles.
    pub valu_cycles: u64,
    /// Transcendental pipe busy cycles.
    pub trans_cycles: u64,
    /// Matrix FMA pipe busy cycles.
    pub mfma_cycles: u64,
    /// Scalar ALU pipe busy cycles.
    pub salu_cycles: u64,
    /// Vector memory pipe busy cycles.
    pub vmem_cycles: u64,
    /// LDS pipe busy cycles.
    pub lds_cycles: u64,
    /// Scalar memory pipe busy cycles.
    pub smem_cycles: u64,
    /// Branch/barrier pipe busy cycles.
    pub branch_cycles: u64,
}

impl PipeUtilization {
    fn add(&mut self, pipe: ExecPipe, cycles: u64) {
        match pipe {
            ExecPipe::Valu => self.valu_cycles += cycles,
            ExecPipe::Trans => self.trans_cycles += cycles,
            ExecPipe::Mfma => self.mfma_cycles += cycles,
            ExecPipe::Salu => self.salu_cycles += cycles,
            ExecPipe::Vmem => self.vmem_cycles += cycles,
            ExecPipe::Lds => self.lds_cycles += cycles,
            ExecPipe::Smem => self.smem_cycles += cycles,
            ExecPipe::Branch => self.branch_cycles += cycles,
            ExecPipe::Misc => {}
        }
    }
}

/// Why the scoreboard stopped, independent of any timeline recording cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Every resident wave reached the end of its modeled path.
    Completed,
    /// At least one wave still had work at its instruction limit.
    StepLimit,
    /// The scheduler could neither issue an instruction nor advance its clock.
    NoProgress,
}

/// Cycle and stall report emitted by the multi-wavefront SIMD performance simulator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CycleStallReport {
    /// Target architecture name (`"gfx942"` or `"gfx950"`).
    pub target: String,
    /// Always `false` until calibrated against physical hardware counters.
    pub calibrated_on_silicon: bool,
    /// Plain disclosure of simulation scope.
    pub model_note: String,
    /// Simulated resident wavefronts per SIMD (`1..=8`).
    pub waves_per_simd: u32,
    /// Resource limiting occupancy (`"vgpr"`, `"sgpr"`, `"lds"`, `"wave_limit"`, or `"override"`).
    pub occupancy_limiter: String,
    /// Loop backedge iteration bound used during simulation.
    pub loop_iters: u32,
    /// Only complete runs may participate in performance comparisons.
    pub completed: bool,
    /// Termination of the simulation itself.
    pub stop_reason: StopReason,
    /// Issued instructions per resident wave, including any partial last wave.
    pub steps_per_wave: Vec<usize>,
    /// Simulated shader clocks through the last issue on one SIMD, inclusive.
    pub total_cycles: u64,
    /// Cycles during which at least one wave issued an instruction.
    pub busy_cycles: u64,
    /// Cycles during which no resident wave was eligible to issue.
    pub stall_cycles: u64,
    /// Total instructions issued across all resident waves.
    pub issued_instructions: u64,
    /// Effective instructions issued per simulated clock per SIMD.
    pub ipc_per_simd: f64,
    /// Count of statically bank-conflicted DS instructions observed.
    pub lds_conflicted_ops: usize,
    /// Per-reason stall cycle attribution.
    pub stalls: StallBreakdown,
    /// Per-pipe busy issue cycle totals.
    pub pipes: PipeUtilization,
}

/// One simulated instruction issue recorded in a pipeline timeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineIssue {
    /// Shader clock at which the instruction issued.
    pub cycle: u64,
    /// Pipe occupancy duration in shader clocks (including LDS conflict penalty).
    pub duration: u64,
    /// Result completion latency in shader clocks.
    pub latency: u64,
    /// Resident wave index (`0..waves_per_simd`).
    pub wave: u8,
    /// Instruction index in the decoded flow.
    pub pc: usize,
    /// Execution pipe name (`"mfma"`, `"valu"`, `"vmem"`, `"lds"`, ...).
    pub pipe: String,
    /// Disassembled instruction text.
    pub instr: String,
    /// Extra LDS bank-conflict cycles attributed to this issue.
    pub lds_conflict_cycles: u64,
}

/// One contiguous SIMD-wide stall bubble recorded in a pipeline timeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineStall {
    /// Shader clock at which the stall bubble began.
    pub start: u64,
    /// Bubble width in shader clocks.
    pub duration: u64,
    /// Attributed stall reason matching [`StallBreakdown`] fields.
    pub reason: String,
}

/// Full cycle summary plus bounded per-instruction issue and stall-bubble timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CycleTimelineReport {
    /// Aggregate cycle, stall, and pipe utilization report.
    pub summary: CycleStallReport,
    /// Event cap applied to each of `issues` and `stalls`.
    pub max_events: usize,
    /// `true` when either `issues` or `stalls` reached `max_events`.
    pub truncated: bool,
    /// Per-instruction issue events in chronological order.
    pub issues: Vec<TimelineIssue>,
    /// Contiguous SIMD stall bubbles in chronological order.
    pub stalls: Vec<TimelineStall>,
}

fn pipe_name(pipe: ExecPipe) -> &'static str {
    match pipe {
        ExecPipe::Valu => "valu",
        ExecPipe::Trans => "trans",
        ExecPipe::Mfma => "mfma",
        ExecPipe::Salu => "salu",
        ExecPipe::Vmem => "vmem",
        ExecPipe::Lds => "lds",
        ExecPipe::Smem => "smem",
        ExecPipe::Branch => "branch",
        ExecPipe::Misc => "misc",
    }
}

struct TimelineSink {
    issues: Vec<TimelineIssue>,
    stalls: Vec<TimelineStall>,
    max_events: usize,
    truncated: bool,
}

impl TimelineSink {
    fn new(max_events: usize) -> Self {
        Self {
            issues: Vec::with_capacity(max_events.min(4096)),
            stalls: Vec::with_capacity(max_events.min(2048)),
            max_events,
            truncated: false,
        }
    }

    fn push_stall(&mut self, start: u64, duration: u64, reason: &'static str) {
        if duration == 0 {
            return;
        }
        if self.stalls.len() < self.max_events {
            self.stalls.push(TimelineStall {
                start,
                duration,
                reason: reason.to_owned(),
            });
        } else {
            self.truncated = true;
        }
    }

    fn record_stall(&mut self, start: u64, reason: StallReason, delta: u64) {
        match reason {
            StallReason::VmemWait => self.push_stall(start, delta, "vmem_wait"),
            StallReason::LgkmWait(lds_extra) => {
                let conflict = lds_extra.min(delta);
                let wait = delta - conflict;
                self.push_stall(start, wait, "lgkm_wait");
                self.push_stall(start + wait, conflict, "lds_bank_conflict");
            }
            StallReason::ValuRaw => self.push_stall(start, delta, "valu_raw"),
            StallReason::Mfma => self.push_stall(start, delta, "mfma_stall"),
            StallReason::Barrier => self.push_stall(start, delta, "barrier_wait"),
            StallReason::Nop => self.push_stall(start, delta, "nop_stall"),
            StallReason::PipeContention => self.push_stall(start, delta, "pipe_contention"),
            StallReason::LdsPipe(lds_extra) => {
                let conflict = lds_extra.min(delta);
                let base = delta - conflict;
                self.push_stall(start, base, "pipe_contention");
                self.push_stall(start + base, conflict, "lds_bank_conflict");
            }
        }
    }

    fn record_issue(&mut self, ev: TimelineIssue) {
        if self.issues.len() < self.max_events {
            self.issues.push(ev);
        } else {
            self.truncated = true;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StallReason {
    VmemWait,
    LgkmWait(u64),
    ValuRaw,
    Mfma,
    Barrier,
    Nop,
    PipeContention,
    LdsPipe(u64),
}

struct SimWave {
    pc: usize,
    ready: Option<(u64, StallReason)>,
    v_ready: [u64; 256],
    a_ready: [u64; 256],
    s_ready: [u64; 128],
    spec_ready: [u64; 4],
    v_mfma: [bool; 256],
    a_mfma: [bool; 256],
    vm_done: VecDeque<u64>,
    lgkm_done: VecDeque<(u64, u64)>,
    nop_until: u64,
    at_barrier: bool,
    halted: bool,
    backedge_counts: HashMap<usize, u32>,
    steps: usize,
    vmem_seq: u64,
}

impl SimWave {
    fn new(entry: usize) -> Self {
        Self {
            pc: entry,
            v_ready: [0; 256],
            a_ready: [0; 256],
            s_ready: [0; 128],
            spec_ready: [0; 4],
            v_mfma: [false; 256],
            a_mfma: [false; 256],
            vm_done: VecDeque::new(),
            lgkm_done: VecDeque::new(),
            nop_until: 0,
            ready: None,
            at_barrier: false,
            halted: false,
            backedge_counts: HashMap::new(),
            steps: 0,
            vmem_seq: 0,
        }
    }

    fn reg_ready(&self, file: AsmRegFile, idx: u16) -> (u64, bool) {
        let i = usize::from(idx);
        match file {
            AsmRegFile::V if i < 256 => (self.v_ready[i], self.v_mfma[i]),
            AsmRegFile::A if i < 256 => (self.a_ready[i], self.a_mfma[i]),
            AsmRegFile::S if i < 128 => (self.s_ready[i], false),
            _ => (0, false),
        }
    }

    fn set_reg_ready(&mut self, file: AsmRegFile, idx: u16, ready: u64, from_mfma: bool) {
        let i = usize::from(idx);
        match file {
            AsmRegFile::V if i < 256 => {
                self.v_ready[i] = ready;
                self.v_mfma[i] = from_mfma;
            }
            AsmRegFile::A if i < 256 => {
                self.a_ready[i] = ready;
                self.a_mfma[i] = from_mfma;
            }
            AsmRegFile::S if i < 128 => {
                self.s_ready[i] = ready;
            }
            _ => {}
        }
    }
}

struct PreInstr {
    class: Option<OpClass>,
    pipe: ExecPipe,
    issue_cycles: u64,
    result_latency: u64,
    rw: dep::FullRw,
    wait: Option<(Option<u8>, Option<u8>)>,
    nop_states: u64,
    lds_extra: u64,
    is_kernarg_sload: bool,
    is_branch: bool,
    is_uncond_branch: bool,
    is_endpgm: bool,
    branch_target: Option<usize>,
}

fn attribute_stall(stalls: &mut StallBreakdown, reason: StallReason, delta: u64) {
    match reason {
        StallReason::VmemWait => stalls.vmem_wait_cycles += delta,
        StallReason::LgkmWait(extra) | StallReason::LdsPipe(extra) => {
            let exposed = extra.min(delta);
            stalls.lds_bank_conflict_cycles += exposed;
            if matches!(reason, StallReason::LgkmWait(_)) {
                stalls.lgkm_wait_cycles += delta - exposed;
            } else {
                stalls.pipe_contention_cycles += delta - exposed;
            }
        }
        StallReason::ValuRaw => stalls.valu_raw_cycles += delta,
        StallReason::Mfma => stalls.mfma_stall_cycles += delta,
        StallReason::Barrier => stalls.barrier_wait_cycles += delta,
        StallReason::Nop => stalls.nop_stall_cycles += delta,
        StallReason::PipeContention => stalls.pipe_contention_cycles += delta,
    }
}

fn wave_ready(w: &SimWave, pi: &PreInstr, t: u64) -> (u64, StallReason) {
    let mut ready = t;
    let mut reason = StallReason::PipeContention;

    if w.nop_until > ready {
        ready = w.nop_until;
        reason = StallReason::Nop;
    }
    if let Some((vm, lgkm)) = pi.wait {
        if let Some(v) = vm {
            let need = usize::from(v);
            if w.vm_done.len() > need {
                let idx = w.vm_done.len() - need - 1;
                let done = w.vm_done.iter().take(idx + 1).copied().max().unwrap_or(0);
                if done > ready {
                    ready = done;
                    reason = StallReason::VmemWait;
                }
            }
        }
        if let Some(l) = lgkm {
            let need = usize::from(l);
            if w.lgkm_done.len() > need {
                let idx = w.lgkm_done.len() - need - 1;
                let (done, base) = w
                    .lgkm_done
                    .iter()
                    .take(idx + 1)
                    .fold((0u64, ready), |(done, base), &(time, extra)| {
                        (done.max(time), base.max(time - extra))
                    });
                if done > ready {
                    ready = done;
                    reason = StallReason::LgkmWait(done - base);
                }
            }
        }
    }

    let is_mfma_cur = pi.class == Some(OpClass::Mfma);
    for r in pi.rw.reads.iter().chain(&pi.rw.writes) {
        let (rt, from_mfma) = w.reg_ready(r.file, r.idx);
        if rt > ready {
            ready = rt;
            reason = if from_mfma || is_mfma_cur {
                StallReason::Mfma
            } else {
                StallReason::ValuRaw
            };
        }
    }
    let spec_mask = pi.rw.spec_reads | pi.rw.spec_writes;
    for bit in 0..4u8 {
        if (spec_mask & (1 << bit)) != 0 {
            let rt = w.spec_ready[usize::from(bit)];
            if rt > ready {
                ready = rt;
                reason = StallReason::ValuRaw;
            }
        }
    }

    (ready, reason)
}

fn next_ready(
    w: &mut SimWave,
    pi: &PreInstr,
    t: u64,
    pipe_free: &[u64; ExecPipe::PIPE_COUNT],
    lds_pipe_extra: u64,
) -> (u64, StallReason) {
    if w.at_barrier {
        return (u64::MAX, StallReason::Barrier);
    }
    // Only this wave can change its scoreboard. Other waves can still
    // reserve its pipe while it waits for the same instruction.
    let (due, mut reason) = w.ready.unwrap_or_else(|| wave_ready(w, pi, t));
    w.ready = Some((due, reason));
    let mut ready = t.max(due);
    if let StallReason::LgkmWait(extra) = reason {
        reason = StallReason::LgkmWait(extra.min(ready - t));
    }
    let pf = pipe_free[pi.pipe.index()];
    if pf > ready {
        reason = match pi.pipe {
            ExecPipe::Mfma => StallReason::Mfma,
            ExecPipe::Lds => StallReason::LdsPipe(lds_pipe_extra.min(pf - ready)),
            _ => StallReason::PipeContention,
        };
        ready = pf;
    }
    (ready, reason)
}

/// Simulates multi-wavefront execution using default config and inferred occupancy.
pub fn simulate_asm_perf(asm_text: &str, target: Target) -> Result<CycleStallReport, String> {
    PreparedKernel::new(asm_text, target)?.simulate(&PerfConfig::default())
}

/// Simulates multi-wavefront SIMD execution with ELF-enriched occupancy metadata.
pub fn simulate_asm_perf_with_pressure(
    asm_text: &str,
    target: Target,
    pressure: &RegisterPressureReport,
    cfg: &PerfConfig,
) -> Result<CycleStallReport, String> {
    if cfg.loop_iters == 0 {
        return Err("loop_iters must be positive".into());
    }
    let f = flow::flow(asm_text)?;
    Ok(simulate_flow_perf_with_pressure(&f, target, pressure, cfg))
}

/// Simulates multi-wavefront execution and captures a bounded issue/stall timeline.
pub fn simulate_asm_perf_timeline(
    asm_text: &str,
    target: Target,
    max_events: usize,
) -> Result<CycleTimelineReport, String> {
    PreparedKernel::new(asm_text, target)?.timeline(&PerfConfig::default(), max_events)
}

/// Simulates multi-wavefront SIMD execution with ELF pressure metadata and timeline recording.
pub fn simulate_asm_perf_timeline_with_pressure(
    asm_text: &str,
    target: Target,
    pressure: &RegisterPressureReport,
    cfg: &PerfConfig,
    max_events: usize,
) -> Result<CycleTimelineReport, String> {
    if cfg.loop_iters == 0 {
        return Err("loop_iters must be positive".into());
    }
    let f = flow::flow(asm_text)?;
    let (lds, per_op) = analyze_flow_lds_conflicts_with_ops(&f, target);
    let pre = prepare_instructions(&f, target, &per_op);
    Ok(record_timeline(
        &f,
        target,
        pressure,
        cfg,
        &pre,
        lds.conflicted_ops,
        max_events,
    ))
}

fn record_timeline(
    f: &flow::Flow,
    target: Target,
    pressure: &RegisterPressureReport,
    cfg: &PerfConfig,
    pre: &[PreInstr],
    conflicted_ops: usize,
    max_events: usize,
) -> CycleTimelineReport {
    let mut sink = TimelineSink::new(max_events);
    let summary = simulate_flow_perf_core(
        f,
        target,
        pressure,
        cfg,
        pre,
        conflicted_ops,
        Some(&mut sink),
    );
    CycleTimelineReport {
        summary,
        max_events,
        truncated: sink.truncated,
        issues: sink.issues,
        stalls: sink.stalls,
    }
}

/// Reusable static analysis for one kernel. Each simulation starts with fresh wave state.
pub struct PreparedKernel {
    f: flow::Flow,
    target: Target,
    pre: Vec<PreInstr>,
    /// Static metrics, with pressure available for ELF descriptor enrichment.
    pub metrics: super::metrics::StaticMetrics,
}

impl PreparedKernel {
    /// Build the CFG, liveness, LDS and issue model once across loop counts and timelines.
    pub fn new(asm: &str, target: Target) -> Result<Self, String> {
        let f = flow::flow(asm)?;
        let pressure = super::pressure::analyze_register_pressure_flow(&f, target);
        let (lds, per_op) = analyze_flow_lds_conflicts_with_ops(&f, target);
        let pre = prepare_instructions(&f, target, &per_op);
        let metrics = super::metrics::analyze_flow_metrics(&f, target, pressure, lds);
        Ok(Self {
            f,
            target,
            pre,
            metrics,
        })
    }

    /// Run the scoreboard without retaining individual events.
    pub fn simulate(&self, cfg: &PerfConfig) -> Result<CycleStallReport, String> {
        if cfg.loop_iters == 0 {
            return Err("loop_iters must be positive".into());
        }
        Ok(simulate_flow_perf_core(
            &self.f,
            self.target,
            &self.metrics.pressure,
            cfg,
            &self.pre,
            self.metrics.lds_conflicts.conflicted_ops,
            None,
        ))
    }

    /// Record bounded events from the same issue model as a summary-only run.
    pub fn timeline(
        &self,
        cfg: &PerfConfig,
        max_events: usize,
    ) -> Result<CycleTimelineReport, String> {
        if cfg.loop_iters == 0 {
            return Err("loop_iters must be positive".into());
        }
        Ok(record_timeline(
            &self.f,
            self.target,
            &self.metrics.pressure,
            cfg,
            &self.pre,
            self.metrics.lds_conflicts.conflicted_ops,
            max_events,
        ))
    }
}

/// Simulates multi-wavefront SIMD execution directly on a pre-built CFG [`flow::Flow`].
pub(crate) fn simulate_flow_perf_with_pressure(
    f: &flow::Flow,
    target: Target,
    pressure: &RegisterPressureReport,
    cfg: &PerfConfig,
) -> CycleStallReport {
    let (lds, lds_per_op) = analyze_flow_lds_conflicts_with_ops(f, target);
    simulate_flow_perf_core(
        f,
        target,
        pressure,
        cfg,
        &prepare_instructions(f, target, &lds_per_op),
        lds.conflicted_ops,
        None,
    )
}

fn prepare_instructions(f: &flow::Flow, target: Target, lds_per_op: &[usize]) -> Vec<PreInstr> {
    f.instrs
        .iter()
        .enumerate()
        .map(|(i, ins)| {
            let mnem = ins.mnemonic.as_str();
            let spec = lookup_op(mnem, ins.has_lds_mod());
            let class = spec.map(|s| s.class);
            let prof = op_profile(target, class, mnem);
            let nop_states = if class == Some(OpClass::Nop) {
                match ins.operands.first() {
                    Some(ParsedOperand::Int(v)) => ((*v).clamp(0, 15) + 1) as u64,
                    _ => 1,
                }
            } else {
                0
            };
            let is_kernarg_sload = mnem.starts_with("s_load_")
                && matches!(
                    ins.operands.get(1),
                    Some(ParsedOperand::Reg {
                        file: AsmRegFile::S,
                        start: 0,
                        count: 2
                    })
                );
            let is_branch = class == Some(OpClass::Branch);
            let branch_target = is_branch
                .then(|| f.succs[i].iter().copied().find(|&s| s != i + 1))
                .flatten();
            let mfma_lat = spec.map_or(0u64, |s| u64::from(s.matrix_waits(target).0) * 4);
            let base_lat = u64::from(prof.result_latency).max(mfma_lat);
            PreInstr {
                class,
                pipe: prof.pipe,
                issue_cycles: u64::from(prof.issue_cycles),
                result_latency: base_lat,
                rw: dep::full_rw(ins),
                wait: (mnem == "s_waitcnt").then(|| {
                    let (vm, lgkm, _) = ins.wait_counts();
                    (vm, lgkm)
                }),
                nop_states,
                lds_extra: lds_per_op[i] as u64,
                is_kernarg_sload,
                is_branch,
                is_uncond_branch: mnem == "s_branch",
                is_endpgm: class == Some(OpClass::Endpgm),
                branch_target,
            }
        })
        .collect()
}

fn simulate_flow_perf_core(
    f: &flow::Flow,
    target: Target,
    pressure: &RegisterPressureReport,
    cfg: &PerfConfig,
    pre: &[PreInstr],
    lds_conflicted_ops: usize,
    mut timeline: Option<&mut TimelineSink>,
) -> CycleStallReport {
    let (waves_per_simd, limiter) = match cfg.waves_override {
        Some(w) => (w.clamp(1, 8), "override".to_owned()),
        None => (
            pressure.estimated_waves_per_simd.clamp(1, 8),
            pressure.occupancy_limiter.clone(),
        ),
    };
    let n_waves = waves_per_simd as usize;
    let mut waves: Vec<SimWave> = (0..n_waves).map(|_| SimWave::new(0)).collect();
    let mut pipe_free = [0u64; ExecPipe::PIPE_COUNT];
    let mut lds_pipe_extra = 0;
    let mut stalls = StallBreakdown::default();
    let mut pipes = PipeUtilization::default();
    let mut t = 0u64;
    let mut stall_cycles = 0u64;
    let mut issued = 0u64;
    let mut issued_this_tick = 0u8;
    let mut rr_next = 0usize;
    let n_instrs = pre.len();

    let stop_reason = 'simulation: loop {
        let mut issued_wave: Option<usize> = None;
        let mut soonest: Option<(u64, StallReason)> = None;
        for off in 0..n_waves {
            let wi = (rr_next + off) % n_waves;
            let w = &mut waves[wi];
            if w.halted || issued_this_tick & (1 << wi) != 0 {
                continue;
            }
            if w.pc >= n_instrs {
                w.halted = true;
                continue;
            }
            // A capped wave must not release its peers from a barrier.
            if w.steps >= cfg.max_steps_per_wave {
                break 'simulation StopReason::StepLimit;
            }
            let (rt, reason) = next_ready(w, &pre[w.pc], t, &pipe_free, lds_pipe_extra);
            if rt <= t {
                issued_wave = Some(wi);
                break;
            }
            if soonest.is_none_or(|(best_t, _)| rt < best_t) {
                soonest = Some((rt, reason));
            }
        }

        let Some(wi) = issued_wave else {
            // Different pipes can issue together, but a wave issues at most
            // once per tick. Count the last issue even when it halts the SIMD.
            if issued_this_tick != 0 {
                issued_this_tick = 0;
                t += 1;
                continue;
            }
            if waves.iter().all(|w| w.halted) {
                break StopReason::Completed;
            }
            if waves.iter().all(|w| w.halted || w.at_barrier) {
                for wave in &mut waves {
                    wave.at_barrier = false;
                }
                continue;
            }
            let Some((next_t, reason)) = soonest else {
                break StopReason::NoProgress;
            };
            if next_t == u64::MAX || next_t <= t {
                break StopReason::NoProgress;
            }
            let delta = next_t - t;
            if let Some(sink) = timeline.as_deref_mut() {
                sink.record_stall(t, reason, delta);
            }
            t = next_t;
            stall_cycles += delta;
            attribute_stall(&mut stalls, reason, delta);
            continue;
        };

        let w = &mut waves[wi];
        let pc = w.pc;
        let pi = &pre[pc];
        w.ready = None;
        w.steps += 1;
        issued += 1;
        issued_this_tick |= 1 << wi;
        rr_next = (wi + 1) % n_waves;

        let lds_extra = pi.lds_extra;
        if pi.pipe == ExecPipe::Lds {
            lds_pipe_extra = lds_extra;
        }
        let occ = pi.issue_cycles + lds_extra;
        pipe_free[pi.pipe.index()] = t + occ;
        pipes.add(pi.pipe, occ);

        let lat = match pi.class {
            Some(OpClass::VmemLoad | OpClass::VmemLdsDma | OpClass::ScratchLoad) => {
                let hit = ((w.vmem_seq.wrapping_mul(37)) % 100) < u64::from(cfg.vmem_hit_rate_pct);
                w.vmem_seq = w.vmem_seq.wrapping_add(1);
                u64::from(if hit {
                    cfg.vmem_l2_hit_cycles
                } else {
                    cfg.vmem_hbm_miss_cycles
                })
            }
            Some(OpClass::Smem) => u64::from(if pi.is_kernarg_sload {
                cfg.smem_kernarg_cycles
            } else {
                cfg.smem_global_cycles
            }),
            Some(OpClass::DsRead | OpClass::DsWrite) => pi.result_latency + lds_extra,
            _ => pi.result_latency,
        };
        if let Some(sink) = timeline.as_deref_mut() {
            sink.record_issue(TimelineIssue {
                cycle: t,
                duration: occ,
                latency: lat,
                wave: wi as u8,
                pc,
                pipe: pipe_name(pi.pipe).to_owned(),
                instr: f.instrs[pc].text.trim().to_owned(),
                lds_conflict_cycles: lds_extra,
            });
        }

        if let Some((vm, lgkm)) = pi.wait {
            if let Some(v) = vm {
                while w.vm_done.len() > usize::from(v) {
                    w.vm_done.pop_front();
                }
            }
            if let Some(l) = lgkm {
                while w.lgkm_done.len() > usize::from(l) {
                    w.lgkm_done.pop_front();
                }
            }
        }
        if pi.class == Some(OpClass::Nop) {
            w.nop_until = w.nop_until.max(t + pi.nop_states * 4);
        }
        let done_at = t + lat;
        match pi.class {
            Some(
                OpClass::VmemLoad
                | OpClass::VmemStore
                | OpClass::VmemLdsDma
                | OpClass::ScratchLoad
                | OpClass::ScratchStore,
            ) => w.vm_done.push_back(done_at),
            Some(OpClass::DsRead | OpClass::DsWrite | OpClass::Smem) => {
                w.lgkm_done.push_back((done_at, lds_extra));
            }
            _ => {}
        }

        let from_mfma = pi.class == Some(OpClass::Mfma);
        for wr in &pi.rw.writes {
            w.set_reg_ready(wr.file, wr.idx, done_at, from_mfma);
        }
        for bit in 0..4u8 {
            if (pi.rw.spec_writes & (1 << bit)) != 0 {
                w.spec_ready[usize::from(bit)] = done_at;
            }
        }

        if pi.is_endpgm {
            w.halted = true;
            continue;
        }
        if pi.class == Some(OpClass::Barrier) {
            w.at_barrier = true;
            w.pc = pc + 1;
            continue;
        }
        if pi.is_branch {
            if let Some(bt) = pi.branch_target {
                if bt <= pc {
                    let count = w.backedge_counts.entry(pc).or_insert(0);
                    if *count + 1 < cfg.loop_iters {
                        *count += 1;
                        w.pc = bt;
                        continue;
                    }
                    *count = 0;
                    w.pc = pc + 1;
                    continue;
                }
                if pi.is_uncond_branch {
                    w.pc = bt;
                    continue;
                }
            }
        }
        w.pc = pc + 1;
    };

    let total_cycles = t + u64::from(issued_this_tick != 0);
    let busy_cycles = total_cycles - stall_cycles;
    let ipc_per_simd = if total_cycles == 0 {
        0.0
    } else {
        issued as f64 / total_cycles as f64
    };
    CycleStallReport {
        target: target.name().to_owned(),
        calibrated_on_silicon: false,
        model_note: "uncalibrated CPU scoreboard through the final issue, one issue per wave per tick across independent pipes, VM and LGKM queues only".to_owned(),
        waves_per_simd,
        occupancy_limiter: limiter,
        loop_iters: cfg.loop_iters,
        completed: stop_reason == StopReason::Completed,
        stop_reason,
        steps_per_wave: waves.iter().map(|wave| wave.steps).collect(),
        total_cycles,
        busy_cycles,
        stall_cycles,
        issued_instructions: issued,
        ipc_per_simd,
        lds_conflicted_ops,
        stalls,
        pipes,
    }
}
