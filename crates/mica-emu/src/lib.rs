//! Functional Wave64 interpreter for MICA kernels.
//! Device addresses are virtual. No kernel can dereference a host pointer.

mod bytecode;
mod mem;
mod trace;
mod wave;
pub use trace::TraceConfig;

use bytecode::{compute_vgpr_slots, lower_fast_op, FastOp};
use mem::{
    commit_writes, commit_writes_to_mem, has_inter_wg_raw_conflict, MemSpace, WgMem, WgMemResult,
};
use mica_audit::{read_code_object, KernelEntry, MpValue};
use mica_isa::{
    decode_stream_for_target, encode_instruction_for_target, parse_asm, AsmItem, ParsedInstruction,
};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Barrier, Mutex,
};

const KERNARG: u64 = 1 << 32;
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
    trace: Option<trace::Trace>,
    #[serde(skip)]
    pc: usize,
    #[serde(skip)]
    pc_idx: usize,
    #[serde(skip)]
    recording: bool,
    #[serde(skip)]
    op_counts: Vec<u64>,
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
    fn new_hot(lds_banks: usize, num_instrs: usize, num_mnems: usize) -> Self {
        let mut r = Self::default();
        r.lds.banks = lds_banks;
        r.lds.init_hot(num_instrs);
        r.op_counts = vec![0u64; num_mnems];
        r
    }

    fn merge_hot(&mut self, other: &Self) {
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

    fn finalize(&mut self, mnemonics: &[String]) {
        self.instructions.clear();
        for (id, &cnt) in self.op_counts.iter().enumerate() {
            if cnt > 0 {
                self.instructions.insert(mnemonics[id].clone(), cnt);
            }
        }
        self.lds.finalize();
    }
}

fn field(meta: &MpValue, name: &str) -> Result<usize, String> {
    meta.get(name)
        .and_then(MpValue::as_u64)
        .and_then(|n| n.try_into().ok())
        .ok_or_else(|| format!("missing or invalid {name}"))
}

fn launch(
    k: &KernelEntry,
    abi: u8,
    groups: (u32, u32, u32),
    args: &[(bool, u32)],
    buffers: &[Vec<u8>],
) -> Result<(usize, Vec<u8>), String> {
    let meta = k.metadata.as_ref().ok_or("missing kernel metadata")?;
    let desc = k.descriptor.as_ref().ok_or("missing kernel descriptor")?;
    let (addr, kd) = k
        .descriptor_image
        .as_ref()
        .ok_or("missing descriptor bytes")?;
    let wg = field(meta, ".max_flat_workgroup_size")?;
    let size = field(meta, ".kernarg_segment_size")?;
    // Some V4 assembly objects leave KERNARG_SIZE zero. The metadata
    // still has to describe each argument and exactly fill the segment.
    let metadata_size = abi == 4 && kd[8..12] == [0; 4] && size != 0;
    let rsrc1 = u32::from_le_bytes(kd[48..52].try_into().unwrap());
    let rsrc2 = u32::from_le_bytes(kd[52..56].try_into().unwrap());
    let props = u16::from_le_bytes(kd[56..58].try_into().unwrap());
    let props_hi = u16::from_le_bytes(kd[58..60].try_into().unwrap());
    let priv_meta = meta
        .get(".private_segment_fixed_size")
        .and_then(MpValue::as_u64)
        .unwrap_or(u64::from(desc.private_bytes));
    // MICA uses the metadata maximum as its fixed 1-D local size (while honoring AMDHSA user/sys SGPRs & TIDs).
    let expected_user_sgprs: u32 = u32::from((props & (1 << 0)) != 0) * 4
        + u32::from((props & (1 << 1)) != 0) * 2
        + u32::from((props & (1 << 2)) != 0) * 2
        + u32::from((props & (1 << 3)) != 0) * 2
        + u32::from((props & (1 << 4)) != 0) * 2
        + u32::from((props & (1 << 5)) != 0) * 2
        + u32::from((props & (1 << 6)) != 0);
    let user_sgpr_cnt = (rsrc2 >> 1) & 0x1f;
    if !(1..=1024).contains(&wg)
        || field(meta, ".wavefront_size")? != 64
        || addr.checked_add_signed(desc.entry_byte_offset) != Some(k.vaddr)
        || size > 65536
        || (!metadata_size && kd[8..12] != (size as u32).to_le_bytes())
        || desc.private_bytes > 1024 * 1024
        || priv_meta != u64::from(desc.private_bytes)
        || desc.lds_bytes % 4 != 0
        || field(meta, ".group_segment_fixed_size")? != desc.lds_bytes as usize
        || (props & (1 << 3)) == 0
        || props_hi != 0
        || user_sgpr_cnt < expected_user_sgprs
        || desc.float_round_mode & 12 != 0
        || desc.float_denorm_mode & 12 != 12
    {
        let _ = rsrc1;
        return Err(
            "unsupported launch ABI (expected MICA Wave64, kernarg pointer and X, XY or XYZ workgroup IDs)"
                .into(),
        );
    }
    let Some(MpValue::Array(specs)) = meta.get(".args") else {
        return Err("missing kernel arguments".into());
    };
    let is_pad = |spec: &MpValue| -> bool {
        // Native MICA arguments may use the same suffix as V4 padding slots.
        if abi != 4 {
            return false;
        }
        let kind = spec.get(".value_kind").and_then(MpValue::as_str);
        let width = spec.get(".size").and_then(MpValue::as_u64);
        let name = spec.get(".name").and_then(MpValue::as_str);
        kind == Some("by_value")
            && matches!(width, Some(4 | 8 | 12))
            && matches!(name, Some(n) if n == "pad" || n.ends_with("_pad"))
    };
    let is_hidden = |spec: &MpValue| -> bool {
        spec.get(".value_kind")
            .and_then(MpValue::as_str)
            .is_some_and(|k| k.starts_with("hidden_"))
    };
    let non_pad_count = specs.iter().filter(|s| !is_pad(s) && !is_hidden(s)).count();
    if non_pad_count != args.len() {
        return Err(format!("expected {non_pad_count} arguments"));
    }
    let mut data = vec![0; size];
    let mut end = 0;
    let mut arg_iter = args.iter();
    let mut arg_index = 0usize;
    for (i, spec) in specs.iter().enumerate() {
        let offset = field(spec, ".offset")?;
        let width = field(spec, ".size")?;
        if is_pad(spec) {
            if offset < end || offset % 4 != 0 || offset > size || width > size - offset {
                return Err(format!("invalid argument layout at {i}"));
            }
            end = offset + width;
            continue;
        }
        if is_hidden(spec) {
            if offset > size || width > size - offset {
                return Err(format!("invalid hidden argument layout at {i}"));
            }
            let hk = spec.get(".value_kind").and_then(MpValue::as_str).unwrap();
            let hval: u64 = match hk {
                "hidden_group_size_x" => wg as u64,
                "hidden_group_size_y" | "hidden_group_size_z" => 1,
                "hidden_block_count_x" => u64::from(groups.0),
                "hidden_block_count_y" => u64::from(groups.1),
                "hidden_block_count_z" => u64::from(groups.2),
                "hidden_grid_dims" => {
                    if groups.2 > 1 {
                        3
                    } else if groups.1 > 1 {
                        2
                    } else {
                        1
                    }
                }
                "hidden_shared_base" => {
                    if width == 4 {
                        u64::from(SHARED_APERTURE_HI)
                    } else {
                        SHARED_APERTURE
                    }
                }
                "hidden_private_base" => {
                    if width == 4 {
                        u64::from(PRIVATE_APERTURE_HI)
                    } else {
                        PRIVATE_APERTURE
                    }
                }
                _ => 0,
            };
            let take = width.min(8);
            data[offset..offset + take].copy_from_slice(&hval.to_le_bytes()[..take]);
            end = end.max(offset + width);
            continue;
        }
        let &(pointer, value) = arg_iter.next().expect("checked non-pad count");
        let kind = spec.get(".value_kind").and_then(MpValue::as_str);
        let bits = match (kind, width, pointer) {
            (Some("global_buffer"), 8, true)
                if (value as usize) < buffers.len() && value < 65534 =>
            {
                if buffers[value as usize].len() > u32::MAX as usize {
                    return Err("buffer exceeds 4 GiB".into());
                }
                (u64::from(value) + 2) << 32
            }
            (Some("by_value"), 1 | 2 | 4 | 8, false) => u64::from(value),
            _ => {
                return Err(format!(
                "argument {arg_index}: expected global buffer or 32-bit scalar matching metadata"
            ))
            }
        };
        if offset < end || offset % width != 0 || offset > size || width > size - offset {
            return Err(format!("invalid argument layout at {i}"));
        }
        end = offset + width;
        data[offset..end].copy_from_slice(&bits.to_le_bytes()[..width]);
        arg_index += 1;
    }
    if metadata_size && end != size {
        return Err("incomplete V4 argument layout".into());
    }
    Ok((wg, data))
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
    execute(image, symbol, groups, args, buffers, config, false, cpus)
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
            execute(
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
        let r_a = execute(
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

struct LaunchCtx<'a> {
    symbol: &'a str,
    target: mica_isa::Target,
    base_vaddr: u64,
    program: &'a Program,
    wg: usize,
    data: &'a [u8],
    lds_words: usize,
    private_bytes: usize,
    agprs: usize,
    rsrc1: u32,
    rsrc2: u32,
    props: u16,
    has_y: bool,
    has_z: bool,
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    fp: wave::FpMode,
    alternate: bool,
}

struct WaveBarrierState {
    lds: Vec<Option<u32>>,
    snapshot: Arc<[Option<u32>]>,
    publishes: Vec<Vec<(usize, wave::LdsWord)>>,
    waiting: usize,
    barriers: u64,
    err: Option<String>,
    done: bool,
}

fn run_workgroup_parallel_waves(
    ctx: &LaunchCtx<'_>,
    (x, y, z): (u32, u32, u32),
    base_global: &[Vec<u8>],
) -> Result<(bool, Report, Vec<WgMemResult>), String> {
    let mut waves: Vec<_> = (0..ctx.wg)
        .step_by(64)
        .map(|base| {
            let mut wave = wave::Wave::with_sizes(
                ctx.target,
                x,
                ctx.has_y.then_some(y),
                ctx.has_z.then_some(z),
                base,
                (ctx.wg - base).min(64),
                ctx.agprs,
                ctx.program.vgpr_slots,
                ctx.lds_words,
                ctx.private_bytes,
            );
            wave.pending = ctx
                .alternate
                .then(|| wave::PendingMemory::with_lds_words(ctx.lds_words));
            wave.fp = ctx.fp;
            wave.configure_amdhsa(
                ctx.rsrc2,
                ctx.props,
                (ctx.wg, 1, 1),
                (x, y, z),
                (ctx.groups_x, ctx.groups_y, ctx.groups_z),
                ctx.private_bytes as u32,
                ctx.rsrc1,
            );
            wave
        })
        .collect();
    if ctx.alternate {
        waves.reverse();
    }
    let num_waves = waves.len();
    let init_lds = vec![None; ctx.lds_words];
    let init_snap: Arc<[Option<u32>]> = Arc::from(init_lds.as_slice());
    let sync = Mutex::new(WaveBarrierState {
        lds: init_lds,
        snapshot: init_snap,
        publishes: vec![Vec::new(); num_waves],
        waiting: 0,
        barriers: 0,
        err: None,
        done: false,
    });
    let b1 = Barrier::new(num_waves);
    let b2 = Barrier::new(num_waves);
    let instrs = &ctx.program.instrs;
    let lds_banks = ctx.target.spec().lds_banks as usize;
    let num_instrs = instrs.len();
    let num_mnems = ctx.program.mnemonics.len();

    let outcomes: Vec<Mutex<Option<(Report, WgMemResult)>>> =
        (0..num_waves).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for (slot, mut w) in waves.into_iter().enumerate() {
            let sync = &sync;
            let b1 = &b1;
            let b2 = &b2;
            let outcomes = &outcomes;
            let id = if ctx.alternate {
                num_waves - 1 - slot
            } else {
                slot
            };
            s.spawn(move || {
                let mut local_report = Report::new_hot(lds_banks, num_instrs, num_mnems);
                let mut mem = MemSpace::Parallel(WgMem::new(base_global));
                let mut snap = {
                    let st = sync.lock().unwrap();
                    Arc::clone(&st.snapshot)
                };
                let mut finished = false;
                loop {
                    let mut hit_barrier = false;
                    let mut local_err: Option<String> = None;
                    if !finished {
                        loop {
                            let idx = w.index;
                            let ins = &instrs[idx];
                            local_report.pc = ins.pc;
                            local_report.pc_idx = idx;
                            local_report.recording = false;
                            if let Err(e) = ins.execute(
                                (ctx.base_vaddr, instrs),
                                &mut w,
                                ctx.data,
                                &snap,
                                &mut mem,
                                &mut local_report,
                            ) {
                                local_err = Some(if ctx.groups_z > 1 {
                                    format!(
                                        "{} group ({x},{y},{z}) wave {id} +{:#x} ({}): {e}",
                                        ctx.symbol, ins.pc, ins.ins.text
                                    )
                                } else {
                                    format!(
                                        "{} group ({x},{y}) wave {id} +{:#x} ({}): {e}",
                                        ctx.symbol, ins.pc, ins.ins.text
                                    )
                                });
                                break;
                            }
                            match ins.fast {
                                FastOp::Barrier => {
                                    hit_barrier = true;
                                    break;
                                }
                                FastOp::Endpgm => {
                                    finished = true;
                                    break;
                                }
                                _ if w.halted => {
                                    finished = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                    {
                        let mut st = sync.lock().unwrap();
                        if let Some(e) = local_err {
                            if st.err.is_none() {
                                st.err = Some(e);
                            }
                        }
                        if hit_barrier {
                            st.waiting += 1;
                            st.publishes[slot] = w.take_local_publishes();
                        }
                    }
                    b1.wait();
                    if slot == 0 {
                        let mut st = sync.lock().unwrap();
                        if st.err.is_some() || st.waiting == 0 {
                            st.done = true;
                        } else if st.waiting != num_waves {
                            st.err = Some(if ctx.groups_z > 1 {
                                format!("group ({x},{y},{z}): divergent barrier")
                            } else {
                                format!("group ({x},{y}): divergent barrier")
                            });
                            st.done = true;
                        } else {
                            let WaveBarrierState {
                                lds,
                                publishes,
                                snapshot,
                                waiting,
                                barriers,
                                ..
                            } = &mut *st;
                            for pub_vec in publishes.iter_mut() {
                                for (idx, word) in pub_vec.drain(..) {
                                    lds[idx] = match word {
                                        wave::LdsWord::Value(v) => Some(v),
                                        wave::LdsWord::Unpublished(_) => None,
                                    };
                                }
                            }
                            *snapshot = Arc::from(lds.as_slice());
                            *waiting = 0;
                            *barriers += 1;
                        }
                    }
                    b2.wait();
                    let (done, next_snap) = {
                        let st = sync.lock().unwrap();
                        (
                            st.done,
                            if st.done {
                                None
                            } else {
                                Some(Arc::clone(&st.snapshot))
                            },
                        )
                    };
                    if done {
                        break;
                    }
                    snap = next_snap.unwrap();
                }
                let MemSpace::Parallel(wg_mem) = mem else {
                    unreachable!()
                };
                *outcomes[slot].lock().unwrap() = Some((local_report, wg_mem.finish()));
            });
        }
    });

    let st = sync.into_inner().unwrap();
    if let Some(err) = st.err {
        return Err(err);
    }
    let mut combined_report = Report::new_hot(lds_banks, num_instrs, num_mnems);
    combined_report.waves = num_waves as u64;
    combined_report.barriers = st.barriers;
    let mut wave_mems = Vec::with_capacity(num_waves);
    for slot in outcomes {
        let (wr, wm) = slot.into_inner().unwrap().expect("wave slot filled");
        combined_report.merge_hot(&wr);
        wave_mems.push(wm);
    }
    let raw_conflict = has_inter_wg_raw_conflict(&wave_mems, base_global.len());
    Ok((raw_conflict, combined_report, wave_mems))
}

fn run_workgroup(
    ctx: &LaunchCtx<'_>,
    (x, y, z): (u32, u32, u32),
    mem: &mut MemSpace<'_>,
    report: &mut Report,
    trace_cfg: Option<&TraceConfig>,
) -> Result<(), String> {
    let mut lds = vec![None; ctx.lds_words];
    let mut waves: Vec<_> = (0..ctx.wg)
        .step_by(64)
        .map(|base| {
            let mut wave = wave::Wave::with_sizes(
                ctx.target,
                x,
                ctx.has_y.then_some(y),
                ctx.has_z.then_some(z),
                base,
                (ctx.wg - base).min(64),
                ctx.agprs,
                ctx.program.vgpr_slots,
                ctx.lds_words,
                ctx.private_bytes,
            );
            wave.pending = ctx
                .alternate
                .then(|| wave::PendingMemory::with_lds_words(ctx.lds_words));
            wave.fp = ctx.fp;
            wave.configure_amdhsa(
                ctx.rsrc2,
                ctx.props,
                (ctx.wg, 1, 1),
                (x, y, z),
                (ctx.groups_x, ctx.groups_y, ctx.groups_z),
                ctx.private_bytes as u32,
                ctx.rsrc1,
            );
            wave
        })
        .collect();
    if ctx.alternate {
        waves.reverse();
    }
    report.waves += waves.len() as u64;
    let instrs = &ctx.program.instrs;
    loop {
        let mut waiting = 0;
        let count = waves.len();
        for (id, w) in waves.iter_mut().enumerate() {
            let id = if ctx.alternate { count - 1 - id } else { id };
            let selected =
                trace_cfg.filter(|c| c.group == (x, y) && c.group_z == z && c.wave == id);
            loop {
                let idx = w.index;
                let ins = &instrs[idx];
                report.pc = ins.pc;
                report.pc_idx = idx;
                report.recording = false;
                let snapshot = selected.and_then(|c| {
                    let trace = report.trace.as_mut()?;
                    if trace.events.len() >= c.limit {
                        trace.truncated = true;
                        return None;
                    }
                    report.recording = true;
                    trace.events.push(trace::Event {
                        hazard: w.hazards.issue(ctx.target, &ins.ins),
                        group: (x, y),
                        group_z: z,
                        wave: id,
                        lane: c.lane,
                        pc: ins.pc,
                        instruction: ins.ins.text.clone(),
                        ..Default::default()
                    });
                    Some(w.snapshot(c.lane))
                });
                ins.execute((ctx.base_vaddr, instrs), w, ctx.data, &lds, mem, report)
                    .map_err(|e| {
                        if ctx.groups_z > 1 {
                            format!(
                                "{} group ({x},{y},{z}) wave {id} +{:#x} ({}): {e}",
                                ctx.symbol, ins.pc, ins.ins.text
                            )
                        } else {
                            format!(
                                "{} group ({x},{y}) wave {id} +{:#x} ({}): {e}",
                                ctx.symbol, ins.pc, ins.ins.text
                            )
                        }
                    })?;
                if let (Some(before), Some(event)) = (snapshot, report.event()) {
                    event.next_pc = if matches!(ins.fast, FastOp::Endpgm)
                        || w.halted
                        || w.index >= instrs.len()
                    {
                        None
                    } else {
                        Some(instrs[w.index].pc)
                    };
                    w.finish_event(before, event);
                }
                match ins.fast {
                    FastOp::Barrier => {
                        waiting += 1;
                        break;
                    }
                    FastOp::Endpgm => break,
                    _ if w.halted => break,
                    _ => {}
                }
            }
        }
        if waiting == 0 {
            break;
        }
        if waiting != waves.len() {
            if ctx.groups_z > 1 {
                return Err(format!("group ({x},{y},{z}): divergent barrier"));
            }
            return Err(format!("group ({x},{y}): divergent barrier"));
        }
        // Publish only after every wave reaches this barrier generation.
        for w in &mut waves {
            w.publish(&mut lds)
        }
        report.barriers += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute(
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: &[(bool, u32)],
    buffers: &mut [Vec<u8>],
    config: Option<TraceConfig>,
    alternate: bool,
    max_threads: usize,
) -> Result<Report, String> {
    if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
        return Err("empty grid".into());
    }
    let obj = read_code_object(image).map_err(|e| e.to_string())?;
    let k = obj
        .kernels
        .iter()
        .find(|k| k.name == symbol)
        .ok_or_else(|| format!("unknown kernel {symbol}"))?;
    let (wg, data) = launch(k, image[8], groups, args, buffers)?;
    let program = decode(k, obj.target)?;
    let mut report = Report::new_hot(
        obj.target.spec().lds_banks as usize,
        program.instrs.len(),
        program.mnemonics.len(),
    );
    if let Some(c) = &config {
        if c.group.0 >= groups.0
            || c.group.1 >= groups.1
            || c.group_z >= groups.2
            || c.wave >= wg.div_ceil(64)
            || c.lane >= 64
            || c.wave * 64 + c.lane >= wg
            || !(1..=100000).contains(&c.limit)
        {
            return Err("invalid trace group, wave, lane or event limit (1..100000)".into());
        }
        report.trace = Some(trace::Trace::default());
    }
    let desc = k.descriptor.as_ref().ok_or("missing descriptor")?;
    let has_y = desc.workgroup_ids[1];
    let has_z = desc.workgroup_ids[2];
    if !has_y && groups.1 != 1 {
        return Err("grid Y requires workgroup ID Y".into());
    }
    if !has_z && groups.2 != 1 {
        return Err("grid Z requires workgroup ID Z".into());
    }
    if desc.lds_bytes > obj.target.spec().lds_bytes_per_cu {
        return Err("LDS exceeds target limit".into());
    }
    let ctx = LaunchCtx {
        symbol,
        target: obj.target,
        base_vaddr: k.vaddr,
        program: &program,
        wg,
        data: &data,
        lds_words: desc.lds_bytes as usize / 4,
        private_bytes: desc.private_bytes as usize,
        agprs: desc.agpr_count as usize,
        rsrc1: {
            let (_, kd) = k.descriptor_image.as_ref().unwrap();
            u32::from_le_bytes(kd[48..52].try_into().unwrap())
        },
        rsrc2: {
            let (_, kd) = k.descriptor_image.as_ref().unwrap();
            u32::from_le_bytes(kd[52..56].try_into().unwrap())
        },
        props: {
            let (_, kd) = k.descriptor_image.as_ref().unwrap();
            u16::from_le_bytes(kd[56..58].try_into().unwrap())
        },
        has_y,
        has_z,
        groups_x: groups.0,
        groups_y: groups.1,
        groups_z: groups.2,
        fp: wave::FpMode {
            denorm: desc.float_denorm_mode & 3,
            rounding: desc.float_round_mode & 3,
        },
        alternate,
    };

    let total_groups = (groups.0 as usize) * (groups.1 as usize) * (groups.2 as usize);
    let order = |n: u32| (0..n).map(move |i| if alternate { n - 1 - i } else { i });
    let coords: Vec<(u32, u32, u32)> = {
        let mut v = Vec::with_capacity(total_groups);
        for z in order(groups.2) {
            for y in order(groups.1) {
                for x in order(groups.0) {
                    v.push((x, y, z));
                }
            }
        }
        v
    };

    let use_parallel = config.is_none() && total_groups > 1 && max_threads > 1;
    let num_waves_per_wg = wg.div_ceil(64);
    let use_parallel_waves_single =
        config.is_none() && total_groups == 1 && num_waves_per_wg > 1 && max_threads > 1;
    let mut need_seq_fallback = !use_parallel && !use_parallel_waves_single;

    if use_parallel_waves_single {
        let base_ref: &[Vec<u8>] = buffers;
        let (raw_conflict, wr, wave_mems) =
            run_workgroup_parallel_waves(&ctx, coords[0], base_ref)?;
        if raw_conflict {
            need_seq_fallback = true;
        } else {
            commit_writes(buffers, &wave_mems);
            report.merge_hot(&wr);
        }
    } else if use_parallel {
        let n_workers = max_threads.min(total_groups);
        let par_waves_in_wg = num_waves_per_wg > 1
            && total_groups.saturating_mul(num_waves_per_wg) <= max_threads * 2;
        let base_ref: &[Vec<u8>] = buffers;
        type WgOutcome = Result<(Report, WgMemResult), String>;
        let results: Vec<Mutex<Option<WgOutcome>>> =
            (0..total_groups).map(|_| Mutex::new(None)).collect();

        let ctx_ref = &ctx;
        let coords_ref = &coords;
        if total_groups >= n_workers * 4 {
            // Static chunking avoids per-workgroup atomic/mutex contention on large grids.
            let chunk = total_groups.div_ceil(n_workers);
            std::thread::scope(|s| {
                for w_id in 0..n_workers {
                    let start = w_id * chunk;
                    let end = (start + chunk).min(total_groups);
                    if start >= end {
                        continue;
                    }
                    let results = &results;
                    s.spawn(move || {
                        let lds_banks = ctx_ref.target.spec().lds_banks as usize;
                        let num_instrs = ctx_ref.program.instrs.len();
                        let num_mnems = ctx_ref.program.mnemonics.len();
                        for idx in start..end {
                            let mut local_report =
                                Report::new_hot(lds_banks, num_instrs, num_mnems);
                            let mut mem = MemSpace::Parallel(WgMem::new(base_ref));
                            let res = run_workgroup(
                                ctx_ref,
                                coords_ref[idx],
                                &mut mem,
                                &mut local_report,
                                None,
                            )
                            .map(|()| {
                                let MemSpace::Parallel(wg_mem) = mem else {
                                    unreachable!()
                                };
                                (local_report, wg_mem.finish())
                            });
                            *results[idx].lock().unwrap() = Some(res);
                        }
                    });
                }
            });
        } else {
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    let next = &next;
                    let results = &results;
                    s.spawn(move || loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= total_groups {
                            break;
                        }
                        if par_waves_in_wg {
                            let res =
                                run_workgroup_parallel_waves(ctx_ref, coords_ref[idx], base_ref)
                                    .and_then(|(raw_conflict, wr, wave_mems)| {
                                        let mut mem = MemSpace::Parallel(WgMem::new(base_ref));
                                        if raw_conflict {
                                            let mut lr = Report::new_hot(
                                                ctx_ref.target.spec().lds_banks as usize,
                                                ctx_ref.program.instrs.len(),
                                                ctx_ref.program.mnemonics.len(),
                                            );
                                            run_workgroup(
                                                ctx_ref,
                                                coords_ref[idx],
                                                &mut mem,
                                                &mut lr,
                                                None,
                                            )?;
                                            let MemSpace::Parallel(wg_mem) = mem else {
                                                unreachable!()
                                            };
                                            Ok((lr, wg_mem.finish()))
                                        } else {
                                            commit_writes_to_mem(&mut mem, &wave_mems);
                                            let MemSpace::Parallel(wg_mem) = mem else {
                                                unreachable!()
                                            };
                                            Ok((wr, wg_mem.finish()))
                                        }
                                    });
                            *results[idx].lock().unwrap() = Some(res);
                        } else {
                            let mut local_report = Report::new_hot(
                                ctx_ref.target.spec().lds_banks as usize,
                                ctx_ref.program.instrs.len(),
                                ctx_ref.program.mnemonics.len(),
                            );
                            let mut mem = MemSpace::Parallel(WgMem::new(base_ref));
                            let res = run_workgroup(
                                ctx_ref,
                                coords_ref[idx],
                                &mut mem,
                                &mut local_report,
                                None,
                            )
                            .map(|()| {
                                let MemSpace::Parallel(wg_mem) = mem else {
                                    unreachable!()
                                };
                                (local_report, wg_mem.finish())
                            });
                            *results[idx].lock().unwrap() = Some(res);
                        }
                    });
                }
            });
        }

        let mut wg_reports = Vec::with_capacity(total_groups);
        let mut wg_mems = Vec::with_capacity(total_groups);
        for slot in results {
            let (lr, lm) = slot.into_inner().unwrap().expect("workgroup slot filled")?;
            wg_reports.push(lr);
            wg_mems.push(lm);
        }
        if has_inter_wg_raw_conflict(&wg_mems, buffers.len()) {
            need_seq_fallback = true;
        } else {
            commit_writes(buffers, &wg_mems);
            for lr in &wg_reports {
                report.merge_hot(lr);
            }
        }
    }

    if need_seq_fallback {
        let mut mem = MemSpace::Direct(buffers);
        for coord in coords {
            run_workgroup(&ctx, coord, &mut mem, &mut report, config.as_ref())?;
        }
    }

    report.finalize(&program.mnemonics);
    Ok(report)
}

struct Program {
    instrs: Vec<Instruction>,
    mnemonics: Vec<String>,
    vgpr_slots: usize,
}

struct Instruction {
    pc: usize,
    mnem_id: u16,
    fast: FastOp,
    ins: ParsedInstruction,
    target: Option<usize>,
}

impl Instruction {
    #[inline]
    fn execute(
        &self,
        (base, program): (u64, &[Instruction]),
        wave: &mut wave::Wave,
        args: &[u8],
        lds: &[Option<u32>],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        wave.budget = wave
            .budget
            .checked_sub(1)
            .ok_or("wave instruction limit reached")?;
        report.op_counts[self.mnem_id as usize] += 1;
        if !matches!(self.fast, FastOp::Slow) {
            if wave.exec_fast(self.fast, &self.ins, args, lds, buffers, report)? {
                return Ok(());
            }
            wave.index += 1;
            return Ok(());
        }
        if self.ins.mnemonic == "s_getpc_b64" {
            wave.write_sgpr64(&self.ins.operands[0], base.wrapping_add(self.pc as u64 + 4))?;
        } else if self.ins.mnemonic == "s_setpc_b64" {
            let addr = wave.read_sgpr64(&self.ins.operands[0])?;
            wave.index = program
                .binary_search_by_key(&addr.wrapping_sub(base), |s| s.pc as u64)
                .map_err(|_| format!("invalid setpc target {addr:#x}"))?;
            return Ok(());
        } else if self.ins.mnemonic == "s_swappc_b64" {
            // Read target before writing return PC so `s_swappc_b64 s[a:b], s[a:b]` works.
            let addr = wave.read_sgpr64(&self.ins.operands[1])?;
            wave.write_sgpr64(&self.ins.operands[0], base.wrapping_add(self.pc as u64 + 4))?;
            wave.index = program
                .binary_search_by_key(&addr.wrapping_sub(base), |s| s.pc as u64)
                .map_err(|_| format!("invalid swappc target {addr:#x}"))?;
            return Ok(());
        } else if self.ins.mnemonic == "s_call_b64" {
            let target = self
                .target
                .ok_or_else(|| format!("unresolved s_call_b64 target at +{:#x}", self.pc))?;
            wave.write_sgpr64(&self.ins.operands[0], base.wrapping_add(self.pc as u64 + 4))?;
            wave.index = target;
            return Ok(());
        } else if self.ins.mnemonic == "s_cbranch_i_fork" {
            let target = self
                .target
                .ok_or_else(|| format!("unresolved s_cbranch_i_fork target at +{:#x}", self.pc))?;
            let mask = wave.read_sgpr64(&self.ins.operands[0])?;
            let orig_exec = wave.exec;
            let taken = orig_exec & mask;
            let fall = orig_exec & !mask;
            if taken != 0 && fall != 0 {
                // Hardware executes the path with fewer active lanes first to bound stack depth.
                wave.fork_stack.push((orig_exec, None));
                if taken.count_ones() <= fall.count_ones() {
                    wave.fork_stack.push((fall, Some(wave.index + 1)));
                    wave.exec = taken;
                    wave.index = target;
                } else {
                    wave.fork_stack.push((taken, Some(target)));
                    wave.exec = fall;
                    wave.index += 1;
                }
                return Ok(());
            } else if taken != 0 {
                wave.exec = taken;
                wave.index = target;
                return Ok(());
            }
            wave.exec = fall;
        } else if self.ins.mnemonic == "s_cbranch_g_fork" {
            let mask = wave.read_sgpr64(&self.ins.operands[0])?;
            let orig_exec = wave.exec;
            let taken = orig_exec & mask;
            let fall = orig_exec & !mask;
            if taken != 0 {
                let addr = wave.read_sgpr64(&self.ins.operands[1])?;
                let target = program
                    .binary_search_by_key(&addr.wrapping_sub(base), |s| s.pc as u64)
                    .map_err(|_| format!("invalid s_cbranch_g_fork target {addr:#x}"))?;
                if fall != 0 {
                    wave.fork_stack.push((orig_exec, None));
                    if taken.count_ones() <= fall.count_ones() {
                        wave.fork_stack.push((fall, Some(wave.index + 1)));
                        wave.exec = taken;
                        wave.index = target;
                    } else {
                        wave.fork_stack.push((taken, Some(target)));
                        wave.exec = fall;
                        wave.index += 1;
                    }
                    return Ok(());
                }
                wave.exec = taken;
                wave.index = target;
                return Ok(());
            }
            wave.exec = fall;
        } else if self.ins.mnemonic == "s_cbranch_join" {
            let saved_csp = wave.scalar(&self.ins.operands[0])?;
            if (wave.fork_stack.len() as u32) > saved_csp {
                match wave.fork_stack.pop() {
                    Some((saved_mask, Some(resume_idx))) => {
                        wave.exec = saved_mask;
                        wave.index = resume_idx;
                        return Ok(());
                    }
                    Some((orig_exec, None)) => {
                        wave.exec = orig_exec;
                    }
                    None => {}
                }
            }
        } else if let Some(target) = self.target {
            if wave.taken(&self.ins.mnemonic)? {
                wave.index = target;
                return Ok(());
            }
        } else {
            wave.step(&self.ins, args, lds, buffers, report)?;
        }
        wave.index += 1;
        Ok(())
    }
}

fn decode(k: &KernelEntry, target: mica_isa::Target) -> Result<Program, String> {
    let mut instrs = Vec::new();
    let mut raw_ins = Vec::new();
    let mut mnemonics = Vec::new();
    let mut mnem_map: HashMap<String, u16> = HashMap::new();
    let words = decode_stream_for_target(&k.code_bytes, target).map_err(|e| e.to_string())?;
    for word in &words {
        let mut items = parse_asm(&word.text).map_err(|e| e.to_string())?;
        let Some(AsmItem::Instruction(ins)) = items.pop() else {
            return Err(format!("invalid instruction at {:#x}", word.offset));
        };
        // Refuse encodings whose modifiers the text decoder cannot preserve.
        let mut target_index = None;
        let mut displacement = None;
        if matches!(
            ins.mnemonic.as_str(),
            "s_branch"
                | "s_cbranch_scc0"
                | "s_cbranch_scc1"
                | "s_cbranch_execz"
                | "s_cbranch_execnz"
                | "s_cbranch_vccz"
                | "s_cbranch_vccnz"
                | "s_call_b64"
                | "s_cbranch_i_fork"
                | "s_cbranch_cdbgsys"
                | "s_cbranch_cdbgsys_and_user"
                | "s_cbranch_cdbgsys_or_user"
                | "s_cbranch_cdbguser"
        ) {
            // SOPP displacements count dwords starting after the branch. A literal
            // extension word must never become an instruction entry point.
            let rel =
                i16::from_le_bytes([k.code_bytes[word.offset], k.code_bytes[word.offset + 1]]);
            let dest = (word.offset + 4)
                .checked_add_signed(isize::from(rel) * 4)
                .and_then(|pc| words.binary_search_by_key(&pc, |w| w.offset).ok())
                .ok_or_else(|| format!("invalid branch target at +{:#x}", word.offset))?;
            target_index = Some(dest);
            displacement = Some(rel);
        }
        let encoded = encode_instruction_for_target(&ins, displacement, target)
            .map_err(|e| format!("unsupported at +{:#x}: {e}", word.offset))?;
        if encoded != k.code_bytes[word.offset..word.offset + word.size] {
            return Err(format!("lossy decode at +{:#x}", word.offset));
        }
        let mnem_id = if let Some(&id) = mnem_map.get(&ins.mnemonic) {
            id
        } else {
            let id = u16::try_from(mnemonics.len()).map_err(|_| "too many distinct mnemonics")?;
            mnemonics.push(ins.mnemonic.clone());
            mnem_map.insert(ins.mnemonic.clone(), id);
            id
        };
        let fast = lower_fast_op(&ins, target_index, target);
        raw_ins.push(ins.clone());
        instrs.push(Instruction {
            pc: word.offset,
            mnem_id,
            fast,
            ins,
            target: target_index,
        });
    }
    if !instrs.iter().any(|i| i.ins.mnemonic == "s_endpgm") {
        return Err("expected final s_endpgm".into());
    }
    let vgpr_slots = compute_vgpr_slots(&raw_ins);
    Ok(Program {
        instrs,
        mnemonics,
        vgpr_slots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_workgroup_memory_commits_in_grid_order_and_detects_raw() {
        let mut base = vec![vec![0u8; 16]];
        let mut w0 = WgMem::new(&base);
        let mut w1 = WgMem::new(&base);
        // Overlapping write by WG0 then WG1: deterministic grid order keeps WG1's bytes.
        assert!(w0.write_bytes(0, 0, &11u32.to_le_bytes()));
        assert!(w1.write_bytes(0, 0, &22u32.to_le_bytes()));
        let r0 = w0.finish();
        let r1 = w1.finish();
        assert!(!has_inter_wg_raw_conflict(&[r0, r1], 1));

        let mut w0 = WgMem::new(&base);
        let mut w1 = WgMem::new(&base);
        assert!(w0.write_bytes(0, 0, &11u32.to_le_bytes()));
        assert!(w1.write_bytes(0, 0, &22u32.to_le_bytes()));
        let results = vec![w0.finish(), w1.finish()];
        commit_writes(&mut base, &results);
        assert_eq!(u32::from_le_bytes(base[0][0..4].try_into().unwrap()), 22);

        // Same-WG read-after-write sees its own overlay without touching base.
        let mut w_self = WgMem::new(&base);
        assert!(w_self.write_bytes(0, 4, &99u32.to_le_bytes()));
        assert_eq!(w_self.read_u32(0, 4), Some(99));
        assert_eq!(u32::from_le_bytes(base[0][4..8].try_into().unwrap()), 0);

        // Inter-WG RAW conflict triggers sequential fallback.
        let mut wa = WgMem::new(&base);
        let mut wb = WgMem::new(&base);
        assert!(wa.write_bytes(0, 0, &7u32.to_le_bytes()));
        assert_eq!(wb.read_u32(0, 0), Some(22));
        assert!(has_inter_wg_raw_conflict(&[wa.finish(), wb.finish()], 1));
    }
}
