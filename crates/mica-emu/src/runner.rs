//! AMDHSA kernel launch, workgroup scheduling, and parallel wave execution.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Barrier, Mutex,
};

use mica_audit::{read_code_object, select_bundle_slice, KernelEntry, MpValue};

use crate::bytecode::FastOp;
use crate::mem::{
    commit_writes, has_inter_wg_raw_conflict, has_intra_wg_barrier_global_conflict,
    merge_wave_mem_results, MemSpace, WgMem, WgMemResult,
};
use crate::program::{decode, Instruction, Program};
use crate::{
    trace, wave, Report, TraceConfig, PRIVATE_APERTURE, PRIVATE_APERTURE_HI, SHARED_APERTURE,
    SHARED_APERTURE_HI,
};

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
    args: &[(bool, u64)],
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
    // Some COV4 (EI_ABIVERSION=2) and COV6 (EI_ABIVERSION=4) assembly objects leave
    // KERNARG_SIZE zero in the KD; metadata still describes every argument and fills the segment.
    let metadata_size = matches!(abi, 2 | 4) && kd[8..12] == [0; 4] && size != 0;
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
        return Err(
            "unsupported launch ABI (expected MICA Wave64, kernarg pointer and X, XY or XYZ workgroup IDs)"
                .into(),
        );
    }
    let Some(MpValue::Array(specs)) = meta.get(".args") else {
        return Err("missing kernel arguments".into());
    };
    let is_pad = |spec: &MpValue| -> bool {
        // Native MICA COV5 (EI_ABIVERSION=3) arguments may use the same suffix as external pad slots.
        if !matches!(abi, 2 | 4) {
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
                (value + 2) << 32
            }
            (Some("by_value"), 1 | 2 | 4 | 8, false) => value,
            _ => {
                return Err(format!(
                    "argument {arg_index}: expected global buffer or scalar matching metadata"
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
        return Err("incomplete COV4/COV6 argument layout".into());
    }
    Ok((wg, data))
}

/// Execution schedule mode for workgroup and wavefront ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScheduleMode {
    Forward,
    Reverse,
    Randomized(u64),
}

impl ScheduleMode {
    #[inline]
    fn uses_pending(self) -> bool {
        !matches!(self, Self::Forward)
    }

    #[inline]
    fn is_reverse(self) -> bool {
        matches!(self, Self::Reverse)
    }
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = (*state).max(1);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn shuffle<T>(slice: &mut [T], rng: &mut u64) {
    for i in (1..slice.len()).rev() {
        let j = (next_u64(rng) as usize) % (i + 1);
        slice.swap(i, j);
    }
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
    schedule: ScheduleMode,
}

impl LaunchCtx<'_> {
    fn new_report(&self) -> Report {
        Report::new_hot(
            self.target.spec().lds_banks as usize,
            self.program.instrs.len(),
            self.program.mnemonics.len(),
        )
    }

    fn format_group(&self, (x, y, z): (u32, u32, u32)) -> String {
        if self.groups_z > 1 {
            format!("group ({x},{y},{z})")
        } else {
            format!("group ({x},{y})")
        }
    }

    fn format_step_err(
        &self,
        coord: (u32, u32, u32),
        wave_id: usize,
        ins: &Instruction,
        err: impl std::fmt::Display,
    ) -> String {
        format!(
            "{} {} wave {wave_id} +{:#x} ({}): {err}",
            self.symbol,
            self.format_group(coord),
            ins.pc,
            ins.ins.text
        )
    }

    fn spawn_waves(&self, (x, y, z): (u32, u32, u32)) -> Vec<wave::Wave> {
        let mut waves: Vec<_> = (0..self.wg)
            .step_by(64)
            .map(|base| {
                let mut wave = wave::Wave::with_sizes(
                    self.target,
                    x,
                    self.has_y.then_some(y),
                    self.has_z.then_some(z),
                    base,
                    (self.wg - base).min(64),
                    self.agprs,
                    self.program.vgpr_slots,
                    self.lds_words,
                    self.private_bytes,
                );
                wave.pending = self
                    .schedule
                    .uses_pending()
                    .then(|| wave::PendingMemory::with_lds_words(self.lds_words));
                wave.fp = self.fp;
                wave.configure_amdhsa(
                    self.rsrc2,
                    self.props,
                    (self.wg, 1, 1),
                    (x, y, z),
                    (self.groups_x, self.groups_y, self.groups_z),
                    self.private_bytes as u32,
                    self.rsrc1,
                );
                wave
            })
            .collect();
        if self.schedule.is_reverse() {
            waves.reverse();
        }
        waves
    }

    fn run_isolated_wg(
        &self,
        coord: (u32, u32, u32),
        base_global: &[Vec<u8>],
    ) -> Result<(Report, WgMemResult), String> {
        let mut local_report = self.new_report();
        let mut mem = MemSpace::Parallel(WgMem::new(base_global));
        run_workgroup(self, coord, &mut mem, &mut local_report, None)?;
        let MemSpace::Parallel(wg_mem) = mem else {
            unreachable!()
        };
        Ok((local_report, wg_mem.finish()))
    }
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
    coord: (u32, u32, u32),
    base_global: &[Vec<u8>],
) -> Result<(bool, Report, Vec<WgMemResult>), String> {
    let waves = ctx.spawn_waves(coord);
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

    let outcomes: Vec<Mutex<Option<(Report, WgMemResult)>>> =
        (0..num_waves).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for (slot, mut w) in waves.into_iter().enumerate() {
            let sync = &sync;
            let b1 = &b1;
            let b2 = &b2;
            let outcomes = &outcomes;
            let id = if ctx.schedule.is_reverse() {
                num_waves - 1 - slot
            } else {
                slot
            };
            s.spawn(move || {
                let mut local_report = ctx.new_report();
                let mut mem = MemSpace::Parallel(WgMem::new(base_global));
                let mut snap = Arc::clone(&sync.lock().unwrap().snapshot);
                let mut finished = false;
                loop {
                    let mut hit_barrier = false;
                    let mut local_err: Option<String> = None;
                    if !finished {
                        loop {
                            let idx = w.index;
                            let Some(ins) = instrs.get(idx) else {
                                local_err = Some(format!(
                                    "{} w{id}: execution fell off end of kernel .text without s_endpgm",
                                    ctx.format_group(coord)
                                ));
                                break;
                            };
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
                                local_err = Some(ctx.format_step_err(coord, id, ins, e));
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
                            st.err =
                                Some(format!("{}: divergent barrier", ctx.format_group(coord)));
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
                        (st.done, (!st.done).then(|| Arc::clone(&st.snapshot)))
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
    let mut combined_report = ctx.new_report();
    combined_report.waves = num_waves as u64;
    combined_report.barriers = st.barriers;
    let mut wave_mems = Vec::with_capacity(num_waves);
    for slot in outcomes {
        let (wr, wm) = slot.into_inner().unwrap().expect("wave slot filled");
        combined_report.merge_hot(&wr);
        wave_mems.push(wm);
    }
    let raw_conflict = if st.barriers > 0 {
        has_intra_wg_barrier_global_conflict(&wave_mems, base_global.len())
    } else {
        has_inter_wg_raw_conflict(&wave_mems, base_global.len())
    };
    Ok((raw_conflict, combined_report, wave_mems))
}

fn run_workgroup(
    ctx: &LaunchCtx<'_>,
    coord: (u32, u32, u32),
    mem: &mut MemSpace<'_>,
    report: &mut Report,
    trace_cfg: Option<&TraceConfig>,
) -> Result<(), String> {
    let (x, y, z) = coord;
    let mut lds = vec![None; ctx.lds_words];
    let mut waves = ctx.spawn_waves(coord);
    report.waves += waves.len() as u64;
    let instrs = &ctx.program.instrs;
    loop {
        let mut waiting = 0;
        let count = waves.len();
        for (id, w) in waves.iter_mut().enumerate() {
            let id = if ctx.schedule.is_reverse() {
                count - 1 - id
            } else {
                id
            };
            let selected =
                trace_cfg.filter(|c| c.group == (x, y) && c.group_z == z && c.wave == id);
            loop {
                let idx = w.index;
                let Some(ins) = instrs.get(idx) else {
                    return Err(format!(
                        "{} w{id}: execution fell off end of kernel .text without s_endpgm",
                        ctx.format_group(coord)
                    ));
                };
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
                    .map_err(|e| ctx.format_step_err(coord, id, ins, e))?;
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
            return Err(format!("{}: divergent barrier", ctx.format_group(coord)));
        }
        // Publish only after every wave reaches this barrier generation.
        for w in &mut waves {
            w.publish(&mut lds)
        }
        report.barriers += 1;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaveRunState {
    Active,
    AtBarrier,
    Halted,
}

fn run_workgroup_interleaved(
    ctx: &LaunchCtx<'_>,
    coord: (u32, u32, u32),
    mem: &mut MemSpace<'_>,
    report: &mut Report,
    rng: &mut u64,
) -> Result<(), String> {
    let mut lds = vec![None; ctx.lds_words];
    let mut waves = ctx.spawn_waves(coord);
    let num_waves = waves.len();
    report.waves += num_waves as u64;
    let instrs = &ctx.program.instrs;
    let mut states = vec![WaveRunState::Active; num_waves];
    let mut pub_order: Vec<usize> = (0..num_waves).collect();

    loop {
        let active: Vec<usize> = (0..num_waves)
            .filter(|&i| states[i] == WaveRunState::Active)
            .collect();
        if active.is_empty() {
            let waiting = states
                .iter()
                .filter(|&&s| s == WaveRunState::AtBarrier)
                .count();
            if waiting == 0 {
                break;
            }
            if waiting != num_waves {
                return Err(format!("{}: divergent barrier", ctx.format_group(coord)));
            }
            shuffle(&mut pub_order, rng);
            for &i in &pub_order {
                waves[i].publish(&mut lds);
            }
            report.barriers += 1;
            states.fill(WaveRunState::Active);
            continue;
        }
        let pick = active[(next_u64(rng) as usize) % active.len()];
        let quantum = ((next_u64(rng) as usize) % 8) + 1;
        let w = &mut waves[pick];
        for _ in 0..quantum {
            let idx = w.index;
            let Some(ins) = instrs.get(idx) else {
                return Err(format!(
                    "{} w{pick}: execution fell off end of kernel .text without s_endpgm",
                    ctx.format_group(coord)
                ));
            };
            report.pc = ins.pc;
            report.pc_idx = idx;
            report.recording = false;
            ins.execute((ctx.base_vaddr, instrs), w, ctx.data, &lds, mem, report)
                .map_err(|e| ctx.format_step_err(coord, pick, ins, e))?;
            match ins.fast {
                FastOp::Barrier => {
                    states[pick] = WaveRunState::AtBarrier;
                    break;
                }
                FastOp::Endpgm => {
                    states[pick] = WaveRunState::Halted;
                    break;
                }
                _ if w.halted => {
                    states[pick] = WaveRunState::Halted;
                    break;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute(
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: &[(bool, u64)],
    buffers: &mut [Vec<u8>],
    config: Option<TraceConfig>,
    schedule: ScheduleMode,
    max_threads: usize,
) -> Result<Report, String> {
    if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
        return Err("empty grid".into());
    }
    let (image, _) = select_bundle_slice(image, None).map_err(|e| e.to_string())?;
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
    let (_, kd) = k.descriptor_image.as_ref().unwrap();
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
        rsrc1: u32::from_le_bytes(kd[48..52].try_into().unwrap()),
        rsrc2: u32::from_le_bytes(kd[52..56].try_into().unwrap()),
        props: u16::from_le_bytes(kd[56..58].try_into().unwrap()),
        has_y,
        has_z,
        groups_x: groups.0,
        groups_y: groups.1,
        groups_z: groups.2,
        fp: wave::FpMode {
            denorm: desc.float_denorm_mode & 3,
            rounding: desc.float_round_mode & 3,
        },
        schedule,
    };

    let total_groups = (groups.0 as usize) * (groups.1 as usize) * (groups.2 as usize);
    let rev = schedule.is_reverse();
    let order = |n: u32| (0..n).map(move |i| if rev { n - 1 - i } else { i });
    let mut coords = Vec::with_capacity(total_groups);
    for z in order(groups.2) {
        for y in order(groups.1) {
            for x in order(groups.0) {
                coords.push((x, y, z));
            }
        }
    }
    let mut rng_state = match schedule {
        ScheduleMode::Randomized(seed) => seed.max(1),
        _ => 1,
    };
    if matches!(schedule, ScheduleMode::Randomized(_)) {
        shuffle(&mut coords, &mut rng_state);
    }

    let is_rand = matches!(schedule, ScheduleMode::Randomized(_));
    let use_parallel = !is_rand && config.is_none() && total_groups > 1 && max_threads > 1;
    let num_waves_per_wg = wg.div_ceil(64);
    let use_parallel_waves_single = !is_rand
        && config.is_none()
        && total_groups == 1
        && num_waves_per_wg > 1
        && max_threads > 1;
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
                        for idx in start..end {
                            let res = ctx_ref.run_isolated_wg(coords_ref[idx], base_ref);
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
                        let res = if par_waves_in_wg {
                            run_workgroup_parallel_waves(ctx_ref, coords_ref[idx], base_ref)
                                .and_then(|(raw_conflict, wr, wave_mems)| {
                                    if raw_conflict {
                                        ctx_ref.run_isolated_wg(coords_ref[idx], base_ref)
                                    } else {
                                        Ok((wr, merge_wave_mem_results(wave_mems, base_ref.len())))
                                    }
                                })
                        } else {
                            ctx_ref.run_isolated_wg(coords_ref[idx], base_ref)
                        };
                        *results[idx].lock().unwrap() = Some(res);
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
            if is_rand {
                run_workgroup_interleaved(&ctx, coord, &mut mem, &mut report, &mut rng_state)?;
            } else {
                run_workgroup(&ctx, coord, &mut mem, &mut report, config.as_ref())?;
            }
        }
    }

    report.finalize(&program.mnemonics);
    Ok(report)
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

        // Intra-WG barrier global conflict catches reverse-order RAW (wave 1 writes, wave 0 reads)
        // and overlapping WAW between distinct waves.
        let mut wave0 = WgMem::new(&base);
        let mut wave1 = WgMem::new(&base);
        assert_eq!(wave0.read_u32(0, 0), Some(22));
        assert!(wave1.write_bytes(0, 0, &33u32.to_le_bytes()));
        let r_rev = vec![wave0.finish(), wave1.finish()];
        assert!(!has_inter_wg_raw_conflict(&r_rev, 1));
        assert!(has_intra_wg_barrier_global_conflict(&r_rev, 1));

        // Merging parallel wave results preserves read_bounds for inter-WG conflict detection.
        let mut wg0 = WgMem::new(&base);
        assert!(wg0.write_bytes(0, 8, &44u32.to_le_bytes()));
        let mut wg1_w0 = WgMem::new(&base);
        let wg1_w1 = WgMem::new(&base);
        assert_eq!(wg1_w0.read_u32(0, 8), Some(0));
        let merged_wg1 = merge_wave_mem_results(vec![wg1_w0.finish(), wg1_w1.finish()], 1);
        assert!(has_inter_wg_raw_conflict(&[wg0.finish(), merged_wg1], 1));
    }

    #[test]
    fn seeded_rng_and_shuffle_are_deterministic() {
        let mut a = [0u32, 1, 2, 3, 4, 5, 6, 7];
        let mut b = a;
        let mut r1 = 42u64;
        let mut r2 = 42u64;
        shuffle(&mut a, &mut r1);
        shuffle(&mut b, &mut r2);
        assert_eq!(a, b);
        assert_ne!(a, [0, 1, 2, 3, 4, 5, 6, 7]);
        let mut sorted = a;
        sorted.sort();
        assert_eq!(sorted, [0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
