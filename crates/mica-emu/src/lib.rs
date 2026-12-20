//! Functional Wave64 interpreter for MICA kernels.
//! Device addresses are virtual. No kernel can dereference a host pointer.

mod trace;
mod wave;
pub use trace::TraceConfig;

use mica_audit::{read_code_object, KernelEntry, MpValue};
use mica_isa::{
    decode_stream_for_target, encode_instruction_for_target, parse_asm, AsmItem, ParsedInstruction,
};
use serde::Serialize;
use std::collections::BTreeMap;

const KERNARG: u64 = 1 << 32;

/// Dynamic counts across all waves. Memory counts are per lane.
#[derive(Default, Serialize)]
pub struct Report {
    lds: trace::Banks,
    #[serde(skip_serializing_if = "Option::is_none")]
    trace: Option<trace::Trace>,
    #[serde(skip)]
    pc: usize,
    #[serde(skip)]
    recording: bool,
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

fn field(meta: &MpValue, name: &str) -> Result<usize, String> {
    meta.get(name)
        .and_then(MpValue::as_u64)
        .and_then(|n| n.try_into().ok())
        .ok_or_else(|| format!("missing or invalid {name}"))
}

fn launch(
    k: &KernelEntry,
    abi: u8,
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
    // MICA uses the metadata maximum as its fixed 1-D local size.
    if !(1..=1024).contains(&wg)
        || field(meta, ".wavefront_size")? != 64
        || addr.checked_add_signed(desc.entry_byte_offset) != Some(k.vaddr)
        || size > 65536
        || (!metadata_size && kd[8..12] != (size as u32).to_le_bytes())
        || desc.private_bytes != 0
        || desc.lds_bytes % 4 != 0
        || field(meta, ".group_segment_fixed_size")? != desc.lds_bytes as usize
        || !matches!(
            u32::from_le_bytes(kd[52..56].try_into().unwrap()),
            0x84 | 0x184 | 0x384
        )
        || kd[56..60] != 8u32.to_le_bytes()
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
    let non_pad_count = specs.iter().filter(|s| !is_pad(s)).count();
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
            (Some("by_value"), 4, false) => u64::from(value),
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
    execute(image, symbol, groups, args, buffers, config, false)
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
    let mut baseline = buffers.to_vec();
    let mut alternate = baseline.clone();
    let report = execute(image, symbol, groups, args, &mut baseline, config, false)?;
    execute(image, symbol, groups, args, &mut alternate, None, true)?;
    for (i, (a, b)) in baseline.iter().zip(alternate).enumerate() {
        if let Some(byte) = a.iter().zip(&b).position(|(x, y)| x != y) {
            return Err(format!("async replay differs at buffer {i} byte {byte}"));
        }
    }
    buffers.swap_with_slice(&mut baseline);
    Ok(report)
}

fn execute(
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: &[(bool, u32)],
    buffers: &mut [Vec<u8>],
    config: Option<TraceConfig>,
    alternate: bool,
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
    let (wg, data) = launch(k, image[8], args, buffers)?;
    let program = decode(k, obj.target)?;
    let mut report = Report::default();
    report.lds.banks = obj.target.spec().lds_banks as usize;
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
    let order = |n: u32| (0..n).map(move |i| if alternate { n - 1 - i } else { i });
    for z in order(groups.2) {
        for y in order(groups.1) {
            for x in order(groups.0) {
                let mut lds = vec![None; desc.lds_bytes as usize / 4];
                let mut waves: Vec<_> = (0..wg)
                    .step_by(64)
                    .map(|base| {
                        let mut wave = wave::Wave::new(
                            obj.target,
                            x,
                            has_y.then_some(y),
                            has_z.then_some(z),
                            base,
                            (wg - base).min(64),
                            desc.agpr_count as usize,
                        );
                        wave.pending = alternate.then(Default::default);
                        wave.fp = wave::FpMode {
                            denorm: desc.float_denorm_mode & 3,
                            rounding: desc.float_round_mode & 3,
                        };
                        wave
                    })
                    .collect();
                if alternate {
                    waves.reverse();
                }
                report.waves += waves.len() as u64;
                loop {
                    let mut waiting = 0;
                    let count = waves.len();
                    for (id, w) in waves.iter_mut().enumerate() {
                        let id = if alternate { count - 1 - id } else { id };
                        let selected = config
                            .as_ref()
                            .filter(|c| c.group == (x, y) && c.group_z == z && c.wave == id);
                        loop {
                            let ins = &program[w.index];
                            report.pc = ins.pc;
                            report.recording = false;
                            let snapshot = selected.and_then(|c| {
                                let trace = report.trace.as_mut()?;
                                if trace.events.len() >= c.limit {
                                    trace.truncated = true;
                                    return None;
                                }
                                report.recording = true;
                                trace.events.push(trace::Event {
                                    hazard: w.hazards.issue(obj.target, &ins.ins),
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
                            ins.execute((k.vaddr,&program),w, &data, &lds, buffers, &mut report)
                                .map_err(|e| {
                                    if groups.2 > 1 {
                                        format!(
                                            "{symbol} group ({x},{y},{z}) wave {id} +{:#x} ({}): {e}",
                                            ins.pc, ins.ins.text
                                        )
                                    } else {
                                        format!(
                                            "{symbol} group ({x},{y}) wave {id} +{:#x} ({}): {e}",
                                            ins.pc, ins.ins.text
                                        )
                                    }
                                })?;
                            if let (Some(before), Some(event)) = (snapshot, report.event()) {
                                event.next_pc = if ins.ins.mnemonic == "s_endpgm" {
                                    None
                                } else {
                                    Some(program[w.index].pc)
                                };
                                w.finish_event(before, event);
                            }
                            match ins.ins.mnemonic.as_str() {
                                "s_barrier" => {
                                    waiting += 1;
                                    break;
                                }
                                "s_endpgm" => break,
                                _ => {}
                            }
                        }
                    }
                    if waiting == 0 {
                        break;
                    }
                    if waiting != waves.len() {
                        if groups.2 > 1 {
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
            }
        }
    }
    Ok(report)
}

struct Instruction {
    pc: usize,
    ins: ParsedInstruction,
    target: Option<usize>,
}

impl Instruction {
    fn execute(
        &self,
        (base, program): (u64, &[Instruction]),
        wave: &mut wave::Wave,
        args: &[u8],
        lds: &[Option<u32>],
        buffers: &mut [Vec<u8>],
        report: &mut Report,
    ) -> Result<(), String> {
        wave.budget = wave
            .budget
            .checked_sub(1)
            .ok_or("wave instruction limit reached")?;
        *report
            .instructions
            .entry(self.ins.mnemonic.clone())
            .or_default() += 1;
        if self.ins.mnemonic == "s_getpc_b64" {
            wave.write_sgpr64(&self.ins.operands[0], base.wrapping_add(self.pc as u64 + 4))?;
        } else if self.ins.mnemonic == "s_setpc_b64" {
            let addr = wave.read_sgpr64(&self.ins.operands[0])?;
            wave.index = program
                .binary_search_by_key(&addr.wrapping_sub(base), |s| s.pc as u64)
                .map_err(|_| format!("invalid setpc target {addr:#x}"))?;
            return Ok(());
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

fn decode(k: &KernelEntry, target: mica_isa::Target) -> Result<Vec<Instruction>, String> {
    let mut program = Vec::new();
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
        program.push(Instruction {
            pc: word.offset,
            ins,
            target: target_index,
        });
    }
    if program.last().map(|i| i.ins.mnemonic.as_str()) != Some("s_endpgm") {
        return Err("expected final s_endpgm".into());
    }
    Ok(program)
}
