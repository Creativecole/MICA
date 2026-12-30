//! Checked disassembly of an entire executable section using the native encoder.
use std::collections::BTreeSet;
use std::fmt::Write;

use mica_isa::{table_decoder::decode_text_section, Target};

use crate::elf::assemble_text_body_for_target;
use mica_passes::rewrite::perf::{
    CycleStallReport, CycleTimelineReport, PerfConfig, PreparedKernel,
};
use mica_passes::rewrite::{leaf, repair};

/// A listing is returned only after re-parsing and re-encoding its instructions.
pub struct VerifiedText {
    /// Architecture read from the ELF header.
    pub target: Target,
    /// Offset of .text in the input image.
    pub offset: usize,
    /// Instruction count excluding linker padding.
    pub instructions: usize,
    /// Labelled assembly, including explicit padding instructions.
    pub assembly: String,
    /// Independently assembled bytes, with no raw input fallback.
    pub encoded: Vec<u8>,
}

/// Independently assemble a MICA listing. Require its canonical spelling so the
/// general compiler assembler cannot silently discard directives or modifiers.
pub fn reencode_text(listing: &str) -> Result<Vec<u8>, String> {
    let arch = listing
        .lines()
        .next()
        .and_then(|s| s.trim().strip_prefix("// "))
        .ok_or("expected MICA listing header // gfx942 or // gfx950")?;
    let target = Target::parse(arch)?;
    let bytes = assemble_text_body_for_target(listing, target)?;
    let checked = verify(&bytes, target, 0)?;
    fn lines(text: &str) -> impl Iterator<Item = &str> {
        text.lines()
            .map(|s| s.split_once("//").map_or(s, |(code, _)| code).trim())
            .filter(|s| !s.is_empty())
    }
    if !lines(listing).eq(lines(&checked.assembly)) {
        return Err("not a canonical MICA listing: check directives, labels and operands".into());
    }
    Ok(bytes)
}

/// Read one AMDGPU ELF (or Clang offload bundle) and verify its complete .text section.
pub fn roundtrip_co(image: &[u8], expected: Option<Target>) -> Result<VerifiedText, String> {
    let (elf, base) =
        mica_audit::select_bundle_slice(image, expected).map_err(|e| e.to_string())?;
    let (target, range) = mica_audit::elf::text_range(elf).map_err(|e| e.to_string())?;
    if let Some(hint) = expected {
        if hint != target {
            return Err(format!(
                "target mismatch: ELF is {}, requested {}",
                target.name(),
                hint.name()
            ));
        }
    }
    verify(&elf[range.clone()], target, base + range.start)
}

fn verify(code: &[u8], target: Target, offset: usize) -> Result<VerifiedText, String> {
    let words = decode_text_section(code, target).map_err(|e| format!(".text: {e}"))?;
    let instructions = words.iter().filter(|w| w.text != "s_code_end").count();
    if instructions == 0 {
        return Err("no instructions in .text".into());
    }
    let mut labels = BTreeSet::new();
    for word in &words {
        if let Some(label) = word
            .text
            .split_whitespace()
            .last()
            .and_then(|s| s.strip_prefix(".L"))
        {
            let dest = usize::from_str_radix(label, 16)
                .ok()
                .and_then(|pc| words.binary_search_by_key(&pc, |w| w.offset).ok())
                .map(|i| &words[i])
                .filter(|w| w.text != "s_code_end")
                .ok_or_else(|| {
                    format!(
                        "invalid branch target at .text+{:#x}: {}",
                        word.offset, word.text
                    )
                })?;
            labels.insert(dest.offset);
        }
    }
    let mut assembly = format!("// {}\n.text\n", target.name());
    for word in &words {
        if labels.contains(&word.offset) {
            writeln!(assembly, ".L{:x}:", word.offset).unwrap();
        }
        writeln!(assembly, "\t{} // +{:#x}", word.text, word.offset).unwrap();
    }
    let encoded = assemble_text_body_for_target(&assembly, target)?;
    if encoded != code {
        let pos = encoded
            .iter()
            .zip(code)
            .position(|(a, b)| a != b)
            .unwrap_or(encoded.len().min(code.len()));
        let word = &words[words.partition_point(|w| w.offset <= pos) - 1];
        let byte = |data: &[u8]| {
            data.get(pos)
                .map_or_else(|| "EOF".into(), |b| format!("{b:#04x}"))
        };
        return Err(format!(
            "byte mismatch at .text+{pos:#x} (file {:#x}): expected {}, encoded {} [{}]",
            offset + pos,
            byte(code),
            byte(&encoded),
            word.text
        ));
    }
    Ok(VerifiedText {
        target,
        offset,
        instructions,
        assembly,
        encoded,
    })
}

/// Static instructions by mnemonic, excluding linker padding. Each pair counts
/// decoded occurrences and exact local encodings. Whole-object verification
/// separately validates branch destinations and layout.
pub fn instruction_coverage(
    image: &[u8],
    expected: Option<Target>,
) -> Result<std::collections::BTreeMap<String, [usize; 2]>, String> {
    use mica_isa::{encode_instruction_for_target, parse_asm, AsmItem};
    let (elf, _) = mica_audit::select_bundle_slice(image, expected).map_err(|e| e.to_string())?;
    let (target, range) = mica_audit::elf::text_range(elf).map_err(|e| e.to_string())?;
    if let Some(hint) = expected {
        if hint != target {
            return Err(format!(
                "target mismatch: ELF is {}, requested {}",
                target.name(),
                hint.name()
            ));
        }
    }
    let code = &elf[range];
    let mut counts = std::collections::BTreeMap::new();
    for word in decode_text_section(code, target).map_err(|e| e.to_string())? {
        if word.text == "s_code_end" {
            continue;
        }
        let mnemonic = word
            .text
            .split_whitespace()
            .next()
            .ok_or("empty instruction")?;
        let entry = counts.entry(mnemonic.to_owned()).or_insert([0, 0]);
        entry[0] += 1;
        let Ok(items) = parse_asm(&word.text) else {
            continue;
        };
        let [AsmItem::Instruction(ins)] = items.as_slice() else {
            continue;
        };
        let rel = if mnemonic == "s_branch"
            || mnemonic.starts_with("s_cbranch_")
            || mnemonic == "s_call_b64"
        {
            let Some(dest) = word
                .text
                .split_whitespace()
                .last()
                .and_then(|s| s.strip_prefix(".L"))
                .and_then(|s| i64::from_str_radix(s, 16).ok())
            else {
                continue;
            };
            let bytes = dest - word.offset as i64 - 4;
            if bytes % 4 != 0 {
                continue;
            }
            let Ok(dwords) = i16::try_from(bytes / 4) else {
                continue;
            };
            Some(dwords)
        } else {
            None
        };
        if let Ok(bytes) = encode_instruction_for_target(ins, rel, target) {
            entry[1] += usize::from(bytes == code[word.offset..word.offset + word.size]);
        }
    }
    Ok(counts)
}

/// Lift explicit wait regions into IR. Labels, raw immediates and every
/// other instruction are fences. Reassemble branches after compaction.
pub fn compact_waits(image: &[u8]) -> Result<Vec<u8>, String> {
    use mica_ir::{Instr, InstrMod};
    use mica_isa::{parse_asm, AsmItem, ParsedMod};
    mica_audit::elf::single_entry_text(image).map_err(|e| e.0)?;
    let original = roundtrip_co(image, None)?;
    let mut body = String::new();
    let mut run = vec![];
    let mut saw_endpgm = false;
    let mut trailing_pad = false;
    let flush = |run: &mut Vec<Instr>, body: &mut String| {
        if let Some(wait) = mica_passes::waitcnt::fold_waits(run) {
            writeln!(body, "{}", wait.render(&[])).unwrap();
            run.clear();
        }
    };
    for item in parse_asm(&original.assembly).map_err(|e| e.to_string())? {
        match item {
            AsmItem::Directive { .. } => continue,
            AsmItem::Label { name, .. } => {
                if trailing_pad {
                    return Err(format!("unsupported label after s_code_end at {name}"));
                }
                flush(&mut run, &mut body);
                writeln!(body, "{name}:").unwrap();
            }
            AsmItem::Instruction(ins) => {
                if ins.mnemonic == "s_code_end" && saw_endpgm {
                    trailing_pad = true;
                    continue;
                }
                if trailing_pad
                    || ins.mnemonic.contains("pc_")
                    || ins.mnemonic.starts_with("s_call")
                    || ins.mnemonic.starts_with("s_rfe")
                {
                    return Err(format!("unsupported control flow at {}", ins.text));
                }
                if ins.mnemonic == "s_waitcnt" && ins.operands.is_empty() && !ins.mods.is_empty() {
                    let mods = ins
                        .mods
                        .into_iter()
                        .map(|m| match m {
                            ParsedMod::WaitCount { counter, value } => {
                                Ok(InstrMod::WaitCnt { counter, value })
                            }
                            _ => Err("unexpected wait modifier"),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    run.push(Instr::op(ins.mnemonic, vec![], vec![], mods));
                    continue;
                }
                flush(&mut run, &mut body);
                if ins.mnemonic == "s_endpgm" {
                    saw_endpgm = true;
                }
                writeln!(body, "{}", ins.text).unwrap();
            }
        }
    }
    if !saw_endpgm {
        return Err("expected terminal s_endpgm".into());
    }
    let mut code = assemble_text_body_for_target(&body, original.target)?;
    let padding = original
        .encoded
        .len()
        .checked_sub(code.len())
        .ok_or("text grew")?;
    for _ in 0..padding / 4 {
        code.extend(0xbf9f0000u32.to_le_bytes());
    }
    let checked = verify(&code, original.target, original.offset)?;
    if !mica_passes::verify_asm_waits(&checked.assembly, original.target).is_empty()
        || !mica_passes::hazards::audit_asm_hazards_for_target(&checked.assembly, checked.target)
            .is_empty()
    {
        return Err("post-pass wait or hazard diagnostics".into());
    }
    mica_passes::rewrite::equiv::verify_asm_equivalence(
        &original.assembly,
        &checked.assembly,
        original.target,
    )?;
    let mut result = image.to_vec();
    result[original.offset..original.offset + original.encoded.len()].copy_from_slice(&code);
    Ok(result)
}

/// Output ELF image and rewrite statistics from [`optimize_waits`].
#[derive(Clone, Debug)]
pub struct WaitOptArtifact {
    /// Rewritten ELF image with identical size and preserved non-`.text` bytes.
    pub image: Vec<u8>,
    /// Static counts recorded during wait optimization.
    pub stats: mica_passes::rewrite::WaitOptStats,
    /// Independent validation of the final encoded slices and surrounding layout.
    pub equivalence: mica_passes::rewrite::equiv::EquivalenceReport,
}

/// Optimize explicit waits in all isolated kernel slices and verify wait/hazard safety.
pub fn optimize_waits(image: &[u8]) -> Result<WaitOptArtifact, String> {
    rewrite_image(image, mica_passes::rewrite::optimize_asm_waits)
}

/// Apply scheduling and wait optimization to a code object or offload bundle.
pub fn optimize_binary(image: &[u8]) -> Result<WaitOptArtifact, String> {
    rewrite_image(image, mica_passes::rewrite::optimize_binary_asm)
}

fn repack_for_waits(bytes: &[u8], original: &VerifiedText) -> Result<Vec<u8>, String> {
    use repair::Repack;
    let target = original.target;
    let edits = repair::repack(&original.assembly, target)?;
    let words = decode_text_section(bytes, target).map_err(|e| e.to_string())?;
    let mut output = Vec::with_capacity(bytes.len());
    for (i, word) in words.iter().enumerate() {
        if let Some(edit) = edits.get(&i) {
            let text: &str = match edit {
                Repack::Compact(text) if word.size == 8 => text,
                Repack::Replace(text) if word.size == 4 => text,
                Repack::Remove if word.size == 4 => continue,
                Repack::Before(text) => text,
                _ => return Err("invalid compact instruction width".into()),
            };
            let encoded = assemble_text_body_for_target(text, target)?;
            let check = decode_text_section(&encoded, target).map_err(|e| e.to_string())?;
            if encoded.len() != 4 || check.len() != 1 || check[0].text != text {
                return Err("unexpected pipeline repair encoding".into());
            }
            output.extend(encoded);
            if !matches!(edit, Repack::Before(_)) {
                continue;
            }
        }
        output.extend_from_slice(&bytes[word.offset..word.offset + word.size]);
    }
    if output.len() != bytes.len() {
        return Err("pipeline repair changed kernel size".into());
    }
    Ok(output)
}

fn repair_leaf(original: &VerifiedText, allow_repack: bool) -> Result<Vec<u8>, String> {
    let target = original.target;
    let asm = leaf::repair(&original.assembly, target, allow_repack)?;
    if asm == original.assembly {
        return Ok(original.encoded.clone());
    }
    let code = reencode_text(&format!("// {}\n.text\n{asm}", target.name()))?;
    // Inspect the actual encodings. The canonical labels include their byte
    // offsets and saving a PC also exposes the location of the next word.
    let anchors = |bytes: &[u8]| {
        decode_text_section(bytes, target)
            .map_err(|e| e.to_string())
            .map(|words| {
                words
                    .into_iter()
                    .filter(|w| {
                        w.text.contains(".L") || w.text.contains("pc_b64") || w.text == "s_endpgm"
                    })
                    .map(|w| (w.offset, w.text))
                    .collect::<Vec<_>>()
            })
    };
    if code.len() != original.encoded.len() || anchors(&code)? != anchors(&original.encoded)? {
        return Err("packed leaf repair changed a control-flow address".into());
    }
    Ok(code)
}

/// Strengthen explicit counters or replace one-state NOPs at fixed offsets.
/// This repairs a rejected baseline and makes no equivalence claim about its original races.
pub fn repair_waits(image: &[u8]) -> Result<Vec<u8>, String> {
    repair_waits_with_options(image, false)
}

/// Optionally compact integer instructions or schedule independent work within a block.
/// Instruction offsets inside a block may change. Branches and labels stay fixed.
pub fn repair_waits_with_options(image: &[u8], allow_repack: bool) -> Result<Vec<u8>, String> {
    let mut result = image.to_vec();
    for slice in mica_audit::elf::rewritable_kernel_slices(image).map_err(|e| e.0)? {
        let start = slice.file_offset;
        let bytes = &image[start..start + slice.len];
        let target = slice.target;
        let original = verify(bytes, target, start)?;
        if leaf::applies(&original.assembly, target) {
            let code = repair_leaf(&original, allow_repack)?;
            result[start..start + slice.len].copy_from_slice(&code);
            continue;
        }
        let mut reference = None;
        let plan = match repair::plan(&original.assembly, target) {
            Ok(plan) => plan,
            Err(_) if allow_repack => {
                let repacked = repack_for_waits(bytes, &original)?;
                let base = verify(&repacked, target, start)?;
                let dst = &mut result[start..start + slice.len];
                if let Some(order) = repair::schedule_delays(&base.assembly, target)? {
                    let words =
                        decode_text_section(&repacked, target).map_err(|e| e.to_string())?;
                    let mut reordered = Vec::with_capacity(repacked.len());
                    for i in order {
                        let word = words.get(i).ok_or("invalid pipeline repair source")?;
                        reordered
                            .extend_from_slice(&repacked[word.offset..word.offset + word.size]);
                    }
                    if reordered.len() != dst.len() {
                        return Err("pipeline scheduling changed kernel size".into());
                    }
                    let scheduled = verify(&reordered, target, start)?;
                    let plan = repair::plan(&scheduled.assembly, target)?;
                    reference = Some(repair::padded_reference(&base.assembly, target, &plan)?);
                    dst.copy_from_slice(&reordered);
                    plan
                } else {
                    dst.copy_from_slice(&repacked);
                    repair::plan(&base.assembly, target)?
                }
            }
            Err(err) => return Err(err),
        };
        let words = decode_text_section(&result[start..start + slice.len], target)
            .map_err(|e| e.to_string())?;
        for (&idx, wait) in &plan {
            let word = words.get(idx).ok_or("invalid wait repair index")?;
            let patch = assemble_text_body_for_target(wait, target)?;
            if word.size != 4 || patch.len() != 4 || !wait.starts_with("s_waitcnt ") {
                return Err("invalid wait repair instruction".into());
            }
            let pos = start + word.offset;
            if word.text != "s_nop 0" {
                // Only VM and LGKM bits may be cleared. Preserve EXP and reserved fields.
                let before = u32::from_le_bytes(result[pos..pos + 4].try_into().unwrap());
                let after = u32::from_le_bytes(patch[..].try_into().unwrap());
                if !word.text.starts_with("s_waitcnt ")
                    || after & !before != 0
                    || (before ^ after) & !0xcf0f != 0
                {
                    return Err("wait repair would change a protected field".into());
                }
            }
            result[pos..pos + 4].copy_from_slice(&patch);
        }
        let checked = verify(&result[start..start + slice.len], target, start)?;
        if !mica_passes::verify_asm_waits(&checked.assembly, target).is_empty()
            || !mica_passes::hazards::audit_asm_hazards_for_target(&checked.assembly, target)
                .is_empty()
        {
            return Err("post-repair wait or hazard diagnostic".into());
        }
        if let Some(reference) = reference {
            mica_passes::rewrite::equiv::verify_asm_equivalence(
                &reference,
                &checked.assembly,
                target,
            )?;
        }
    }
    Ok(result)
}

fn rewrite_image(
    image: &[u8],
    pass: fn(&str, Target) -> Result<mica_passes::rewrite::WaitRewrite, String>,
) -> Result<WaitOptArtifact, String> {
    let slices = mica_audit::elf::rewritable_kernel_slices(image).map_err(|e| e.0)?;
    let mut result = image.to_vec();
    let mut total_stats = mica_passes::rewrite::WaitOptStats::default();

    let mut reports = Vec::with_capacity(slices.len());
    for slice in &slices {
        let slice_bytes = &image[slice.file_offset..slice.file_offset + slice.len];
        let original = verify(slice_bytes, slice.target, slice.file_offset)?;
        let rewritten = pass(&original.assembly, original.target)?;
        let mut code = assemble_text_body_for_target(&rewritten.assembly, original.target)?;
        let padding = original
            .encoded
            .len()
            .checked_sub(code.len())
            .ok_or("text grew")?;
        for _ in 0..padding / 4 {
            code.extend(0xbf9f0000u32.to_le_bytes());
        }
        let checked = verify(&code, original.target, original.offset)?;
        reports.push(mica_passes::rewrite::equiv::verify_asm_equivalence(
            &original.assembly,
            &checked.assembly,
            original.target,
        )?);
        result[slice.file_offset..slice.file_offset + slice.len].copy_from_slice(&code);
        total_stats += &rewritten.stats;
    }
    Ok(WaitOptArtifact {
        equivalence: check_layout_and_sum(image, &result, &slices, |i, _| Ok(reports[i].clone()))?,
        image: result,
        stats: total_stats,
    })
}

/// Combined static analysis report for a verified AMDGPU code object.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BinaryAnalysis {
    /// Target architecture name (`"gfx942"` or `"gfx950"`).
    pub target: &'static str,
    /// Selected function within the target member.
    pub symbol: String,
    /// Size of the selected function in bytes.
    pub text_bytes: usize,
    /// Static instruction mix, stall-cycle proxy, and register pressure metrics.
    pub metrics: mica_passes::rewrite::metrics::StaticMetrics,
}

/// A verified kernel slice and its immutable analysis, independent of the rewrite verifier.
pub struct PreparedBinary {
    target: Target,
    symbol: String,
    text_bytes: usize,
    kernel: PreparedKernel,
}

impl PreparedBinary {
    /// Resolve a unique target and function before decoding instructions or computing occupancy.
    pub fn new(
        image: &[u8],
        expected: Option<Target>,
        symbol: Option<&str>,
    ) -> Result<Self, String> {
        let (target, offset, entry) =
            mica_audit::elf::select_kernel(image, expected, symbol).map_err(|e| e.0)?;
        let listing = verify(&entry.code_bytes, target, offset)?;
        let mut kernel = PreparedKernel::new(&listing.assembly, target)?;
        if let Some(desc) = &entry.descriptor {
            let wgsize = entry.metadata.as_ref().and_then(|m| {
                if let Some(mica_audit::MpValue::Array(s)) = m.get(".reqd_workgroup_size") {
                    let x = s.first()?.as_u64()? as u32;
                    let y = s.get(1).and_then(|v| v.as_u64()).unwrap_or(1) as u32;
                    let z = s.get(2).and_then(|v| v.as_u64()).unwrap_or(1) as u32;
                    return Some(x.saturating_mul(y).saturating_mul(z));
                }
                m.get(".max_flat_workgroup_size")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32)
            });
            mica_passes::rewrite::pressure::enrich_occupancy(
                &mut kernel.metrics.pressure,
                target,
                desc.allocated_unified_vgprs,
                desc.vgpr_split,
                desc.agpr_count,
                desc.allocated_sgprs,
                desc.lds_bytes,
                wgsize,
            );
        }
        Ok(Self {
            target,
            symbol: entry.name,
            text_bytes: entry.code_size,
            kernel,
        })
    }

    /// Read the static metrics used for simulation.
    pub fn analysis(&self) -> BinaryAnalysis {
        BinaryAnalysis {
            target: self.target.name(),
            symbol: self.symbol.clone(),
            text_bytes: self.text_bytes,
            metrics: self.kernel.metrics.clone(),
        }
    }

    /// Simulate one loop count with fresh queues and registers.
    pub fn simulate(
        &self,
        loop_iters: u32,
        waves_override: Option<u32>,
    ) -> Result<CycleStallReport, String> {
        self.kernel.simulate(&PerfConfig {
            loop_iters,
            waves_override,
            ..Default::default()
        })
    }

    /// Simulate while recording a bounded event stream.
    pub fn timeline(
        &self,
        loop_iters: u32,
        waves_override: Option<u32>,
        max_events: usize,
    ) -> Result<CycleTimelineReport, String> {
        self.kernel.timeline(
            &PerfConfig {
                loop_iters,
                waves_override,
                ..Default::default()
            },
            max_events,
        )
    }
}

/// Analyze the unique kernel in a code object.
pub fn analyze_binary(image: &[u8]) -> Result<BinaryAnalysis, String> {
    Ok(PreparedBinary::new(image, None, None)?.analysis())
}

/// Simulate multi-wavefront SIMD cycles and stalls for a single kernel.
pub fn simulate_binary_perf(
    image: &[u8],
    loop_iters: u32,
    waves_override: Option<u32>,
) -> Result<CycleStallReport, String> {
    PreparedBinary::new(image, None, None)?.simulate(loop_iters, waves_override)
}

/// Simulate a single kernel and capture its bounded instruction timeline.
pub fn simulate_binary_perf_timeline(
    image: &[u8],
    loop_iters: u32,
    waves_override: Option<u32>,
    max_events: usize,
) -> Result<CycleTimelineReport, String> {
    PreparedBinary::new(image, None, None)?.timeline(loop_iters, waves_override, max_events)
}

/// Independently verify binary rewrite equivalence over ELF layout, CFG, dependencies, and hazards.
pub fn verify_binary_equivalence(
    original: &[u8],
    candidate: &[u8],
) -> Result<mica_passes::rewrite::equiv::EquivalenceReport, String> {
    if original.len() != candidate.len() {
        return Err("ELF metadata or section layout changed".into());
    }
    let slices = mica_audit::elf::rewritable_kernel_slices(original).map_err(|e| e.0)?;
    check_layout_and_sum(original, candidate, &slices, |_, s| {
        let obytes = &original[s.file_offset..s.file_offset + s.len];
        let cbytes = &candidate[s.file_offset..s.file_offset + s.len];

        let before = verify(obytes, s.target, s.file_offset)?;
        let after = verify(cbytes, s.target, s.file_offset)?;
        mica_passes::rewrite::equiv::verify_asm_equivalence(
            &before.assembly,
            &after.assembly,
            s.target,
        )
    })
}

fn check_layout_and_sum(
    original: &[u8],
    candidate: &[u8],
    slices: &[mica_audit::elf::KernelTextSlice],
    mut report: impl FnMut(
        usize,
        &mica_audit::elf::KernelTextSlice,
    ) -> Result<mica_passes::rewrite::equiv::EquivalenceReport, String>,
) -> Result<mica_passes::rewrite::equiv::EquivalenceReport, String> {
    // Verify every non-kernel byte across the ELF/bundle is byte-identical.
    let mut cursor = 0usize;
    for s in slices {
        if original[cursor..s.file_offset] != candidate[cursor..s.file_offset] {
            return Err("ELF metadata or section layout changed".into());
        }
        cursor = s.file_offset + s.len;
    }
    if original[cursor..] != candidate[cursor..] {
        return Err("ELF metadata or section layout changed".into());
    }

    let mut agg = mica_passes::rewrite::equiv::EquivalenceReport {
        target: slices
            .iter()
            .map(|s| s.target.name())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
            .join(","),
        kernels_checked: slices.len(),
        verified: true,
        scope: "cfg+dependency-dag+audit".to_owned(),
        blocks_checked: 0,
        ops_checked: 0,
        dep_edges_checked: 0,
        reordered_ops: 0,
        cross_block_moves: 0,
        waits_before: 0,
        waits_after: 0,
        nops_before: 0,
        nops_after: 0,
    };
    for (i, slice) in slices.iter().enumerate() {
        let rep = report(i, slice)?;
        agg.blocks_checked += rep.blocks_checked;
        agg.ops_checked += rep.ops_checked;
        agg.dep_edges_checked += rep.dep_edges_checked;
        agg.reordered_ops += rep.reordered_ops;
        agg.cross_block_moves += rep.cross_block_moves;
        agg.waits_before += rep.waits_before;
        agg.waits_after += rep.waits_after;
        agg.nops_before += rep.nops_before;
        agg.nops_after += rep.nops_after;
    }
    if agg.cross_block_moves > 0 {
        agg.scope = "cfg+dependency-dag+cross-block+audit".to_owned();
    }
    Ok(agg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_padding_and_backward_branch() {
        let code = [
            0xbf800000u32,
            0xbf82fffe,
            0xbf9f0000,
            0xbf810000,
            0xbf9f0000,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
        for target in [Target::Gfx942, Target::Gfx950] {
            let result = verify(&code, target, 0).unwrap();
            assert_eq!(result.instructions, 3);
            assert_eq!(result.encoded, code);
            assert_eq!(result.assembly.matches("s_code_end").count(), 2);
            assert!(result.assembly.contains(".L0:"));
            assert!(verify(&code[8..12], target, 0).is_err());
            assert!(verify(&code[..7], target, 0).is_err());
        }
    }
}
