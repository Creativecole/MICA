//! Validate input values, tuple assignments and the reported resource footprint.

use super::{
    file_index, file_limit, push_violation, round_up_u32, RegAllocClaim, RegAllocViolation,
    ValueIndex,
};
use mica_ir::{Operand, Program, RegFile, WaitTarget};
use mica_isa::TargetSpec;
use std::collections::{BTreeMap, BTreeSet};

fn tuple_alignment(file: RegFile, count: u16) -> u16 {
    match (file, count) {
        (RegFile::S, 2) => 2,
        (RegFile::S, 3..) => 4,
        (RegFile::V | RegFile::A, 2..) => 2,
        _ => 1,
    }
}

pub(super) fn check_value_table_and_assignments<'a>(
    virtual_prog: &'a Program,
    claim: &RegAllocClaim,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> ValueIndex<'a> {
    let mut by_id = BTreeMap::new();
    let mut missing_reported = BTreeSet::new();

    for (idx, v) in virtual_prog.values.iter().enumerate() {
        if by_id.insert(v.id.0, v).is_some() {
            push_violation(
                violations,
                "VALUE_TABLE_DUPLICATE_ID",
                format!("duplicate virtual value id {} in value table", v.id.0),
                None,
                vec![v.id.0],
                None,
            );
        }
        if v.id.0 as usize != idx {
            push_violation(
                violations,
                "VALUE_TABLE_ID_MISMATCH",
                format!(
                    "value table entry {idx} ('{}') has id {} instead of {idx}",
                    v.name, v.id.0
                ),
                None,
                vec![v.id.0],
                None,
            );
        }
        if v.dwords == 0 {
            push_violation(
                violations,
                "VALUE_INVALID_DWORDS",
                format!("virtual value '{}' (id {}) has zero dwords", v.name, v.id.0),
                None,
                vec![v.id.0],
                None,
            );
        }
        if !v.align.is_power_of_two() {
            push_violation(
                violations,
                "VALUE_INVALID_ALIGN",
                format!(
                    "virtual value '{}' (id {}) requires positive power-of-two alignment",
                    v.name, v.id.0
                ),
                None,
                vec![v.id.0],
                None,
            );
        }
        if !claim.assignments.contains_key(&v.id.0) {
            missing_reported.insert(v.id.0);
            push_violation(
                violations,
                "MISSING_ASSIGNMENT",
                format!(
                    "virtual value '{}' (id {}) has no physical register assignment in claim",
                    v.name, v.id.0
                ),
                None,
                vec![v.id.0],
                None,
            );
        }
    }

    for &vid in claim.assignments.keys() {
        if !by_id.contains_key(&vid) {
            push_violation(
                violations,
                "UNKNOWN_ASSIGNMENT_ID",
                format!("claim contains assignment for unknown virtual value id {vid}"),
                None,
                vec![vid],
                None,
            );
        }
    }

    let val_index = ValueIndex { by_id };

    for (i, ins) in virtual_prog.instrs.iter().enumerate() {
        for op in ins.dsts.iter().chain(&ins.srcs) {
            if let Some((id, range)) = super::operand_phys_range(op, &val_index, claim) {
                let alignment = tuple_alignment(range.file, range.count);
                if range.start % alignment != 0 {
                    push_violation(
                        violations,
                        "ALIGNMENT_VIOLATION",
                        format!(
                            "instruction {i} uses a misaligned {} tuple at {}{} (alignment {alignment})",
                            range.file.letter(),
                            range.file.letter(),
                            range.start
                        ),
                        Some(i),
                        id.into_iter().collect(),
                        Some((range.file, range.start, range.count)),
                    );
                }
            }
            match op {
                Operand::Virt(id) => {
                    if val_index.get(id.0).is_none() {
                        push_violation(
                            violations,
                            "UNKNOWN_VIRTUAL_VALUE",
                            format!(
                                "instruction {i} references unknown virtual value id {}",
                                id.0
                            ),
                            Some(i),
                            vec![id.0],
                            None,
                        );
                    } else if !claim.assignments.contains_key(&id.0)
                        && missing_reported.insert(id.0)
                    {
                        push_violation(
                            violations,
                            "MISSING_ASSIGNMENT",
                            format!(
                                "referenced virtual value id {} at instruction {i} has no assignment",
                                id.0
                            ),
                            Some(i),
                            vec![id.0],
                            None,
                        );
                    }
                }
                Operand::VirtSlice { id, offset, dwords } => {
                    if let Some(def) = val_index.get(id.0) {
                        let valid_slice = *dwords > 0
                            && offset.checked_add(*dwords).is_some_and(|e| e <= def.dwords);
                        if !valid_slice {
                            push_violation(
                                violations,
                                "INVALID_VIRT_SLICE",
                                format!(
                                    "instruction {i} slices '{}' (id {}, width {}) with offset={offset}, dwords={dwords}",
                                    def.name, id.0, def.dwords
                                ),
                                Some(i),
                                vec![id.0],
                                None,
                            );
                        }
                        if !claim.assignments.contains_key(&id.0) && missing_reported.insert(id.0) {
                            push_violation(
                                violations,
                                "MISSING_ASSIGNMENT",
                                format!(
                                    "sliced virtual value id {} at instruction {i} has no assignment",
                                    id.0
                                ),
                                Some(i),
                                vec![id.0],
                                None,
                            );
                        }
                    } else {
                        push_violation(
                            violations,
                            "UNKNOWN_VIRTUAL_VALUE",
                            format!("instruction {i} slices unknown virtual value id {}", id.0),
                            Some(i),
                            vec![id.0],
                            None,
                        );
                    }
                }
                Operand::Phys { file, start, count } => {
                    let limit = file_limit(spec, *file);
                    let valid = *count > 0 && start.checked_add(*count).is_some_and(|e| e <= limit);
                    if !valid {
                        push_violation(
                            violations,
                            "EXPLICIT_PHYS_OUT_OF_RANGE",
                            format!(
                                "instruction {i} explicit physical range {}[{start}:+{count}] exceeds {} limit ({limit})",
                                file.letter(),
                                spec.name
                            ),
                            Some(i),
                            vec![],
                            Some((*file, *start, *count)),
                        );
                    }
                }
                _ => {}
            }
        }
        if let Some(WaitTarget::Values(vs)) = &ins.wait_directive {
            for &id in vs {
                if val_index.get(id.0).is_none() {
                    push_violation(
                        violations,
                        "UNKNOWN_VIRTUAL_VALUE",
                        format!(
                            "wait directive at instruction {i} references unknown virtual value id {}",
                            id.0
                        ),
                        Some(i),
                        vec![id.0],
                        None,
                    );
                }
            }
        }
    }

    val_index
}

pub(super) fn check_assignments_and_limits(
    virtual_prog: &Program,
    claim: &RegAllocClaim,
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) -> [u32; 3] {
    let mut allocated = [0u32; 3];

    for v in &virtual_prog.values {
        let Some(&start) = claim.assignments.get(&v.id.0) else {
            continue;
        };

        if let Some(pinned) = v.pinned {
            if start != pinned {
                push_violation(
                    violations,
                    "PINNED_MISMATCH",
                    format!(
                        "pinned value '{}' (id {}) requires {}{pinned}, but claim assigns {}{start}",
                        v.name,
                        v.id.0,
                        v.file.letter(),
                        v.file.letter()
                    ),
                    None,
                    vec![v.id.0],
                    Some((v.file, start, v.dwords)),
                );
            }
        }

        let align = v.align.max(tuple_alignment(v.file, v.dwords));
        if start % align != 0 {
            push_violation(
                violations,
                "ALIGNMENT_VIOLATION",
                format!(
                    "value '{}' (id {}) assigned {}{start} violates required alignment {align}",
                    v.name,
                    v.id.0,
                    v.file.letter()
                ),
                None,
                vec![v.id.0],
                Some((v.file, start, v.dwords)),
            );
        }

        let limit = file_limit(spec, v.file);
        match start.checked_add(v.dwords) {
            Some(end) if end <= limit => {}
            _ => {
                push_violation(
                    violations,
                    "PHYS_RANGE_EXCEEDS_LIMIT",
                    format!(
                        "value '{}' (id {}) assigned {}[{start}:+{}] exceeds {} limit ({limit})",
                        v.name,
                        v.id.0,
                        v.file.letter(),
                        v.dwords,
                        spec.name
                    ),
                    None,
                    vec![v.id.0],
                    Some((v.file, start, v.dwords)),
                );
            }
        }

        let end_u32 = u32::from(start) + u32::from(v.dwords);
        let fi = file_index(v.file);
        allocated[fi] = allocated[fi].max(end_u32);
    }

    for ins in &virtual_prog.instrs {
        for op in ins.dsts.iter().chain(&ins.srcs) {
            if let Operand::Phys { file, start, count } = op {
                let end_u32 = u32::from(*start) + u32::from(*count);
                let fi = file_index(*file);
                allocated[fi] = allocated[fi].max(end_u32);
            }
        }
    }

    let vgpr_alloc = allocated[0];
    let sgpr_alloc = allocated[1];
    let agpr_alloc = allocated[2];

    if sgpr_alloc > spec.max_sgprs_per_wave {
        push_violation(
            violations,
            "SGPR_LIMIT_EXCEEDED",
            format!(
                "allocated SGPRs ({sgpr_alloc}) exceed {} hardware limit ({})",
                spec.name, spec.max_sgprs_per_wave
            ),
            None,
            vec![],
            None,
        );
    }

    if agpr_alloc > 0 {
        let unified = round_up_u32(vgpr_alloc.max(1), spec.accum_granule) + agpr_alloc;
        if unified > spec.unified_vgpr_per_simd {
            push_violation(
                violations,
                "UNIFIED_VGPR_AGPR_EXCEEDS_LIMIT",
                format!(
                    "unified VGPR+AGPR footprint ({unified} = round_up({}, {}) + {agpr_alloc}) exceeds {} SIMD limit ({})",
                    vgpr_alloc.max(1),
                    spec.accum_granule,
                    spec.name,
                    spec.unified_vgpr_per_simd
                ),
                None,
                vec![],
                None,
            );
        }
    }

    allocated
}

pub(super) fn check_resource_consistency(
    claim: &RegAllocClaim,
    recomputed_allocated: [u32; 3],
    recomputed_peak_live: [u32; 3],
    spec: &TargetSpec,
    violations: &mut Vec<RegAllocViolation>,
) {
    let claimed_alloc = [
        (
            RegFile::V,
            "VGPR",
            claim.vgpr_allocated,
            recomputed_allocated[0],
        ),
        (
            RegFile::S,
            "SGPR",
            claim.sgpr_allocated,
            recomputed_allocated[1],
        ),
        (
            RegFile::A,
            "AGPR",
            claim.agpr_allocated,
            recomputed_allocated[2],
        ),
    ];
    for (_file, label, claimed, actual) in claimed_alloc {
        if claimed != actual {
            push_violation(
                violations,
                "RESOURCE_ALLOCATED_MISMATCH",
                format!(
                    "claimed {label} allocated dwords ({claimed}) does not match independently recomputed value ({actual})"
                ),
                None,
                vec![],
                None,
            );
        }
    }

    if claim.agpr_allocated > 0 {
        let claimed_unified =
            round_up_u32(claim.vgpr_allocated.max(1), spec.accum_granule) + claim.agpr_allocated;
        if claimed_unified > spec.unified_vgpr_per_simd {
            push_violation(
                violations,
                "UNIFIED_VGPR_AGPR_EXCEEDS_LIMIT",
                format!(
                    "claimed unified VGPR+AGPR ({claimed_unified}) exceeds {} limit ({})",
                    spec.name, spec.unified_vgpr_per_simd
                ),
                None,
                vec![],
                None,
            );
        }
    }

    let claimed_peaks = [
        ("VGPR", claim.vgpr_peak_live, recomputed_peak_live[0]),
        ("SGPR", claim.sgpr_peak_live, recomputed_peak_live[1]),
        ("AGPR", claim.agpr_peak_live, recomputed_peak_live[2]),
    ];
    for (label, claimed_opt, actual) in claimed_peaks {
        if let Some(claimed) = claimed_opt {
            if claimed != actual {
                push_violation(
                    violations,
                    "RESOURCE_PEAK_LIVE_MISMATCH",
                    format!(
                        "claimed {label} peak live dwords ({claimed}) does not match independently recomputed value ({actual})"
                    ),
                    None,
                    vec![],
                    None,
                );
            }
        }
    }
}
