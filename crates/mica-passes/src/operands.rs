//! Explicit register effects for the optimizer, scoreboard and hazard passes.
//! The translation validators derive their own effects from the ISA tables.

use mica_ir::{Instr, InstrMod, Operand};
use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand},
    facts, OpClass,
};

fn preserves_lanes(key: &str, value: &str) -> bool {
    matches!(key, "row_mask" | "bank_mask" | "bound_ctrl")
        || (key == "dst_unused" && value.eq_ignore_ascii_case("unused_preserve"))
}

pub(crate) fn ir_reads_dst(ins: &Instr) -> bool {
    let name = ins.mnemonic.trim().to_ascii_lowercase();
    facts::is_rmw_dst(&name)
        || facts::is_lane_swap(&name)
        || (facts::atomic_data_inout(&name) && has_glc(ins))
        || ins
            .mods
            .iter()
            .any(|m| matches!(m, InstrMod::KeyVal{key, value} if preserves_lanes(key,value)))
}

pub(crate) fn has_glc(ins: &Instr) -> bool {
    ins.mods.iter().any(|m| {
        matches!(
            m,
            InstrMod::Flag(f)
                if f.eq_ignore_ascii_case("glc") || f.eq_ignore_ascii_case("sc0")
        )
    })
}

/// A swap may spell its second output as a source. Buffer atomics can use the
/// store form of the IR with the input/output data register in operand zero.
pub(crate) fn ir_writes(ins: &Instr) -> impl Iterator<Item = &Operand> {
    let name = ins.mnemonic.trim().to_ascii_lowercase();
    let extra = (ins.dsts.len() == 1 && facts::is_lane_swap(&name))
        || (ins.dsts.is_empty() && facts::atomic_data_inout(&name) && has_glc(ins));
    ins.dsts.iter().chain(ins.srcs.first().filter(|_| extra))
}

/// Visit each operand once, passing its position, read flag and write flag.
pub(crate) fn asm_accesses(
    ins: &ParsedInstruction,
    class: Option<OpClass>,
    mut visit: impl FnMut(usize, &ParsedOperand, bool, bool),
) {
    let name = ins.mnemonic.as_str();
    let n = ins.operands.len();
    let swap = facts::is_lane_swap(name);
    let glc = ins
        .mods
        .iter()
        .any(|m| matches!(m, ParsedMod::Flag(f) if f == "glc" || f == "sc0"));
    let returning = facts::is_returning_mem_atomic(name, glc);
    let no_dst = facts::is_read_only_salu(name)
        || (n == 2 && (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")))
        || (class == Some(OpClass::Branch)
            && !name.starts_with("s_call")
            && !name.starts_with("s_swappc_"))
        || matches!(
            class,
            Some(
                OpClass::Nop
                    | OpClass::Wait
                    | OpClass::Endpgm
                    | OpClass::Barrier
                    | OpClass::VmemLdsDma
            )
        )
        || (!returning
            && (facts::is_smem_non_load(name)
                || matches!(
                    class,
                    Some(OpClass::VmemStore | OpClass::DsWrite | OpClass::ScratchStore)
                )));
    let rmw =
        swap || facts::is_rmw_dst(name)
            || (returning && facts::atomic_data_inout(name))
            || ins.mods.iter().any(
                |m| matches!(m, ParsedMod::KeyValue{key, value} if preserves_lanes(key,value)),
            );
    let second_dst = swap
        || facts::has_vop_carry_sdst(name, n)
        || (n == 5
            && (name.starts_with("v_div_scale_")
                || name.starts_with("v_mad_i64_")
                || name.starts_with("v_mad_u64_")));
    for (i, op) in ins.operands.iter().enumerate() {
        let write = !no_dst && (i == 0 || (i == 1 && second_dst));
        let read = !write || (i == 0 && rmw) || swap;
        visit(i, op, read, write);
    }
}
