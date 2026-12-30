//! Full explicit and implicit register read/write model for binary rewriting.

use mica_isa::{
    asm::{ParsedInstruction, ParsedOperand},
    facts, lookup_op, OpClass,
};

use crate::waitcnt::{physical_rw_sets, PhysReg, PhysRegMask};

pub(crate) const SPEC_SCC: u8 = 1 << 0;
pub(crate) const SPEC_VCC: u8 = 1 << 1;
pub(crate) const SPEC_EXEC: u8 = 1 << 2;
pub(crate) const SPEC_M0: u8 = 1 << 3;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FullRw {
    pub(crate) reads: Vec<PhysReg>,
    pub(crate) writes: Vec<PhysReg>,
    pub(crate) read_mask: PhysRegMask,
    pub(crate) write_mask: PhysRegMask,
    pub(crate) spec_reads: u8,
    pub(crate) spec_writes: u8,
    pub(crate) is_fence: bool,
}

fn named_special(op: &ParsedOperand) -> u8 {
    let ParsedOperand::Named(name) = op else {
        return 0;
    };
    match name.as_str() {
        "scc" | "src_scc" => SPEC_SCC,
        // Zero predicates observe both words of the underlying mask.
        "vcc" | "vcc_lo" | "vcc_hi" | "vccz" | "src_vccz" => SPEC_VCC,
        "exec" | "exec_lo" | "exec_hi" | "execz" | "src_execz" => SPEC_EXEC,
        "m0" => SPEC_M0,
        _ => 0,
    }
}

/// Computes explicit and implicit physical/special register accesses and fence flags.
pub(crate) fn full_rw(ins: &ParsedInstruction) -> FullRw {
    let spec = lookup_op(&ins.mnemonic, ins.has_lds_mod());
    let class = spec.map(|s| s.class);
    let mnem = ins.mnemonic.as_str();
    let (writes, reads) = physical_rw_sets(ins, class);
    let mut spec_reads = 0u8;
    let mut spec_writes = 0u8;
    crate::operands::asm_accesses(ins, class, |_, op, read, write| {
        let mask = named_special(op);
        if read {
            spec_reads |= mask;
        }
        if write {
            spec_writes |= mask;
        }
    });

    if facts::reads_implicit_scc(mnem) {
        spec_reads |= SPEC_SCC;
    }
    if facts::writes_implicit_scc(mnem) {
        spec_writes |= SPEC_SCC;
    }

    if facts::writes_implicit_vcc(mnem, ins.operands.len()) {
        spec_writes |= SPEC_VCC;
    }
    if facts::reads_implicit_vcc(mnem, ins.operands.len()) {
        spec_reads |= SPEC_VCC;
    }

    if facts::writes_implicit_exec(mnem) {
        spec_reads |= SPEC_EXEC;
        spec_writes |= SPEC_EXEC;
    }
    if mnem.starts_with("s_cbranch_exec")
        || matches!(
            class,
            Some(
                OpClass::Valu
                    | OpClass::Mfma
                    | OpClass::VmemLoad
                    | OpClass::VmemStore
                    | OpClass::VmemLdsDma
                    | OpClass::DsRead
                    | OpClass::DsWrite
                    | OpClass::ScratchLoad
                    | OpClass::ScratchStore
            )
        )
    {
        spec_reads |= SPEC_EXEC;
    }

    if matches!(
        class,
        Some(OpClass::VmemLdsDma | OpClass::DsRead | OpClass::DsWrite)
    ) || mnem.starts_with("s_sendmsg")
    {
        spec_reads |= SPEC_M0;
    }

    let is_fence = spec.is_none()
        || matches!(
            class,
            Some(
                OpClass::Branch | OpClass::Wait | OpClass::Barrier | OpClass::Nop | OpClass::Endpgm
            )
        )
        || facts::is_sys_or_mem_fence(mnem);

    let read_mask = PhysRegMask::from_slice(&reads);
    let write_mask = PhysRegMask::from_slice(&writes);
    FullRw {
        reads,
        writes,
        read_mask,
        write_mask,
        spec_reads,
        spec_writes,
        is_fence,
    }
}

/// Returns true if `src` writes any physical register read by `dst`.
#[inline]
pub(crate) fn has_raw_dep(src: &FullRw, dst: &FullRw) -> bool {
    src.write_mask.intersects(&dst.read_mask)
}

/// Returns true if reordering `a` and `b` would violate any register RAW/WAR/WAW hazard.
#[inline]
pub(crate) fn regs_conflict(a: &FullRw, b: &FullRw) -> bool {
    if ((a.spec_writes & b.spec_reads)
        | (a.spec_reads & b.spec_writes)
        | (a.spec_writes & b.spec_writes))
        != 0
    {
        return true;
    }
    a.write_mask.intersects(&b.read_mask)
        || a.write_mask.intersects(&b.write_mask)
        || a.read_mask.intersects(&b.write_mask)
}
