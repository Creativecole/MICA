//! Pure, deterministic compiler passes and independent verifiers for CDNA 3/4 IR.
//!
//! Only the opt-in scheduler reorders instructions. Each transform reads an
//! immutable [`mica_ir::Snapshot`] and produces a new [`mica_ir::Program`] or diagnostic list.

pub mod checks;
mod flow;
pub mod hazards;
mod operands;
pub mod regalloc;
pub mod rewrite;
pub mod schedule;
pub mod waitcnt;

#[cfg(test)]
mod passes_tests;

pub use checks::{audit_program, StaticAuditOptions};
pub use hazards::{audit_hazards, insert_hazards};
pub use regalloc::{allocate_registers, AllocationReport, FilePressure};
pub use waitcnt::{lower_waits, verify_asm_waits};
