//! Pure-Rust AMDGPU ELF64 `.co` reader, MessagePack parser, and static kernel auditor.
//!
//! Inspects compiled code objects (including `__CLANG_OFFLOAD_BUNDLE__` archives) and
//! AMDGCN `.s` / `llvm-objdump` listings for occupancy, instruction mix, register spills,
//! `s_waitcnt` RAW/WAW bugs, CDNA manual wait-state hazards, and 32-bit address overflow risks.

pub mod audit;
mod bundle;
pub mod elf;
pub mod msgpack;

pub use audit::{
    audit_asm, audit_code_object, compute_ir_instruction_mix, AuditReport, InstructionMix,
};
pub use bundle::select_bundle_slice;
pub use elf::{
    read_code_object, unbundle_offload, CodeObject, ElfError, KernelDescInfo, KernelEntry,
};
pub use msgpack::{decode_msgpack, encode_msgpack, MpValue};
