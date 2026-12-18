//! Deterministic CDNA 3/4 compilation pipeline, AMDHSA `.s` assembly renderer,
//! and native ELF64 `.co` code-object emitter.

pub mod elf;
pub mod pipeline;
pub mod roundtrip;

pub use elf::{assemble_external, emit_code_object};
pub use pipeline::{compile_program, CompileArtifact, CompileOptions, KernelManifest};
