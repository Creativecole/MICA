//! AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) target specifications,
//! canonical instruction metadata, assembly reader, and reversible machine-code codec.

pub mod asm;
pub mod encoding;
pub mod op;
pub mod target;

pub use asm::{parse_asm, AsmError, AsmItem, ParsedInstruction, ParsedMod, ParsedOperand};
pub use encoding::{decode_stream, encode_instruction, CodecError, DecodedWord};
pub use op::{lookup_op, OpClass, OpSpec, WaitQueue};
pub use target::{Residency, Target, TargetSpec};
