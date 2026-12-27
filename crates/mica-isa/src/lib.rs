//! AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) target specifications,
//! canonical instruction metadata, assembly reader, and reversible machine-code codec.

pub mod asm;
pub mod encoding;
pub mod facts;
pub mod lds;
pub mod op;
pub(crate) mod table;
pub mod table_decoder;
pub mod table_encoder;
pub mod target;

pub use asm::{
    parse_asm, AsmError, AsmItem, DppControl, ParsedInstruction, ParsedMod, ParsedOperand,
};
pub use encoding::{
    decode_stream, encode_instruction, encode_instruction_for_target, CodecError, DecodedWord,
};
pub use op::{lookup_op, OpClass, OpSpec, WaitQueue};
pub use table::{
    is_gfx950_only_mnemonic, is_known_isa_mnemonic, known_isa_mnemonics, lookup_isa_operand_dirs,
    IsaOperandDir,
};
pub use table_decoder::decode_stream_for_target;
pub use target::{Residency, Target, TargetSpec};

fn mx_width(fmt: u32, default: u32) -> u32 {
    match fmt {
        0 | 1 => 8,
        2 | 3 => 6,
        4 => 4,
        _ => default,
    }
}
