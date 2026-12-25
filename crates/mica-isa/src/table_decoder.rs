//! Full table-driven AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) machine-code decoder.
//!
//! Decode tables in `crates/mica-isa/data/{gfx942,gfx950}/isa_table.json` are generated
//! deterministically by `tools/isagen.py` from AMD's official MIT-licensed Machine-Readable
//! GPU ISA XML specifications (`amdgpu_isa_cdna3.xml`, `amdgpu_isa_cdna4.xml`).
//!
//! All 20 CDNA encoding families are decoded without external tools (`llvm-objdump` is not
//! required on Windows or Linux): `SOPP`, `SOP1`, `SOPC`, `SOPK`, `SOP2`, `SMEM`, `VOP1`,
//! `VOPC`, `VOP2` (including `DPP16`, `SDWA`, and 32-bit literals), `VOP3`, `VOP3SD`,
//! `VOP3P`, `VOP3P_MFMA`, `VOP3PX2` (128-bit CDNA 4 scaled MFMA), `DS`, `MUBUF`, `MTBUF`,
//! `FLAT`, `GLOBAL`, and `SCRATCH`.

mod format;
mod memory;
mod scalar;
mod vector;

use crate::encoding::{CodecError, DecodedWord};
pub use crate::table::{is_gfx950_only_mnemonic, is_known_isa_mnemonic};
use crate::table::{table_for, TargetTable};
use crate::target::Target;

use format::read_u32;
use memory::{decode_ds, decode_flat_global_scratch, decode_mtbuf, decode_mubuf};
use scalar::{decode_smem, decode_sop1, decode_sop2, decode_sopc, decode_sopk, decode_sopp};
use vector::{
    decode_vop1, decode_vop2, decode_vop3, decode_vop3p, decode_vopc, try_decode_vop3px2,
};

/// Decodes a raw AMDGCN machine-code stream for `target` using the embedded AMD XML ISA tables.
pub fn decode_stream_for_target(
    bytes: &[u8],
    target: Target,
) -> Result<Vec<DecodedWord>, CodecError> {
    decode_section(bytes, target, false)
}

/// Decode all words, including explicit linker padding between functions.
pub fn decode_text_section(bytes: &[u8], target: Target) -> Result<Vec<DecodedWord>, CodecError> {
    decode_section(bytes, target, true)
}

fn decode_section(
    bytes: &[u8],
    target: Target,
    retain_padding: bool,
) -> Result<Vec<DecodedWord>, CodecError> {
    if bytes.len() % 4 != 0 {
        return Err(CodecError::new(
            Some(bytes.len()),
            "code byte stream length must be a multiple of 4",
        ));
    }
    let tbl = table_for(target);
    let mut out = Vec::new();
    let mut off = 0usize;

    while off < bytes.len() {
        let w0 = read_u32(bytes, off)?;
        // LLVM emits `s_code_end` (0xBF9F0000) as trailing padding between kernels in `.text`.
        if w0 == 0xBF9F_0000 {
            if retain_padding {
                out.push(DecodedWord {
                    offset: off,
                    size: 4,
                    text: "s_code_end".into(),
                });
                off += 4;
                continue;
            }
            if !bytes[off..]
                .chunks_exact(4)
                .all(|word| word == 0xBF9F_0000u32.to_le_bytes())
            {
                return Err(CodecError::new(
                    Some(off),
                    "unexpected data after s_code_end padding",
                ));
            }
            break;
        }
        let (size, text) = decode_one(bytes, off, w0, target, tbl)?;
        out.push(DecodedWord {
            offset: off,
            size,
            text,
        });
        off += size;
    }

    Ok(out)
}

fn decode_one(
    bytes: &[u8],
    off: usize,
    w0: u32,
    target: Target,
    tbl: &TargetTable,
) -> Result<(usize, String), CodecError> {
    // --- 1. SOPP / SOPC / SOP1 (bits [31:23] = 0x17F / 0x17E / 0x17D) ---
    match w0 >> 23 {
        0x17F => return decode_sopp(off, w0, tbl),
        0x17E => return decode_sopc(bytes, off, w0, tbl),
        0x17D => return decode_sop1(bytes, off, w0, tbl),
        _ => {}
    }

    // --- 2. SOPK (bits [31:28] == 0b1011 = 0xB, excluding SOP1/SOPC/SOPP above) ---
    if (w0 >> 28) == 0xB {
        return decode_sopk(bytes, off, w0, tbl);
    }

    // --- 3. SOP2 (bits [31:30] == 0b10, excluding SOPK/SOP1/SOPC/SOPP above) ---
    if (w0 >> 30) == 0b10 {
        return decode_sop2(bytes, off, w0, tbl);
    }

    // --- 4. VOP1 (bits [31:25] == 0b0111111 = 0x3F) ---
    if (w0 >> 25) == 0x3F {
        return decode_vop1(bytes, off, w0, tbl);
    }

    // --- 5. VOPC (bits [31:25] == 0b0111110 = 0x3E) ---
    if (w0 >> 25) == 0x3E {
        return decode_vopc(bytes, off, w0, tbl);
    }

    // --- 6. VOP2 (bit [31] == 0, excluding VOP1/VOPC above) ---
    if (w0 >> 31) == 0 {
        return decode_vop2(bytes, off, w0, tbl);
    }

    // --- 7. 64-bit / 128-bit encodings (bits [31:30] == 0b11) ---
    // Check 9-bit VOP3P / VOP3P_MFMA / VOP3PX2 prefix first: bits [31:23] == 0b110100111 = 0x1A7.
    if (w0 >> 23) == 0x1A7 {
        if target == Target::Gfx950 {
            if let Some(decoded) = try_decode_vop3px2(bytes, off, w0, tbl)? {
                return Ok(decoded);
            }
        }
        return decode_vop3p(bytes, off, w0, tbl);
    }

    match w0 >> 26 {
        0x30 => decode_smem(bytes, off, w0, tbl),
        0x34 => decode_vop3(bytes, off, w0, tbl),
        0x36 => decode_ds(bytes, off, w0, tbl),
        0x37 => decode_flat_global_scratch(bytes, off, w0, tbl),
        0x38 => decode_mubuf(bytes, off, w0, tbl),
        0x3A => decode_mtbuf(bytes, off, w0, tbl),
        _ => Err(CodecError::new(
            Some(off),
            format!("unrecognized CDNA instruction encoding word {w0:#010x}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_tables_load_for_both_targets() {
        assert!(table_for(Target::Gfx942).by_key.len() > 1400);
        assert!(table_for(Target::Gfx950).by_key.len() > 1500);
        assert!(is_known_isa_mnemonic("v_mfma_f32_16x16x16_bf16"));
        assert!(is_gfx950_only_mnemonic("ds_read_b64_tr_b8"));
        assert!(!is_gfx950_only_mnemonic("ds_read_b128"));
    }

    #[test]
    fn decodes_cdna4_transpose_read_and_mfma() {
        // Real CDNA4 `v_mfma_f32_32x32x64_f8f6f4` (0xd3ae0034, 0x02020914) +
        // `ds_read_b128` (0xd9fe0200, 0x240000da).
        let words: [u32; 4] = [0xD3AE_0034, 0x0202_0914, 0xD9FE_0200, 0x2400_00DA];
        let mut bytes = Vec::new();
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let decoded = decode_stream_for_target(&bytes, Target::Gfx950).unwrap();
        assert_eq!(decoded.len(), 2);
        assert!(decoded[0].text.starts_with("v_mfma_f32_32x32x64_f8f6f4 "));
        assert!(decoded[1].text.starts_with("ds_read_b128 "));
    }
}
