//! Checked disassembly of an entire executable section using the native encoder.
use std::collections::BTreeSet;
use std::fmt::Write;

use mica_isa::{table_decoder::decode_text_section, Target};

use crate::elf::assemble_text_body;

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
    let bytes = assemble_text_body(listing)?;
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

/// Read one AMDGPU ELF and verify its complete .text section.
pub fn roundtrip_co(image: &[u8], expected: Option<Target>) -> Result<VerifiedText, String> {
    let (target, range) = mica_audit::elf::text_range(image).map_err(|e| e.to_string())?;
    if let Some(hint) = expected {
        if hint != target {
            return Err(format!(
                "target mismatch: ELF is {}, requested {}",
                target.name(),
                hint.name()
            ));
        }
    }
    verify(&image[range.clone()], target, range.start)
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
    let encoded = assemble_text_body(&assembly)?;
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
