//! Strict AMDGCN assembly (`.s`) and `llvm-objdump` disassembly reader.
//!
//! Parses labels, assembler directives, instructions, physical/named register
//! operands (`v0`, `v[4:7]`, `s[0:3]`, `a[0:3]`, `m0`, `vcc`, `exec`, `scc`),
//! integer/float immediates, and instruction modifiers (`offen`, `lds`, `nt`,
//! `offset:N`, `vmcnt(N)`, `lgkmcnt(N)`, `expcnt(N)`).

use std::fmt;

/// Error returned when parsing AMDGCN assembly fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmError {
    /// 1-based line number where the error occurred.
    pub line: usize,
    /// Human-readable cause.
    pub message: String,
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for AsmError {}

/// Register file letter for physical AMDGCN registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegFile {
    /// Vector GPR (`vN` / `v[N:M]`).
    V,
    /// Scalar GPR (`sN` / `s[N:M]`).
    S,
    /// Matrix Accumulator GPR (`aN` / `a[N:M]`).
    A,
}

impl RegFile {
    /// Lowercase single-letter prefix.
    pub const fn letter(self) -> char {
        match self {
            Self::V => 'v',
            Self::S => 's',
            Self::A => 'a',
        }
    }
}

/// One parsed operand of an assembly instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedOperand {
    /// Contiguous numbered register range in `file`, starting at `start` with `count` dwords.
    Reg {
        /// Register file (`v`, `s`, `a`).
        file: RegFile,
        /// First register index.
        start: u16,
        /// Number of consecutive 32-bit registers.
        count: u16,
    },
    /// Special named hardware register (`m0`, `vcc`, `vcc_lo`, `vcc_hi`, `exec`, `scc`, `null`, `off`).
    Named(String),
    /// Signed integer immediate (decimal or `0x` hex).
    Int(i64),
    /// Floating-point literal token (preserved verbatim).
    Float(String),
    /// Branch target label or symbolic operand.
    Symbol(String),
}

/// One parsed modifier attached to an instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedMod {
    /// Bare flag (`offen`, `idxen`, `lds`, `glc`, `slc`, `nt`, `sc0`, `sc1`, `clamp`).
    Flag(String),
    /// Key-value modifier (`offset:256`, `offset0:128`, `row_newbcast:0`, `row_mask:0xf`).
    KeyValue {
        /// Modifier key.
        key: String,
        /// Modifier value text.
        value: String,
    },
    /// Wait-counter clause (`vmcnt(24)`, `lgkmcnt(4)`, `expcnt(0)`).
    WaitCount {
        /// Counter name (`vmcnt`, `lgkmcnt`, `expcnt`).
        counter: String,
        /// Target outstanding count.
        value: u8,
    },
}

/// A parsed AMDGCN instruction with exact source metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedInstruction {
    /// Raw mnemonic as written (e.g. `v_mov_b32_dpp` or `buffer_load_dwordx4`).
    pub mnemonic: String,
    /// Positional operands in source order.
    pub operands: Vec<ParsedOperand>,
    /// Trailing modifiers (flags, `key:val`, or wait counts).
    pub mods: Vec<ParsedMod>,
    /// Optional byte offset extracted from `llvm-objdump` (`// 000000001234: ...` or `0x1234 ...`).
    pub byte_offset: Option<u64>,
    /// 1-based line number in the input text.
    pub line: usize,
    /// Original instruction text (comment stripped, trimmed).
    pub text: String,
}

impl ParsedInstruction {
    /// Returns true if the `lds` modifier flag is present (VMEM-to-LDS DMA).
    pub fn has_lds_mod(&self) -> bool {
        self.mods
            .iter()
            .any(|m| matches!(m, ParsedMod::Flag(f) if f.eq_ignore_ascii_case("lds")))
    }

    /// Returns parsed `(vmcnt, lgkmcnt, expcnt)` values if this is an `s_waitcnt` instruction.
    pub fn wait_counts(&self) -> (Option<u8>, Option<u8>, Option<u8>) {
        if let [ParsedOperand::Int(raw)] = self.operands.as_slice() {
            if let Ok(bits) = u16::try_from(*raw) {
                let (vm, exp, lgkm) = crate::encoding::decode_waitcnt_simm16(bits);
                return (vm, lgkm, exp);
            }
        }
        let mut vm = None;
        let mut lgkm = None;
        let mut exp = None;
        for m in &self.mods {
            if let ParsedMod::WaitCount { counter, value } = m {
                match counter.as_str() {
                    "vmcnt" => vm = Some(*value),
                    "lgkmcnt" => lgkm = Some(*value),
                    "expcnt" => exp = Some(*value),
                    _ => {}
                }
            }
        }
        (vm, lgkm, exp)
    }

    /// Returns integer `offset:N` value if present.
    pub fn offset_mod(&self) -> Option<i64> {
        for m in &self.mods {
            if let ParsedMod::KeyValue { key, value } = m {
                if key == "offset" {
                    return parse_int(value);
                }
            }
        }
        None
    }
}

/// One top-level item parsed from an assembly stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AsmItem {
    /// A basic-block or function label (`foo:` or `.LBB0_1:`).
    Label {
        /// Label name without trailing `:`.
        name: String,
        /// 1-based line number.
        line: usize,
    },
    /// An assembler directive (`.text`, `.amdhsa_kernel`, etc.).
    Directive {
        /// Directive name starting with `.`.
        name: String,
        /// Remainder of the directive line.
        args: String,
        /// 1-based line number.
        line: usize,
    },
    /// One parsed instruction.
    Instruction(ParsedInstruction),
}

/// Parses an AMDGCN `.s` file or `llvm-objdump -d` disassembly into structured items.
pub fn parse_asm(source: &str) -> Result<Vec<AsmItem>, AsmError> {
    let mut items = Vec::new();
    let mut in_metadata = false;

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Skip YAML metadata block contents between .amdgpu_metadata and .end_amdgpu_metadata.
        if trimmed.starts_with(".amdgpu_metadata") {
            in_metadata = true;
            items.push(AsmItem::Directive {
                name: ".amdgpu_metadata".to_owned(),
                args: String::new(),
                line: line_no,
            });
            continue;
        }
        if trimmed.starts_with(".end_amdgpu_metadata") {
            in_metadata = false;
            items.push(AsmItem::Directive {
                name: ".end_amdgpu_metadata".to_owned(),
                args: String::new(),
                line: line_no,
            });
            continue;
        }
        if in_metadata {
            continue;
        }

        // Extract optional llvm-objdump address comment: `... // 000000000494: E0540000 ...`
        let (code_part, objdump_addr) = split_comment_and_addr(raw_line);
        let code = code_part.trim();
        if code.is_empty() {
            continue;
        }

        // Skip llvm-objdump section headers like `Disassembly of section .text:`
        if code.starts_with("Disassembly of section") {
            continue;
        }

        // Handle llvm-objdump function headers: `0000000000001000 <kernel_name>:`
        if let Some(label) = parse_objdump_header(code) {
            items.push(AsmItem::Label {
                name: label,
                line: line_no,
            });
            continue;
        }

        // Handle standard labels: `.L0_loop:` or `label_11E2:`
        if let Some(label) = code.strip_suffix(':') {
            if !label.is_empty() && !label.contains(char::is_whitespace) {
                items.push(AsmItem::Label {
                    name: label.to_owned(),
                    line: line_no,
                });
                continue;
            }
        }

        // Handle directives starting with `.` (that are not labels).
        if code.starts_with('.') {
            let mut parts = code.splitn(2, char::is_whitespace);
            let name = parts.next().unwrap_or("").to_owned();
            let args = parts.next().unwrap_or("").trim().to_owned();
            items.push(AsmItem::Directive {
                name,
                args,
                line: line_no,
            });
            continue;
        }

        // Strip optional leading hex offset column (`0x494 buffer_load_dwordx4 ...`)
        let (inline_addr, instr_text) = strip_leading_hex_offset(code);
        let byte_offset = objdump_addr.or(inline_addr);
        let instr = parse_instruction(instr_text, line_no, byte_offset)?;
        items.push(AsmItem::Instruction(instr));
    }

    Ok(items)
}

fn split_comment_and_addr(line: &str) -> (&str, Option<u64>) {
    let mut addr = None;
    let mut cut = line.len();
    if let Some(pos) = line.find("//") {
        cut = cut.min(pos);
        let comment = line[pos + 2..].trim();
        if let Some(hex) = comment.split(':').next() {
            let hex = hex.trim();
            if !hex.is_empty() && hex.len() <= 16 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
                addr = u64::from_str_radix(hex, 16).ok();
            }
        }
    }
    if let Some(pos) = line[..cut].find(';') {
        cut = pos;
    }
    (&line[..cut], addr)
}

fn parse_objdump_header(code: &str) -> Option<String> {
    let rest = code.strip_suffix(">:")?;
    let (addr_part, name) = rest.split_once('<')?;
    let addr_part = addr_part.trim();
    if !addr_part.is_empty() && addr_part.chars().all(|c| c.is_ascii_hexdigit()) && !name.is_empty()
    {
        Some(name.to_owned())
    } else {
        None
    }
}

fn strip_leading_hex_offset(code: &str) -> (Option<u64>, &str) {
    let mut parts = code.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("");
    if let Some(hex) = first
        .strip_prefix("0x")
        .or_else(|| first.strip_prefix("0X"))
    {
        if !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit()) {
            if let (Ok(v), Some(rest)) = (u64::from_str_radix(hex, 16), parts.next()) {
                return (Some(v), rest.trim());
            }
        }
    }
    (None, code)
}

fn parse_instruction(
    text: &str,
    line: usize,
    byte_offset: Option<u64>,
) -> Result<ParsedInstruction, AsmError> {
    let mut parts = text.splitn(2, char::is_whitespace);
    let mnemonic = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AsmError {
            line,
            message: "empty instruction".to_owned(),
        })?
        .to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim();

    let mut operands = Vec::new();
    let mut mods = Vec::new();

    if mnemonic == "s_waitcnt" {
        for tok in rest.split_whitespace() {
            if let Some(wc) = parse_wait_count(tok) {
                mods.push(wc);
            } else if let Some(v) = parse_int(tok) {
                operands.push(ParsedOperand::Int(v));
            } else {
                return Err(AsmError {
                    line,
                    message: format!("invalid s_waitcnt argument '{tok}'"),
                });
            }
        }
        return Ok(ParsedInstruction {
            mnemonic,
            operands,
            mods,
            byte_offset,
            line,
            text: text.to_owned(),
        });
    }

    if !rest.is_empty() {
        let comma_groups: Vec<&str> = rest.split(',').collect();
        for (gi, group) in comma_groups.iter().enumerate() {
            let group = group.trim();
            if group.is_empty() {
                continue;
            }
            let is_last = gi + 1 == comma_groups.len();
            if !is_last {
                operands.push(parse_operand(group, line)?);
            } else {
                // The final comma-separated group may carry trailing whitespace-separated modifiers.
                let tokens = split_tokens_preserving_brackets(group);
                for (ti, tok) in tokens.iter().enumerate() {
                    if let Some(m) = try_parse_mod(tok) {
                        mods.push(m);
                    } else if ti == 0 {
                        operands.push(parse_operand(tok, line)?);
                    } else {
                        // Remaining bare flag modifier (e.g. `offen`, `lds`, `nt`, `glc`, `slc`, `clamp`).
                        mods.push(ParsedMod::Flag(tok.to_ascii_lowercase()));
                    }
                }
            }
        }
    }

    Ok(ParsedInstruction {
        mnemonic,
        operands,
        mods,
        byte_offset,
        line,
        text: text.to_owned(),
    })
}

fn split_tokens_preserving_brackets(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start: Option<usize> = None;
    for (i, ch) in s.char_indices() {
        match ch {
            '[' | '(' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            ']' | ')' => {
                depth = depth.saturating_sub(1);
            }
            c if c.is_whitespace() && depth == 0 => {
                if let Some(st) = start.take() {
                    out.push(&s[st..i]);
                }
            }
            _ => {
                if start.is_none() {
                    start = Some(i);
                }
            }
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

fn parse_wait_count(tok: &str) -> Option<ParsedMod> {
    let lower = tok.to_ascii_lowercase();
    let (name, rest) = lower.split_once('(')?;
    let inner = rest.strip_suffix(')')?;
    if !matches!(name, "vmcnt" | "lgkmcnt" | "expcnt") {
        return None;
    }
    let val: u8 = inner.parse().ok()?;
    Some(ParsedMod::WaitCount {
        counter: name.to_owned(),
        value: val,
    })
}

fn try_parse_mod(tok: &str) -> Option<ParsedMod> {
    if let Some(wc) = parse_wait_count(tok) {
        return Some(wc);
    }
    if let Some((k, v)) = tok.split_once(':') {
        // Avoid misclassifying register ranges like `v[0:3]` (contains `[`).
        if !k.contains('[') && !k.is_empty() && !v.is_empty() {
            return Some(ParsedMod::KeyValue {
                key: k.to_ascii_lowercase(),
                value: v.to_owned(),
            });
        }
    }
    let lower = tok.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "offen" | "idxen" | "lds" | "glc" | "slc" | "dlc" | "nt" | "sc0" | "sc1" | "clamp" | "gds"
    ) {
        return Some(ParsedMod::Flag(lower));
    }
    None
}

fn parse_operand(raw: &str, line: usize) -> Result<ParsedOperand, AsmError> {
    let tok = raw.trim().trim_start_matches('-').trim_matches('|');
    if tok.is_empty() {
        return Err(AsmError {
            line,
            message: format!("empty operand in '{raw}'"),
        });
    }

    if let Some(reg) = try_parse_reg(tok) {
        return Ok(reg);
    }

    let lower = tok.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "m0" | "vcc"
            | "vcc_lo"
            | "vcc_hi"
            | "exec"
            | "exec_lo"
            | "exec_hi"
            | "scc"
            | "null"
            | "off"
            | "flat_scratch"
            | "flat_scratch_lo"
            | "flat_scratch_hi"
    ) {
        return Ok(ParsedOperand::Named(lower));
    }

    if let Some(v) = parse_int(raw.trim()) {
        return Ok(ParsedOperand::Int(v));
    }

    if raw.trim().parse::<f64>().is_ok() {
        return Ok(ParsedOperand::Float(raw.trim().to_owned()));
    }

    Ok(ParsedOperand::Symbol(tok.to_owned()))
}

fn try_parse_reg(tok: &str) -> Option<ParsedOperand> {
    let mut chars = tok.chars();
    let prefix = chars.next()?;
    let file = match prefix {
        'v' | 'V' => RegFile::V,
        's' | 'S' => RegFile::S,
        'a' | 'A' => RegFile::A,
        _ => return None,
    };
    let rest = chars.as_str();
    if let Some(inner) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        let (lo_s, hi_s) = inner.split_once(':')?;
        let lo: u16 = lo_s.trim().parse().ok()?;
        let hi: u16 = hi_s.trim().parse().ok()?;
        if hi < lo {
            return None;
        }
        return Some(ParsedOperand::Reg {
            file,
            start: lo,
            count: (hi - lo).checked_add(1)?,
        });
    }
    let idx: u16 = rest.parse().ok()?;
    Some(ParsedOperand::Reg {
        file,
        start: idx,
        count: 1,
    })
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i64::from_str_radix(hex, 16).ok().map(|v| -v)
    } else {
        s.parse::<i64>().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dma_waitcnt_and_mfma() {
        let src = r#"
            .Lloop:
                s_mov_b32 m0, s12
                s_nop 0
                buffer_load_dwordx4 v4, s[8:11], 0 offen offset:256 lds // 000000000494: E0540000
                s_waitcnt vmcnt(4) lgkmcnt(0)
                v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
                s_cbranch_scc1 .Lloop
                s_endpgm
        "#;
        let items = parse_asm(src).unwrap();
        assert_eq!(items.len(), 8);
        match &items[3] {
            AsmItem::Instruction(ins) => {
                assert_eq!(ins.mnemonic, "buffer_load_dwordx4");
                assert!(ins.has_lds_mod());
                assert_eq!(ins.offset_mod(), Some(256));
                assert_eq!(ins.byte_offset, Some(0x494));
            }
            _ => panic!("expected instruction"),
        }
        match &items[4] {
            AsmItem::Instruction(ins) => {
                assert_eq!(ins.wait_counts(), (Some(4), Some(0), None));
            }
            _ => panic!("expected s_waitcnt"),
        }
    }
}
