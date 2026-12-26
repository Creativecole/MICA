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

/// Parsed DPP16 control modifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DppControl {
    /// 9-bit `dpp_ctrl` selector (`0x00..=0xff`, `0x101..=0x15f`).
    pub ctrl: u32,
    /// 4-bit row mask (`0..=15`).
    pub row_mask: u32,
    /// 4-bit bank mask (`0..=15`).
    pub bank_mask: u32,
    /// `bound_ctrl:1` returns zero for out-of-bounds lanes.
    pub bound_ctrl: bool,
    /// `fi:1` forces inactive lane reads to zero.
    pub fi: bool,
}

/// A parsed AMDGCN instruction with exact source metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedInstruction {
    /// Raw mnemonic as written (e.g. `v_mov_b32_dpp` or `buffer_load_dwordx4`).
    pub mnemonic: String,
    /// Positional operands in source order.
    pub operands: Vec<ParsedOperand>,
    /// Bitmask of operands with leading `-` modifier (register/named operands only).
    pub op_neg: u8,
    /// Bitmask of operands wrapped in `|...|` modifier.
    pub op_abs: u8,
    /// Bitmask of operands wrapped in `sext(...)` modifier.
    pub op_sext: u8,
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

    /// Parse all DPP16 modifiers from decoder output or standard AMDGCN syntax.
    pub fn dpp_control(&self) -> Option<DppControl> {
        let mut ctrl: Option<i64> = None;
        let mut row_mask: Option<i64> = None;
        let mut bank_mask: Option<i64> = None;
        let mut bound_ctrl = false;
        let mut fi = false;
        for m in &self.mods {
            let next_ctrl = match m {
                ParsedMod::Flag(f) => match f.as_str() {
                    "row_mirror" => Some(0x140),
                    "row_half_mirror" => Some(0x141),
                    _ => return None,
                },
                ParsedMod::KeyValue { key, value } => match key.as_str() {
                    "quad_perm" => Some(parse_quad_perm(value)?),
                    "dpp_ctrl" => Some(parse_int(value)?),
                    "row_shl" => {
                        let v = parse_int(value)?;
                        (1..=15).contains(&v).then_some(0x100 + v)?.into()
                    }
                    "row_shr" => {
                        let v = parse_int(value)?;
                        (1..=15).contains(&v).then_some(0x110 + v)?.into()
                    }
                    "row_ror" => {
                        let v = parse_int(value)?;
                        (1..=15).contains(&v).then_some(0x120 + v)?.into()
                    }
                    "wave_shl" if parse_int(value) == Some(1) => Some(0x130),
                    "wave_rol" if parse_int(value) == Some(1) => Some(0x134),
                    "wave_shr" if parse_int(value) == Some(1) => Some(0x138),
                    "wave_ror" if parse_int(value) == Some(1) => Some(0x13c),
                    "row_bcast" => match parse_int(value)? {
                        15 => Some(0x142),
                        31 => Some(0x143),
                        _ => return None,
                    },
                    "row_newbcast" => {
                        let v = parse_int(value)?;
                        (0..=15).contains(&v).then_some(0x150 + v)?.into()
                    }
                    "row_mask" => {
                        if row_mask.replace(parse_int(value)?).is_some() {
                            return None;
                        }
                        None
                    }
                    "bank_mask" => {
                        if bank_mask.replace(parse_int(value)?).is_some() {
                            return None;
                        }
                        None
                    }
                    "bound_ctrl" => {
                        let v = parse_int(value)?;
                        if v != 0 && v != 1 {
                            return None;
                        }
                        bound_ctrl = v == 1;
                        None
                    }
                    "fi" => {
                        let v = parse_int(value)?;
                        if v != 0 && v != 1 {
                            return None;
                        }
                        fi = v == 1;
                        None
                    }
                    _ => return None,
                },
                ParsedMod::WaitCount { .. } => return None,
            };
            if let Some(c) = next_ctrl {
                if ctrl.replace(c).is_some() {
                    return None;
                }
            }
        }
        let c = ctrl?;
        let r = row_mask.unwrap_or(0xf);
        let b = bank_mask.unwrap_or(0xf);
        let valid_ctrl = matches!(
            c,
            0x00..=0xff
                | 0x101..=0x10f
                | 0x111..=0x11f
                | 0x121..=0x12f
                | 0x130
                | 0x134
                | 0x138
                | 0x13c
                | 0x140..=0x143
                | 0x150..=0x15f
        );
        (valid_ctrl && (0..16).contains(&r) && (0..16).contains(&b)).then_some(DppControl {
            ctrl: c as u32,
            row_mask: r as u32,
            bank_mask: b as u32,
            bound_ctrl,
            fi,
        })
    }

    /// Decode the full-bank DPP row controls emitted by the table decoder.
    pub fn dpp_rows(&self) -> Option<(u32, u32)> {
        let d = self.dpp_control()?;
        (d.bank_mask == 15
            && !d.bound_ctrl
            && !d.fi
            && matches!(d.ctrl, 0x111..=0x11f | 0x142 | 0x143))
        .then_some((d.ctrl, d.row_mask))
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
            op_neg: 0,
            op_abs: 0,
            op_sext: 0,
            mods,
            byte_offset,
            line,
            text: text.to_owned(),
        });
    }

    let mut op_neg = 0u8;
    let mut op_abs = 0u8;
    let mut op_sext = 0u8;

    if !rest.is_empty() {
        // op_sel lists contain commas that do not separate operands.
        let mut depth = 0usize;
        let comma_groups: Vec<&str> = rest
            .split(|c| {
                match c {
                    '[' => depth += 1,
                    ']' => depth = depth.saturating_sub(1),
                    _ => {}
                }
                c == ',' && depth == 0
            })
            .collect();
        for (gi, group) in comma_groups.iter().enumerate() {
            let group = group.trim();
            if group.is_empty() {
                continue;
            }
            let is_last = gi + 1 == comma_groups.len();
            if !is_last {
                let (op, neg, abs, sext) = parse_operand_with_mods(group, line)?;
                let idx = operands.len();
                if idx < 8 {
                    if neg {
                        op_neg |= 1 << idx;
                    }
                    if abs {
                        op_abs |= 1 << idx;
                    }
                    if sext {
                        op_sext |= 1 << idx;
                    }
                }
                operands.push(op);
            } else {
                // The final comma-separated group may carry trailing whitespace-separated modifiers.
                let tokens = split_tokens_preserving_brackets(group);
                for (ti, tok) in tokens.iter().enumerate() {
                    if let Some(m) = try_parse_mod(tok) {
                        mods.push(m);
                    } else if ti == 0 {
                        let (op, neg, abs, sext) = parse_operand_with_mods(tok, line)?;
                        let idx = operands.len();
                        if idx < 8 {
                            if neg {
                                op_neg |= 1 << idx;
                            }
                            if abs {
                                op_abs |= 1 << idx;
                            }
                            if sext {
                                op_sext |= 1 << idx;
                            }
                        }
                        operands.push(op);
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
        op_neg,
        op_abs,
        op_sext,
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
        "offen"
            | "idxen"
            | "lds"
            | "glc"
            | "slc"
            | "dlc"
            | "nt"
            | "sc0"
            | "sc1"
            | "clamp"
            | "gds"
            | "row_mirror"
            | "row_half_mirror"
    ) {
        return Some(ParsedMod::Flag(lower));
    }
    None
}

fn parse_operand_with_mods(
    raw: &str,
    line: usize,
) -> Result<(ParsedOperand, bool, bool, bool), AsmError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AsmError {
            line,
            message: format!("empty operand in '{raw}'"),
        });
    }

    // Numeric literals (including negative integers/floats) must not set op_neg.
    if let Some(v) = parse_int(trimmed) {
        return Ok((ParsedOperand::Int(v), false, false, false));
    }
    if trimmed.parse::<f64>().is_ok() {
        return Ok((
            ParsedOperand::Float(trimmed.to_owned()),
            false,
            false,
            false,
        ));
    }

    let mut cur = trimmed;
    let mut neg = false;
    let mut abs = false;
    let mut sext = false;

    if let Some(rest) = cur.strip_prefix('-') {
        neg = true;
        cur = rest.trim();
    }
    if let Some(inner) = cur.strip_prefix("sext(").and_then(|s| s.strip_suffix(')')) {
        sext = true;
        cur = inner.trim();
    }
    if let Some(inner) = cur.strip_prefix('|').and_then(|s| s.strip_suffix('|')) {
        abs = true;
        cur = inner.trim();
    }

    if cur.is_empty() {
        return Err(AsmError {
            line,
            message: format!("empty operand in '{raw}'"),
        });
    }

    if let Some(reg) = try_parse_reg(cur) {
        return Ok((reg, neg, abs, sext));
    }

    let lower = cur.to_ascii_lowercase();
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
            | "xnack_mask"
            | "xnack_mask_lo"
            | "xnack_mask_hi"
            | "vccz"
            | "execz"
            | "lds_direct"
            | "shared_base"
            | "src_shared_base"
            | "private_base"
            | "src_private_base"
    ) {
        return Ok((ParsedOperand::Named(lower), neg, abs, sext));
    }

    if let Some(v) = parse_int(cur) {
        return Ok((ParsedOperand::Int(v), neg, abs, sext));
    }

    if cur.parse::<f64>().is_ok() {
        return Ok((ParsedOperand::Float(cur.to_owned()), neg, abs, sext));
    }

    Ok((ParsedOperand::Symbol(cur.to_owned()), neg, abs, sext))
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

fn parse_quad_perm(value: &str) -> Option<i64> {
    let inner = value.trim().strip_prefix('[')?.strip_suffix(']')?;
    let mut parts = inner.split(',');
    let mut code = 0i64;
    for shift in [0, 2, 4, 6] {
        let lane = parse_int(parts.next()?)?;
        if !(0..=3).contains(&lane) {
            return None;
        }
        code |= lane << shift;
    }
    parts.next().is_none().then_some(code)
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

    #[test]
    fn parses_standard_amdgcn_dpp_modifiers() {
        let cases = [
            (
                "v_add_f32_dpp v0, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
                0xb1,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_add_f32_dpp v0, v0, v0 quad_perm:[2, 3, 0, 1]",
                0x4e,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 row_mirror",
                0x140,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 row_half_mirror row_mask:0xa bank_mask:0x5 bound_ctrl:1 fi:1",
                0x141,
                0xa,
                0x5,
                true,
                true,
            ),
            (
                "v_add_f32_dpp v0, v1, v2 row_shl:1 row_mask:0xf bank_mask:0xf",
                0x101,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_add_f32_dpp v0, v1, v2 row_shr:2 row_mask:0xf bank_mask:0xf",
                0x112,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_add_f32_dpp v0, v1, v2 row_ror:4 row_mask:0xf bank_mask:0xf",
                0x124,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 wave_shl:1",
                0x130,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 wave_rol:1",
                0x134,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 wave_shr:1",
                0x138,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 wave_ror:1",
                0x13c,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 row_bcast:15",
                0x142,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 row_bcast:31",
                0x143,
                0xf,
                0xf,
                false,
                false,
            ),
            (
                "v_mov_b32_dpp v0, v1 row_newbcast:7",
                0x157,
                0xf,
                0xf,
                false,
                false,
            ),
        ];
        for (src, ctrl, row_mask, bank_mask, bound_ctrl, fi) in cases {
            let AsmItem::Instruction(ins) = &parse_asm(src).unwrap()[0] else {
                panic!("expected instruction for {src}");
            };
            let want = DppControl {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            };
            assert_eq!(ins.dpp_control(), Some(want), "mismatch for {src}");
        }
        for bad in [
            "v_mov_b32_dpp v0, v1 quad_perm:[4,0,0,0]",
            "v_mov_b32_dpp v0, v1 row_shl:0",
            "v_mov_b32_dpp v0, v1 row_bcast:7",
            "v_mov_b32_dpp v0, v1 wave_shr:2",
            "v_mov_b32_dpp v0, v1 row_mirror row_half_mirror",
            "v_mov_b32_dpp v0, v1 row_newbcast:16",
        ] {
            let AsmItem::Instruction(ins) = &parse_asm(bad).unwrap()[0] else {
                panic!("expected instruction");
            };
            assert_eq!(ins.dpp_control(), None, "should reject {bad}");
        }
    }
}
