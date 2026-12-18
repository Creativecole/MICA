//! Virtual values, physical register operands, and register-file definitions.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Physical register file on AMD CDNA architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegFile {
    /// Vector General-Purpose Register (`v`).
    V,
    /// Scalar General-Purpose Register (`s`).
    S,
    /// Matrix Accumulator General-Purpose Register (`a`).
    A,
}

impl RegFile {
    /// Single-character register prefix (`v`, `s`, or `a`).
    pub const fn letter(self) -> char {
        match self {
            Self::V => 'v',
            Self::S => 's',
            Self::A => 'a',
        }
    }

    /// Parses a single-letter register file identifier.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "v" | "V" => Ok(Self::V),
            "s" | "S" => Ok(Self::S),
            "a" | "A" => Ok(Self::A),
            other => Err(format!(
                "invalid register file '{other}': expected v, s, or a"
            )),
        }
    }
}

impl fmt::Display for RegFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.letter())
    }
}

/// Stable identifier of a virtual value allocated in a kernel builder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ValId(pub u32);

/// Definition metadata for a virtual value prior to register assignment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueDef {
    /// Unique value id (index in `Program::values`).
    pub id: ValId,
    /// Human-readable debug name shown in assembly comments and pressure reports.
    pub name: String,
    /// Target register file (`v`, `s`, or `a`).
    pub file: RegFile,
    /// Width in 32-bit dwords (1, 2, 4, 8, or 16).
    pub dwords: u16,
    /// Required physical register alignment (e.g. 2 for 64-bit pairs, 4 for buffer descriptors).
    pub align: u16,
    /// Optional ABI-pinned physical register start (e.g. `s[0:1]` kernarg pointer or `v0` tid).
    pub pinned: Option<u16>,
    /// True if hardware initializes this value before kernel entry.
    pub entry_live: bool,
}

/// An instruction operand in virtual or physical IR.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Operand {
    /// Virtual value reference (resolved by register allocation).
    Virt(ValId),
    /// Sub-range slice of a virtual value (`base` + `sub_offset` for `sub_dwords`).
    VirtSlice {
        /// Base virtual value.
        id: ValId,
        /// Dword offset inside the base value.
        offset: u16,
        /// Slice width in dwords.
        dwords: u16,
    },
    /// Assigned or explicitly pinned physical register range.
    Phys {
        /// Register file.
        file: RegFile,
        /// Starting physical register index.
        start: u16,
        /// Consecutive dwords.
        count: u16,
    },
    /// Named hardware register (`m0`, `vcc`, `exec`, `scc`, `off`, `null`).
    Named(String),
    /// Integer immediate constant.
    Int(i64),
    /// Floating-point immediate literal string.
    Float(String),
    /// Branch target label.
    Label(String),
}

impl Operand {
    /// Renders this operand in AMDGCN assembly syntax.
    pub fn render(&self, values: &[ValueDef]) -> String {
        match self {
            Self::Virt(id) => values
                .get(id.0 as usize)
                .map_or_else(|| format!("%{}", id.0), |v| format!("%{}", v.name)),
            Self::VirtSlice { id, offset, dwords } => {
                let base = values
                    .get(id.0 as usize)
                    .map_or_else(|| format!("%{}", id.0), |v| format!("%{}", v.name));
                format!("{base}[{offset}:{}]", offset + dwords - 1)
            }
            Self::Phys { file, start, count } => {
                if *count <= 1 {
                    format!("{}{start}", file.letter())
                } else {
                    format!("{}[{start}:{}]", file.letter(), start + count - 1)
                }
            }
            Self::Named(n) => n.clone(),
            Self::Int(v) => {
                if *v >= 0x1000 || *v <= -0x1000 {
                    format!("{v:#x}")
                } else {
                    v.to_string()
                }
            }
            Self::Float(s) => s.clone(),
            Self::Label(l) => l.clone(),
        }
    }

    /// Returns the base [`ValId`] if this operand references a virtual value.
    pub const fn virt_id(&self) -> Option<ValId> {
        match self {
            Self::Virt(id) | Self::VirtSlice { id, .. } => Some(*id),
            _ => None,
        }
    }
}
