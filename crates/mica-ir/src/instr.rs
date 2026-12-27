//! Immutable instruction records, kernel arguments, LDS access annotations, and program containers.

use mica_isa::Target;
use serde::{Deserialize, Serialize};

use crate::value::{Operand, ValId, ValueDef};

/// Structured instruction modifier attached to an IR instruction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InstrMod {
    /// Bare flag (`offen`, `lds`, `nt`, `glc`, `slc`, `clamp`).
    Flag(String),
    /// Key-value modifier (`offset:256`, `row_newbcast:0`).
    KeyVal {
        /// Key name.
        key: String,
        /// Value string.
        value: String,
    },
    /// Wait-count specifier (`vmcnt(4)`, `lgkmcnt(0)`).
    WaitCnt {
        /// Queue counter name (`vmcnt`, `lgkmcnt`, `expcnt`).
        counter: String,
        /// Target outstanding count.
        value: u8,
    },
}

/// Symbolic target of a high-level `wait` directive before lowering to `s_waitcnt`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaitTarget {
    /// Wait until all outstanding operations writing these virtual values have completed.
    Values(Vec<ValId>),
    /// Wait for all in-flight operations on a named queue (`"vmcnt"` or `"lgkmcnt"`) to drain to `count`.
    Queue {
        /// Counter name (`"vmcnt"` or `"lgkmcnt"`).
        counter: String,
        /// Maximum remaining in-flight count allowed after the wait.
        count: u8,
    },
    /// Wait for all LDS DMAs targeting a named LDS region to land (`vmcnt` drain covering region writes).
    LdsRegion(String),
}

/// Optional LDS region access annotation for compile-time cross-wavefront race verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LdsAccess {
    /// Logical LDS buffer/region name (e.g. `"tile_a_buf0"`).
    pub region: String,
    /// True if this instruction writes to LDS (via `ds_write*` or VMEM-to-LDS DMA).
    pub is_write: bool,
    /// Optional byte offset range `(start, end_exclusive)` within the region.
    pub byte_range: Option<(u32, u32)>,
    /// Optional absolute LDS byte interval `(start, end_exclusive)` for union overlap checking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abs_range: Option<(u32, u32)>,
}

/// One immutable IR row: either a label, a wait directive, or a machine instruction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Instr {
    /// Mnemonic (empty for pure label rows; `"__wait__"` for unresolved wait directives).
    pub mnemonic: String,
    /// Label name if this row defines a control-flow target.
    pub label: Option<String>,
    /// Unresolved high-level wait directive lowered by the `waitcnt` pass.
    pub wait_directive: Option<WaitTarget>,
    /// Operands written by this instruction (first in AMDGCN destination-first order).
    pub dsts: Vec<Operand>,
    /// Operands read by this instruction.
    pub srcs: Vec<Operand>,
    /// Modifiers (`offen`, `lds`, `offset:N`, `vmcnt(N)`, etc.).
    pub mods: Vec<InstrMod>,
    /// Optional LDS region access annotation for static race checking.
    pub lds_access: Option<LdsAccess>,
    /// Optional user/compiler inline comment rendered in `.s` output.
    pub comment: Option<String>,
    /// Optional 1-based source line in the authoring Python script.
    pub source_line: Option<u32>,
    /// True if operands should be rendered in `srcs` order before `dsts` (e.g., stores: `data, addr`).
    pub store_order: bool,
}

impl Instr {
    /// Creates a basic-block label row.
    pub fn label(name: impl Into<String>) -> Self {
        Self {
            mnemonic: String::new(),
            label: Some(name.into()),
            wait_directive: None,
            dsts: Vec::new(),
            srcs: Vec::new(),
            mods: Vec::new(),
            lds_access: None,
            comment: None,
            source_line: None,
            store_order: false,
        }
    }

    /// Creates a high-level wait directive to be resolved by the `waitcnt` pass.
    pub fn wait(target: WaitTarget, source_line: Option<u32>) -> Self {
        Self {
            mnemonic: "__wait__".to_owned(),
            label: None,
            wait_directive: Some(target),
            dsts: Vec::new(),
            srcs: Vec::new(),
            mods: Vec::new(),
            lds_access: None,
            comment: None,
            source_line,
            store_order: false,
        }
    }

    /// Creates a concrete instruction row.
    pub fn op(
        mnemonic: impl Into<String>,
        dsts: Vec<Operand>,
        srcs: Vec<Operand>,
        mods: Vec<InstrMod>,
    ) -> Self {
        Self {
            mnemonic: mnemonic.into(),
            label: None,
            wait_directive: None,
            dsts,
            srcs,
            mods,
            lds_access: None,
            comment: None,
            source_line: None,
            store_order: false,
        }
    }

    /// True if this row is a label rather than an executable instruction.
    pub fn is_label(&self) -> bool {
        self.label.is_some() && self.mnemonic.is_empty()
    }

    /// True if the `lds` flag modifier is present.
    pub fn has_lds_mod(&self) -> bool {
        self.mods
            .iter()
            .any(|m| matches!(m, InstrMod::Flag(f) if f.eq_ignore_ascii_case("lds")))
    }

    /// Renders this instruction as one AMDGCN `.s` line.
    pub fn render(&self, values: &[ValueDef]) -> String {
        if let Some(lbl) = &self.label {
            if self.mnemonic.is_empty() {
                return format!("{lbl}:");
            }
        }
        if self.mnemonic == "s_waitcnt" {
            let clauses: Vec<String> = self
                .mods
                .iter()
                .filter_map(|m| match m {
                    InstrMod::WaitCnt { counter, value } => Some(format!("{counter}({value})")),
                    _ => None,
                })
                .collect();
            let base = if clauses.is_empty() {
                "s_waitcnt 0".to_owned()
            } else {
                format!("s_waitcnt {}", clauses.join(" "))
            };
            return append_comment(base, self.comment.as_deref());
        }

        let mut ops = Vec::new();
        if self.store_order {
            for s in &self.srcs {
                ops.push(s.render(values));
            }
            for d in &self.dsts {
                ops.push(d.render(values));
            }
        } else {
            for d in &self.dsts {
                ops.push(d.render(values));
            }
            for s in &self.srcs {
                ops.push(s.render(values));
            }
        }

        let mod_strs: Vec<String> = self
            .mods
            .iter()
            .map(|m| match m {
                InstrMod::Flag(f) => f.clone(),
                InstrMod::KeyVal { key, value } => format!("{key}:{value}"),
                InstrMod::WaitCnt { counter, value } => format!("{counter}({value})"),
            })
            .collect();

        let mut line = String::from("\t");
        line.push_str(&self.mnemonic);
        if !ops.is_empty() {
            line.push(' ');
            line.push_str(&ops.join(", "));
        }
        if !mod_strs.is_empty() {
            line.push(' ');
            line.push_str(&mod_strs.join(" "));
        }
        append_comment(line, self.comment.as_deref())
    }
}

fn append_comment(mut line: String, comment: Option<&str>) -> String {
    if let Some(c) = comment {
        if !c.is_empty() {
            while line.len() < 60 {
                line.push(' ');
            }
            line.push_str(" // ");
            line.push_str(c);
        }
    }
    line
}

/// Kernel ABI argument declaration for AMDHSA kernarg metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelArg {
    /// Frontend scalar type for host argument packing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// Argument name.
    pub name: String,
    /// Kind (`"global_buffer"` or `"by_value"`).
    pub kind: String,
    /// Size in bytes (4 or 8).
    pub size: u32,
    /// Alignment in bytes.
    pub align: u32,
    /// Byte offset inside the kernarg buffer.
    pub offset: u32,
}

/// Complete kernel program IR handed between frontend, passes, and codegen.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Program {
    /// Kernel symbol name.
    pub name: String,
    /// Target architecture (`gfx942` or `gfx950`).
    pub target: Target,
    /// Workgroup size (total work-items per workgroup).
    pub wgsize: u32,
    /// Static LDS size in bytes.
    pub lds_bytes: u32,
    /// Kernel ABI arguments (ordered by offset).
    pub args: Vec<KernelArg>,
    /// Virtual value table.
    pub values: Vec<ValueDef>,
    /// Ordered instruction and label stream.
    pub instrs: Vec<Instr>,
    /// Number of hardware-initialized user SGPRs (typically 2 for kernarg_segment_ptr).
    pub user_sgpr_count: u32,
    /// Enable workgroup ID X/Y/Z SGPR delivery.
    pub workgroup_ids: [bool; 3],
}

impl Program {
    /// Required alignment in bytes of the kernarg segment (at least 8 bytes).
    pub fn kernarg_align(&self) -> u32 {
        self.args.iter().map(|a| a.align).max().unwrap_or(8).max(8)
    }

    /// Total kernarg segment byte size (rounded up to `kernarg_align()`).
    pub fn kernarg_size(&self) -> u32 {
        let end = self
            .args
            .iter()
            .map(|a| a.offset.saturating_add(a.size))
            .max()
            .unwrap_or(0);
        let align = self.kernarg_align();
        end.div_ceil(align) * align
    }
}
