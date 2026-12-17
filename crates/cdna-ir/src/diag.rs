//! Structured diagnostics shared across compiler passes and binary auditing.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Diagnostic severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Severity {
    /// Informational note (e.g. occupancy or instruction mix note).
    Info,
    /// Potential issue or accuracy bias that may not always fail at runtime.
    Warning,
    /// Definite ISA rule violation, race, or unsupported construct.
    Error,
}

/// Stable classification tag for machine-readable reporting and test assertions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagKind {
    /// Missing hardware manual wait state (`s_nop` after `m0` write, DPP, or MFMA latency).
    Hazard,
    /// Missing or under-counted `s_waitcnt` (`vmcnt` or `lgkmcnt`) before register use/overwrite.
    WaitCount,
    /// Cross-wavefront LDS read/write conflict without an intervening `s_barrier`.
    LdsRace,
    /// Unchecked 32-bit multiply feeding a memory offset (>4 GiB silent wraparound risk).
    AddrOverflow32,
    /// Round-toward-zero conversion introducing systematic shrinkage bias.
    TruncatingCvt,
    /// Register or LDS budget exceeded.
    ResourceBudget,
    /// Scratch load/store indicating register spilling.
    RegisterSpill,
    /// Write to a value that is never read on any reachable path.
    DeadWrite,
    /// Read of an uninitialized register or clobbered SCC flag.
    DataflowError,
    /// Instruction not supported on the selected target architecture.
    TargetUnsupported,
}

/// One structured diagnostic finding emitted by a pass or auditor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diag {
    /// Severity level.
    pub severity: Severity,
    /// Machine-readable diagnostic category.
    pub kind: DiagKind,
    /// Optional instruction index in the analyzed stream.
    pub instr_index: Option<usize>,
    /// Optional byte offset in the code object.
    pub byte_offset: Option<u64>,
    /// Optional 1-based source line number.
    pub line: Option<usize>,
    /// Rendered text of the offending instruction.
    pub instr_text: String,
    /// Clear, actionable explanation and suggested fix.
    pub message: String,
}

impl fmt::Display for Diag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sev = match self.severity {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Error => "error",
        };
        if let Some(off) = self.byte_offset {
            write!(
                f,
                "[{sev}:{:?}] +{off:#x} `{}`: {}",
                self.kind, self.instr_text, self.message
            )
        } else if let Some(ln) = self.line {
            write!(
                f,
                "[{sev}:{:?}] line {ln} `{}`: {}",
                self.kind, self.instr_text, self.message
            )
        } else {
            write!(
                f,
                "[{sev}:{:?}] `{}`: {}",
                self.kind, self.instr_text, self.message
            )
        }
    }
}
