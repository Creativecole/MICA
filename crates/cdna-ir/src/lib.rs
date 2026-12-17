//! Immutable instruction-level IR, control-flow graph snapshots, and structured diagnostics.
//!
//! Analyses always execute against an immutable [`Snapshot`]: transformations return a new
//! instruction stream rather than mutating an active snapshot in place.

pub mod cfg;
pub mod diag;
pub mod instr;
pub mod value;

pub use cfg::{CfgError, Snapshot};
pub use diag::{Diag, DiagKind, Severity};
pub use instr::{Instr, InstrMod, KernelArg, LdsAccess, Program, WaitTarget};
pub use value::{Operand, RegFile, ValId, ValueDef};
