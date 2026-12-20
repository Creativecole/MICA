//! Minimal PyO3 conversion layer for `mica._native`.
//!
//! Boundary law (enforced by `tools/check_binding.py`): this crate performs only value
//! conversion, error mapping, and module registration. All compiler, verifier, and auditor
//! decisions live in core Rust crates.

mod audit;
mod compiler;
mod emu;
mod isa;
mod verifier;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Serialize;

/// Serializes a core Rust result value to JSON, mapping errors to `PyValueError`.
pub(crate) fn to_json<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Converts a displayable domain error to `PyValueError`.
pub(crate) fn to_py_err<E: std::fmt::Display>(err: E) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Parses a target string into [`mica_isa::Target`].
pub(crate) fn parse_target(name: &str) -> PyResult<mica_isa::Target> {
    mica_isa::Target::parse(name).map_err(to_py_err)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    isa::register(m)?;
    compiler::register(m)?;
    emu::register(m)?;
    verifier::register(m)?;
    audit::register(m)?;
    Ok(())
}
