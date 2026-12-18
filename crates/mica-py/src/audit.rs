//! Python bindings for `mica-audit` assembly and ELF64 `.co` static auditing.

use pyo3::prelude::*;

use crate::{parse_target, to_json, to_py_err};

#[pyfunction]
fn audit_asm_json(asm_text: &str, target: &str, kernel_name: &str) -> PyResult<String> {
    let t = parse_target(target)?;
    let rep = mica_audit::audit_asm(asm_text, t, kernel_name);
    to_json(&rep)
}

#[pyfunction]
#[pyo3(signature = (raw_bytes, target_hint=None))]
fn audit_code_object_json(raw_bytes: &[u8], target_hint: Option<&str>) -> PyResult<String> {
    let hint = target_hint.map(parse_target).transpose()?;
    let reps = mica_audit::audit_code_object(raw_bytes, hint).map_err(to_py_err)?;
    to_json(&reps)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(audit_asm_json, m)?)?;
    m.add_function(wrap_pyfunction!(audit_code_object_json, m)?)?;
    Ok(())
}
