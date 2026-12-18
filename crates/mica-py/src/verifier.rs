//! Python bindings for independent assembly verification passes in `mica-passes`.

use pyo3::prelude::*;

use crate::{parse_target, to_json};

#[pyfunction]
fn verify_asm_waits_json(asm_text: &str, target: &str) -> PyResult<String> {
    let t = parse_target(target)?;
    let diags = mica_passes::verify_asm_waits(asm_text, t);
    to_json(&diags)
}

#[pyfunction]
fn audit_asm_hazards_json(asm_text: &str) -> PyResult<String> {
    let diags = mica_passes::hazards::audit_asm_hazards(asm_text);
    to_json(&diags)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(verify_asm_waits_json, m)?)?;
    m.add_function(wrap_pyfunction!(audit_asm_hazards_json, m)?)?;
    Ok(())
}
