//! Python bindings for independent verification passes in `mica-passes`, `mica-verify`, and `mica-codegen`.

use pyo3::prelude::*;

use crate::{parse_target, to_json, to_py_err};

#[pyfunction]
fn verify_asm_waits_json(asm_text: &str, target: &str) -> PyResult<String> {
    let t = parse_target(target)?;
    let diags = mica_passes::verify_asm_waits(asm_text, t);
    to_json(&diags)
}

#[pyfunction]
#[pyo3(signature=(asm_text,target="gfx942"))]
fn audit_asm_hazards_json(asm_text: &str, target: &str) -> PyResult<String> {
    let diags = mica_passes::hazards::audit_asm_hazards_for_target(asm_text, parse_target(target)?);
    to_json(&diags)
}

#[pyfunction]
fn validate_regalloc_json(
    virtual_ir_json: &str,
    physical_ir_json: &str,
    claim_json: &str,
    allow_inserted_nops: bool,
) -> PyResult<String> {
    let report = mica_verify::validate_regalloc_json(
        virtual_ir_json,
        physical_ir_json,
        claim_json,
        allow_inserted_nops,
    )
    .map_err(to_py_err)?;
    to_json(&report)
}

#[pyfunction]
fn validate_compiled_regalloc_json(artifact_json: &str) -> PyResult<String> {
    let report = mica_codegen::pipeline::validate_compiled_regalloc_json(artifact_json)
        .map_err(to_py_err)?;
    to_json(&report)
}

#[pyfunction]
fn program_sha256_hex(program_json: &str) -> PyResult<String> {
    mica_verify::program_sha256_hex_json(program_json).map_err(to_py_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(verify_asm_waits_json, m)?)?;
    m.add_function(wrap_pyfunction!(audit_asm_hazards_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_regalloc_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_compiled_regalloc_json, m)?)?;
    m.add_function(wrap_pyfunction!(program_sha256_hex, m)?)?;
    Ok(())
}
