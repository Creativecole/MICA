//! Python bindings for `mica-isa` target specs, residency math, and binary decoding.

use pyo3::prelude::*;

use crate::{parse_target, to_json, to_py_err};

#[pyfunction]
fn analyze_lds_json(
    target: &str,
    op: &str,
    offsets: Vec<Option<u32>>,
    second: Option<Vec<Option<u32>>>,
) -> PyResult<String> {
    let analysis = mica_isa::lds::analyze(parse_target(target)?, op, &offsets, second.as_deref())
        .map_err(to_py_err)?;
    to_json(&analysis)
}

#[pyfunction]
fn target_spec_json(target: &str) -> PyResult<String> {
    let t = parse_target(target)?;
    to_json(&t.spec())
}

#[pyfunction]
fn residency_json(
    target: &str,
    vgprs: u32,
    agprs: u32,
    lds_bytes: u32,
    wgsize: u32,
) -> PyResult<String> {
    let t = parse_target(target)?;
    let rep = t
        .residency(vgprs, agprs, lds_bytes, wgsize)
        .map_err(to_py_err)?;
    to_json(&rep)
}

#[pyfunction]
#[pyo3(signature = (bytes, target = "gfx942"))]
fn decode_machine_bytes(bytes: &[u8], target: &str) -> PyResult<Vec<(usize, usize, String)>> {
    let t = parse_target(target)?;
    let words = mica_isa::decode_stream_for_target(bytes, t).map_err(to_py_err)?;
    Ok(words
        .into_iter()
        .map(|w| (w.offset, w.size, w.text))
        .collect())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(analyze_lds_json, m)?)?;
    m.add_function(wrap_pyfunction!(target_spec_json, m)?)?;
    m.add_function(wrap_pyfunction!(residency_json, m)?)?;
    m.add_function(wrap_pyfunction!(decode_machine_bytes, m)?)?;
    Ok(())
}
