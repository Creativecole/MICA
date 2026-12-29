//! Python bindings for `mica-codegen` deterministic compilation and ELF64 `.co` emission.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::{to_json, to_py_err};

#[pyclass(frozen)]
struct PyCompiledArtifact {
    inner: mica_codegen::CompileArtifact,
}

#[pymethods]
impl PyCompiledArtifact {
    #[getter]
    fn asm(&self) -> &str {
        &self.inner.asm
    }

    #[getter]
    fn summary(&self) -> &str {
        &self.inner.summary
    }

    fn manifest_json(&self) -> PyResult<String> {
        to_json(&self.inner.manifest)
    }

    fn diagnostics_json(&self) -> PyResult<String> {
        to_json(&self.inner.diagnostics)
    }

    fn emit_co<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = mica_codegen::emit_code_object(&self.inner).map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn to_json(&self) -> PyResult<String> {
        to_json(&self.inner)
    }
}

#[pyfunction]
#[pyo3(signature=(program_json,insert_hazards,verify_waits,schedule=false))]
fn compile_program_handle(
    program_json: &str,
    insert_hazards: bool,
    verify_waits: bool,
    schedule: bool,
) -> PyResult<PyCompiledArtifact> {
    let prog: mica_ir::Program = serde_json::from_str(program_json).map_err(to_py_err)?;
    let opts = mica_codegen::CompileOptions {
        schedule,
        insert_hazards,
        verify_waits,
        ..mica_codegen::CompileOptions::default()
    };
    let inner = mica_codegen::compile_program(&prog, opts).map_err(|diags| {
        let payload = serde_json::to_string(&diags).unwrap_or_else(|_| format!("{diags:?}"));
        PyValueError::new_err(payload)
    })?;
    Ok(PyCompiledArtifact { inner })
}

#[pyfunction]
#[pyo3(signature=(program_json,insert_hazards,verify_waits,schedule=false))]
fn compile_program_json(
    program_json: &str,
    insert_hazards: bool,
    verify_waits: bool,
    schedule: bool,
) -> PyResult<String> {
    let prog: mica_ir::Program = serde_json::from_str(program_json).map_err(to_py_err)?;
    let opts = mica_codegen::CompileOptions {
        schedule,
        insert_hazards,
        verify_waits,
        ..mica_codegen::CompileOptions::default()
    };
    let artifact = mica_codegen::compile_program(&prog, opts).map_err(|diags| {
        let payload = serde_json::to_string(&diags).unwrap_or_else(|_| format!("{diags:?}"));
        PyValueError::new_err(payload)
    })?;
    to_json(&artifact)
}

#[pyfunction]
fn emit_code_object_bytes<'py>(
    py: Python<'py>,
    artifact_json: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let artifact: mica_codegen::CompileArtifact =
        serde_json::from_str(artifact_json).map_err(to_py_err)?;
    let bytes = mica_codegen::emit_code_object(&artifact).map_err(to_py_err)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
fn assemble_external(
    asm: std::path::PathBuf,
    output: std::path::PathBuf,
    target: &str,
) -> PyResult<()> {
    mica_codegen::assemble_external(&asm, &output, crate::parse_target(target)?).map_err(to_py_err)
}

#[pyfunction]
fn compact_waits<'py>(py: Python<'py>, image: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = mica_codegen::roundtrip::compact_waits(image).map_err(to_py_err)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
fn optimize_waits<'py>(
    py: Python<'py>,
    image: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, String, String)> {
    let art = mica_codegen::roundtrip::optimize_waits(image).map_err(to_py_err)?;
    Ok((
        PyBytes::new(py, &art.image),
        to_json(&art.stats)?,
        to_json(&art.equivalence)?,
    ))
}

#[pyfunction(signature = (image, *, allow_repack=false))]
fn repair_waits<'py>(
    py: Python<'py>,
    image: &[u8],
    allow_repack: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let repaired = mica_codegen::roundtrip::repair_waits_with_options(image, allow_repack)
        .map_err(to_py_err)?;
    Ok(PyBytes::new(py, &repaired))
}

#[pyfunction]
fn optimize_binary<'py>(
    py: Python<'py>,
    image: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, String, String)> {
    let art = mica_codegen::roundtrip::optimize_binary(image).map_err(to_py_err)?;
    Ok((
        PyBytes::new(py, &art.image),
        to_json(&art.stats)?,
        to_json(&art.equivalence)?,
    ))
}

#[pyclass(frozen)]
struct PyBinaryProfile {
    inner: mica_codegen::roundtrip::PreparedBinary,
}

#[pymethods]
impl PyBinaryProfile {
    fn analysis_json(&self) -> PyResult<String> {
        to_json(&self.inner.analysis())
    }

    #[pyo3(signature=(loop_iters, waves=None))]
    fn simulate_json(&self, loop_iters: u32, waves: Option<u32>) -> PyResult<String> {
        to_json(&self.inner.simulate(loop_iters, waves).map_err(to_py_err)?)
    }

    #[pyo3(signature=(loop_iters, waves, max_events))]
    fn timeline_json(
        &self,
        loop_iters: u32,
        waves: Option<u32>,
        max_events: usize,
    ) -> PyResult<String> {
        to_json(
            &self
                .inner
                .timeline(loop_iters, waves, max_events)
                .map_err(to_py_err)?,
        )
    }
}

#[pyfunction]
#[pyo3(signature=(image, target=None, symbol=None))]
fn prepare_binary(
    image: &[u8],
    target: Option<&str>,
    symbol: Option<&str>,
) -> PyResult<PyBinaryProfile> {
    let expected = target.map(crate::parse_target).transpose()?;
    let inner =
        mica_codegen::roundtrip::PreparedBinary::new(image, expected, symbol).map_err(to_py_err)?;
    Ok(PyBinaryProfile { inner })
}

#[pyfunction]
fn verify_binary_equivalence(original: &[u8], candidate: &[u8]) -> PyResult<String> {
    let report = mica_codegen::roundtrip::verify_binary_equivalence(original, candidate)
        .map_err(to_py_err)?;
    to_json(&report)
}

#[pyfunction]
fn reencode_text<'py>(py: Python<'py>, listing: &str) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = mica_codegen::roundtrip::reencode_text(listing).map_err(to_py_err)?;
    Ok(PyBytes::new(py, &bytes))
}

type TextResult<'py> = (&'static str, usize, usize, String, Bound<'py, PyBytes>);

#[pyfunction]
#[pyo3(signature = (image, target=None))]
fn roundtrip_co<'py>(
    py: Python<'py>,
    image: &[u8],
    target: Option<&str>,
) -> PyResult<TextResult<'py>> {
    let expected = target.map(crate::parse_target).transpose()?;
    let result = mica_codegen::roundtrip::roundtrip_co(image, expected).map_err(to_py_err)?;
    Ok((
        result.target.name(),
        result.offset,
        result.instructions,
        result.assembly,
        PyBytes::new(py, &result.encoded),
    ))
}

#[pyfunction]
#[pyo3(signature = (image, target=None))]
fn instruction_coverage(
    image: &[u8],
    target: Option<&str>,
) -> PyResult<std::collections::BTreeMap<String, [usize; 2]>> {
    let expected = target.map(crate::parse_target).transpose()?;
    mica_codegen::roundtrip::instruction_coverage(image, expected).map_err(to_py_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(instruction_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(compact_waits, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_waits, m)?)?;
    m.add_function(wrap_pyfunction!(repair_waits, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_binary, m)?)?;
    m.add_class::<PyBinaryProfile>()?;
    m.add_function(wrap_pyfunction!(prepare_binary, m)?)?;
    m.add_function(wrap_pyfunction!(verify_binary_equivalence, m)?)?;
    m.add_function(wrap_pyfunction!(reencode_text, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip_co, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_external, m)?)?;
    m.add_class::<PyCompiledArtifact>()?;
    m.add_function(wrap_pyfunction!(compile_program_handle, m)?)?;
    m.add_function(wrap_pyfunction!(compile_program_json, m)?)?;
    m.add_function(wrap_pyfunction!(emit_code_object_bytes, m)?)?;
    Ok(())
}
