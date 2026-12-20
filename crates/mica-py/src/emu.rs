//! Python conversion for CPU emulation.
use crate::{to_json, to_py_err};
use pyo3::{prelude::*, types::PyBytes};

type ResultBuffers<'py> = (String, Vec<Bound<'py, PyBytes>>);

#[pyfunction]
fn emulate_co<'py>(
    py: Python<'py>,
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: Vec<(bool, u32)>,
    mut buffers: Vec<Vec<u8>>,
    trace: Option<&str>,
) -> PyResult<ResultBuffers<'py>> {
    let config = trace
        .map(serde_json::from_str)
        .transpose()
        .map_err(to_py_err)?;
    let report = mica_emu::emulate_with_trace(image, symbol, groups, &args, &mut buffers, config)
        .map_err(to_py_err)?;
    Ok((
        to_json(&report)?,
        buffers.iter().map(|b| PyBytes::new(py, b)).collect(),
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(emulate_co, m)?)?;
    Ok(())
}
