//! Python conversion for CPU emulation.
use crate::{to_json, to_py_err};
use pyo3::{prelude::*, types::PyBytes};

type ResultBuffers<'py> = (String, Vec<Bound<'py, PyBytes>>);

#[pyfunction]
#[pyo3(signature=(image,symbol,groups,args,buffers,trace,check_async=false,async_schedules=0,async_seed=0))]
#[allow(clippy::too_many_arguments)]
fn emulate_co<'py>(
    py: Python<'py>,
    image: &[u8],
    symbol: &str,
    groups: (u32, u32, u32),
    args: Vec<(bool, u64)>,
    buffers: Vec<Bound<'py, PyBytes>>,
    trace: Option<&str>,
    check_async: bool,
    async_schedules: usize,
    async_seed: u64,
) -> PyResult<ResultBuffers<'py>> {
    // Copy each immutable launch snapshot in bulk. Replay writes stay private until success.
    let mut buffers: Vec<_> = buffers.iter().map(|b| b.as_bytes().to_vec()).collect();
    let config = trace
        .map(serde_json::from_str)
        .transpose()
        .map_err(to_py_err)?;
    let report = mica_emu::emulate_checked_seeded(
        image,
        symbol,
        groups,
        &args,
        &mut buffers,
        config,
        check_async,
        async_schedules,
        async_seed,
    )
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
