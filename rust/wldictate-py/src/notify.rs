//! `wldictate/notify.py` bindings.

use std::time::Duration;

use pyo3::prelude::*;
use wldictate_io::notify as io;

/// Show a desktop notification. Returns at once; best effort.
#[pyfunction]
#[pyo3(signature = (message, *, title = io::DEFAULT_TITLE, timeout_ms = io::DEFAULT_TIMEOUT_MS))]
fn notify(message: &str, title: &str, timeout_ms: u32) {
    io::notify(message, title, timeout_ms);
}

/// Wait up to `timeout_ms` for toasts still being sent. True when none is
/// left. The GIL is released while waiting.
#[pyfunction]
#[pyo3(signature = (timeout_ms = 1000))]
fn flush(py: Python<'_>, timeout_ms: u64) -> bool {
    py.detach(|| io::flush(Duration::from_millis(timeout_ms)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(notify, m)?)?;
    m.add_function(wrap_pyfunction!(flush, m)?)?;
    Ok(())
}
