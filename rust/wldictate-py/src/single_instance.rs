//! `wldictate/single_instance.py` bindings (`wldictate-io::single_instance`).

use pyo3::prelude::*;
use wldictate_io::single_instance as core;

/// Take the instance lock; True if another process already holds it.
/// OS errors raise the matching OSError subclass.
#[pyfunction]
fn single_instance_already_running(py: Python<'_>, path: &str) -> PyResult<bool> {
    core::already_running(path).map_err(|e| os_error(py, &e, path))
}

/// `OSError(errno, strerror, filename)`: Python picks the subclass
/// (FileNotFoundError, PermissionError, ...) from the errno.
fn os_error(py: Python<'_>, e: &std::io::Error, path: &str) -> PyErr {
    let Some(errno) = e.raw_os_error() else {
        return pyo3::exceptions::PyOSError::new_err(e.to_string());
    };
    let made = py.import("os").and_then(|os| {
        let msg = os.call_method1("strerror", (errno,))?;
        let cls = py.import("builtins")?.getattr("OSError")?;
        cls.call1((errno, msg, path))
    });
    match made {
        Ok(v) => PyErr::from_value(v),
        Err(err) => err,
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(single_instance_already_running, m)?)?;
    Ok(())
}
