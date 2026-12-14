//! `wldictate/config.py` paths, load and save (`wldictate-io::config_file`).

use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use wldictate_core::config::raw::Raw;
use wldictate_io::config_file as io;

use crate::config::{to_py, to_raw};

fn s(p: PathBuf) -> String {
    p.to_string_lossy().into_owned()
}

#[pyfunction]
fn config_dir() -> String {
    s(io::config_dir())
}

#[pyfunction]
fn config_path() -> String {
    s(io::config_path())
}

#[pyfunction]
fn config_state_dir() -> String {
    s(io::state_dir())
}

#[pyfunction]
fn config_runtime_dir() -> String {
    s(io::runtime_dir())
}

#[pyfunction]
fn config_socket_path() -> String {
    s(io::socket_path())
}

/// `Config.load` from `path`: `(clean dict, warnings)`.
#[pyfunction]
fn config_load<'py>(
    py: Python<'py>,
    path: &str,
    legacy: Vec<String>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyList>)> {
    let legacy: Vec<PathBuf> = legacy.into_iter().map(PathBuf::from).collect();
    let got = io::load_from(Path::new(path), &legacy);
    let config = to_py(py, &Raw::Map(got.config))?;
    Ok((config, PyList::new(py, got.warnings)?))
}

/// `Config.save` of a `to_dict()` dict to `path`; raises the OSError
/// subclass Python would.
#[pyfunction]
fn config_save(py: Python<'_>, path: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
    let Raw::Map(map) = to_raw(data)? else {
        return Err(PyTypeError::new_err("config must be a dict"));
    };
    py.detach(|| io::save_to(Path::new(path), &map))
        .map_err(|e| match e.filename2 {
            Some(two) => PyOSError::new_err((e.errno, e.strerror, e.filename, 0, two)),
            None => PyOSError::new_err((e.errno, e.strerror, e.filename)),
        })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(config_dir, m)?)?;
    m.add_function(wrap_pyfunction!(config_path, m)?)?;
    m.add_function(wrap_pyfunction!(config_state_dir, m)?)?;
    m.add_function(wrap_pyfunction!(config_runtime_dir, m)?)?;
    m.add_function(wrap_pyfunction!(config_socket_path, m)?)?;
    m.add_function(wrap_pyfunction!(config_load, m)?)?;
    m.add_function(wrap_pyfunction!(config_save, m)?)?;
    Ok(())
}
