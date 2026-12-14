//! `wldictate/wordfix_recent.py` bindings (`wldictate-core::wordfix_recent`).

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use wldictate_core::wordfix_recent as core;

#[pyclass(name = "RecentWords")]
struct PyRecent {
    inner: core::RecentWords,
}

#[pymethods]
impl PyRecent {
    #[new]
    #[pyo3(signature = (limit = core::MAX_RECENT))]
    fn new(limit: i64) -> Self {
        Self {
            inner: core::RecentWords::new(limit),
        }
    }

    #[pyo3(signature = (text))]
    fn add_text(&mut self, text: Option<&str>) -> PyResult<()> {
        self.inner
            .add_text(text.unwrap_or(""))
            .map_err(|_| PyIndexError::new_err("pop from an empty deque"))
    }

    fn words(&self) -> Vec<String> {
        self.inner.words()
    }

    fn last(&self) -> String {
        self.inner.last().to_owned()
    }
}

/// (key, value) pairs of a rules mapping, keys as str.
fn items<'py>(rules: &Bound<'py, PyAny>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    rules
        .call_method0("items")?
        .try_iter()?
        .map(|kv| kv?.extract())
        .collect()
}

#[pyfunction]
fn wordfix_existing_rule<'py>(
    rules: Bound<'py, PyAny>,
    heard: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let kv = items(&rules)?;
    let i = core::existing_rule(kv.iter().map(|(k, _)| k.as_str()), heard);
    Ok(i.map(|i| kv[i].1.clone()))
}

#[pyfunction]
fn wordfix_merge_rule<'py>(
    py: Python<'py>,
    rules: Bound<'py, PyAny>,
    heard: &str,
    wanted: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let kv = items(&rules)?;
    let (keep, heard, wanted) = core::merge_rule(kv.iter().map(|(k, _)| k.as_str()), heard, wanted)
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    for i in keep {
        out.set_item(&kv[i].0, &kv[i].1)?;
    }
    out.set_item(heard, wanted)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRecent>()?;
    m.add_function(wrap_pyfunction!(wordfix_existing_rule, m)?)?;
    m.add_function(wrap_pyfunction!(wordfix_merge_rule, m)?)?;
    Ok(())
}
