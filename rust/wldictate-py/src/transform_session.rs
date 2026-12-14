//! `wldictate/transform.py` bindings, part 5: `Transformer` decisions
//! (`wldictate-core::transform::transformer`).

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use wldictate_core::transform::transformer as core;

#[pyfunction]
fn transform_profile_error(name: &str, exists: bool, model: &str) -> Option<String> {
    core::profile_error(name, exists, model)
}

#[pyfunction]
fn transform_system_prompt(persona: &str, vocabulary: Vec<String>) -> String {
    core::system_prompt(persona, &vocabulary)
}

#[pyfunction]
fn transform_include_screenshot(policy: &str, backend_is_local: bool) -> bool {
    core::include_screenshot(policy, backend_is_local)
}

#[pyfunction]
fn transform_wrap_error(type_name: &str, message: &str) -> String {
    core::wrap_error(type_name, message)
}

/// `history` (transcript, output) pairs as user/assistant chat turns; the
/// objects go in as they are.
#[pyfunction]
fn transform_history_messages<'py>(
    py: Python<'py>,
    history: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for pair in history.try_iter()? {
        let (t, o): (Bound<'py, PyAny>, Bound<'py, PyAny>) = pair?.extract()?;
        for (role, content) in [("user", t), ("assistant", o)] {
            let d = PyDict::new(py);
            d.set_item("role", role)?;
            d.set_item("content", content)?;
            out.append(d)?;
        }
    }
    Ok(out)
}

/// The per-app hints, keys lowercased.
#[pyclass(name = "AppHints", frozen)]
struct PyAppHints {
    hints: Vec<(String, String)>,
}

#[pymethods]
impl PyAppHints {
    #[new]
    fn new(hints: Vec<(String, String)>) -> Self {
        Self {
            hints: core::lower_hints(hints),
        }
    }

    /// The hint for this window class, or "".
    fn hint(&self, window_class: &str) -> String {
        core::app_hint(&self.hints, window_class).to_owned()
    }

    fn items(&self) -> Vec<(String, String)> {
        self.hints.clone()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(transform_profile_error, m)?)?;
    m.add_function(wrap_pyfunction!(transform_system_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(transform_include_screenshot, m)?)?;
    m.add_function(wrap_pyfunction!(transform_wrap_error, m)?)?;
    m.add_function(wrap_pyfunction!(transform_history_messages, m)?)?;
    m.add_class::<PyAppHints>()?;
    m.add("TRANSFORM_EMPTY_OUTPUT", core::EMPTY_OUTPUT)?;
    Ok(())
}
