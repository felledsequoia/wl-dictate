//! `wldictate/transform.py` bindings, part 1: prompt text and output
//! cleaning (`wldictate-core::transform::prompt`).

use pyo3::prelude::*;
use wldictate_core::transform::prompt::{self as core, Context};

/// `_truncate(text, max_chars)`.
#[pyfunction]
fn transform_truncate(text: &str, max_chars: i64) -> String {
    core::truncate(text, max_chars)
}

/// `_user_prefix` over the context's four text fields.
#[pyfunction]
#[pyo3(signature = (window_class, window_title, selection, clipboard, hint = ""))]
fn transform_user_prefix(
    window_class: &str,
    window_title: &str,
    selection: &str,
    clipboard: &str,
    hint: &str,
) -> String {
    let c = Context {
        window_class,
        window_title,
        selection,
        clipboard,
    };
    core::user_prefix(&c, hint)
}

#[pyfunction]
fn transform_clean_output(text: &str) -> String {
    core::clean_output(text)
}

#[pyfunction]
fn transform_clean_partial(raw: &str) -> (String, bool) {
    core::clean_partial(raw)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("TRANSFORM_SYSTEM_PROMPT", core::SYSTEM_PROMPT)?;
    m.add("TRANSFORM_REVISE_MARKER", core::REVISE_MARKER)?;
    m.add_function(wrap_pyfunction!(transform_truncate, m)?)?;
    m.add_function(wrap_pyfunction!(transform_user_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(transform_clean_output, m)?)?;
    m.add_function(wrap_pyfunction!(transform_clean_partial, m)?)?;
    Ok(())
}
