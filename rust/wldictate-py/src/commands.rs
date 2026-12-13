//! `wldictate/commands.py` bindings.

use pyo3::prelude::*;
use wldictate_core::commands as core;

/// Action id when `text` is exactly a voice command, else None.
#[pyfunction]
fn match_command(text: &str) -> Option<&'static str> {
    core::match_command(text)
}

/// Text with the leading "literally" guard removed, or None.
#[pyfunction]
fn strip_literal(text: &str) -> Option<String> {
    core::strip_literal(text)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(match_command, m)?)?;
    m.add_function(wrap_pyfunction!(strip_literal, m)?)?;
    Ok(())
}
