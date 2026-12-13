//! `wldictate/phonetic.py` bindings.

use pyo3::prelude::*;
use wldictate_core::phonetic as core;

/// Sound-alike key of `text` (letters only; case, spaces, hyphens ignored).
#[pyfunction]
fn phonetic_key(text: &str) -> String {
    core::phonetic_key(text)
}

/// Levenshtein distance; returns `limit + 1` early once it must exceed `limit`.
#[pyfunction]
#[pyo3(signature = (a, b, limit = None))]
fn edit_distance(a: &str, b: &str, limit: Option<i64>) -> i64 {
    match limit {
        // Python: any length gap exceeds a negative limit.
        Some(l) if l < 0 => l + 1,
        Some(l) => core::edit_distance(a, b, Some(l as usize)) as i64,
        None => core::edit_distance(a, b, None) as i64,
    }
}

/// Spelling similarity in [0, 1]: 1 - edit distance / longer length.
#[pyfunction]
fn similarity(a: &str, b: &str) -> f64 {
    core::similarity(a, b)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(phonetic_key, m)?)?;
    m.add_function(wrap_pyfunction!(edit_distance, m)?)?;
    m.add_function(wrap_pyfunction!(similarity, m)?)?;
    Ok(())
}
