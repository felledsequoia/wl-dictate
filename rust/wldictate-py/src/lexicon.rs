//! `wldictate/lexicon.py` bindings. Python subclasses `LexiconMatcher` to
//! load the common-words sets (file I/O stays in Python for now).

use std::collections::HashSet;

use pyo3::prelude::*;
use wldictate_core::lexicon as core;

fn str_set(items: &Bound<'_, PyAny>) -> PyResult<HashSet<String>> {
    items
        .try_iter()?
        .map(|w| Ok(w?.str()?.to_string()))
        .collect()
}

/// Indexed lexicon; `apply` corrects text. Immutable once built.
#[pyclass(frozen, subclass, module = "wldictate_native")]
pub(crate) struct LexiconMatcher(pub(crate) core::LexiconMatcher);

#[pymethods]
impl LexiconMatcher {
    #[new]
    fn new(
        entries: &Bound<'_, PyAny>,
        common: &Bound<'_, PyAny>,
        frequent: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let entries: Vec<String> = entries
            .try_iter()?
            .map(|e| Ok(e?.str()?.to_string()))
            .collect::<PyResult<_>>()?;
        Ok(Self(core::LexiconMatcher::new(
            entries,
            str_set(common)?,
            str_set(frequent)?,
        )))
    }

    /// Number of distinct indexed spellings.
    #[getter]
    fn size(&self) -> usize {
        self.0.size()
    }

    fn __bool__(&self) -> bool {
        !self.0.is_empty()
    }

    fn apply(&self, text: &str) -> String {
        self.0.apply(text)
    }
}

/// `text` lowercased, letters a-z only.
#[pyfunction]
fn letters(text: &str) -> String {
    core::letters(text)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LexiconMatcher>()?;
    m.add_function(wrap_pyfunction!(letters, m)?)?;
    Ok(())
}
