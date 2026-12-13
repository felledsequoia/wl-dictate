//! `wldictate/textproc.py` bindings: `TextFormatter`, `clean_text`.

use pyo3::prelude::*;
use wldictate_core::textproc as core;

/// Stateful formatter turning commit deltas into typeable text. One per
/// dictation session.
#[pyclass(module = "wldictate_native")]
struct TextFormatter {
    inner: core::TextFormatter,
    /// `fixes()` returns an object with `.apply(str) -> str`; None = no fixes.
    fixes: Option<Py<PyAny>>,
}

impl TextFormatter {
    /// The word-fix step: `fixes().apply(text)`, asked on every delta.
    fn fix<'a>(&'a self, py: Python<'a>) -> impl FnOnce(String) -> PyResult<String> + 'a {
        move |text| match &self.fixes {
            None => Ok(text),
            Some(f) => f.call0(py)?.call_method1(py, "apply", (text,))?.extract(py),
        }
    }
}

#[pymethods]
impl TextFormatter {
    #[new]
    #[pyo3(signature = (*, sentence_trailing_space=true, capitalize_sentences=true, fixes=None))]
    fn new(
        sentence_trailing_space: bool,
        capitalize_sentences: bool,
        fixes: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            inner: core::TextFormatter::new(sentence_trailing_space, capitalize_sentences),
            fixes,
        }
    }

    fn on_utterance_start(&mut self) {
        self.inner.on_utterance_start();
    }

    /// Set punctuation to prepend to the utterance's first output.
    fn set_lead(&mut self, lead: &str) {
        self.inner.set_lead(lead);
    }

    /// Held sentence punctuation (plus trailing space) to append to the
    /// emitted output; "" if nothing was emitted.
    fn terminal(&mut self, punct: &str) -> String {
        self.inner.terminal(punct)
    }

    /// Format one commit delta; "" if nothing remains after cleanup.
    fn format_delta(&mut self, py: Python<'_>, raw: &str) -> PyResult<String> {
        let mut inner = self.inner.clone();
        let out = inner.format_delta(raw, self.fix(py))?;
        self.inner = inner; // state changes only when fixes() succeeded
        Ok(out)
    }

    /// Make spacing state match `text` now ending the on-screen output.
    fn reseed(&mut self, text: &str) {
        self.inner.reseed(text);
    }

    /// Format `raw` exactly as `format_delta` would, without changing state.
    fn peek(&self, py: Python<'_>, raw: &str) -> PyResult<String> {
        self.inner.peek(raw, self.fix(py))
    }

    /// Trailing output for a finished utterance ("" or a single space).
    fn end_utterance(&mut self) -> String {
        self.inner.end_utterance()
    }
}

/// Normalize one chunk of raw transcript text.
#[pyfunction]
#[pyo3(signature = (text, *, utterance_start))]
fn clean_text(text: &str, utterance_start: bool) -> String {
    core::clean_text(text, utterance_start)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TextFormatter>()?;
    m.add_function(wrap_pyfunction!(clean_text, m)?)?;
    Ok(())
}
