//! `wldictate/wordfix.py` bindings: `WordFixer`, `parse_rules`, `format_rules`.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use wldictate_core::wordfix as core;

/// `(str(key), str(value))` pairs of any mapping, in iteration order.
fn mapping_pairs(rules: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    let mut out = Vec::new();
    for item in rules.call_method0("items")?.try_iter()? {
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
        out.push((k.str()?.to_string(), v.str()?.to_string()));
    }
    Ok(out)
}

fn to_dict<'py>(py: Python<'py>, pairs: &[(String, String)]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in pairs {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// Compiled set of rules. Immutable; cheap to apply.
#[pyclass(frozen, module = "wldictate_native")]
pub(crate) struct WordFixer(pub(crate) core::WordFixer);

#[pymethods]
impl WordFixer {
    #[new]
    fn new(rules: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(core::WordFixer::new(mapping_pairs(rules)?)))
    }

    /// The normalized rules (a new dict on each access).
    #[getter]
    fn rules<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        to_dict(py, self.0.rules())
    }

    fn __bool__(&self) -> bool {
        !self.0.is_empty()
    }

    fn apply(&self, text: &str) -> String {
        self.0.apply(text)
    }

    fn __repr__(&self) -> String {
        format!("WordFixer({} rules)", self.0.rules().len())
    }
}

/// `heard -> wanted` lines to a dict. Blank or invalid lines are skipped.
#[pyfunction]
fn parse_rules<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    to_dict(py, &core::parse_rules(text))
}

/// A mapping to `heard -> wanted` lines.
#[pyfunction]
fn format_rules(rules: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(core::format_rules(&mapping_pairs(rules)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<WordFixer>()?;
    m.add_function(wrap_pyfunction!(parse_rules, m)?)?;
    m.add_function(wrap_pyfunction!(format_rules, m)?)?;
    m.add("RULE_SEP", core::RULE_SEP)?;
    Ok(())
}
