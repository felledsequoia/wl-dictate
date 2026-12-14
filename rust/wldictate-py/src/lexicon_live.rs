//! `wldictate/lexicon_live.py` bindings (`wldictate-core::lexicon_live`,
//! `wldictate-io::lexicon_live`).

use std::path::Path;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use wldictate_core::config::raw::{Map, Raw};
use wldictate_core::lexicon_live as core;
use wldictate_io::lexicon_live as io;

use crate::config::to_raw;
use crate::lexicon::LexiconMatcher;
use crate::wordfix::WordFixer;

/// Word fixes, then lexicon correction. Same `apply(text)` as WordFixer.
#[pyclass(frozen, module = "wldictate_native")]
struct Corrector {
    #[pyo3(get)]
    fixer: Py<WordFixer>,
    #[pyo3(get)]
    matcher: Py<LexiconMatcher>,
}

#[pymethods]
impl Corrector {
    #[new]
    fn new(fixer: Py<WordFixer>, matcher: Py<LexiconMatcher>) -> Self {
        Self { fixer, matcher }
    }

    fn apply(&self, text: &str) -> String {
        self.matcher.get().0.apply(&self.fixer.get().0.apply(text))
    }
}

fn mined_err(e: io::MinedDecodeError) -> PyErr {
    PyValueError::new_err(e.0)
}

/// A `Config.to_dict()`-shaped dict as the clean config map.
fn config_map(cfg: &Bound<'_, PyAny>) -> PyResult<Map> {
    match to_raw(cfg)? {
        Raw::Map(m) => Ok(m),
        _ => Err(PyTypeError::new_err("config must be a dict")),
    }
}

/// `mined` if given, else the mined file.
fn mined_or_file(mined: Option<Vec<String>>) -> PyResult<Vec<String>> {
    match mined {
        Some(m) => Ok(m),
        None => io::read_mined(&io::lexicon_path()).map_err(mined_err),
    }
}

fn wrap(py: Python<'_>, built: core::Built) -> PyResult<Py<PyAny>> {
    Ok(match built {
        core::Built::Fixer(f) => Py::new(py, WordFixer(f))?.into_any(),
        core::Built::Corrector(f, m) => Py::new(
            py,
            Corrector {
                fixer: Py::new(py, WordFixer(f))?,
                matcher: Py::new(py, LexiconMatcher(*m))?,
            },
        )?
        .into_any(),
    })
}

fn build_map(
    py: Python<'_>,
    cfg: &Map,
    mined: Option<Vec<String>>,
    common: &str,
) -> PyResult<Py<PyAny>> {
    let built = core::build(
        cfg,
        || mined_or_file(mined),
        || io::common_sets(Path::new(common)),
    )?;
    wrap(py, built)
}

#[pyfunction]
fn lexicon_path() -> String {
    io::lexicon_path().to_string_lossy().into_owned()
}

#[pyfunction]
fn lexicon_read_mined(path: &str) -> PyResult<Vec<String>> {
    io::read_mined(Path::new(path)).map_err(mined_err)
}

#[pyfunction]
#[pyo3(signature = (cfg, mined=None))]
fn lexicon_entries_for(
    cfg: &Bound<'_, PyAny>,
    mined: Option<Vec<String>>,
) -> PyResult<Vec<String>> {
    core::entries_for(&config_map(cfg)?, || mined_or_file(mined))
}

#[pyfunction]
#[pyo3(signature = (cfg, mined, common_path))]
fn lexicon_build(
    py: Python<'_>,
    cfg: &Bound<'_, PyAny>,
    mined: Option<Vec<String>>,
    common_path: &str,
) -> PyResult<Py<PyAny>> {
    build_map(py, &config_map(cfg)?, mined, common_path)
}

/// The reload cache behind `lexicon_live.fixes`.
#[pyclass(frozen, module = "wldictate_native")]
struct LexiconLive {
    live: io::Live<Py<PyAny>>,
    common: String,
}

#[pymethods]
impl LexiconLive {
    #[new]
    fn new(initial: Py<PyAny>, common_path: String) -> Self {
        Self {
            live: io::Live::new(initial),
            common: common_path,
        }
    }

    fn get(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        let got = self
            .live
            .get(path, |cfg| build_map(py, cfg, None, &self.common));
        got.map(|o| o.clone_ref(py))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LEXICON_MAX_MINED_ENTRIES", core::MAX_MINED_ENTRIES)?;
    m.add_class::<Corrector>()?;
    m.add_class::<LexiconLive>()?;
    m.add_function(wrap_pyfunction!(lexicon_path, m)?)?;
    m.add_function(wrap_pyfunction!(lexicon_read_mined, m)?)?;
    m.add_function(wrap_pyfunction!(lexicon_entries_for, m)?)?;
    m.add_function(wrap_pyfunction!(lexicon_build, m)?)?;
    Ok(())
}
