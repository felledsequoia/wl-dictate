//! `wldictate/worker.py` bindings, part 1: utterance routing over the
//! session's Python emitter, formatter and coordinator.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use wldictate_core::worker::{self as core, route};

struct PyScreen<'py> {
    emitter: Bound<'py, PyAny>,
    formatter: Bound<'py, PyAny>,
    coordinator: Option<Bound<'py, PyAny>>,
    correcting: bool,
}

impl route::Screen for PyScreen<'_> {
    type Err = PyErr;
    fn correcting(&self) -> bool {
        self.correcting
    }
    fn sync(&mut self, text: &str) -> PyResult<()> {
        self.emitter.call_method1("sync", (text,)).map(drop)
    }
    fn merge_previous(&mut self) -> PyResult<()> {
        self.emitter.call_method0("merge_previous").map(drop)
    }
    fn press_key(&mut self, key: &str) -> PyResult<()> {
        self.emitter.call_method1("press_key", (key,)).map(drop)
    }
    fn reset_regions(&mut self) -> PyResult<()> {
        self.emitter.call_method0("reset_regions").map(drop)
    }
    fn set_clipboard(&mut self, text: &str) -> PyResult<()> {
        self.emitter
            .call_method1("set_clipboard", (text,))
            .map(drop)
    }
    fn previous_logical(&mut self) -> PyResult<String> {
        self.emitter.getattr("previous_logical")?.extract()
    }
    fn reseed(&mut self, text: &str) -> PyResult<()> {
        self.formatter.call_method1("reseed", (text,)).map(drop)
    }
    fn has_coordinator(&self) -> bool {
        self.coordinator.is_some()
    }
    fn submit(&mut self, text: &str, merge_all: bool) -> PyResult<()> {
        let c = self.coordinator.as_ref().expect("has_coordinator checked");
        let kw = PyDict::new(c.py());
        kw.set_item("merge_all", merge_all)?;
        c.call_method("submit", (text,), Some(&kw)).map(drop)
    }
}

fn screen<'py>(
    emitter: Bound<'py, PyAny>,
    formatter: Bound<'py, PyAny>,
    coordinator: Option<Bound<'py, PyAny>>,
    correcting: bool,
) -> PyScreen<'py> {
    PyScreen {
        emitter,
        formatter,
        coordinator,
        correcting,
    }
}

/// `_handle_final`; True when the utterance was the stop phrase.
#[pyfunction]
fn worker_handle_final<'py>(
    final_: Option<&str>,
    emitter: Bound<'py, PyAny>,
    formatter: Bound<'py, PyAny>,
    coordinator: Option<Bound<'py, PyAny>>,
    correcting: bool,
    merge_all: bool,
    stop_phrase: &str,
) -> PyResult<bool> {
    let mut s = screen(emitter, formatter, coordinator, correcting);
    route::handle_final(&mut s, final_, merge_all, stop_phrase)
}

#[pyfunction]
fn worker_finish_voice_stop<'py>(
    final_: Option<&str>,
    emitter: Bound<'py, PyAny>,
    formatter: Bound<'py, PyAny>,
    coordinator: Option<Bound<'py, PyAny>>,
    correcting: bool,
    phrase: &str,
    merge_all: bool,
) -> PyResult<bool> {
    let mut s = screen(emitter, formatter, coordinator, correcting);
    route::finish_voice_stop(&mut s, final_, phrase, merge_all)
}

#[pyfunction]
fn worker_execute_voice_command<'py>(
    action: &str,
    emitter: Bound<'py, PyAny>,
    formatter: Bound<'py, PyAny>,
) -> PyResult<()> {
    let mut s = screen(emitter, formatter, None, true);
    route::execute_voice_command(&mut s, action)
}

#[pyfunction]
fn worker_session_join_timeout(contextual_timeout_s: f64, batch_engine: bool) -> f64 {
    core::session_join_timeout(contextual_timeout_s, batch_engine)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BATCH_DECODE_BUDGET_S", core::BATCH_DECODE_BUDGET_S)?;
    m.add_function(wrap_pyfunction!(worker_handle_final, m)?)?;
    m.add_function(wrap_pyfunction!(worker_finish_voice_stop, m)?)?;
    m.add_function(wrap_pyfunction!(worker_execute_voice_command, m)?)?;
    m.add_function(wrap_pyfunction!(worker_session_join_timeout, m)?)?;
    Ok(())
}
