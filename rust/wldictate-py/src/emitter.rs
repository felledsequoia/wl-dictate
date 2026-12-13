//! `wldictate/emitter.py` bindings: correcting-mode `Regions` and the
//! `WtypeEmitter` device logic. The device's host calls back into the
//! Python emitter's own hooks (`_vkbd`, `_focused_window_class`,
//! `_read_clipboard`, `_write_clipboard`) and `subprocess.run`, looked up
//! at call time, so the emitter keeps its exact I/O.

use pyo3::exceptions::{PyFileNotFoundError, PyOSError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use wldictate_core::regions as core;
use wldictate_io::wtype::{self as io, Config, Keyboard, RunError, RunOutcome};

/// Correcting-mode screen regions (`CorrectingEmitter` state).
#[pyclass(module = "wldictate_native")]
#[derive(Default)]
struct Regions(core::Regions);

#[pymethods]
impl Regions {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[pyo3(signature = (carry=false))]
    fn begin_utterance(&mut self, carry: bool) {
        self.0.begin_utterance(carry);
    }

    #[getter]
    fn previous_len(&self) -> usize {
        self.0.previous_len()
    }

    fn merge_previous(&mut self) -> bool {
        self.0.merge_previous()
    }

    #[getter]
    fn logical(&self) -> &str {
        self.0.logical()
    }

    #[getter]
    fn previous_logical(&self) -> &str {
        self.0.previous_logical()
    }

    #[getter]
    fn frozen(&self) -> bool {
        self.0.frozen()
    }

    fn reset_regions(&mut self) {
        self.0.reset_regions();
    }

    /// None when frozen, else (keep, backspaces, suffix); (_, 0, "") is a no-op.
    fn plan(&self, desired: &str, cap: i64) -> Option<(usize, i64, String)> {
        match self.0.plan(desired, cap) {
            core::Sync::Frozen => None,
            core::Sync::Noop => Some((0, 0, String::new())),
            core::Sync::Rewrite(p) => Some((p.keep, p.backspaces, p.suffix)),
        }
    }

    fn commit(&mut self, keep: usize, typed: &str) {
        self.0.commit(keep, typed);
    }

    fn freeze(&mut self) {
        self.0.freeze();
    }
}

fn err_text(py: Python<'_>, e: &PyErr) -> String {
    e.value(py).to_string()
}

/// The shared Python virtual keyboard object.
struct PyKb(Py<PyAny>);

impl PyKb {
    /// Call `name`; an exception becomes its text.
    fn call<A>(&self, name: &str, args: A) -> Result<(), String>
    where
        A: for<'py> pyo3::call::PyCallArgs<'py>,
    {
        Python::attach(|py| {
            self.0
                .bind(py)
                .call_method1(name, args)
                .map(drop)
                .map_err(|e| err_text(py, &e))
        })
    }
}

impl Keyboard<PyErr> for PyKb {
    fn keys_sent(&mut self) -> PyResult<u64> {
        Python::attach(|py| self.0.bind(py).getattr("keys_sent")?.extract())
    }
    fn type_backspaces(&mut self, count: i64, delay_ms: i64) -> Result<(), String> {
        self.call("type_backspaces", (count, delay_ms))
    }
    fn type_text(&mut self, text: &str, delay_ms: i64) -> Result<(), String> {
        self.call("type_text", (text, delay_ms))
    }
    fn press_named(&mut self, keysym: &str) -> Result<(), String> {
        self.call("press_named", (keysym,))
    }
    fn ctrl_tap(&mut self, ch: &str) -> Result<(), String> {
        self.call("ctrl_tap", (ch,))
    }
}

/// The Python `WtypeEmitter` as the device host.
struct PyHost<'py>(Bound<'py, PyAny>);

impl PyHost<'_> {
    fn config(&self) -> PyResult<Config> {
        let e = &self.0;
        Ok(Config {
            delay_ms: e.getattr("_delay_ms")?.extract()?,
            press_delay_ms: e.getattr("_press_delay_ms")?.extract()?,
            electron_workaround: e.getattr("_electron_workaround")?.is_truthy()?,
            electron_classes: e.getattr("_electron_classes")?.extract()?,
        })
    }

    fn classify(&self, e: PyErr) -> PyResult<RunError<PyErr>> {
        let py = self.0.py();
        let text = err_text(py, &e);
        let timeout = py.import("subprocess")?.getattr("TimeoutExpired")?;
        Ok(if e.is_instance(py, &timeout) {
            RunError::Timeout(text)
        } else if e.is_instance_of::<PyFileNotFoundError>(py) {
            RunError::NotFound(text)
        } else if e.is_instance_of::<PyOSError>(py) {
            RunError::Os(text)
        } else {
            RunError::Other(e, text)
        })
    }
}

impl io::Host for PyHost<'_> {
    type Err = PyErr;
    type Kb = PyKb;
    fn vkbd(&mut self) -> PyResult<Option<PyKb>> {
        let vk = self.0.call_method0("_vkbd")?;
        Ok((!vk.is_none()).then(|| PyKb(vk.unbind())))
    }
    fn vkbd_failed(&mut self, err: &str) -> PyResult<()> {
        self.0.call_method1("_vkbd_failed", (err,)).map(drop)
    }
    fn run(&mut self, argv: &[String], input: Option<&str>) -> PyResult<RunOutcome<PyErr>> {
        let py = self.0.py();
        let kw = PyDict::new(py);
        if let Some(text) = input {
            kw.set_item("input", text)?;
        }
        kw.set_item("env", self.0.getattr("_env")?)?;
        kw.set_item("timeout", self.0.getattr("_timeout")?)?;
        kw.set_item("capture_output", true)?;
        kw.set_item("text", true)?;
        let run = py.import("subprocess")?.getattr("run")?;
        match run.call((argv.to_vec(),), Some(&kw)) {
            Ok(r) => {
                let stderr = r.getattr("stderr")?;
                // `(result.stderr or "")`, as text.
                let stderr = if stderr.is_truthy()? {
                    stderr.str()?.to_string()
                } else {
                    String::new()
                };
                Ok(Ok((r.getattr("returncode")?.extract()?, stderr)))
            }
            Err(e) => Ok(Err(self.classify(e)?)),
        }
    }
    fn focused_class(&mut self) -> PyResult<String> {
        self.0.call_method0("_focused_window_class")?.extract()
    }
    fn read_clipboard(&mut self) -> PyResult<Option<String>> {
        self.0.call_method0("_read_clipboard")?.extract()
    }
    fn write_clipboard(&mut self, text: &str) -> PyResult<bool> {
        self.0
            .call_method1("_write_clipboard", (text,))?
            .is_truthy()
    }
    fn restore_clipboard_later(&mut self, previous: String) -> PyResult<()> {
        let py = self.0.py();
        let kw = PyDict::new(py);
        kw.set_item("args", (previous,))?;
        let timer = py.import("threading")?.getattr("Timer")?.call(
            (
                io::CLIPBOARD_RESTORE_DELAY_S,
                self.0.getattr("_write_clipboard")?,
            ),
            Some(&kw),
        )?;
        timer.setattr("daemon", true)?;
        timer.call_method0("start").map(drop)
    }
    fn log(&mut self, msg: &str) -> PyResult<()> {
        let py = self.0.py();
        let kw = PyDict::new(py);
        kw.set_item("file", py.import("sys")?.getattr("stderr")?)?;
        py.import("builtins")?
            .getattr("print")?
            .call((msg,), Some(&kw))
            .map(drop)
    }
}

/// `WtypeEmitter.rewrite`: delete then type; the typed text or None.
#[pyfunction]
fn wtype_rewrite(
    emitter: Bound<'_, PyAny>,
    backspaces: i64,
    text: &str,
) -> PyResult<Option<String>> {
    let mut host = PyHost(emitter);
    let cfg = host.config()?;
    io::rewrite(&mut host, &cfg, backspaces, text)
}

/// `WtypeEmitter.rewrite_bulk`: clipboard + Ctrl+V in Electron apps.
#[pyfunction]
fn wtype_rewrite_bulk(
    emitter: Bound<'_, PyAny>,
    backspaces: i64,
    text: &str,
) -> PyResult<Option<String>> {
    let mut host = PyHost(emitter);
    let cfg = host.config()?;
    io::rewrite_bulk(&mut host, &cfg, backspaces, text)
}

/// `WtypeEmitter.press_key`.
#[pyfunction]
fn wtype_press_key(emitter: Bound<'_, PyAny>, keysym: &str) -> PyResult<bool> {
    let mut host = PyHost(emitter);
    let cfg = host.config()?;
    io::press_key(&mut host, &cfg, keysym)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Regions>()?;
    m.add_function(wrap_pyfunction!(wtype_rewrite, m)?)?;
    m.add_function(wrap_pyfunction!(wtype_rewrite_bulk, m)?)?;
    m.add_function(wrap_pyfunction!(wtype_press_key, m)?)?;
    m.add("MAX_BACKSPACES", core::MAX_BACKSPACES)?;
    m.add("PASTE_MIN_CHARS", io::PASTE_MIN_CHARS)?;
    m.add("CLIPBOARD_RESTORE_DELAY_S", io::CLIPBOARD_RESTORE_DELAY_S)?;
    Ok(())
}
