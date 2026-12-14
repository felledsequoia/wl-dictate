//! `wldictate/worker.py` bindings, part 2: the capture manager and the live
//! session loop over the session's Python objects.

use pyo3::exceptions::{PyException, PyRuntimeError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use wldictate_core::worker::capture::{Capture, CaptureManager};
use wldictate_core::worker::route::Screen;
use wldictate_core::worker::session::{self, Event, Gate, Live, Settings, Sink};

use crate::streaming_host::py_str;

/// A Python exception, its `str(e)`, and whether `except Exception`
/// catches it.
pub struct PyE {
    pub err: PyErr,
    text: String,
    exception: bool,
}

impl PyE {
    pub fn new(py: Python<'_>, err: PyErr) -> Self {
        Self {
            text: py_str(py, &err),
            exception: err.is_instance_of::<PyException>(py),
            err,
        }
    }
}

impl PyE {
    /// Python's `except Exception` catches it.
    pub fn is_exception(&self) -> bool {
        self.exception
    }
}

impl std::fmt::Display for PyE {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

fn ok<T>(py: Python<'_>, r: PyResult<T>) -> Result<T, PyE> {
    r.map_err(|e| PyE::new(py, e))
}

// ── Capture manager ──────────────────────────────────────────────────────────

struct PyCapture(Py<PyAny>);

impl Capture for PyCapture {
    type Err = PyErr;
    type Device = Py<PyAny>;
    fn active(&self) -> PyResult<bool> {
        Python::attach(|py| self.0.bind(py).getattr("active")?.is_truthy())
    }
    fn has_name(&self, name: &str) -> PyResult<bool> {
        Python::attach(|py| self.0.bind(py).getattr("device_name")?.eq(name))
    }
    fn is_device(&self, device: &Py<PyAny>) -> PyResult<bool> {
        Python::attach(|py| self.0.bind(py).getattr("device")?.eq(device))
    }
    fn flush(&self) -> PyResult<()> {
        Python::attach(|py| self.0.bind(py).call_method0("flush").map(drop))
    }
    fn stop(&self) -> PyResult<()> {
        Python::attach(|py| self.0.bind(py).call_method0("stop").map(drop))
    }
}

/// Owns the audio capture; in persistent mode the mic stream stays open
/// across dictation toggles (see `wldictate-core::worker::capture`).
/// `open(device)` creates and starts a new capture.
#[pyclass(subclass, module = "wldictate_native")]
pub struct CaptureManagerCore {
    inner: CaptureManager<PyCapture>,
    open: Py<PyAny>,
}

#[pymethods]
impl CaptureManagerCore {
    #[new]
    fn new(persistent: bool, open: Py<PyAny>) -> Self {
        Self {
            inner: CaptureManager::new(persistent),
            open,
        }
    }

    #[pyo3(signature = (device, device_name=None, *, flush=true))]
    fn acquire(
        &mut self,
        py: Python<'_>,
        device: Py<PyAny>,
        device_name: Option<&str>,
        flush: bool,
    ) -> PyResult<Py<PyAny>> {
        let open = self.open.clone_ref(py);
        let c = self.inner.acquire(&device, device_name, flush, |d| {
            open.call1(py, (d.clone_ref(py),)).map(PyCapture)
        })?;
        Ok(c.0.clone_ref(py))
    }

    fn release(&mut self) -> PyResult<()> {
        self.inner.release()
    }

    fn invalidate(&mut self) -> PyResult<()> {
        self.inner.invalidate()
    }

    fn shutdown(&mut self) -> PyResult<()> {
        self.inner.shutdown()
    }

    /// The open capture, if any (`_capture` in the Python class).
    #[getter]
    fn _capture(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner.current().map(|c| c.0.clone_ref(py))
    }
}

// ── Session loop ─────────────────────────────────────────────────────────────

struct PyLive<'py> {
    py: Python<'py>,
    emit: Bound<'py, PyAny>,
    log: Bound<'py, PyAny>,
    captures: Bound<'py, PyAny>,
    device: Bound<'py, PyAny>,
    device_name: Bound<'py, PyAny>,
    capture: Option<Bound<'py, PyAny>>,
    ensure_model: Bound<'py, PyAny>,
    stop_event: Bound<'py, PyAny>,
    gate: Bound<'py, PyAny>,
    session: Bound<'py, PyAny>,
    emitter: Bound<'py, PyAny>,
    formatter: Bound<'py, PyAny>,
    coordinator: Option<Bound<'py, PyAny>>,
    correcting: bool,
    stop_stream: Option<Bound<'py, PyAny>>,
    stop_key: Bound<'py, PyAny>,
    clock: Bound<'py, PyAny>,
    frame: Option<Bound<'py, PyAny>>,
    result: Option<Bound<'py, PyAny>>,
}

impl<'py> PyLive<'py> {
    fn ok<T>(&self, r: PyResult<T>) -> Result<T, PyE> {
        ok(self.py, r)
    }

    fn call0(&self, obj: &Bound<'py, PyAny>, name: &Bound<'py, PyString>) -> Result<(), PyE> {
        self.ok(obj.call_method0(name).map(drop))
    }

    fn coord(&self, name: &Bound<'py, PyString>) -> Result<(), PyE> {
        let c = self.coordinator.as_ref().expect("has_coordinator checked");
        self.call0(c, name)
    }

    fn capture(&self) -> Result<Bound<'py, PyAny>, PyE> {
        let none = || PyRuntimeError::new_err("no capture");
        self.ok(self.capture.clone().ok_or_else(none))
    }

    fn flag(&self, r: &Bound<'py, PyAny>, name: &Bound<'py, PyString>) -> Result<bool, PyE> {
        self.ok(r.getattr(name).and_then(|v| v.is_truthy()))
    }
}

impl Screen for PyLive<'_> {
    type Err = PyE;
    fn correcting(&self) -> bool {
        self.correcting
    }
    fn sync(&mut self, text: &str) -> Result<(), PyE> {
        self.ok(self.emitter.call_method1("sync", (text,)).map(drop))
    }
    fn merge_previous(&mut self) -> Result<(), PyE> {
        self.call0(&self.emitter, intern!(self.py, "merge_previous"))
    }
    fn press_key(&mut self, key: &str) -> Result<(), PyE> {
        self.ok(self.emitter.call_method1("press_key", (key,)).map(drop))
    }
    fn reset_regions(&mut self) -> Result<(), PyE> {
        self.call0(&self.emitter, intern!(self.py, "reset_regions"))
    }
    fn set_clipboard(&mut self, text: &str) -> Result<(), PyE> {
        let r = self.emitter.call_method1("set_clipboard", (text,));
        self.ok(r.map(drop))
    }
    fn previous_logical(&mut self) -> Result<String, PyE> {
        let r = self.emitter.getattr("previous_logical");
        self.ok(r.and_then(|v| v.extract()))
    }
    fn reseed(&mut self, text: &str) -> Result<(), PyE> {
        self.ok(self.formatter.call_method1("reseed", (text,)).map(drop))
    }
    fn has_coordinator(&self) -> bool {
        self.coordinator.is_some()
    }
    fn submit(&mut self, text: &str, merge_all: bool) -> Result<(), PyE> {
        let c = self.coordinator.as_ref().expect("has_coordinator checked");
        let kw = PyDict::new(self.py);
        self.ok(kw.set_item("merge_all", merge_all))?;
        self.ok(c.call_method("submit", (text,), Some(&kw)).map(drop))
    }
}

impl Live for PyLive<'_> {
    fn emit(&mut self, ev: Event) -> Result<(), PyE> {
        let r = match ev {
            Event::Log(m) => self.log.call1((m,)),
            Event::Error(m) => {
                let kw = PyDict::new(self.py);
                self.ok(kw.set_item("msg", m))?;
                self.emit.call(("error",), Some(&kw))
            }
            Event::Listening => self.emit.call1(("listening",)),
            Event::VoiceStop => self.emit.call1(("voice_stop",)),
            Event::Stopped => self.emit.call1(("stopped",)),
        };
        self.ok(r.map(drop))
    }
    fn catches(&self, e: &PyE) -> bool {
        e.exception
    }
    fn acquire(&mut self, flush: bool) -> Result<u32, PyE> {
        let kw = PyDict::new(self.py);
        self.ok(kw.set_item("flush", flush))?;
        let args = (&self.device, &self.device_name);
        let c = self.ok(self.captures.call_method("acquire", args, Some(&kw)))?;
        self.capture = Some(c.clone());
        self.ok(c.getattr("sample_rate_in").and_then(|v| v.extract()))
    }
    fn release(&mut self) -> Result<(), PyE> {
        self.call0(&self.captures, intern!(self.py, "release"))
    }
    fn invalidate(&mut self) -> Result<(), PyE> {
        self.call0(&self.captures, intern!(self.py, "invalidate"))
    }
    fn ensure_model(&mut self) -> Result<(), PyE> {
        self.ok(self.ensure_model.call0().map(drop))
    }
    fn stopped(&mut self) -> Result<bool, PyE> {
        let r = self.stop_event.call_method0(intern!(self.py, "is_set"));
        self.ok(r.and_then(|v| v.is_truthy()))
    }
    fn frames(&mut self, timeout: f64, sink: &mut Sink<'_, Self, PyE>) -> Result<(), PyE> {
        let kw = PyDict::new(self.py);
        self.ok(kw.set_item("timeout", timeout))?;
        let gen_ = self
            .capture()?
            .call_method(intern!(self.py, "get_frames"), (), Some(&kw));
        let it = self.ok(gen_.and_then(|g| g.try_iter()))?;
        for frame in it {
            self.frame = Some(self.ok(frame)?);
            if sink(self)? {
                break;
            }
        }
        self.frame = None;
        Ok(())
    }
    fn spot(&mut self) -> Result<bool, PyE> {
        let Some(stream) = &self.stop_stream else {
            return Ok(false);
        };
        let frame = self.frame.as_ref().expect("called from the sink");
        let r = stream.call_method1(intern!(self.py, "feed"), (frame,));
        self.ok(r.and_then(|k| k.eq(&self.stop_key)))
    }
    fn gate(&mut self) -> Result<Gate, PyE> {
        let frame = self.frame.as_ref().expect("called from the sink");
        let r = self.ok(self
            .gate
            .call_method1(intern!(self.py, "process"), (frame,)))?;
        let g = Gate {
            started: self.flag(&r, intern!(self.py, "utterance_started"))?,
            speech: self.flag(&r, intern!(self.py, "speech_frames"))?,
            speculation_cancelled: self.flag(&r, intern!(self.py, "speculation_cancelled"))?,
            maybe_ended: self.flag(&r, intern!(self.py, "utterance_maybe_ended"))?,
            ended: self.flag(&r, intern!(self.py, "utterance_ended"))?,
            restarted: false,
        };
        let g = Gate {
            // Read only for an ended utterance, as Python does.
            restarted: g.ended && self.flag(&r, intern!(self.py, "utterance_restarted"))?,
            ..g
        };
        self.result = Some(r);
        Ok(g)
    }
    fn gate_flush(&mut self) -> Result<bool, PyE> {
        let r = self.ok(self.gate.call_method0(intern!(self.py, "flush")))?;
        self.flag(&r, intern!(self.py, "utterance_ended"))
    }
    fn feed(&mut self) -> Result<(), PyE> {
        let r = self.result.as_ref().expect("gate ran first");
        let frames = self.ok(r.getattr(intern!(self.py, "speech_frames")))?;
        self.ok(self
            .session
            .call_method1(intern!(self.py, "feed"), (frames,))
            .map(drop))
    }
    fn start_utterance(&mut self, carry: bool) -> Result<(), PyE> {
        if !carry {
            return self.call0(&self.session, intern!(self.py, "start_utterance"));
        }
        let kw = PyDict::new(self.py);
        self.ok(kw.set_item("carry", true))?;
        let r = self.session.call_method("start_utterance", (), Some(&kw));
        self.ok(r.map(drop))
    }
    fn cancel_speculation(&mut self) -> Result<(), PyE> {
        self.call0(&self.session, intern!(self.py, "cancel_speculation"))
    }
    fn speculate_final(&mut self) -> Result<(), PyE> {
        self.call0(&self.session, intern!(self.py, "speculate_final"))
    }
    fn finalize(&mut self) -> Result<Option<String>, PyE> {
        let r = self.session.call_method0(intern!(self.py, "finalize"));
        self.ok(r.and_then(|v| v.extract()))
    }
    fn discard_pending_period(&mut self) -> Result<(), PyE> {
        self.call0(&self.session, intern!(self.py, "discard_pending_period"))
    }
    fn tick(&mut self) -> Result<(), PyE> {
        self.call0(&self.session, intern!(self.py, "tick"))
    }
    fn session_stop(&mut self) -> Result<(), PyE> {
        self.call0(&self.session, intern!(self.py, "stop"))
    }
    fn emitter_close(&mut self) -> Result<(), PyE> {
        self.call0(&self.emitter, intern!(self.py, "close"))
    }
    fn cancel_pending(&mut self) -> Result<(), PyE> {
        self.coord(intern!(self.py, "cancel_pending"))
    }
    fn prefetch(&mut self) -> Result<(), PyE> {
        self.coord(intern!(self.py, "prefetch"))
    }
    fn poll(&mut self) -> Result<(), PyE> {
        self.coord(intern!(self.py, "poll"))
    }
    fn drain(&mut self) -> Result<(), PyE> {
        self.coord(intern!(self.py, "drain"))
    }
    fn coordinator_shutdown(&mut self) -> Result<(), PyE> {
        self.coord(intern!(self.py, "shutdown"))
    }
    fn take_dropped(&mut self) -> Result<u64, PyE> {
        let r = self
            .capture()?
            .call_method0(intern!(self.py, "take_dropped"));
        self.ok(r.and_then(|v| v.extract()))
    }
    fn clock(&mut self) -> Result<f64, PyE> {
        let r = self.clock.call_method0(intern!(self.py, "monotonic"));
        self.ok(r.and_then(|v| v.extract()))
    }
}

/// Run one live session (see `wldictate.worker._run_session`).
#[pyfunction]
#[pyo3(signature = (*, emit, log, captures, device, device_name, keep_buffer,
    ensure_model, stop_event, gate, session, emitter, formatter, coordinator,
    correcting, stop_phrase, stop_stream, stop_key, clock))]
#[allow(clippy::too_many_arguments)]
fn worker_run_session<'py>(
    py: Python<'py>,
    emit: Bound<'py, PyAny>,
    log: Bound<'py, PyAny>,
    captures: Bound<'py, PyAny>,
    device: Bound<'py, PyAny>,
    device_name: Bound<'py, PyAny>,
    keep_buffer: bool,
    ensure_model: Bound<'py, PyAny>,
    stop_event: Bound<'py, PyAny>,
    gate: Bound<'py, PyAny>,
    session: Bound<'py, PyAny>,
    emitter: Bound<'py, PyAny>,
    formatter: Bound<'py, PyAny>,
    coordinator: Option<Bound<'py, PyAny>>,
    correcting: bool,
    stop_phrase: &str,
    stop_stream: Option<Bound<'py, PyAny>>,
    stop_key: Bound<'py, PyAny>,
    clock: Bound<'py, PyAny>,
) -> PyResult<()> {
    let mut live = PyLive {
        py,
        emit,
        log,
        captures,
        device,
        device_name,
        capture: None,
        ensure_model,
        stop_event,
        gate,
        session,
        emitter,
        formatter,
        coordinator,
        correcting,
        stop_stream,
        stop_key,
        clock,
        frame: None,
        result: None,
    };
    let s = Settings {
        stop_phrase,
        keep_buffer,
    };
    session::run(&mut live, &s).map_err(|e| e.err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CaptureManagerCore>()?;
    m.add_function(wrap_pyfunction!(worker_run_session, m)?)?;
    Ok(())
}
