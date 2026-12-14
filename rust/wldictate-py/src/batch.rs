//! `wldictate/batch.py` bindings: the batch session flow driving Python
//! capture, VAD, model, formatter and typing objects.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use wldictate_core::batch::{self as core, Event, Host, Settings, Sink};

use crate::streaming_host::py_str;

/// A Python exception and its `str(e)`.
struct PyE(PyErr, String);

impl std::fmt::Display for PyE {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.1)
    }
}

struct PyBatchHost<'py> {
    py: Python<'py>,
    make_vad: Bound<'py, PyAny>,
    vad: Option<Bound<'py, PyAny>>,
    captures: Bound<'py, PyAny>,
    device: Bound<'py, PyAny>,
    device_name: Bound<'py, PyAny>,
    capture: Option<Bound<'py, PyAny>>,
    stop_event: Bound<'py, PyAny>,
    transcriber: Bound<'py, PyAny>,
    format: Bound<'py, PyAny>,
    type_text: Bound<'py, PyAny>,
    emit: Bound<'py, PyAny>,
    clock: Bound<'py, PyAny>,
    /// Every frame object recorded (the VAD gets the last one as is;
    /// the model gets them joined by numpy).
    frames: Bound<'py, PyList>,
}

impl<'py> PyBatchHost<'py> {
    fn e(&self, err: PyErr) -> PyE {
        let s = py_str(self.py, &err);
        PyE(err, s)
    }

    fn ok<T>(&self, r: PyResult<T>) -> Result<T, PyE> {
        r.map_err(|e| self.e(e))
    }

    fn capture(&self) -> Result<Bound<'py, PyAny>, PyE> {
        let err = || pyo3::exceptions::PyRuntimeError::new_err("no capture");
        self.capture.clone().ok_or_else(|| self.e(err()))
    }
}

impl Host for PyBatchHost<'_> {
    type Err = PyE;

    fn emit(&mut self, ev: Event) -> Result<(), PyE> {
        let kw = PyDict::new(self.py);
        let name = match ev {
            Event::Listening => "listening",
            Event::Stopped => "stopped",
            Event::Error(m) => self.ok(kw.set_item("msg", m)).map(|()| "error")?,
            Event::Log(m) => self.ok(kw.set_item("msg", m)).map(|()| "log")?,
            Event::Commit(t) => self.ok(kw.set_item("text", t)).map(|()| "commit")?,
        };
        let r = self.emit.call((name,), Some(&kw));
        self.ok(r).map(drop)
    }

    fn make_vad(&mut self) -> Result<(), PyE> {
        let v = self.make_vad.call0();
        self.vad = Some(self.ok(v)?);
        Ok(())
    }

    fn acquire(&mut self) -> Result<(), PyE> {
        let args = (&self.device, &self.device_name);
        let c = self.captures.call_method1("acquire", args);
        self.capture = Some(self.ok(c)?);
        Ok(())
    }

    fn release(&mut self) -> Result<(), PyE> {
        let r = self.captures.call_method0("release");
        self.ok(r).map(drop)
    }

    fn invalidate(&mut self) -> Result<(), PyE> {
        let r = self.captures.call_method0("invalidate");
        self.ok(r).map(drop)
    }

    fn stopped(&mut self) -> Result<bool, PyE> {
        let r = self
            .stop_event
            .call_method0("is_set")
            .and_then(|v| v.is_truthy());
        self.ok(r)
    }

    fn frames(&mut self, timeout: f64, sink: &mut Sink<'_, Self, PyE>) -> Result<(), PyE> {
        let kw = PyDict::new(self.py);
        self.ok(kw.set_item("timeout", timeout))?;
        let it = self.capture()?.call_method("get_frames", (), Some(&kw));
        let it = self.ok(it.and_then(|g| g.try_iter()))?;
        for frame in it {
            let frame = self.ok(frame)?;
            let n = self.ok(frame.len())?;
            self.ok(self.frames.append(frame))?;
            sink(self, n)?;
        }
        Ok(())
    }

    fn take_dropped(&mut self) -> Result<u64, PyE> {
        let r = self.capture()?.call_method0("take_dropped");
        let r = r.and_then(|v| v.extract());
        self.ok(r)
    }

    fn vad_prob(&mut self) -> Result<f64, PyE> {
        let frame = self.ok(self.frames.get_item(self.frames.len() - 1))?;
        let vad = self.vad.as_ref().expect("make_vad runs first");
        let r = vad.call_method1("prob", (frame,)).and_then(|v| v.extract());
        self.ok(r)
    }

    fn recognize(&mut self) -> Result<String, PyE> {
        let np = self.ok(self.py.import("numpy"))?;
        let audio = if self.frames.is_empty() {
            np.call_method1("zeros", (0, np.getattr("float32").ok()))
        } else {
            np.call_method1("concatenate", (&self.frames,))
        };
        let r = audio.and_then(|a| self.transcriber.call_method1("recognize", (a,)));
        self.ok(r.and_then(|v| v.extract()))
    }

    fn format(&mut self, raw: &str) -> Result<String, PyE> {
        let r = self.format.call1((raw,)).and_then(|v| v.extract());
        self.ok(r)
    }

    fn type_text(&mut self, text: &str) -> Result<(), PyE> {
        let r = self.type_text.call1((text,));
        self.ok(r).map(drop)
    }

    fn clock(&mut self) -> Result<f64, PyE> {
        let r = self
            .clock
            .call_method0("monotonic")
            .and_then(|v| v.extract());
        self.ok(r)
    }
}

/// Run one batch session (see `wldictate.batch.run_batch_session`).
#[pyfunction]
#[pyo3(signature = (*, onset, min_speech_s, make_vad, captures, device, device_name,
    stop_event, transcriber, format, type_text, emit, clock))]
#[allow(clippy::too_many_arguments)]
fn batch_run_session<'py>(
    py: Python<'py>,
    onset: f64,
    min_speech_s: f64,
    make_vad: Bound<'py, PyAny>,
    captures: Bound<'py, PyAny>,
    device: Bound<'py, PyAny>,
    device_name: Bound<'py, PyAny>,
    stop_event: Bound<'py, PyAny>,
    transcriber: Bound<'py, PyAny>,
    format: Bound<'py, PyAny>,
    type_text: Bound<'py, PyAny>,
    emit: Bound<'py, PyAny>,
    clock: Bound<'py, PyAny>,
) -> PyResult<()> {
    let mut host = PyBatchHost {
        py,
        make_vad,
        vad: None,
        captures,
        device,
        device_name,
        capture: None,
        stop_event,
        transcriber,
        format,
        type_text,
        emit,
        clock,
        frames: PyList::empty(py),
    };
    let s = Settings {
        onset,
        min_speech_s,
    };
    core::run(&mut host, &s).map_err(|e| e.0)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(batch_run_session, m)?)?;
    Ok(())
}
