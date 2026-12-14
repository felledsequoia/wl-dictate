//! Python-side implementations of the streaming session's host traits:
//! formatter/emitter/callbacks, transcriber, timer, and the decode pool
//! (native thread, or a Python `ThreadPoolExecutor`-like factory used by
//! the replay harness and the session recorder).

use std::sync::{Arc, Mutex};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict, PyList};
use wldictate_core::streaming::{
    DecodeResult, Decoder, Executor, Handle, Host, Job, ThreadExecutor, ThreadHandle, Timer,
};
use wldictate_core::word::Word;

use crate::convert;

/// Python `str(e)`.
pub fn py_str(py: Python<'_>, e: &PyErr) -> String {
    e.value(py).to_string()
}

/// A float32 numpy array copy of `audio`.
pub fn np_array<'py>(py: Python<'py>, audio: &[f32]) -> PyResult<Bound<'py, PyAny>> {
    // One copy, straight into the bytearray numpy wraps (writable).
    // SAFETY: f32 has no padding or invalid bit patterns; the byte view
    // covers exactly the slice and lives only for this copy.
    let bytes = unsafe {
        std::slice::from_raw_parts(audio.as_ptr().cast::<u8>(), std::mem::size_of_val(audio))
    };
    let buf = PyByteArray::new(py, bytes);
    py.import("numpy")?
        .getattr("frombuffer")?
        .call((buf, "float32"), None)
}

/// `transcriber.Word` objects.
pub fn py_words<'py>(py: Python<'py>, words: &[Word]) -> PyResult<Bound<'py, PyList>> {
    let cls = py.import("wldictate.transcriber")?.getattr("Word")?;
    let items = words
        .iter()
        .map(|w| cls.call1((w.text.as_str(), w.start, w.end, w.prob)))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

pub struct PyDecoder(pub Py<PyAny>);

impl PyDecoder {
    fn call(&self, audio: &[f32], final_: bool, prompt: Option<Option<&str>>) -> DecodeResult {
        Python::attach(|py| {
            let run = || -> PyResult<Vec<Word>> {
                let kw = PyDict::new(py);
                kw.set_item("final", final_)?;
                if let Some(p) = prompt {
                    kw.set_item("prompt", p)?;
                }
                let out = self.0.bind(py).call_method(
                    "transcribe",
                    (np_array(py, audio)?,),
                    Some(&kw),
                )?;
                convert::words(&out)
            };
            run().map_err(|e| py_str(py, &e))
        })
    }
}

impl Decoder for PyDecoder {
    fn transcribe(&self, audio: &[f32], final_: bool, prompt: Option<&str>) -> DecodeResult {
        self.call(audio, final_, Some(prompt))
    }
    fn transcribe_plain(&self, audio: &[f32], final_: bool) -> DecodeResult {
        self.call(audio, final_, None)
    }
}

/// An object with `.monotonic()` (the `time` module by default).
pub struct PyTimer(pub Py<PyAny>);

impl Timer for PyTimer {
    fn monotonic(&self) -> Result<f64, String> {
        Python::attach(|py| {
            let r = self.0.bind(py).call_method0("monotonic");
            r.and_then(|v| v.extract()).map_err(|e| py_str(py, &e))
        })
    }
}

pub struct PyHost {
    pub formatter: Py<PyAny>,
    pub emitter: Py<PyAny>,
    pub on_commit: Option<Py<PyAny>>,
    pub on_error: Option<Py<PyAny>>,
    pub clock: Py<PyAny>,
}

impl PyHost {
    fn fmt<T: for<'py> FromPyObjectOwned<'py>>(
        &self,
        name: &str,
        arg: Option<&str>,
    ) -> PyResult<T> {
        Python::attach(|py| {
            let f = self.formatter.bind(py);
            let out = match arg {
                Some(a) => f.call_method1(name, (a,))?,
                None => f.call_method0(name)?,
            };
            out.extract().map_err(Into::into)
        })
    }

    fn emitter_call(&self, name: &str, text: &str) -> PyResult<bool> {
        Python::attach(|py| {
            self.emitter
                .bind(py)
                .call_method1(name, (text,))?
                .is_truthy()
        })
    }

    fn callback(cb: &Option<Py<PyAny>>, arg: &str) -> PyResult<()> {
        match cb {
            None => Ok(()),
            Some(f) => Python::attach(|py| f.bind(py).call1((arg,)).map(drop)),
        }
    }
}

impl Host for PyHost {
    type Err = PyErr;
    fn clock(&mut self) -> PyResult<f64> {
        Python::attach(|py| self.clock.bind(py).call0()?.extract())
    }
    fn fmt_on_utterance_start(&mut self) -> PyResult<()> {
        Python::attach(|py| {
            self.formatter
                .bind(py)
                .call_method0("on_utterance_start")
                .map(drop)
        })
    }
    fn fmt_set_lead(&mut self, lead: &str) -> PyResult<()> {
        Python::attach(|py| {
            self.formatter
                .bind(py)
                .call_method1("set_lead", (lead,))
                .map(drop)
        })
    }
    fn fmt_terminal(&mut self, punct: &str) -> PyResult<String> {
        self.fmt("terminal", Some(punct))
    }
    fn fmt_format_delta(&mut self, raw: &str) -> PyResult<String> {
        self.fmt("format_delta", Some(raw))
    }
    fn fmt_peek(&mut self, raw: &str) -> PyResult<String> {
        self.fmt("peek", Some(raw))
    }
    fn fmt_end_utterance(&mut self) -> PyResult<String> {
        self.fmt("end_utterance", None)
    }
    fn emit(&mut self, text: &str) -> PyResult<bool> {
        self.emitter_call("emit", text)
    }
    fn sync(&mut self, text: &str) -> PyResult<bool> {
        self.emitter_call("sync", text)
    }
    fn begin_utterance(&mut self, carry: bool) -> PyResult<()> {
        Python::attach(|py| {
            let begin = self.emitter.bind(py).getattr_opt("begin_utterance")?;
            match begin.filter(|b| !b.is_none()) {
                Some(b) => b.call1((carry,)).map(drop),
                None => Ok(()),
            }
        })
    }
    fn publish(&mut self, text: &str) -> PyResult<bool> {
        Python::attach(|py| {
            let publish = self.emitter.bind(py).getattr_opt("publish")?;
            match publish.filter(|p| !p.is_none()) {
                Some(p) => p.call1((text,)).map(|_| true),
                None => Ok(false),
            }
        })
    }
    fn on_commit(&mut self, text: &str) -> PyResult<()> {
        Self::callback(&self.on_commit, text)
    }
    fn on_error(&mut self, msg: &str) -> PyResult<()> {
        Self::callback(&self.on_error, msg)
    }
}

type Slot = Arc<Mutex<Option<DecodeResult>>>;

/// A decode job handed to a Python pool: calling it runs the job (GIL
/// released) and raises RuntimeError(msg) when it failed.
#[pyclass(module = "wldictate_native", name = "_DecodeJob")]
pub struct PyJob {
    job: Mutex<Option<Job>>,
    slot: Slot,
}

#[pymethods]
impl PyJob {
    fn __call__(&self, py: Python<'_>) -> PyResult<()> {
        let job = self.job.lock().unwrap_or_else(|e| e.into_inner()).take();
        let job = job.ok_or_else(|| PyRuntimeError::new_err("decode job already ran"))?;
        let out = py.detach(job);
        *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(out.clone());
        out.map(drop).map_err(PyRuntimeError::new_err)
    }
}

pub enum PyHandle {
    Native(ThreadHandle),
    Py { fut: Py<PyAny>, slot: Slot },
}

impl Handle for PyHandle {
    type Err = PyErr;
    fn done(&mut self) -> PyResult<bool> {
        match self {
            Self::Native(h) => Ok(h.is_done()),
            Self::Py { fut, .. } => {
                Python::attach(|py| fut.bind(py).call_method0("done")?.is_truthy())
            }
        }
    }
    fn result(&mut self, timeout: f64) -> DecodeResult {
        match self {
            Self::Native(h) => Python::attach(|py| py.detach(|| h.wait(timeout))),
            Self::Py { fut, slot } => Python::attach(|py| {
                let kw = PyDict::new(py);
                kw.set_item("timeout", timeout)
                    .map_err(|e| py_str(py, &e))?;
                let r = fut.bind(py).call_method("result", (), Some(&kw));
                let stored = slot.lock().unwrap_or_else(|e| e.into_inner()).clone();
                match (r, stored) {
                    (Ok(_), Some(out)) => out,
                    (Ok(_), None) => Ok(vec![]),
                    (Err(_), Some(Err(msg))) => Err(msg),
                    (Err(e), _) => Err(py_str(py, &e)),
                }
            }),
        }
    }
}

impl PyHandle {
    /// The Python object tests see as `_inflight[0]`.
    pub fn to_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Self::Native(h) => Ok(Py::new(py, DecodeFuture(h.clone()))?.into_any()),
            Self::Py { fut, .. } => Ok(fut.clone_ref(py)),
        }
    }
}

pub enum PyExec {
    Native(ThreadExecutor),
    Py(Py<PyAny>),
}

impl Executor for PyExec {
    type Err = PyErr;
    type Handle = PyHandle;
    fn submit(&mut self, job: Job) -> PyResult<PyHandle> {
        match self {
            Self::Native(ex) => Ok(PyHandle::Native(ex.submit_job(job))),
            Self::Py(pool) => Python::attach(|py| {
                let slot = Slot::default();
                let callable = PyJob {
                    job: Mutex::new(Some(job)),
                    slot: slot.clone(),
                };
                let fut = pool.bind(py).call_method1("submit", (callable,))?;
                Ok(PyHandle::Py {
                    fut: fut.unbind(),
                    slot,
                })
            }),
        }
    }
    fn shutdown(&mut self) -> PyResult<()> {
        match self {
            Self::Native(ex) => {
                Python::attach(|py| py.detach(|| ex.close(true)));
                Ok(())
            }
            Self::Py(pool) => Python::attach(|py| {
                let kw = PyDict::new(py);
                kw.set_item("wait", true)?;
                kw.set_item("cancel_futures", true)?;
                pool.bind(py)
                    .call_method("shutdown", (), Some(&kw))
                    .map(drop)
            }),
        }
    }
    fn describe(err: &PyErr) -> String {
        Python::attach(|py| py_str(py, err))
    }
}

/// A native decode job's future (`concurrent.futures.Future` subset).
#[pyclass(module = "wldictate_native")]
pub struct DecodeFuture(ThreadHandle);

#[pymethods]
impl DecodeFuture {
    fn done(&self) -> bool {
        self.0.is_done()
    }

    #[pyo3(signature = (timeout=None))]
    fn result<'py>(&self, py: Python<'py>, timeout: Option<f64>) -> PyResult<Bound<'py, PyList>> {
        let h = self.0.clone();
        let out = py.detach(|| h.wait(timeout.unwrap_or(1e7)));
        match out {
            Ok(words) => py_words(py, &words),
            Err(msg) if msg.is_empty() && !self.0.is_done() => {
                Err(pyo3::exceptions::PyTimeoutError::new_err(()))
            }
            Err(msg) => Err(PyRuntimeError::new_err(msg)),
        }
    }
}
