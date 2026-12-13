//! `wldictate/render.py` binding: `RenderThread`, the native core of
//! `RenderProxy` (the proxy itself stays a Python `Emitter` subclass).

use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use wldictate_io::render as io;

/// Calls the wrapped emitter and `on_error` on the render thread.
struct PySink {
    wrapped: Py<PyAny>,
    on_error: Option<Py<PyAny>>,
}

impl io::Sink for PySink {
    fn sync(&mut self, desired: &str, max_backspaces: Option<i64>) -> Result<bool, String> {
        Python::attach(|py| {
            let run = || -> PyResult<bool> {
                let kw = PyDict::new(py);
                kw.set_item("max_backspaces", max_backspaces)?;
                self.wrapped
                    .bind(py)
                    .call_method("sync", (desired,), Some(&kw))?
                    .is_truthy()
            };
            run().map_err(|e| e.value(py).to_string())
        })
    }

    fn error(&mut self, msg: &str) {
        if let Some(f) = &self.on_error {
            Python::attach(|py| {
                let _ = f.bind(py).call1((msg,)); // errors from on_error are swallowed
            });
        }
    }
}

type Slot = Arc<(Mutex<Option<PyResult<Py<PyAny>>>>, Condvar)>;

/// Owns the render thread: latest-wins publishes plus ordered jobs.
#[pyclass(module = "wldictate_native")]
struct RenderThread(io::RenderThread);

#[pymethods]
impl RenderThread {
    #[new]
    #[pyo3(signature = (wrapped, on_error=None))]
    fn new(wrapped: Py<PyAny>, on_error: Option<Py<PyAny>>) -> Self {
        Self(io::RenderThread::new(PySink { wrapped, on_error }))
    }

    /// Latest-wins screen sync; never blocks the caller.
    #[pyo3(signature = (desired, max_backspaces=None))]
    fn publish(&self, desired: &str, max_backspaces: Option<i64>) {
        self.0.publish(desired, max_backspaces);
    }

    /// Run `fn` on the render thread; block (GIL released) for its result,
    /// re-raising its exception.
    #[pyo3(signature = (r#fn, supersede=false))]
    fn call(&self, py: Python<'_>, r#fn: Py<PyAny>, supersede: bool) -> PyResult<Py<PyAny>> {
        let slot: Slot = Arc::default();
        let done = slot.clone();
        let job: io::Job = Box::new(move || {
            let out = Python::attach(|py| r#fn.bind(py).call0().map(Bound::unbind));
            *done.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
            done.1.notify_all();
        });
        self.0
            .call(job, supersede)
            .map_err(|_| PyRuntimeError::new_err("render thread is closed"))?;
        py.detach(|| {
            let mut g = slot.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(out) = g.take() {
                    return out;
                }
                g = slot.1.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        })
    }

    /// Queue `fn` in order without waiting; it reports its own errors.
    fn post(&self, r#fn: Py<PyAny>) {
        self.0.post(Box::new(move || {
            Python::attach(|py| {
                let _ = r#fn.bind(py).call0();
            });
        }));
    }

    /// Drain queued work and stop the thread (waits up to `timeout` s,
    /// GIL released). False when already closed.
    #[pyo3(signature = (timeout=10.0))]
    fn close(&self, py: Python<'_>, timeout: f64) -> bool {
        py.detach(|| self.0.close(Duration::from_secs_f64(timeout.max(0.0))))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RenderThread>()
}
