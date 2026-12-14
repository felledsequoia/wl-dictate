//! `wldictate/model_holder.py` bindings: the idle-unload state machine
//! holding a Python transcriber.

use std::sync::Mutex;

use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use wldictate_engines::model_holder::{Holder, monotonic};

/// The lock is taken with `lock_py_attached`: a loader that releases the
/// GIL (native loads do) cannot deadlock against a thread waiting here.
#[pyclass(module = "wldictate_native")]
struct NativeModelHolder {
    state: Mutex<Holder<Py<PyAny>>>,
    loader: Py<PyAny>,
    log: Py<PyAny>,
}

impl NativeModelHolder {
    fn with<R>(&self, py: Python<'_>, f: impl FnOnce(&mut Holder<Py<PyAny>>) -> R) -> R {
        let mut guard = self
            .state
            .lock_py_attached(py)
            .unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

#[pymethods]
impl NativeModelHolder {
    #[new]
    fn new(loader: Py<PyAny>, idle_unload_s: f64, log: Py<PyAny>) -> Self {
        Self {
            state: Mutex::new(Holder::new(idle_unload_s, monotonic())),
            loader,
            log,
        }
    }

    #[getter]
    fn loaded(&self, py: Python<'_>) -> bool {
        self.with(py, |h| h.get().is_some())
    }

    #[getter]
    fn last_used(&self, py: Python<'_>) -> f64 {
        self.with(py, |h| h.last_used())
    }

    /// The loaded transcriber, or None.
    fn current(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.with(py, |h| h.get().map(|e| e.clone_ref(py)))
    }

    fn adopt(&self, py: Python<'_>, inner: Py<PyAny>) {
        self.with(py, |h| h.adopt(inner, monotonic()));
    }

    /// The transcriber, calling the loader first when unloaded.
    fn ensure(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.with(py, |h| {
            let mut t0 = 0.0;
            let load = || -> PyResult<Py<PyAny>> {
                t0 = monotonic();
                self.log
                    .call1(py, ("reloading model after idle unload...",))?;
                self.loader.call0(py)
            };
            let (e, loaded) = h.ensure(load, monotonic)?;
            let e = e.clone_ref(py);
            if loaded {
                let msg = format!("model reloaded in {:.2}s", monotonic() - t0);
                self.log.call1(py, (msg,))?;
            }
            Ok(e)
        })
    }

    fn touch(&self, py: Python<'_>) {
        self.with(py, |h| h.touch(monotonic()));
    }

    /// The dropped transcriber when idle long enough (the caller lets it
    /// go and collects), else None.
    #[pyo3(signature = (now=None))]
    fn take_if_idle(&self, py: Python<'_>, now: Option<f64>) -> Option<Py<PyAny>> {
        let now = now.unwrap_or_else(monotonic);
        self.with(py, |h| h.take_if_idle(now))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeModelHolder>()?;
    Ok(())
}
