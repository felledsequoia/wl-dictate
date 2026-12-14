//! `wldictate/transform.py` bindings, part 6: `TransformCoordinator`
//! decisions (`wldictate-core::transform::coordinator`). The host is the
//! Python coordinator (`owner`): its emitter, formatter, history deque,
//! `_notify` and `_error`.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use wldictate_core::transform::coordinator::{self as core, Coordinator, Host};

struct PyHost<'py> {
    owner: Bound<'py, PyAny>,
}

impl<'py> PyHost<'py> {
    fn emitter(&self) -> PyResult<Bound<'py, PyAny>> {
        self.owner.getattr("_emitter")
    }

    fn formatter(&self) -> PyResult<Bound<'py, PyAny>> {
        self.owner.getattr("_formatter")
    }

    fn max_bs(&self) -> PyResult<Bound<'py, PyDict>> {
        let kw = PyDict::new(self.owner.py());
        kw.set_item("max_backspaces", core::MAX_BACKSPACES)?;
        Ok(kw)
    }
}

impl Host for PyHost<'_> {
    type Err = PyErr;
    fn merge_previous(&mut self) -> PyResult<bool> {
        self.emitter()?.call_method0("merge_previous")?.is_truthy()
    }
    fn logical(&mut self) -> PyResult<String> {
        self.emitter()?.getattr("logical")?.extract()
    }
    fn has_publish(&mut self) -> PyResult<bool> {
        let e = self.emitter()?;
        let py = e.py();
        let p = py
            .import("builtins")?
            .getattr("getattr")?
            .call1((e, "publish", py.None()))?;
        Ok(!p.is_none())
    }
    fn publish(&mut self, text: &str) -> PyResult<()> {
        let kw = self.max_bs()?;
        self.emitter()?.call_method("publish", (text,), Some(&kw))?;
        Ok(())
    }
    fn sync(&mut self, text: &str, bulk: bool) -> PyResult<bool> {
        let kw = self.max_bs()?;
        if bulk {
            kw.set_item("bulk", true)?;
        }
        self.emitter()?
            .call_method("sync", (text,), Some(&kw))?
            .is_truthy()
    }
    fn reseed(&mut self, text: &str) -> PyResult<()> {
        self.formatter()?.call_method1("reseed", (text,))?;
        Ok(())
    }
    fn end_utterance(&mut self) -> PyResult<String> {
        self.formatter()?.call_method0("end_utterance")?.extract()
    }
    fn has_history(&mut self) -> PyResult<bool> {
        self.owner.getattr("_history")?.is_truthy()
    }
    fn history_append(&mut self, transcript: &str, reply: &str) -> PyResult<()> {
        self.owner
            .getattr("_history")?
            .call_method1("append", ((transcript, reply),))?;
        Ok(())
    }
    fn notify(&mut self, msg: &str, timeout_ms: Option<i64>) -> PyResult<()> {
        self.owner.call_method1("_notify", (msg, timeout_ms))?;
        Ok(())
    }
    fn on_error(&mut self, msg: &str) -> PyResult<()> {
        self.owner.call_method1("_error", (msg,))?;
        Ok(())
    }
}

/// The coordinator's state; every method takes the Python coordinator.
#[pyclass(name = "CoordinatorCore")]
struct PyCore {
    inner: Coordinator,
}

#[pymethods]
impl PyCore {
    #[new]
    fn new(notify_enabled: bool) -> Self {
        Self {
            inner: Coordinator::new(notify_enabled),
        }
    }

    #[getter]
    fn generation(&self) -> i64 {
        self.inner.generation
    }

    fn has_stream(&self) -> bool {
        self.inner.stream.is_some()
    }

    fn submitted(&mut self, owner: Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.submitted(&mut PyHost { owner })
    }

    fn begin_stream(&mut self, original: &str, merge_all: bool) {
        self.inner.begin_stream(original, merge_all);
    }

    fn cancel_pending(&mut self, owner: Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.cancel_pending(&mut PyHost { owner })
    }

    fn stream_current(&mut self) -> bool {
        self.inner.stream_current()
    }

    fn stream_delta(&mut self, delta: &str) {
        self.inner.stream_delta(delta);
    }

    fn stream_progress(&mut self, owner: Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.stream_progress(&mut PyHost { owner })
    }

    fn stream_error(&mut self, owner: Bound<'_, PyAny>, msg: &str) -> PyResult<()> {
        self.inner.stream_error(&mut PyHost { owner }, msg)
    }

    fn stream_done(&mut self, owner: Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.stream_done(&mut PyHost { owner })
    }

    fn stream_timeout(&mut self, owner: Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.stream_timeout(&mut PyHost { owner })
    }

    fn apply(
        &mut self,
        owner: Bound<'_, PyAny>,
        original: &str,
        transformed: &str,
        merge_all: bool,
    ) -> PyResult<()> {
        self.inner
            .apply(&mut PyHost { owner }, original, transformed, merge_all)
    }

    fn fail(&mut self, owner: Bound<'_, PyAny>, msg: &str) -> PyResult<()> {
        self.inner.fail(&mut PyHost { owner }, msg)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCore>()?;
    m.add("TRANSFORM_MAX_BACKSPACES", core::MAX_BACKSPACES)?;
    m.add("TRANSFORM_TIMED_OUT", core::TIMED_OUT)?;
    Ok(())
}
