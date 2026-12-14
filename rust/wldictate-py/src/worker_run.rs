//! `wldictate/worker.py` bindings, part 4: `run()`'s startup sequence and
//! command loop over Python callables (`fns`).

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use wldictate_core::worker::run::{self as core, Boot, Launch, Next, Settings, Worker};

use crate::worker_session::PyE;

struct PyWorker<'py> {
    py: Python<'py>,
    fns: Bound<'py, PyDict>,
}

impl<'py> PyWorker<'py> {
    fn e(&self, err: PyErr) -> PyE {
        PyE::new(self.py, err)
    }

    fn ok<T>(&self, r: PyResult<T>) -> Result<T, PyE> {
        r.map_err(|e| self.e(e))
    }

    fn call(
        &self,
        name: &str,
        args: impl pyo3::call::PyCallArgs<'py>,
    ) -> Result<Bound<'py, PyAny>, PyE> {
        let f = self.ok(self.fns.get_item(name))?;
        let f = self.ok(f.ok_or_else(|| PyKeyError::new_err(name.to_owned())))?;
        self.ok(f.call1(args))
    }

    fn unit(&self, name: &str, args: impl pyo3::call::PyCallArgs<'py>) -> Result<(), PyE> {
        self.call(name, args).map(drop)
    }

    fn truthy(&self, name: &str) -> Result<bool, PyE> {
        let v = self.call(name, ())?;
        self.ok(v.is_truthy())
    }

    fn strings(&self, name: &str) -> Result<Vec<String>, PyE> {
        let v = self.call(name, ())?;
        let it = self.ok(v.try_iter())?;
        it.map(|x| self.ok(x.and_then(|x| x.extract()))).collect()
    }

    /// `("empty",)`, `("quit",)`, `("stop",)`, `("wake", on)`,
    /// `("start", mode, device, device_name)` or `("other",)`.
    fn parse_next(&self, t: &Bound<'py, PyTuple>) -> PyResult<Next<Bound<'py, PyAny>>> {
        let kind: String = t.get_item(0)?.extract()?;
        Ok(match kind.as_str() {
            "empty" => Next::Empty,
            "quit" => Next::Quit,
            "stop" => Next::Stop,
            "wake" => Next::Wake(t.get_item(1)?.is_truthy()?),
            "start" => Next::Start {
                mode: t.get_item(1)?.extract()?,
                device: t.get_item(2)?,
                device_name: t.get_item(3)?.extract()?,
            },
            _ => Next::Other,
        })
    }
}

impl<'py> Worker for PyWorker<'py> {
    type Err = PyE;
    type D = Bound<'py, PyAny>;
    type T = Bound<'py, PyAny>;
    fn catches(&self, e: &PyE) -> bool {
        e.is_exception()
    }
    fn transform_unavailable(&self, e: &PyE) -> bool {
        let cls = self.fns.get_item("TransformUnavailable").ok().flatten();
        cls.is_some_and(|c| e.err.value(self.py).is_instance(&c).unwrap_or(false))
    }
    fn log(&mut self, msg: String) -> Result<(), PyE> {
        self.unit("log", (msg,))
    }
    fn emit_error(&mut self, msg: String) -> Result<(), PyE> {
        self.unit("error", (msg,))
    }
    fn notify(&mut self, msg: String) -> Result<(), PyE> {
        self.unit("notify", (msg,))
    }
    fn next(&mut self, timeout: f64) -> Result<Next<Self::D>, PyE> {
        let v = self.call("next", (timeout,))?;
        let t = self.ok(v.cast_into::<PyTuple>().map_err(PyErr::from))?;
        self.ok(self.parse_next(&t))
    }
    fn session_running(&mut self) -> Result<bool, PyE> {
        self.truthy("session_running")
    }
    fn idle(&mut self) -> Result<(), PyE> {
        self.unit("idle", ())
    }
    fn set_wake(&mut self, on: bool) -> Result<(), PyE> {
        self.unit("set_wake", (on,))
    }
    fn has_session(&mut self) -> Result<bool, PyE> {
        self.truthy("has_session")
    }
    fn stop_and_join(&mut self, timeout: f64) -> Result<bool, PyE> {
        let v = self.call("stop_and_join", (timeout,))?;
        self.ok(v.is_truthy())
    }
    fn reap(&mut self) -> Result<(), PyE> {
        self.unit("reap", ())
    }
    fn make_transformer(&mut self) -> Result<Self::T, PyE> {
        self.call("make_transformer", ())
    }
    fn resolve_by_name(&mut self, name: &str, fallback: Self::D) -> Result<Self::D, PyE> {
        self.call("resolve_by_name", (name, fallback))
    }
    fn set_mic(&mut self, device: &Self::D, name: Option<&str>) -> Result<(), PyE> {
        self.unit("set_mic", (device, name))
    }
    fn pause_wake(&mut self) -> Result<bool, PyE> {
        self.truthy("pause_wake")
    }
    fn start(&mut self, l: Launch<Self::D, Self::T>) -> Result<(), PyE> {
        let args = (
            l.batch,
            l.device,
            l.device_name,
            l.mode,
            l.transformer,
            l.woke,
        );
        self.unit("start", args)
    }
    fn shutdown_captures(&mut self) -> Result<(), PyE> {
        self.unit("shutdown_captures", ())
    }
}

impl Boot for PyWorker<'_> {
    type Err = PyE;
    fn catches(&self, e: &PyE) -> bool {
        e.is_exception()
    }
    fn log(&mut self, msg: String) -> Result<(), PyE> {
        self.unit("log", (msg,))
    }
    fn config_warnings(&mut self) -> Result<Vec<String>, PyE> {
        self.strings("config_warnings")
    }
    fn pin_gpu(&mut self) -> Result<(), PyE> {
        self.unit("pin_gpu", ())
    }
    fn autoselect_profile(&mut self) -> Result<Vec<String>, PyE> {
        self.strings("autoselect_profile")
    }
    fn load_engine(&mut self) -> Result<Option<String>, PyE> {
        let v = self.call("load_engine", ())?;
        self.ok(v.extract())
    }
    fn set_engine(&mut self, engine: &str) -> Result<(), PyE> {
        self.unit("set_engine", (engine,))
    }
    fn manage_model(&mut self, engine: &str, idle_unload: bool) -> Result<(), PyE> {
        self.unit("manage_model", (engine, idle_unload))
    }
    fn emit_ready(&mut self) -> Result<(), PyE> {
        self.unit("ready", ())
    }
    fn resolve_mic(&mut self) -> Result<(), PyE> {
        self.unit("resolve_mic", ())
    }
    fn preopen(&mut self) -> Result<bool, PyE> {
        self.truthy("preopen")
    }
    fn start_inputs(&mut self) -> Result<(), PyE> {
        self.unit("start_inputs", ())
    }
}

/// `run()`: startup, then the command loop. The exit code.
/// `fns["loop_settings"]()` gives `(batch_engine, join_timeout_s)` once the
/// engine is final (after boot: a whisper fallback changes it).
#[pyfunction]
#[pyo3(signature = (*, contextual_enabled, fns))]
fn worker_run<'py>(
    py: Python<'py>,
    contextual_enabled: bool,
    fns: Bound<'py, PyDict>,
) -> PyResult<i32> {
    let mut w = PyWorker { py, fns };
    if !core::boot(&mut w, contextual_enabled).map_err(|e| e.err)? {
        return Ok(1);
    }
    let (batch_engine, join_timeout_s): (bool, f64) =
        w.call("loop_settings", ()).map_err(|e| e.err)?.extract()?;
    let s = Settings {
        contextual_enabled,
        batch_engine,
        join_timeout_s,
    };
    core::command_loop(&mut w, &s).map_err(|e| e.err)?;
    Ok(0)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(worker_run, m)?)?;
    Ok(())
}
