//! `wldictate/worker.py` bindings, part 3: engine selection and loading
//! over Python callables (`fns`: loaders, probes, log/emit/notify, clock).

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use wldictate_core::worker::engine::{self as core, Loader, ParakeetLoader, Settings};

use crate::worker_session::PyE;

struct PyLoader<'py> {
    py: Python<'py>,
    fns: Bound<'py, PyDict>,
}

impl<'py> PyLoader<'py> {
    fn e(&self, err: PyErr) -> PyE {
        PyE::new(self.py, err)
    }

    fn call(
        &self,
        name: &str,
        args: impl pyo3::call::PyCallArgs<'py>,
    ) -> Result<Bound<'py, PyAny>, PyE> {
        let f = self.fns.get_item(name).map_err(|e| self.e(e))?;
        let f = f.ok_or_else(|| self.e(PyKeyError::new_err(name.to_owned())))?;
        f.call1(args).map_err(|e| self.e(e))
    }

    fn get<T: for<'a> FromPyObject<'a, 'py, Error = PyErr>>(&self, name: &str) -> Result<T, PyE> {
        let v = self.call(name, ())?;
        v.extract::<T>().map_err(|e| self.e(e))
    }

    fn truthy(&self, name: &str) -> Result<bool, PyE> {
        let v = self.call(name, ())?;
        v.is_truthy().map_err(|e| self.e(e))
    }
}

impl<'py> Loader for PyLoader<'py> {
    type Err = PyE;
    type M = Bound<'py, PyAny>;
    fn catches(&self, e: &PyE) -> bool {
        e.is_exception()
    }
    fn is_value_error(&self, e: &PyE) -> bool {
        e.err.is_instance_of::<PyValueError>(self.py)
    }
    fn runtime_error(&self, msg: String) -> PyE {
        self.e(PyRuntimeError::new_err(msg))
    }
    fn emit_error(&mut self, msg: String) -> Result<(), PyE> {
        let kw = PyDict::new(self.py);
        kw.set_item("msg", msg).map_err(|e| self.e(e))?;
        let f = self.fns.get_item("emit").map_err(|e| self.e(e))?;
        let f = f.ok_or_else(|| self.e(PyKeyError::new_err("emit")))?;
        f.call(("error",), Some(&kw))
            .map(drop)
            .map_err(|e| self.e(e))
    }
    fn log(&mut self, msg: String) -> Result<(), PyE> {
        self.call("log", (msg,)).map(drop)
    }
    fn notify(&mut self, msg: &str) -> Result<(), PyE> {
        self.call("notify", (msg,)).map(drop)
    }
    fn clock(&mut self) -> Result<f64, PyE> {
        self.get("clock")
    }
    fn cuda_available(&mut self) -> Result<bool, PyE> {
        self.truthy("cuda_available")
    }
    fn parakeet_backend(&mut self) -> Result<String, PyE> {
        self.get("parakeet_backend")
    }
    fn has_cloud_key(&mut self) -> Result<bool, PyE> {
        self.truthy("cloud_key")
    }
    fn load_cloud(&mut self) -> Result<Self::M, PyE> {
        self.call("load_cloud", ())
    }
    fn load_parakeet(&mut self) -> Result<Self::M, PyE> {
        self.call("load_parakeet", ())
    }
    fn load_whisper(&mut self) -> Result<Self::M, PyE> {
        self.call("load_whisper", ())
    }
    fn warmup(&mut self, m: &Self::M) -> Result<f64, PyE> {
        let r = m.call_method0("warmup").and_then(|v| v.extract());
        r.map_err(|e| self.e(e))
    }
    fn device(&mut self, m: &Self::M) -> Result<String, PyE> {
        let r = m
            .getattr("device")
            .and_then(|v| v.str())
            .map(|s| s.to_string());
        r.map_err(|e| self.e(e))
    }
}

impl ParakeetLoader for PyLoader<'_> {
    fn load_vulkan(&mut self) -> Result<Self::M, PyE> {
        self.call("load_vulkan", ())
    }
    fn ensure_cuda(&mut self) -> Result<(), PyE> {
        self.call("ensure_cuda", ()).map(drop)
    }
    fn load_onnx(&mut self, device: &str) -> Result<Self::M, PyE> {
        self.call("load_onnx", (device,))
    }
}

fn settings(s: &Bound<'_, PyDict>) -> PyResult<Settings> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        s.get_item(k)?
            .ok_or_else(|| PyKeyError::new_err(k.to_owned()))
    };
    Ok(Settings {
        engine: get("engine")?.extract()?,
        device: get("device")?.extract()?,
        cloud_fallback: get("cloud_fallback")?.is_truthy()?,
        api_key_env: get("api_key_env")?.extract()?,
        api_key_file: get("api_key_file")?.extract()?,
    })
}

#[pyfunction]
fn worker_pick_engine<'py>(
    py: Python<'py>,
    settings_: Bound<'py, PyDict>,
    fns: Bound<'py, PyDict>,
) -> PyResult<String> {
    let s = settings(&settings_)?;
    core::pick_engine(&mut PyLoader { py, fns }, &s).map_err(|e| e.err)
}

#[pyfunction]
fn worker_load_engine<'py>(
    py: Python<'py>,
    settings_: Bound<'py, PyDict>,
    fns: Bound<'py, PyDict>,
) -> PyResult<(Option<Bound<'py, PyAny>>, String)> {
    let s = settings(&settings_)?;
    core::load_engine(&mut PyLoader { py, fns }, &s).map_err(|e| e.err)
}

#[pyfunction]
fn worker_load_named<'py>(
    py: Python<'py>,
    engine: &str,
    fns: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    core::load_named(&mut PyLoader { py, fns }, engine).map_err(|e| e.err)
}

#[pyfunction]
fn worker_load_parakeet<'py>(
    py: Python<'py>,
    model: &str,
    fns: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    core::load_parakeet(&mut PyLoader { py, fns }, model).map_err(|e| e.err)
}

#[pyfunction]
fn worker_load_cloud<'py>(
    py: Python<'py>,
    settings_: Bound<'py, PyDict>,
    model: &str,
    base_url: &str,
    fns: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let s = settings(&settings_)?;
    let make = |l: &mut PyLoader<'py>| -> Result<Option<Bound<'py, PyAny>>, PyE> {
        let m = l.call("make_cloud", ())?;
        Ok((!m.is_none()).then_some(m))
    };
    core::load_cloud(&mut PyLoader { py, fns }, &s, model, base_url, make).map_err(|e| e.err)
}

/// `_resolve_by_name`: `fns["resolve"]()`, or `fallback` on ValueError.
#[pyfunction]
fn worker_resolve_by_name<'py>(
    py: Python<'py>,
    name: &str,
    fallback: Bound<'py, PyAny>,
    fns: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let shown = fallback.str()?.to_string();
    let resolve = |l: &mut PyLoader<'py>| l.call("resolve", ());
    core::resolve_by_name(&mut PyLoader { py, fns }, name, fallback, &shown, resolve)
        .map_err(|e| e.err)
}

/// `_load_whisper`: (device for CTranslate2, log messages).
#[pyfunction]
fn worker_whisper_plan(device: &str, model: &str, note: &str) -> (String, Vec<String>) {
    (
        core::whisper_device(device).to_owned(),
        core::whisper_messages(model, note),
    )
}

/// `_pin_gpu` log message: found label, or the missing id.
#[pyfunction]
#[pyo3(signature = (label, gpu_id))]
fn worker_pin_message(label: Option<&str>, gpu_id: &str) -> String {
    core::pin_message(label.ok_or(gpu_id))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CLOUD_ENGINE", core::CLOUD_ENGINE)?;
    m.add("BATCH_ENGINE", core::BATCH_ENGINE)?;
    m.add("PARAKEET_ENGINES", core::PARAKEET_ENGINES.to_vec())?;
    m.add_function(wrap_pyfunction!(worker_pick_engine, m)?)?;
    m.add_function(wrap_pyfunction!(worker_load_engine, m)?)?;
    m.add_function(wrap_pyfunction!(worker_load_named, m)?)?;
    m.add_function(wrap_pyfunction!(worker_load_parakeet, m)?)?;
    m.add_function(wrap_pyfunction!(worker_load_cloud, m)?)?;
    m.add_function(wrap_pyfunction!(worker_resolve_by_name, m)?)?;
    m.add_function(wrap_pyfunction!(worker_whisper_plan, m)?)?;
    m.add_function(wrap_pyfunction!(worker_pin_message, m)?)?;
    Ok(())
}
