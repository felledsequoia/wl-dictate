//! `wldictate/addons.py` bindings. Failures raise `NativeAddOnError(msg)`
//! (the shim turns it into `addons.AddOnError`) or `OSError`.

use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use wldictate_engines::addons::{self, AddOn, Error, Pin};

create_exception!(wldictate_native, NativeAddOnError, PyException);

/// `(url, sha256, size)`.
type PinT = (String, String, u64);
/// `(name, version, pins, members)`.
type AddOnT = (String, String, Vec<PinT>, Vec<(String, String)>);

fn to_t(a: AddOn) -> AddOnT {
    let pins = a
        .pins
        .into_iter()
        .map(|p| (p.url, p.sha256, p.size))
        .collect();
    (a.name, a.version, pins, a.members)
}

fn from_t(t: AddOnT) -> AddOn {
    AddOn {
        name: t.0,
        version: t.1,
        pins: t
            .2
            .into_iter()
            .map(|(url, sha256, size)| Pin { url, sha256, size })
            .collect(),
        members: t.3,
    }
}

/// The built-in add-ons: `[(key, addon)]` for cuda, whisper, vulkan,
/// handsfree.
#[pyfunction]
fn addons_pinned() -> Vec<(&'static str, AddOnT)> {
    vec![
        ("cuda", to_t(addons::cuda())),
        ("whisper", to_t(addons::whisper())),
        ("vulkan", to_t(addons::vulkan())),
        ("handsfree", to_t(addons::handsfree())),
    ]
}

#[pyfunction]
fn addons_gguf(model_name: &str, precision: &str) -> PyResult<AddOnT> {
    addons::gguf_model(model_name, precision)
        .map(to_t)
        .map_err(NativeAddOnError::new_err)
}

#[pyfunction]
fn addons_root() -> PathBuf {
    addons::root()
}

/// Download, verify and unpack (no-op when present). `progress(name,
/// done, total)` and `sleep(seconds)` are called with the GIL held; an
/// exception from either stops the install and is re-raised.
#[pyfunction]
#[pyo3(signature = (addon, progress, sleep))]
fn addons_install(
    py: Python<'_>,
    addon: AddOnT,
    progress: Option<Py<PyAny>>,
    sleep: Py<PyAny>,
) -> PyResult<PathBuf> {
    let addon = from_t(addon);
    let mut raised: Option<PyErr> = None;
    let result = py.detach(|| {
        let mut call = |f: &Py<PyAny>, args: (String, u64, u64)| -> Result<(), Error> {
            Python::attach(|py| f.call1(py, args).map(drop)).map_err(|e| {
                raised = Some(e);
                Error::Aborted
            })
        };
        let mut on_progress = |name: &str, done: u64, total: u64| match &progress {
            Some(f) => call(f, (name.to_string(), done, total)),
            None => Ok(()),
        };
        let mut raised_sleep: Option<PyErr> = None;
        let mut on_sleep = |s: f64| {
            Python::attach(|py| sleep.call1(py, (s,)).map(drop)).map_err(|e| {
                raised_sleep = Some(e);
                Error::Aborted
            })
        };
        let r = addons::install(&addon, &mut on_progress, &mut on_sleep);
        (r, raised_sleep)
    });
    let (result, raised_sleep) = result;
    match result {
        Ok(path) => Ok(path),
        Err(Error::Aborted) => Err(raised
            .or(raised_sleep)
            .unwrap_or_else(|| NativeAddOnError::new_err("install aborted"))),
        Err(Error::Io(e)) => Err(e.into()),
        Err(Error::AddOn(m)) => Err(NativeAddOnError::new_err(m)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("NativeAddOnError", py.get_type::<NativeAddOnError>())?;
    m.add_function(wrap_pyfunction!(addons_pinned, m)?)?;
    m.add_function(wrap_pyfunction!(addons_gguf, m)?)?;
    m.add_function(wrap_pyfunction!(addons_root, m)?)?;
    m.add_function(wrap_pyfunction!(addons_install, m)?)?;
    Ok(())
}
