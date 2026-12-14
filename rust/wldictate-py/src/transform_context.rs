//! `wldictate/transform.py` bindings, part 2: screen context capture
//! (`wldictate-io::context`) over Python callables (`fns`): `run(argv,
//! timeout, read)` → `(returncode, stdout)` and `focused_window()`.

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use wldictate_io::context::{self as core, Host, Out, Read};

use crate::worker_session::PyE;

struct PyHost<'py> {
    py: Python<'py>,
    fns: Bound<'py, PyDict>,
}

impl<'py> PyHost<'py> {
    fn e(&self, err: PyErr) -> PyE {
        PyE::new(self.py, err)
    }

    fn call(
        &self,
        name: &str,
        args: impl pyo3::call::PyCallArgs<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let f = self.fns.get_item(name)?;
        f.ok_or_else(|| PyKeyError::new_err(name.to_owned()))?
            .call1(args)
    }

    fn output(
        &self,
        rc: &Bound<'py, PyAny>,
        out: &Bound<'py, PyAny>,
        read: Read,
    ) -> PyResult<(i64, Out)> {
        let rc: i64 = rc.extract()?;
        let out = if read == Read::Bytes {
            Out::Bytes(out.extract()?)
        } else {
            Out::Text(out.extract()?)
        };
        Ok((rc, out))
    }
}

impl Host for PyHost<'_> {
    type Err = PyE;
    fn catches(&self, e: &PyE) -> bool {
        e.is_exception()
    }
    fn run(&mut self, argv: &[String], timeout: f64, read: Read) -> Result<(i64, Out), PyE> {
        let mode = match read {
            Read::TextReplace => "replace",
            Read::Text => "strict",
            Read::Bytes => "bytes",
        };
        let r = self
            .call("run", (argv.to_vec(), timeout, mode))
            .and_then(|v| {
                let (rc, out): (Bound<'_, PyAny>, Bound<'_, PyAny>) = v.extract()?;
                self.output(&rc, &out, read)
            });
        r.map_err(|e| self.e(e))
    }
    fn focused_window(&mut self) -> Result<(String, String), PyE> {
        let r = self.call("focused_window", ()).and_then(|v| v.extract());
        r.map_err(|e| self.e(e))
    }
}

/// (class, title, selection, clipboard, screenshot).
type Captured<'py> = (String, String, String, String, Option<Bound<'py, PyBytes>>);

/// `capture_context`: (class, title, selection, clipboard, screenshot).
#[pyfunction]
#[pyo3(signature = (*, max_chars, include_screenshot, fns))]
fn transform_capture_context<'py>(
    py: Python<'py>,
    max_chars: i64,
    include_screenshot: bool,
    fns: Bound<'py, PyDict>,
) -> PyResult<Captured<'py>> {
    let c = core::capture_context(&mut PyHost { py, fns }, max_chars, include_screenshot)
        .map_err(|e| e.err)?;
    let shot = c.screenshot.map(|b| PyBytes::new(py, &b));
    Ok((
        c.window_class,
        c.window_title,
        c.selection,
        c.clipboard,
        shot,
    ))
}

#[pyfunction]
fn transform_capture_screenshot<'py>(
    py: Python<'py>,
    fns: Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let shot = core::capture_screenshot(&mut PyHost { py, fns }).map_err(|e| e.err)?;
    Ok(shot.map(|b| PyBytes::new(py, &b)))
}

#[pyfunction]
fn transform_wl_paste<'py>(
    py: Python<'py>,
    args: Vec<String>,
    fns: Bound<'py, PyDict>,
) -> PyResult<String> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    core::wl_paste(&mut PyHost { py, fns }, &args).map_err(|e| e.err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(transform_capture_context, m)?)?;
    m.add_function(wrap_pyfunction!(transform_capture_screenshot, m)?)?;
    m.add_function(wrap_pyfunction!(transform_wl_paste, m)?)?;
    Ok(())
}
