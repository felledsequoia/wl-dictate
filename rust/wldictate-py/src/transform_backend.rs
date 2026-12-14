//! `wldictate/transform.py` bindings, part 4: backend request bodies, reply
//! and stream parsing, key and backend choice
//! (`wldictate-core::transform::backend`). Replies stay Python objects and
//! are read with Python semantics.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use wldictate_core::transform::backend::{self as core, Choice, Host, J, KeySource};

/// Python operations; `errs` maps "truncated"/"http_error" to exception
/// constructors.
struct PyHost<'py> {
    py: Python<'py>,
    errs: Bound<'py, PyDict>,
}

impl<'py> PyHost<'py> {
    fn raise(&self, name: &str, msg: String) -> PyErr {
        let made = self
            .errs
            .get_item(name)
            .and_then(|f| f.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.to_owned())))
            .and_then(|f| f.call1((msg,)));
        match made {
            Ok(e) => PyErr::from_value(e),
            Err(e) => e,
        }
    }
}

impl<'py> Host for PyHost<'py> {
    type O = Bound<'py, PyAny>;
    type Err = PyErr;
    fn get(&mut self, o: &Self::O, key: &str) -> PyResult<Self::O> {
        o.call_method1("get", (key,))
    }
    fn get_or(&mut self, o: &Self::O, key: &str, default: &Self::O) -> PyResult<Self::O> {
        o.call_method1("get", (key, default))
    }
    fn item(&mut self, o: &Self::O, key: &str) -> PyResult<Self::O> {
        o.get_item(key)
    }
    fn first(&mut self, o: &Self::O) -> PyResult<Self::O> {
        o.get_item(0)
    }
    fn truthy(&mut self, o: &Self::O) -> PyResult<bool> {
        o.is_truthy()
    }
    fn is_none(&mut self, o: &Self::O) -> bool {
        o.is_none()
    }
    fn eq_str(&mut self, o: &Self::O, s: &str) -> PyResult<bool> {
        o.eq(s)
    }
    fn iter(&mut self, o: &Self::O) -> PyResult<Vec<Self::O>> {
        o.try_iter()?.collect()
    }
    fn to_str(&mut self, o: &Self::O) -> PyResult<String> {
        Ok(o.str()?.to_string())
    }
    fn text(&mut self, s: &str) -> Self::O {
        PyString::new(self.py, s).into_any()
    }
    fn none(&mut self) -> Self::O {
        self.py.None().into_bound(self.py)
    }
    fn join(&mut self, parts: Vec<Self::O>) -> PyResult<Self::O> {
        PyString::new(self.py, "").call_method1("join", (PyList::new(self.py, parts)?,))
    }
    fn truncated(&mut self, msg: &str) -> PyErr {
        self.raise("truncated", msg.to_owned())
    }
    fn http_error(&mut self, msg: String) -> PyErr {
        self.raise("http_error", msg)
    }
}

fn to_py<'py>(py: Python<'py>, j: J<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    Ok(match j {
        J::Str(s) => PyString::new(py, &s).into_any(),
        J::Int(i) => i.into_pyobject(py)?.into_any(),
        J::Bool(b) => pyo3::types::PyBool::new(py, b).to_owned().into_any(),
        J::List(items) => {
            let l = PyList::empty(py);
            for v in items {
                l.append(to_py(py, v)?)?;
            }
            l.into_any()
        }
        J::Obj(fields) => {
            let d = PyDict::new(py);
            for (k, v) in fields {
                d.set_item(k, to_py(py, v)?)?;
            }
            d.into_any()
        }
        J::Host(o) => o,
    })
}

/// (is_openrouter, is_local, url, headers).
#[pyfunction]
fn transform_openai_endpoint<'py>(
    py: Python<'py>,
    base_url: &str,
    api_key: &str,
) -> PyResult<(bool, bool, String, Bound<'py, PyDict>)> {
    let e = core::openai_endpoint(base_url, api_key);
    Ok((e.is_openrouter, e.is_local, e.url, headers(py, e.headers)?))
}

fn headers(py: Python<'_>, pairs: Vec<(String, String)>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in pairs {
        d.set_item(k, v)?;
    }
    Ok(d)
}

#[pyfunction]
fn transform_anthropic_headers<'py>(
    py: Python<'py>,
    api_key: &str,
) -> PyResult<Bound<'py, PyDict>> {
    headers(py, core::anthropic_headers(api_key))
}

#[pyfunction]
#[pyo3(signature = (system, messages, model, max_tokens, openrouter, stream = false))]
fn transform_openai_body<'py>(
    py: Python<'py>,
    system: &str,
    messages: Bound<'py, PyAny>,
    model: &str,
    max_tokens: i64,
    openrouter: bool,
    stream: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let msgs: Vec<Bound<'py, PyAny>> = messages.try_iter()?.collect::<PyResult<_>>()?;
    let body = core::openai_body(system, msgs, model, max_tokens, openrouter);
    to_py(py, if stream { core::streaming(body) } else { body })
}

#[pyfunction]
#[pyo3(signature = (system, messages, model, max_tokens, stream = false))]
fn transform_anthropic_body<'py>(
    py: Python<'py>,
    system: &str,
    messages: Bound<'py, PyAny>,
    model: &str,
    max_tokens: i64,
    stream: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let body = core::anthropic_body(system, messages, model, max_tokens);
    to_py(py, if stream { core::streaming(body) } else { body })
}

#[pyfunction]
fn transform_user_content<'py>(
    py: Python<'py>,
    anthropic: bool,
    prefix: &str,
    transcript: &str,
    screenshot: Option<Vec<u8>>,
) -> PyResult<Bound<'py, PyAny>> {
    let shot = screenshot.as_deref();
    let j: J<Bound<'py, PyAny>> = if anthropic {
        core::anthropic_user_content(prefix, transcript, shot)
    } else {
        core::openai_user_content(prefix, transcript, shot)
    };
    to_py(py, j)
}

/// The text of a non-streamed reply.
#[pyfunction]
fn transform_complete<'py>(
    py: Python<'py>,
    anthropic: bool,
    reply: Bound<'py, PyAny>,
    errs: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let h = &mut PyHost { py, errs };
    if anthropic {
        core::anthropic_complete(h, &reply)
    } else {
        core::openai_complete(h, &reply)
    }
}

/// Parse state of one streamed reply: `step` each event, then `finish`.
#[pyclass(name = "TransformStream")]
struct PyStream {
    anthropic: bool,
    /// The stop/finish reason seen so far.
    reason: Option<Py<PyAny>>,
    errs: Py<PyDict>,
}

impl PyStream {
    /// Run one core step over the stored reason.
    fn run<'py, T>(
        &mut self,
        py: Python<'py>,
        f: impl FnOnce(&mut PyHost<'py>, &mut Option<Bound<'py, PyAny>>) -> PyResult<T>,
    ) -> PyResult<T> {
        let mut reason = self.reason.take().map(|o| o.into_bound(py));
        let h = &mut PyHost {
            py,
            errs: self.errs.bind(py).clone(),
        };
        let r = f(h, &mut reason);
        self.reason = reason.map(Bound::unbind);
        r
    }
}

#[pymethods]
impl PyStream {
    #[new]
    fn new(anthropic: bool, errs: Py<PyDict>) -> Self {
        Self {
            anthropic,
            reason: None,
            errs,
        }
    }

    /// The text delta in this event, or None.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        event: Bound<'py, PyAny>,
        data: Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let anthropic = self.anthropic;
        self.run(py, |h, reason| {
            if anthropic {
                let mut s = core::AnthropicStream {
                    reason: reason.take(),
                };
                let r = s.step(h, &event, &data);
                *reason = s.reason;
                r
            } else {
                let mut s = core::OpenAiStream {
                    reason: reason.take(),
                };
                let r = s.step(h, &data);
                *reason = s.reason;
                r
            }
        })
    }

    /// Raise if the reply stopped at the token cap.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        let anthropic = self.anthropic;
        self.run(py, |h, reason| {
            if anthropic {
                core::AnthropicStream {
                    reason: reason.take(),
                }
                .finish(h)
            } else {
                core::OpenAiStream {
                    reason: reason.take(),
                }
                .finish(h)
            }
        })
    }
}

struct PyKeys<'py> {
    fns: Bound<'py, PyDict>,
}

impl PyKeys<'_> {
    fn call(&self, name: &str, arg: &str) -> PyResult<Option<String>> {
        let f = self.fns.get_item(name)?;
        let f = f.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.to_owned()))?;
        f.call1((arg,))?.extract()
    }
}

impl KeySource for PyKeys<'_> {
    type Err = PyErr;
    fn read_file(&mut self, path: &str) -> PyResult<Option<String>> {
        self.call("read_file", path)
    }
    fn env(&mut self, name: &str) -> PyResult<String> {
        Ok(self.call("env", name)?.unwrap_or_default())
    }
}

/// `resolve_api_key`: `fns` has `read_file(path) -> str | None` (None on
/// OSError) and `env(name) -> str`.
#[pyfunction]
fn transform_resolve_api_key(
    key_file: &str,
    key_env: &str,
    fns: Bound<'_, PyDict>,
) -> PyResult<String> {
    core::resolve_api_key(&mut PyKeys { fns }, key_file, key_env)
}

/// `make_backend`'s choice: ("anthropic" | "openai" | "unavailable", message).
#[pyfunction]
fn transform_choose_backend(
    backend: &str,
    base_url: &str,
    key: &str,
    key_env: &str,
    key_file: &str,
) -> (&'static str, String) {
    match core::choose(backend, base_url, key, key_env, key_file) {
        Choice::Anthropic => ("anthropic", String::new()),
        Choice::OpenAi => ("openai", String::new()),
        Choice::Unavailable(m) => ("unavailable", m),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(transform_openai_endpoint, m)?)?;
    m.add_function(wrap_pyfunction!(transform_anthropic_headers, m)?)?;
    m.add_function(wrap_pyfunction!(transform_openai_body, m)?)?;
    m.add_function(wrap_pyfunction!(transform_anthropic_body, m)?)?;
    m.add_function(wrap_pyfunction!(transform_user_content, m)?)?;
    m.add_function(wrap_pyfunction!(transform_complete, m)?)?;
    m.add_function(wrap_pyfunction!(transform_resolve_api_key, m)?)?;
    m.add_function(wrap_pyfunction!(transform_choose_backend, m)?)?;
    m.add_class::<PyStream>()?;
    Ok(())
}
