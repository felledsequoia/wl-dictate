//! `wldictate/config.py` binding: `config_normalize(raw) -> (dict, warnings)`,
//! the body of `Config.from_dict`. Python still builds the dataclasses.

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use wldictate_core::config::{self as core, raw::Key, raw::Raw};

fn key_of(k: &Bound<'_, PyAny>) -> PyResult<Key> {
    if let Ok(s) = k.cast::<PyString>() {
        return Ok(Key::str(s.to_str()?));
    }
    Ok(Key {
        text: k.str()?.to_string(),
        repr: k.repr()?.to_string(),
        is_str: false,
    })
}

/// Python object to [`Raw`], keeping `isinstance` semantics. Integers
/// beyond ±2^127 raise OverflowError (the caller falls back to Python).
fn to_raw(obj: &Bound<'_, PyAny>) -> PyResult<Raw> {
    if obj.is_none() {
        Ok(Raw::None)
    } else if let Ok(b) = obj.cast::<PyBool>() {
        Ok(Raw::Bool(b.is_true()))
    } else if obj.is_instance_of::<PyInt>() {
        obj.extract::<i128>()
            .map(Raw::Int)
            .map_err(|_| PyOverflowError::new_err("int too large for the native config"))
    } else if let Ok(f) = obj.cast::<PyFloat>() {
        Ok(Raw::Float(f.value()))
    } else if let Ok(s) = obj.cast::<PyString>() {
        Ok(Raw::Str(s.to_str()?.to_owned()))
    } else if let Ok(l) = obj.cast::<PyList>() {
        l.iter()
            .map(|x| to_raw(&x))
            .collect::<PyResult<_>>()
            .map(Raw::List)
    } else if let Ok(d) = obj.cast::<PyDict>() {
        let items = d.iter().map(|(k, v)| Ok((key_of(&k)?, to_raw(&v)?)));
        items.collect::<PyResult<_>>().map(Raw::Map)
    } else {
        Ok(Raw::Other)
    }
}

fn to_py<'py>(py: Python<'py>, raw: &Raw) -> PyResult<Bound<'py, PyAny>> {
    Ok(match raw {
        Raw::None | Raw::Other => py.None().into_bound(py),
        Raw::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Raw::Int(i) => i.into_pyobject(py)?.into_any(),
        Raw::Float(f) => PyFloat::new(py, *f).into_any(),
        Raw::Str(s) => PyString::new(py, s).into_any(),
        Raw::List(v) => PyList::new(
            py,
            v.iter()
                .map(|x| to_py(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
        Raw::Map(m) => {
            let d = PyDict::new(py);
            for (k, v) in m {
                d.set_item(&k.text, to_py(py, v)?)?;
            }
            d.into_any()
        }
    })
}

/// `Config.from_dict(raw)` as `(Config().to_dict()-shaped dict, warnings)`.
#[pyfunction]
fn config_normalize<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Vec<String>)> {
    let n = core::normalize(&to_raw(raw)?);
    Ok((to_py(py, &Raw::Map(n.config))?, n.warnings))
}

/// `handsfree.normalize_phrase`.
#[pyfunction]
fn normalize_phrase(phrase: &str) -> String {
    core::normalize_phrase(phrase)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(config_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_phrase, m)?)?;
    Ok(())
}
