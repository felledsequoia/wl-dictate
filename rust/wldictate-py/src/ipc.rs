//! `wldictate/ipc.py` bindings (`wldictate-core::ipc`).

use pyo3::exceptions::PyRecursionError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PyString};
use wldictate_core::ipc as core;
use wldictate_core::pyjson::{LoadError, dumps_str};

fn load_err(_: LoadError) -> PyErr {
    PyRecursionError::new_err("maximum recursion depth exceeded while decoding a JSON document")
}

/// Rust strings cannot hold lone surrogates; such input is read lossily.
fn text(s: &Bound<'_, PyString>) -> String {
    s.to_string_lossy().into_owned()
}

/// `json.dumps(value)` text: exact in Rust for str/int/bool, Python's
/// encoder for anything else (or a str holding lone surrogates).
fn dumped(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = value.cast::<PyString>()
        && let Ok(s) = s.to_str()
    {
        return Ok(dumps_str(s));
    }
    if let Ok(b) = value.cast::<PyBool>() {
        return Ok(b.is_true().to_string());
    }
    if value.is_exact_instance_of::<PyInt>() {
        return Ok(value.str()?.to_string());
    }
    let json = value.py().import("json")?;
    json.call_method1("dumps", (value,))?.extract()
}

fn device_obj<'py>(py: Python<'py>, d: &core::Device) -> PyResult<Bound<'py, PyAny>> {
    match d {
        core::Device::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any()),
        core::Device::Int(i) => py.get_type::<PyInt>().call1((i,)),
    }
}

type EventTuple = (String, Option<String>, Option<String>);
type CommandTuple<'py> = (String, Bound<'py, PyAny>, Option<String>, String);

/// (cmd, device, device_name, mode), or None for junk.
#[pyfunction]
fn ipc_parse_command<'py>(
    py: Python<'py>,
    line: &Bound<'py, PyString>,
) -> PyResult<Option<CommandTuple<'py>>> {
    let Some(c) = core::parse_command(&text(line)).map_err(load_err)? else {
        return Ok(None);
    };
    let device = match &c.device {
        Some(d) => device_obj(py, d)?,
        None => py.None().into_bound(py),
    };
    Ok(Some((c.cmd, device, c.device_name, c.mode)))
}

/// (ev, text, msg), or None for non-JSON/unknown lines.
#[pyfunction]
fn ipc_parse_event(line: &Bound<'_, PyString>) -> PyResult<Option<EventTuple>> {
    let e = core::parse_event(&text(line)).map_err(load_err)?;
    Ok(e.map(|e| (e.ev, e.text, e.msg)))
}

fn opt(v: Option<&Bound<'_, PyAny>>) -> PyResult<Option<String>> {
    v.filter(|v| !v.is_none()).map(dumped).transpose()
}

/// Splice already-dumped values in place of the key's value.
fn join(fields: Vec<(&str, Option<String>)>) -> String {
    let f: Vec<(&str, String)> = fields
        .into_iter()
        .filter_map(|(k, v)| v.map(|v| (k, v)))
        .collect();
    wldictate_core::pyjson::dumps_obj(&f)
}

#[pyfunction]
#[pyo3(signature = (cmd, device=None, device_name=None, mode=None))]
fn ipc_format_command(
    cmd: &Bound<'_, PyAny>,
    device: Option<&Bound<'_, PyAny>>,
    device_name: Option<&Bound<'_, PyAny>>,
    mode: Option<&Bound<'_, PyAny>>,
) -> PyResult<String> {
    Ok(join(vec![
        ("cmd", Some(dumped(cmd)?)),
        ("device", opt(device)?),
        ("device_name", opt(device_name)?),
        ("mode", opt(mode)?),
    ]))
}

#[pyfunction]
#[pyo3(signature = (ev, text=None, msg=None))]
fn ipc_format_event(
    ev: &Bound<'_, PyAny>,
    text: Option<&Bound<'_, PyAny>>,
    msg: Option<&Bound<'_, PyAny>>,
) -> PyResult<String> {
    Ok(join(vec![
        ("ev", Some(dumped(ev)?)),
        ("text", opt(text)?),
        ("msg", opt(msg)?),
    ]))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("IPC_VALID_COMMANDS", core::VALID_COMMANDS.to_vec())?;
    m.add("IPC_VALID_EVENTS", core::VALID_EVENTS.to_vec())?;
    m.add("IPC_VALID_MODES", core::VALID_MODES.to_vec())?;
    m.add_function(wrap_pyfunction!(ipc_parse_command, m)?)?;
    m.add_function(wrap_pyfunction!(ipc_parse_event, m)?)?;
    m.add_function(wrap_pyfunction!(ipc_format_command, m)?)?;
    m.add_function(wrap_pyfunction!(ipc_format_event, m)?)?;
    Ok(())
}
