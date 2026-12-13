//! `wldictate/vkbd.py` bindings: the native virtual-keyboard connection
//! plus the pure keymap/wire helpers the Python shim delegates to.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use pyo3::create_exception;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use wldictate_io::vkbd as io;

create_exception!(
    wldictate_native,
    VkbdUnavailable,
    PyRuntimeError,
    "The virtual keyboard cannot be set up (no compositor support, ...)."
);
create_exception!(
    wldictate_native,
    VkbdError,
    PyRuntimeError,
    "A runtime failure on an established connection."
);

fn to_py(e: io::Error) -> PyErr {
    match e {
        io::Error::Unavailable(m) => VkbdUnavailable::new_err(m),
        io::Error::Runtime(m) => VkbdError::new_err(m),
    }
}

fn one_char(ch: &str) -> PyResult<char> {
    let mut it = ch.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected a character, but string of length {} found",
            ch.chars().count()
        ))),
    }
}

/// One long-lived zwp_virtual_keyboard_v1 (all calls serialized).
#[pyclass(module = "wldictate_native")]
struct VirtualKeyboard(Mutex<io::Connection>);

impl VirtualKeyboard {
    /// Run `f` on the connection with the GIL released.
    fn with<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut io::Connection) -> Result<T, io::Error> + Send,
    ) -> PyResult<T> {
        py.detach(|| f(&mut self.0.lock().unwrap_or_else(|e| e.into_inner())))
            .map_err(to_py)
    }
}

#[pymethods]
impl VirtualKeyboard {
    #[new]
    #[pyo3(signature = (path, timeout_s=3.0))]
    fn new(py: Python<'_>, path: &str, timeout_s: f64) -> PyResult<Self> {
        let conn = py
            .detach(|| io::Connection::connect(path, timeout_s))
            .map_err(to_py)?;
        Ok(Self(Mutex::new(conn)))
    }

    #[getter]
    fn keys_sent(&self) -> u64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).keys_sent
    }

    /// Exotic keysym -> wire code, least recently used first.
    fn sym_code(&self) -> Vec<(String, u16)> {
        let c = self.0.lock().unwrap_or_else(|e| e.into_inner());
        c.keymap().sym_code().to_vec()
    }

    /// (wire code, modifier mask) for one character; uploads on change.
    fn char_plan(&self, py: Python<'_>, ch: &str) -> PyResult<(u16, u32)> {
        let ch = one_char(ch)?;
        self.with(py, |c| c.char_plan(ch))
    }

    fn upload_keymap(&self, py: Python<'_>) -> PyResult<()> {
        self.with(py, |c| c.upload_keymap())
    }

    fn drain(&self, py: Python<'_>) -> PyResult<()> {
        self.with(py, |c| c.drain())
    }

    #[pyo3(signature = (count, delay_ms=0))]
    fn type_backspaces(&self, py: Python<'_>, count: i64, delay_ms: i64) -> PyResult<()> {
        self.with(py, |c| c.type_backspaces(count, delay_ms.max(0) as u64))
    }

    #[pyo3(signature = (text, delay_ms=0))]
    fn type_text(&self, py: Python<'_>, text: &str, delay_ms: i64) -> PyResult<()> {
        self.with(py, |c| c.type_text(text, delay_ms.max(0) as u64))
    }

    #[pyo3(signature = (keysym, delay_ms=0))]
    fn press_named(&self, py: Python<'_>, keysym: &str, delay_ms: i64) -> PyResult<()> {
        self.with(py, |c| c.press_named(keysym, delay_ms.max(0) as u64))
    }

    fn ctrl_tap(&self, py: Python<'_>, ch: &str) -> PyResult<()> {
        let ch = one_char(ch)?;
        self.with(py, |c| c.ctrl_tap(ch))
    }

    fn close(&self, py: Python<'_>) {
        let _ = self.with(py, |c| {
            c.close();
            Ok(())
        });
    }
}

/// Socket path for `env` (WAYLAND_DISPLAY, XDG_RUNTIME_DIR).
#[pyfunction]
fn vkbd_socket_path(env: HashMap<String, String>) -> PyResult<String> {
    io::socket_path(&env).map_err(to_py)
}

#[pyfunction]
fn vkbd_sym_for_char(ch: &str) -> PyResult<String> {
    Ok(io::sym_for_char(one_char(ch)?))
}

fn keymap_of(sym_code: Vec<(String, u16)>) -> io::Keymap {
    io::Keymap::from_sym_code(sym_code)
}

/// `(code, mods, sym_code, upload)`: the slot table after the lookup (LRU
/// order refreshed) and whether the keymap must be re-uploaded.
#[pyfunction]
fn vkbd_char_plan(ch: &str, sym_code: Vec<(String, u16)>) -> PyResult<CharPlan> {
    let mut k = keymap_of(sym_code);
    let (code, mods, upload) = k.char_plan(one_char(ch)?);
    Ok((code, mods, k.sym_code().to_vec(), upload))
}

type CharPlan = (u16, u32, Vec<(String, u16)>, bool);

#[pyfunction]
fn vkbd_keymap_text(sym_code: Vec<(String, u16)>) -> String {
    keymap_of(sym_code).keymap_text()
}

#[pyfunction]
fn vkbd_pad<'py>(py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &io::pad(data))
}

#[pyfunction]
fn vkbd_marshal_string<'py>(py: Python<'py>, s: &str) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &io::marshal_string(s))
}

/// `("error", msg)`, `("global", name, iface, version)`, `("done", id)` or
/// None. A short payload raises `struct.error` (as Python's unpack did).
#[pyfunction]
fn vkbd_parse_event<'py>(
    py: Python<'py>,
    obj: u32,
    opcode: u16,
    payload: &[u8],
    registry: u32,
    callbacks: HashSet<u32>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let ev = match io::parse_event(obj, opcode, payload, registry, &callbacks) {
        Ok(ev) => ev,
        Err(msg) => {
            let cls = py.import("struct")?.getattr("error")?;
            return Err(PyErr::from_value(cls.call1((msg,))?));
        }
    };
    let t = match ev {
        io::Event::Error(m) => ("error", m).into_pyobject(py)?.into_any(),
        io::Event::Global {
            name,
            interface,
            version,
        } => ("global", name, interface, version)
            .into_pyobject(py)?
            .into_any(),
        io::Event::Done(id) => ("done", id).into_pyobject(py)?.into_any(),
        io::Event::Ignored => return Ok(None),
    };
    Ok(Some(t))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<VirtualKeyboard>()?;
    m.add("VkbdUnavailable", py.get_type::<VkbdUnavailable>())?;
    m.add("VkbdError", py.get_type::<VkbdError>())?;
    m.add("VKBD_DYN_CODES", io::DYN_CODES.to_vec())?;
    m.add_function(wrap_pyfunction!(vkbd_socket_path, m)?)?;
    m.add_function(wrap_pyfunction!(vkbd_sym_for_char, m)?)?;
    m.add_function(wrap_pyfunction!(vkbd_char_plan, m)?)?;
    m.add_function(wrap_pyfunction!(vkbd_keymap_text, m)?)?;
    m.add_function(wrap_pyfunction!(vkbd_pad, m)?)?;
    m.add_function(wrap_pyfunction!(vkbd_marshal_string, m)?)?;
    m.add_function(wrap_pyfunction!(vkbd_parse_event, m)?)?;
    Ok(())
}
