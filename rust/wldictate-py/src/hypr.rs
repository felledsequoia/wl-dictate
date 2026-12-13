//! `wldictate/hypr.py` bindings: `FocusTracker`, `instance_dir`,
//! `parse_activewindow_event`.

use std::collections::HashMap;

use pyo3::prelude::*;
use wldictate_io::hypr as io;

/// Cached (class, title) of the focused window, fed by socket2 events.
#[pyclass(module = "wldictate_native")]
struct FocusTracker(io::FocusTracker);

#[pymethods]
impl FocusTracker {
    #[new]
    fn new(socket2_path: &str, socket1_path: &str) -> Self {
        Self(io::FocusTracker::new(socket2_path, socket1_path))
    }

    /// True while the event subscription is live (cache is trustworthy).
    #[getter]
    fn ok(&self) -> bool {
        self.0.ok()
    }

    fn focused(&self) -> (String, String) {
        self.0.focused()
    }

    fn close(&self) {
        self.0.close();
    }
}

/// Directory holding Hyprland's IPC sockets, or None when not Hyprland.
#[pyfunction]
fn hypr_instance_dir(env: HashMap<String, String>) -> Option<String> {
    io::instance_dir(&env).map(|p| p.to_string_lossy().into_owned())
}

/// `activewindow>>CLASS,TITLE` -> (class, title); None for other events.
#[pyfunction]
fn parse_activewindow_event(line: &str) -> Option<(String, String)> {
    io::parse_activewindow_event(line)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FocusTracker>()?;
    m.add_function(wrap_pyfunction!(hypr_instance_dir, m)?)?;
    m.add_function(wrap_pyfunction!(parse_activewindow_event, m)?)?;
    Ok(())
}
