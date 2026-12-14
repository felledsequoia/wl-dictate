//! `wldictate/addon_setup.py` bindings (`wldictate-engines::addon_setup`).

use std::path::Path;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use wldictate_engines::addon_setup as core;

#[pyfunction]
fn addon_nvidia_gpu_present(gpus_dir: &str) -> bool {
    core::nvidia_gpu_present(Path::new(gpus_dir))
}

#[pyfunction]
fn addon_amd_gpu_present(drm: &str) -> PyResult<bool> {
    core::amd_gpu_present(Path::new(drm))
        .map_err(|e| PyValueError::new_err(format!("{}: not valid UTF-8", e.0)))
}

#[pyfunction]
fn addon_vulkan_loader_present(py: Python<'_>) -> bool {
    py.detach(core::vulkan_loader_present)
}

/// `parakeet_backend`; the three probes are Python callables, called only
/// when needed and in the same order.
#[pyfunction]
fn addon_parakeet_backend(
    py: Python<'_>,
    device: &str,
    gpu_vendor: &str,
    nvidia: Py<PyAny>,
    amd: Py<PyAny>,
    loader: Py<PyAny>,
) -> PyResult<&'static str> {
    let probe = |f: Py<PyAny>| move || f.call0(py)?.bind(py).is_truthy();
    core::parakeet_backend(device, gpu_vendor, probe(nvidia), probe(amd), probe(loader))
}

/// `log` a line per 10 % of each download (and at the end).
#[pyclass(module = "wldictate_native")]
struct AddOnProgress {
    lines: core::ProgressLines,
    log: Py<PyAny>,
}

#[pymethods]
impl AddOnProgress {
    #[new]
    fn new(log: Py<PyAny>) -> Self {
        Self {
            lines: core::ProgressLines::default(),
            log,
        }
    }

    fn __call__(&mut self, py: Python<'_>, name: &str, done: u64, total: u64) -> PyResult<()> {
        if let Some(line) = self.lines.line(name, done, total) {
            self.log.call1(py, (line,))?;
        }
        Ok(())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ADDON_NVIDIA_GPUS", core::NVIDIA_GPUS)?;
    m.add("ADDON_DRM", core::DRM)?;
    m.add("ADDON_AMD_VENDOR", core::AMD_VENDOR)?;
    m.add("ADDON_VULKAN_LOADER", core::VULKAN_LOADER)?;
    m.add("ADDON_LOG_EVERY", core::LOG_EVERY)?;
    m.add_class::<AddOnProgress>()?;
    m.add_function(wrap_pyfunction!(addon_nvidia_gpu_present, m)?)?;
    m.add_function(wrap_pyfunction!(addon_amd_gpu_present, m)?)?;
    m.add_function(wrap_pyfunction!(addon_vulkan_loader_present, m)?)?;
    m.add_function(wrap_pyfunction!(addon_parakeet_backend, m)?)?;
    Ok(())
}
