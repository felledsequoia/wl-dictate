//! `wldictate/gpus.py` bindings.

use std::path::PathBuf;

use pyo3::prelude::*;
use wldictate_engines::gpus;

/// `(index, pci, vendor, name)`.
type GpuTuple = (usize, String, String, String);

fn to_gpu(t: &GpuTuple) -> gpus::Gpu {
    gpus::Gpu {
        index: t.0,
        pci: t.1.clone(),
        vendor: t.2.clone(),
        name: t.3.clone(),
    }
}

/// Every GPU with a kernel display driver bound, in PCI order.
#[pyfunction]
#[pyo3(signature = (drm=None, nvidia_info=None))]
fn gpus_list(drm: Option<PathBuf>, nvidia_info: Option<PathBuf>) -> Vec<GpuTuple> {
    let drm = drm.unwrap_or_else(|| gpus::DRM.into());
    let nv = nvidia_info.unwrap_or_else(|| gpus::NVIDIA_INFO.into());
    gpus::list_gpus(&drm, &nv)
        .into_iter()
        .map(|g| (g.index, g.pci, g.vendor, g.name))
        .collect()
}

/// `CUDA_VISIBLE_DEVICES` value that pins `gpu` among `gpus`.
#[pyfunction]
fn gpus_cuda_visible(gpu: GpuTuple, gpus: Vec<GpuTuple>) -> String {
    let list: Vec<_> = gpus.iter().map(to_gpu).collect();
    gpus::cuda_visible_devices(&to_gpu(&gpu), &list)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpus_list, m)?)?;
    m.add_function(wrap_pyfunction!(gpus_cuda_visible, m)?)?;
    Ok(())
}
