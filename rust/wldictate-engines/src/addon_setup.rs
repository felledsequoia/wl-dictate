//! `wldictate/addon_setup.py`: pick the Parakeet backend from the `device`
//! setting and the GPUs present, and the progress lines logged while an
//! add-on downloads. The install/import plumbing stays with the host.

use std::collections::HashMap;
use std::path::Path;

use wldictate_core::pycompat::strip;

use crate::gpus::{AMD, NVIDIA};

pub const NVIDIA_GPUS: &str = "/proc/driver/nvidia/gpus";
pub const DRM: &str = "/sys/class/drm";
pub const AMD_VENDOR: &str = "0x1002";
pub const VULKAN_LOADER: &str = "libvulkan.so.1";
/// A progress line per 10 % of a download.
pub const LOG_EVERY: f64 = 0.10;
pub const BACKENDS: [&str; 3] = ["cuda", "vulkan", "cpu"];

/// An NVIDIA GPU with the kernel driver loaded: `gpus_dir` has any entry.
pub fn nvidia_gpu_present(gpus_dir: &Path) -> bool {
    std::fs::read_dir(gpus_dir).is_ok_and(|mut d| d.next().is_some())
}

/// `card[0-9]*` names under the DRM dir (directory order, as Python's glob).
fn is_card(name: &str) -> bool {
    name.strip_prefix("card")
        .and_then(|r| r.chars().next())
        .is_some_and(|c| c.is_ascii_digit())
}

/// A vendor file is not UTF-8 (Python raises UnicodeDecodeError).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VendorDecodeError(pub String);

/// An AMD GPU with a DRM driver bound (`card*/device/vendor` is 0x1002).
pub fn amd_gpu_present(drm: &Path) -> Result<bool, VendorDecodeError> {
    let Ok(entries) = std::fs::read_dir(drm) else {
        return Ok(false);
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_str().is_some_and(is_card) {
            continue;
        }
        let vendor = entry.path().join("device").join("vendor");
        match std::fs::read(&vendor) {
            Ok(bytes) => match String::from_utf8(bytes) {
                Ok(text) if strip(&text) == AMD_VENDOR => return Ok(true),
                Ok(_) => {}
                Err(_) => return Err(VendorDecodeError(vendor.display().to_string())),
            },
            Err(_) => continue,
        }
    }
    Ok(false)
}

/// The Vulkan loader can be opened.
pub fn vulkan_loader_present() -> bool {
    // SAFETY: loading the system Vulkan loader runs only its own library
    // constructors; the handle is dropped right away.
    unsafe { libloading::Library::new(VULKAN_LOADER) }.is_ok()
}

/// `cuda` / `vulkan` / `cpu` for the `device` setting. `gpu_vendor` is the
/// chosen card's PCI vendor id ("" for auto). The probes are called only
/// when needed, in Python's order.
pub fn parakeet_backend<E>(
    device: &str,
    gpu_vendor: &str,
    nvidia: impl FnOnce() -> Result<bool, E>,
    amd: impl FnOnce() -> Result<bool, E>,
    loader: impl FnOnce() -> Result<bool, E>,
) -> Result<&'static str, E> {
    if let Some(b) = BACKENDS.iter().find(|b| **b == device) {
        return Ok(b);
    }
    if gpu_vendor == NVIDIA {
        return Ok("cuda");
    }
    if gpu_vendor == AMD {
        return Ok(if loader()? { "vulkan" } else { "cpu" });
    }
    if nvidia()? {
        return Ok("cuda");
    }
    if amd()? && loader()? {
        return Ok("vulkan");
    }
    Ok("cpu")
}

/// Turns download progress into a log line per 10 % (and at the end).
#[derive(Debug, Default)]
pub struct ProgressLines {
    marks: HashMap<String, f64>,
}

impl ProgressLines {
    pub fn line(&mut self, name: &str, done: u64, total: u64) -> Option<String> {
        let frac = if total == 0 {
            0.0
        } else {
            done as f64 / total as f64
        };
        let last = self.marks.get(name).copied().unwrap_or(0.0);
        if frac - last >= LOG_EVERY || done == total {
            self.marks.insert(name.to_owned(), frac);
            let mb = |n: u64| n as f64 / 1e6;
            return Some(format!("  {name}: {:.0}/{:.0} MB", mb(done), mb(total)));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_and_progress() {
        let t = || Ok::<_, ()>(true);
        let f = || Ok::<_, ()>(false);
        assert_eq!(parakeet_backend("vulkan", "", t, t, f), Ok("vulkan"));
        assert_eq!(parakeet_backend("auto", AMD, t, t, f), Ok("cpu"));
        assert_eq!(parakeet_backend("auto", "", f, t, t), Ok("vulkan"));
        assert_eq!(parakeet_backend("auto", "", t, f, f), Ok("cuda"));
        assert_eq!(parakeet_backend("x", "", f, t, f), Ok("cpu"));
        let mut p = ProgressLines::default();
        assert_eq!(p.line("a", 5, 100), None);
        assert_eq!(
            p.line("a", 2_500_000, 10_000_000).as_deref(),
            Some("  a: 2/10 MB")
        );
        assert_eq!(
            p.line("a", 10_000_000, 10_000_000).as_deref(),
            Some("  a: 10/10 MB")
        );
        assert_eq!(p.line("b", 0, 0).as_deref(), Some("  b: 0/0 MB"));
        assert!(is_card("card0") && is_card("card1-DP-1") && !is_card("card") && !is_card("cardX"));
    }
}
