//! List the machine's GPUs and pick the CUDA device for the chosen one
//! (`wldictate/gpus.py`).
//!
//! A GPU is saved by its PCI address (`0000:0a:00.0`), not by a number:
//! CUDA, Vulkan and the kernel each number GPUs their own way, but the PCI
//! address is the same everywhere. "GPU N" in the settings list is the N-th
//! GPU in PCI order, which is also `nvidia-smi`'s order.
//!
//! Reads sysfs only (no subprocess, no GPU library), so the settings window
//! can call it freely.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use wldictate_core::pycompat::{splitlines, strip};

pub const DRM: &str = "/sys/class/drm";
pub const NVIDIA_INFO: &str = "/proc/driver/nvidia/gpus";
pub const NVIDIA: &str = "0x10de";
pub const AMD: &str = "0x1002";
pub const INTEL: &str = "0x8086";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    /// Position in PCI order ("GPU 0", "GPU 1", ...).
    pub index: usize,
    /// Lower-case PCI address, e.g. "0000:0a:00.0".
    pub pci: String,
    /// PCI vendor id, e.g. "0x10de".
    pub vendor: String,
    pub name: String,
}

impl Gpu {
    pub fn label(&self) -> String {
        let short = self.pci.strip_prefix("0000:").unwrap_or(&self.pci);
        format!("GPU {}: {} ({short})", self.index, self.name)
    }
}

/// `card\d+` (ASCII digits only: Python's `\d` also takes other Unicode
/// digits, which sysfs never produces).
fn is_card(name: &str) -> bool {
    name.strip_prefix("card")
        .is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()))
}

/// `[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]`, whole string.
pub fn is_pci_address(s: &str) -> bool {
    let b = s.as_bytes();
    let hex =
        |r: std::ops::Range<usize>| b[r].iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'));
    b.len() == 12
        && hex(0..4)
        && b[4] == b':'
        && hex(5..7)
        && b[7] == b':'
        && hex(8..10)
        && b[10] == b'.'
        && (b'0'..=b'7').contains(&b[11])
}

/// Every GPU with a kernel display driver bound, in PCI order.
pub fn list_gpus(drm: &Path, nvidia_info: &Path) -> Vec<Gpu> {
    let Ok(entries) = fs::read_dir(drm) else {
        return Vec::new();
    };
    let mut found: BTreeMap<String, (String, String)> = BTreeMap::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_str().is_some_and(is_card) {
            continue;
        }
        // Path.resolve() (non-strict) then a read that fails if missing.
        let Ok(dev) = fs::canonicalize(entry.path().join("device")) else {
            continue;
        };
        let Ok(vendor) = fs::read_to_string(dev.join("vendor")) else {
            continue;
        };
        let vendor = strip(&vendor).to_lowercase();
        let pci = dev
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if is_pci_address(&pci) {
            let label = gpu_name(&dev, &pci, &vendor, nvidia_info);
            found.insert(pci, (vendor, label));
        }
    }
    found
        .into_iter()
        .enumerate()
        .map(|(index, (pci, (vendor, name)))| Gpu {
            index,
            pci,
            vendor,
            name,
        })
        .collect()
}

fn gpu_name(dev: &Path, pci: &str, vendor: &str, nvidia_info: &Path) -> String {
    if let Ok(text) = fs::read_to_string(nvidia_info.join(pci).join("information")) {
        for line in splitlines(&text) {
            let (key, value) = line.split_once(':').unwrap_or((line, ""));
            if strip(key) == "Model" && !strip(value).is_empty() {
                return strip(value).to_string();
            }
        }
    }
    if let Ok(text) = fs::read_to_string(dev.join("product_name"))
        && !strip(&text).is_empty()
    {
        return strip(&text).to_string();
    }
    match vendor {
        NVIDIA => "NVIDIA GPU",
        AMD => "AMD GPU",
        INTEL => "Intel GPU",
        _ => "GPU",
    }
    .to_string()
}

/// The GPU with PCI address `pci` (any case).
pub fn find<'a>(pci: &str, gpus: &'a [Gpu]) -> Option<&'a Gpu> {
    let pci = pci.to_lowercase();
    gpus.iter().find(|g| g.pci == pci)
}

/// `CUDA_VISIBLE_DEVICES` that makes `gpu` the only CUDA device (with
/// `CUDA_DEVICE_ORDER=PCI_BUS_ID`, CUDA numbers NVIDIA GPUs in this
/// sorted order); "-1" hides CUDA when `gpu` is not an NVIDIA card.
pub fn cuda_visible_devices(gpu: &Gpu, gpus: &[Gpu]) -> String {
    gpus.iter()
        .filter(|g| g.vendor == NVIDIA)
        .position(|g| g.pci == gpu.pci)
        .map_or_else(|| "-1".to_string(), |i| i.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn fake_sysfs(root: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let (drm, nv, pci) = (root.join("drm"), root.join("nv"), root.join("pci"));
        let cards = [
            ("card1", "0000:0a:00.0", NVIDIA),
            ("card0", "0000:09:00.0", NVIDIA),
            ("card2", "0000:0c:00.0", AMD),
        ];
        for (card, addr, vendor) in cards {
            let dev = pci.join(addr);
            fs::create_dir_all(&dev).unwrap();
            fs::write(dev.join("vendor"), format!("{vendor}\n")).unwrap();
            fs::create_dir_all(drm.join(card)).unwrap();
            symlink(&dev, drm.join(card).join("device")).unwrap();
            if vendor == NVIDIA {
                fs::create_dir_all(nv.join(addr)).unwrap();
                fs::write(
                    nv.join(addr).join("information"),
                    "Model: \t\t NVIDIA GeForce RTX 3090\nIRQ: 1\n",
                )
                .unwrap();
            }
        }
        fs::create_dir_all(drm.join("card0-DP-1")).unwrap();
        fs::write(pci.join("0000:0c:00.0/product_name"), "Radeon RX 7800 XT\n").unwrap();
        (drm, nv)
    }

    #[test]
    fn lists_in_pci_order_and_pins() {
        let root = std::env::temp_dir().join(format!("wldictate-gpus-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (drm, nv) = fake_sysfs(&root);
        let found = list_gpus(&drm, &nv);
        let pcis: Vec<_> = found.iter().map(|g| g.pci.as_str()).collect();
        assert_eq!(pcis, ["0000:09:00.0", "0000:0a:00.0", "0000:0c:00.0"]);
        assert_eq!(found[1].label(), "GPU 1: NVIDIA GeForce RTX 3090 (0a:00.0)");
        assert_eq!(found[2].name, "Radeon RX 7800 XT");
        assert_eq!(cuda_visible_devices(&found[1], &found), "1");
        assert_eq!(cuda_visible_devices(&found[2], &found), "-1");
        assert_eq!(find("0000:0A:00.0", &found), Some(&found[1]));
        fs::remove_dir_all(&root).unwrap();
        assert!(list_gpus(&root, &nv).is_empty());
    }

    #[test]
    fn pci_address_shape() {
        assert!(is_pci_address("0000:0a:00.0"));
        assert!(!is_pci_address("0000:0A:00.0"));
        assert!(!is_pci_address("0000:0a:00.8"));
        assert!(!is_pci_address("0000:0a:00.0 "));
        assert!(is_card("card12") && !is_card("card") && !is_card("card0-DP-1"));
    }
}
