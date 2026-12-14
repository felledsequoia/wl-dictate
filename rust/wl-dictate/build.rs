//! Embeds the ONNX Runtime shared library (the GPU build the Python app
//! ships: `onnxruntime-gpu`'s `capi/`), like the PyInstaller binary bundles
//! it. The CUDA provider stays a download (the `cuda` add-on).
//!
//! `WLD_ORT_CAPI` points at a `capi/` dir; default: the repo's `.venv`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Must match the `cuda` add-on (`addons::pins::cuda`, "ort-1.32.0").
const ORT_VERSION: &str = "1.32.0";
const SHARED: &str = "libonnxruntime_providers_shared.so";

fn default_capi(manifest: &Path) -> Option<PathBuf> {
    let lib = manifest.join("../../.venv/lib");
    let py = fs::read_dir(&lib)
        .ok()?
        .flatten()
        .find(|e| e.file_name().to_string_lossy().starts_with("python3"))?;
    Some(py.path().join("site-packages/onnxruntime/capi"))
}

/// FNV-1a over the embedded files: names the extraction dir, so a new
/// build never runs an old copy.
fn fnv(files: &[PathBuf]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in files {
        for b in fs::read(f).unwrap_or_else(|e| panic!("{}: {e}", f.display())) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The settings window and word-fix dialog (slint, dark style).
fn compile_ui() {
    let config = slint_build::CompilerConfiguration::new().with_style("fluent-dark".into());
    slint_build::compile_with_config("ui/ui.slint", config).expect("slint ui");
}

fn main() {
    compile_ui();
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=WLD_ORT_CAPI");
    let capi = env::var_os("WLD_ORT_CAPI")
        .map(PathBuf::from)
        .or_else(|| default_capi(&manifest))
        .expect("set WLD_ORT_CAPI to onnxruntime-gpu's capi/ directory");
    let lib = capi.join(format!("libonnxruntime.so.{ORT_VERSION}"));
    let shared = capi.join(SHARED);
    for f in [&lib, &shared] {
        assert!(
            f.is_file(),
            "{} missing (onnxruntime-gpu {ORT_VERSION})",
            f.display()
        );
        println!("cargo:rerun-if-changed={}", f.display());
    }
    let assets = manifest.join("assets");
    let mut hashed = vec![lib.clone(), shared.clone()];
    for name in ["nemo80", "nemo80_conv", "nemo128", "nemo128_conv"] {
        let p = assets.join(format!("onnx-asr/{name}.onnx"));
        println!("cargo:rerun-if-changed={}", p.display());
        hashed.push(p);
    }
    for rel in [
        "../../wldictate/assets/silero_vad_v6.onnx",
        "../../wldictate/data/common_words.txt",
    ] {
        let p = manifest.join(rel);
        println!("cargo:rerun-if-changed={}", p.display());
        hashed.push(p);
    }
    println!("cargo:rustc-env=WLD_ORT_LIB={}", lib.display());
    println!("cargo:rustc-env=WLD_ORT_SHARED={}", shared.display());
    println!("cargo:rustc-env=WLD_ASSET_HASH={:016x}", fnv(&hashed));
}
