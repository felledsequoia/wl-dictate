//! Embeds the ONNX Runtime shared library (the `capi/` directory of the
//! pinned `onnxruntime-gpu` 1.32.0 wheel). The CUDA provider stays a
//! download (the `cuda` add-on).
//!
//! `WLD_ORT_CAPI` points at that `capi/` dir; default: the cache that
//! `utils/build_rust.sh` fills (it downloads and sha256-checks the wheel).

use std::env;
use std::fs;
use std::path::PathBuf;

/// Must match the `cuda` add-on (`addons::pins::cuda`, "ort-1.32.0").
const ORT_VERSION: &str = "1.32.0";
const SHARED: &str = "libonnxruntime_providers_shared.so";

/// The `utils/build_rust.sh` cache:
/// `${XDG_CACHE_HOME:-~/.cache}/wl-dictate/onnxruntime-gpu-<ver>/capi`.
fn default_capi() -> Option<PathBuf> {
    let cache = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(cache.join(format!("wl-dictate/onnxruntime-gpu-{ORT_VERSION}/capi")))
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
        .or_else(default_capi)
        .expect("set WLD_ORT_CAPI to the onnxruntime-gpu capi/ directory (or run utils/build_rust.sh)");
    let lib = capi.join(format!("libonnxruntime.so.{ORT_VERSION}"));
    let shared = capi.join(SHARED);
    for f in [&lib, &shared] {
        assert!(
            f.is_file(),
            "{} missing (onnxruntime-gpu {ORT_VERSION}): run utils/build_rust.sh once, \
             or set WLD_ORT_CAPI",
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
        "assets/silero_vad_v6.onnx",
        "assets/common_words.txt",
    ] {
        let p = manifest.join(rel);
        println!("cargo:rerun-if-changed={}", p.display());
        hashed.push(p);
    }
    println!("cargo:rustc-env=WLD_ORT_LIB={}", lib.display());
    println!("cargo:rustc-env=WLD_ORT_SHARED={}", shared.display());
    println!("cargo:rustc-env=WLD_ASSET_HASH={:016x}", fnv(&hashed));
}
