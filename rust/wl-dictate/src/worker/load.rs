//! Engine loading for the worker (`_load_*`, `_loaders` and
//! `addon_setup.ensure_*` in Python): drives `wldictate-core::worker::engine`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use wldictate_core::config::raw::Map;
use wldictate_core::transform::backend::{KeySource, resolve_api_key};
use wldictate_core::worker::engine::{
    self as core, Loader, ParakeetLoader, Settings, load_cloud, load_parakeet,
};
use wldictate_engines::addon_setup::{
    NVIDIA_GPUS, ProgressLines, VULKAN_LOADER, amd_gpu_present, nvidia_gpu_present,
    parakeet_backend, vulkan_loader_present,
};
use wldictate_engines::addons::{self, AddOn};
use wldictate_engines::gpus::{DRM, NVIDIA_INFO, find, list_gpus};
use wldictate_engines::parakeet::{ModelFiles, Parakeet};
use wldictate_engines::parakeet_cpp::Lib;
use wldictate_engines::{cloud, parakeet_models};
use wldictate_engines::{whisper_addon, whisper_cpp};

use super::Out;
use super::model::{Cloud, Model};
use crate::assets;
use crate::cfg::{f64_at, str_at};
use crate::check_models::cuda_available;

/// ggml's first Vulkan device (`parakeet_cpp.VULKAN_DEVICE`).
const VULKAN_DEVICE: &str = "Vulkan0";
/// parakeet.cpp reads the ggml device from this variable.
const DEVICE_ENV: &str = "PARAKEET_DEVICE";
const DEFAULT_FEATURES: i64 = 80;

pub struct Host<'a> {
    pub cfg: &'a Map,
    pub out: &'a Out,
    t0: Instant,
}

impl<'a> Host<'a> {
    pub fn new(cfg: &'a Map, out: &'a Out) -> Self {
        Self {
            cfg,
            out,
            t0: Instant::now(),
        }
    }

    fn s(&self, path: &[&str]) -> String {
        str_at(self.cfg, path).to_owned()
    }

    pub fn settings(&self) -> Settings {
        Settings {
            engine: self.s(&["engine"]),
            device: self.s(&["device"]),
            cloud_fallback: crate::cfg::bool_at(self.cfg, &["cloud", "fallback"], true),
            api_key_env: self.s(&["cloud", "api_key_env"]),
            api_key_file: self.s(&["cloud", "api_key_file"]),
        }
    }

    fn gpu_vendor(&self) -> String {
        let pci = self.s(&["gpu"]);
        if pci.is_empty() {
            return String::new();
        }
        let gpus = list_gpus(Path::new(DRM), Path::new(NVIDIA_INFO));
        find(&pci, &gpus).map_or_else(String::new, |g| g.vendor.clone())
    }

    /// `addon_setup._install`: download once, with toasts and progress logs.
    fn install(&mut self, addon: &AddOn, label: &str) -> Result<PathBuf, String> {
        if addons::installed(addon) {
            return Ok(addons::addon_dir(addon));
        }
        let mb = (addon.pins.iter().map(|p| p.size).sum::<u64>() as f64 / 1e6).round();
        self.notify(&format!(
            "Downloading the {label} ({mb} MB). This happens once."
        ))?;
        self.out.log(&format!(
            "downloading {label} ({mb} MB) to {}",
            addons::root().display()
        ));
        let mut lines = ProgressLines::default();
        let out = self.out;
        let mut progress = |name: &str, done: u64, total: u64| {
            if let Some(l) = lines.line(name, done, total) {
                out.log(&l);
            }
            Ok(())
        };
        let mut sleep = |s: f64| {
            std::thread::sleep(std::time::Duration::from_secs_f64(s));
            Ok(())
        };
        let path = addons::install(addon, &mut progress, &mut sleep).map_err(|e| match e {
            addons::Error::AddOn(m) => m,
            addons::Error::Io(e) => e.to_string(),
            addons::Error::Aborted => "install aborted".into(),
        })?;
        self.out.log(&format!("{label} installed"));
        self.notify(&format!("{label} installed."))?;
        Ok(path)
    }

    fn cloud_key(&self) -> String {
        let (file, env) = (
            self.s(&["cloud", "api_key_file"]),
            self.s(&["cloud", "api_key_env"]),
        );
        resolve_api_key(&mut Keys, &file, &env).unwrap_or_default()
    }
}

/// `addon_setup._install` for other modules (hands-free).
pub(super) fn install(h: &mut Host<'_>, addon: &AddOn, label: &str) -> Result<PathBuf, String> {
    h.install(addon, label)
}

/// Key files and the environment (`transform._read_key_file`, `os.environ`).
pub struct Keys;

impl KeySource for Keys {
    type Err = std::convert::Infallible;
    fn read_file(&mut self, path: &str) -> Result<Option<String>, Self::Err> {
        let path = match path.strip_prefix("~/") {
            Some(rest) => std::env::var_os("HOME")
                .map_or_else(|| PathBuf::from(path), |h| PathBuf::from(h).join(rest)),
            None => PathBuf::from(path),
        };
        Ok(std::fs::read_to_string(path).ok())
    }
    fn env(&mut self, name: &str) -> Result<String, Self::Err> {
        Ok(std::env::var(name).unwrap_or_default())
    }
}

impl Loader for Host<'_> {
    type Err = String;
    type M = Model;
    fn is_value_error(&self, _e: &String) -> bool {
        true
    }
    fn runtime_error(&self, msg: String) -> String {
        msg
    }
    fn emit_error(&mut self, msg: String) -> Result<(), String> {
        self.out.emit("error", None, Some(&msg));
        Ok(())
    }
    fn log(&mut self, msg: String) -> Result<(), String> {
        self.out.log(&msg);
        Ok(())
    }
    fn notify(&mut self, msg: &str) -> Result<(), String> {
        wldictate_io::notify::notify(msg, super::NOTIFY_TITLE, super::NOTIFY_MS);
        Ok(())
    }
    fn clock(&mut self) -> Result<f64, String> {
        Ok(self.t0.elapsed().as_secs_f64())
    }
    fn cuda_available(&mut self) -> Result<bool, String> {
        Ok(cuda_available())
    }
    fn parakeet_backend(&mut self) -> Result<String, String> {
        let vendor = self.gpu_vendor();
        parakeet_backend(
            str_at(self.cfg, &["device"]),
            &vendor,
            || Ok(nvidia_gpu_present(Path::new(NVIDIA_GPUS))),
            || amd_gpu_present(Path::new(DRM)).map_err(|e| format!("cannot decode {}", e.0)),
            || Ok(vulkan_loader_present()),
        )
        .map(str::to_owned)
    }
    fn has_cloud_key(&mut self) -> Result<bool, String> {
        Ok(!self.cloud_key().is_empty())
    }
    fn load_cloud(&mut self) -> Result<Model, String> {
        let s = self.settings();
        let (model, base) = (self.s(&["cloud", "model"]), self.s(&["cloud", "base_url"]));
        load_cloud(self, &s, &model, &base, |h| {
            let key = h.cloud_key();
            Ok((!key.is_empty()).then(|| {
                Model::Cloud(Cloud {
                    url: cloud::endpoint(&base),
                    model: model.clone(),
                    key,
                    timeout_s: f64_at(h.cfg, &["cloud", "timeout_s"], 10.0),
                    language: h.s(&["cloud", "language"]),
                })
            }))
        })
    }
    fn load_parakeet(&mut self) -> Result<Model, String> {
        let model = self.s(&["parakeet_model"]);
        load_parakeet(self, &model)
    }
    fn load_whisper(&mut self) -> Result<Model, String> {
        self.load_whisper_cpp()
    }
    fn warmup(&mut self, m: &Model) -> Result<f64, String> {
        let _ = m; // warmed at load by `Warming` (decoding needs `&mut`)
        Ok(0.0)
    }
    fn device(&mut self, m: &Model) -> Result<String, String> {
        Ok(m.device())
    }
}

impl Host<'_> {
    /// The add-on library; installed from a local archive
    /// (`WLD_WHISPER_ADDON_ARCHIVE`) or the hosted pin when it is missing.
    fn whisper_lib(&mut self) -> Result<PathBuf, String> {
        let missing = match whisper_cpp::locate_lib(&addons::root()) {
            Ok(p) => return Ok(p),
            Err(e) => e,
        };
        let Some(addon) = whisper_addon::source()? else {
            return Err(missing);
        };
        self.install(&addon, "Whisper engine")?;
        whisper_cpp::locate_lib(&addons::root())
    }

    /// `_load_whisper`: resolve the model, pick CUDA or the CPU (the GPU
    /// chosen in Settings is already pinned through CUDA_VISIBLE_DEVICES),
    /// load the ggml file through the whisper.cpp add-on library.
    fn load_whisper_cpp(&mut self) -> Result<Model, String> {
        let cuda = cuda_available();
        let res = wldictate_engines::hardware::probe();
        let (name, note) =
            wldictate_engines::hardware::select_whisper_model(&self.s(&["model"]), &res, cuda);
        for msg in core::whisper_messages(&name, note.as_deref().unwrap_or("")) {
            self.out.log(&msg);
        }
        let want = core::whisper_device(&self.s(&["device"])).to_owned();
        let gpu = match want.as_str() {
            "cpu" => None,
            "cuda" if !cuda => {
                self.out.log("WARNING: CUDA not available, using CPU");
                None
            }
            _ => cuda.then_some(0),
        };
        let lib = whisper_cpp::Lib::open(&self.whisper_lib()?)?;
        let file = whisper_cpp::resolve_model(&name)?;
        let vocab = crate::cfg::strs_at(self.cfg, &["contextual", "vocabulary"]).join(" ");
        let (ctx, gpu) = match lib.load(&file, gpu) {
            Ok(c) => (c, gpu),
            Err(e) if gpu.is_some() => {
                let msg = format!("WARNING: failed to load on cuda, retrying on CPU: {e}");
                self.out.log(&msg);
                (lib.load(&file, None)?, None)
            }
            Err(e) => return Err(e),
        };
        Ok(Model::Whisper(whisper_cpp::Whisper::new(ctx, gpu, &vocab)))
    }
}

impl ParakeetLoader for Host<'_> {
    fn load_vulkan(&mut self) -> Result<Model, String> {
        if !vulkan_loader_present() {
            return Err(format!(
                "{VULKAN_LOADER} not found: install the Vulkan loader"
            ));
        }
        let precision = self.s(&["vulkan_precision"]);
        let gguf = addons::gguf_model(&self.s(&["parakeet_model"]), &precision)?;
        let lib = self
            .install(&addons::vulkan(), "Vulkan engine")?
            .join("libparakeet.so");
        let file = gguf.pins[0].filename();
        let gguf_path = self
            .install(&gguf, &format!("Vulkan {precision} model"))?
            .join(&file);
        self.out
            .log(&format!("loading parakeet.cpp model '{file}' (Vulkan)..."));
        let lib = Lib::open(&lib)?;
        let pci = self.s(&["gpu"]);
        let dev = if pci.is_empty() {
            VULKAN_DEVICE.to_owned()
        } else {
            lib.device_for_pci(&pci)
                .ok_or_else(|| format!("the chosen GPU {pci} has no Vulkan device"))?
        };
        // parakeet.cpp reads the device from the environment. set_var is
        // sound only while no other thread reads it: true at boot, false on
        // an idle-unload reload (session, capture and stdin threads run).
        // The config is fixed for the worker's life, so a reload finds the
        // value already in place and skips the write.
        if std::env::var_os(DEVICE_ENV).is_none_or(|v| v != *dev) {
            // SAFETY: first load, at boot, before the input threads start.
            unsafe { std::env::set_var(DEVICE_ENV, &dev) };
        }
        let name = lib
            .device(&dev)
            .ok_or_else(|| format!("no {dev} device (no Vulkan GPU or driver)"))?;
        let ctx = lib
            .load(&gguf_path)
            .map_err(|e| format!("parakeet.cpp could not load {file}: {e}"))?;
        super::VULKAN_LOADED.store(true, std::sync::atomic::Ordering::SeqCst);
        let device = if name.is_empty() {
            "vulkan".into()
        } else {
            format!("vulkan ({name})")
        };
        Ok(Model::Cpp { ctx, device })
    }

    fn ensure_cuda(&mut self) -> Result<(), String> {
        let target = assets::cuda_provider_target();
        if target.exists() || !nvidia_gpu_present(Path::new(NVIDIA_GPUS)) {
            return Ok(());
        }
        let linked = self.install(&addons::cuda(), "GPU add-on").and_then(|dir| {
            assets::ort_library()?; // the folder ONNX Runtime loads from
            link_provider(&dir.join(assets::CUDA_PROVIDER), &target).map_err(|e| e.to_string())
        });
        if let Err(e) = linked {
            self.out
                .log(&format!("GPU add-on unavailable, using the CPU: {e}"));
            self.notify("GPU add-on could not be installed. Dictation uses the CPU.")?;
        }
        Ok(())
    }

    fn load_onnx(&mut self, device: &str) -> Result<Model, String> {
        let env = wldictate_io::vad::init_runtime(&assets::ort_library()?)?;
        let model = self.s(&["parakeet_model"]);
        let wanted = self.s(&["parakeet_precision"]);
        let precision = parakeet_models::available(&model, &wanted);
        if precision != wanted {
            self.out
                .log(&format!("{model} has no {wanted} files, using {precision}"));
        }
        let files = parakeet_models::resolve(&model, precision)?;
        self.out.log(&format!("parakeet precision: {precision}"));
        let features = match &files.config {
            Some(c) => std::fs::read_to_string(c)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| v.get("features_size").and_then(serde_json::Value::as_i64))
                .unwrap_or(DEFAULT_FEATURES),
            None => DEFAULT_FEATURES,
        };
        let cuda = device != "cpu";
        let files = ModelFiles {
            encoder: files.encoder,
            decoder_joint: files.decoder_joint,
            vocab: files.vocab,
            preprocessor: assets::preprocessor(features, cuda)?,
            config: files.config,
        };
        let p = Parakeet::new(&env, &files, cuda)?;
        if let Some(why) = p.cuda_error() {
            // Most often a GPU full from another program; it stays on the
            // CPU (much slower) until the model reloads.
            self.out
                .log(&format!("WARNING: CUDA failed, using the CPU for {why}"));
            self.notify(CUDA_FAILED)?;
        }
        Ok(Model::Onnx(p))
    }
}

/// The notification for [`Parakeet::cuda_error`].
const CUDA_FAILED: &str = "Could not use the GPU, so dictation runs on the CPU (slower). \
                           Details are in worker.log.";

/// Link the CUDA provider where ONNX Runtime loads it (a copy where
/// symlinks fail). Reached only when `target` does not resolve: absent, or
/// a dangling link left after the add-on folder was deleted. That link
/// goes first: symlink() fails on it, and the copy would write through it
/// onto the just-reinstalled `src` itself, truncating it to 0 bytes for
/// good (the add-on still counts as installed).
fn link_provider(src: &Path, target: &Path) -> std::io::Result<()> {
    let is_link = |p: &Path| {
        p.symlink_metadata()
            .is_ok_and(|m| m.file_type().is_symlink())
    };
    if is_link(target) {
        std::fs::remove_file(target)?;
    }
    match std::os::unix::fs::symlink(src, target) {
        Ok(()) => Ok(()),
        Err(_) if is_link(target) => Ok(()), // another worker linked it meanwhile
        Err(_) => std::fs::copy(src, target).map(drop),
    }
}

/// `load_engine`, warming the model in place (the core flow's `warmup`
/// takes a shared reference; decoding needs `&mut`).
pub fn load_engine(h: &mut Host<'_>) -> Result<(Option<Model>, String), String> {
    let s = h.settings();
    core::load_engine(&mut Warming(h), &s)
}

/// `_load_named`: load and warm one engine (idle-unload reloads).
pub fn load_named(h: &mut Host<'_>, engine: &str) -> Result<Model, String> {
    core::load_named(&mut Warming(h), engine)
}

/// Delegates to [`Host`], warming each model as it is loaded so the
/// reported warmup time is real.
struct Warming<'h, 'a>(&'h mut Host<'a>);

impl Warming<'_, '_> {
    fn warmed(&mut self, m: Result<Model, String>) -> Result<Model, String> {
        let mut m = m?;
        let secs = m.warmup()?;
        WARMUP_S.with(|w| w.set(secs));
        Ok(m)
    }
}

thread_local! {
    static WARMUP_S: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

impl Loader for Warming<'_, '_> {
    type Err = String;
    type M = Model;
    fn is_value_error(&self, e: &String) -> bool {
        self.0.is_value_error(e)
    }
    fn runtime_error(&self, msg: String) -> String {
        msg
    }
    fn emit_error(&mut self, msg: String) -> Result<(), String> {
        self.0.emit_error(msg)
    }
    fn log(&mut self, msg: String) -> Result<(), String> {
        self.0.log(msg)
    }
    fn notify(&mut self, msg: &str) -> Result<(), String> {
        self.0.notify(msg)
    }
    fn clock(&mut self) -> Result<f64, String> {
        self.0.clock()
    }
    fn cuda_available(&mut self) -> Result<bool, String> {
        self.0.cuda_available()
    }
    fn parakeet_backend(&mut self) -> Result<String, String> {
        self.0.parakeet_backend()
    }
    fn has_cloud_key(&mut self) -> Result<bool, String> {
        self.0.has_cloud_key()
    }
    fn load_cloud(&mut self) -> Result<Model, String> {
        self.0.load_cloud()
    }
    fn load_parakeet(&mut self) -> Result<Model, String> {
        let m = self.0.load_parakeet();
        self.warmed(m)
    }
    fn load_whisper(&mut self) -> Result<Model, String> {
        let m = self.0.load_whisper();
        self.warmed(m)
    }
    fn warmup(&mut self, _m: &Model) -> Result<f64, String> {
        Ok(WARMUP_S.with(|w| w.replace(0.0)))
    }
    fn device(&mut self, m: &Model) -> Result<String, String> {
        Ok(m.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The add-on folder was deleted and reinstalled: the runtime folder's
    /// old link is dangling. Linking again must not copy through it onto
    /// the provider itself (that truncated it to 0 bytes).
    #[test]
    fn relinks_a_dangling_provider_link() {
        let dir = std::env::temp_dir().join(format!("wld-link-{}", std::process::id()));
        let (addon, target) = (dir.join("addon"), dir.join("runtime-provider.so"));
        let src = addon.join("provider.so");
        std::fs::create_dir_all(&addon).unwrap();
        std::fs::write(&src, [7u8; 4096]).unwrap();
        link_provider(&src, &target).unwrap();
        std::fs::remove_dir_all(&addon).unwrap();
        assert!(!target.exists(), "dangling");
        std::fs::create_dir_all(&addon).unwrap();
        std::fs::write(&src, [7u8; 4096]).unwrap();
        link_provider(&src, &target).unwrap();
        assert_eq!(
            std::fs::metadata(&src).unwrap().len(),
            4096,
            "provider truncated"
        );
        assert_eq!(std::fs::read_link(&target).unwrap(), src);
        link_provider(&src, &target).unwrap(); // a valid link: replaced, intact
        assert_eq!(std::fs::metadata(&target).unwrap().len(), 4096);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
