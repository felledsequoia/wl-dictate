//! Engine selection and loading (`wldictate/worker.py`): which engine runs
//! on this machine, the load fallbacks (Vulkan → CPU, cloud → local,
//! Parakeet → Whisper), the GPU pin and device lookup by name.
//!
//! Loading itself (models, add-on downloads, GPU probes) is behind
//! [`Loader`]; this module owns the decisions, their order and messages.

use std::fmt::Display;

use crate::pycompat::py_repr;

pub const CLOUD_ENGINE: &str = "cloud";
pub const BATCH_ENGINE: &str = "parakeet-batch";
pub const PARAKEET_ENGINES: [&str; 2] = ["parakeet", BATCH_ENGINE];

pub fn is_parakeet(engine: &str) -> bool {
    PARAKEET_ENGINES.contains(&engine)
}

/// The machine, the model loaders and the event channel. `M` is a loaded
/// model. Host errors carry Python's `str(e)`.
pub trait Loader {
    type Err: Display;
    type M;
    /// Python's `except Exception` catches this error.
    fn catches(&self, _e: &Self::Err) -> bool {
        true
    }
    /// `except ValueError` catches this error.
    fn is_value_error(&self, e: &Self::Err) -> bool;
    /// A `RuntimeError(msg)`.
    fn runtime_error(&self, msg: String) -> Self::Err;
    fn emit_error(&mut self, msg: String) -> Result<(), Self::Err>;
    fn log(&mut self, msg: String) -> Result<(), Self::Err>;
    fn notify(&mut self, msg: &str) -> Result<(), Self::Err>;
    fn clock(&mut self) -> Result<f64, Self::Err>;
    /// `hardware.cuda_available()`.
    fn cuda_available(&mut self) -> Result<bool, Self::Err>;
    /// `parakeet_backend(cfg.device, gpu vendor)`: cuda / vulkan / cpu.
    fn parakeet_backend(&mut self) -> Result<String, Self::Err>;
    /// A cloud API key is configured (`resolve_api_key(cfg.cloud)`).
    fn has_cloud_key(&mut self) -> Result<bool, Self::Err>;
    /// The module-level loaders (`_load_cloud`, `_load_parakeet`,
    /// `_load_whisper`), so tests can replace them.
    fn load_cloud(&mut self) -> Result<Self::M, Self::Err>;
    fn load_parakeet(&mut self) -> Result<Self::M, Self::Err>;
    fn load_whisper(&mut self) -> Result<Self::M, Self::Err>;
    fn warmup(&mut self, m: &Self::M) -> Result<f64, Self::Err>;
    fn device(&mut self, m: &Self::M) -> Result<String, Self::Err>;
}

/// Engine settings from the config.
#[derive(Debug, Clone)]
pub struct Settings {
    pub engine: String,
    pub device: String,
    pub cloud_fallback: bool,
    pub api_key_env: String,
    pub api_key_file: String,
}

/// The configured engine, or "cloud" when this machine has no usable
/// NVIDIA GPU (local models would run on the CPU) and a cloud key is set.
pub fn pick_engine<L: Loader>(l: &mut L, s: &Settings) -> Result<String, L::Err> {
    if s.engine == CLOUD_ENGINE {
        return Ok(CLOUD_ENGINE.into());
    }
    if !s.cloud_fallback || s.device != "auto" {
        return Ok(s.engine.clone()); // device pinned by the user: respect it
    }
    if l.cuda_available()? {
        return Ok(s.engine.clone());
    }
    if is_parakeet(&s.engine) && l.parakeet_backend()? == "vulkan" {
        return Ok(s.engine.clone()); // AMD GPU: Parakeet runs on Vulkan
    }
    if l.has_cloud_key()? {
        l.log("no CUDA GPU: using the cloud fallback (cloud.fallback)".into())?;
        return Ok(CLOUD_ENGINE.into());
    }
    l.log(format!(
        "no CUDA GPU: the local model runs on the CPU (slow). Set ${} or {} for the cloud fallback",
        s.api_key_env, s.api_key_file
    ))?;
    Ok(s.engine.clone())
}

/// `Err(e)` when Python's `except Exception` would not catch it.
fn caught<L: Loader, T>(l: &L, r: Result<T, L::Err>) -> Result<Result<T, L::Err>, L::Err> {
    match r {
        Err(e) if !l.catches(&e) => Err(e),
        r => Ok(r),
    }
}

/// Load + warm the configured engine. A Parakeet failure (missing
/// onnx-asr, download error) falls back to Whisper so dictation still
/// works; a cloud engine without a key falls back to local Parakeet.
/// `None` when nothing could be loaded.
pub fn load_engine<L: Loader>(l: &mut L, s: &Settings) -> Result<(Option<L::M>, String), L::Err> {
    let mut engine = pick_engine(l, s)?;
    if engine == CLOUD_ENGINE {
        let r = l.load_cloud();
        match caught(l, r)? {
            Ok(m) => return Ok((Some(m), engine)),
            Err(e) => {
                l.emit_error(format!("cloud transcription unavailable, using local: {e}"))?;
                engine = if s.engine == CLOUD_ENGINE {
                    "parakeet".into()
                } else {
                    s.engine.clone()
                };
            }
        }
    }
    let uses_parakeet = is_parakeet(&engine);
    let mut t0 = l.clock()?;
    let r = if uses_parakeet {
        l.load_parakeet()
    } else {
        l.load_whisper()
    };
    let m = match caught(l, r)? {
        Ok(m) => m,
        Err(e) if !uses_parakeet => {
            l.emit_error(format!("model load failed: {e}"))?;
            return Ok((None, engine));
        }
        Err(e) => {
            l.emit_error(format!(
                "parakeet load failed, falling back to whisper: {e}"
            ))?;
            (engine, t0) = ("whisper".into(), l.clock()?);
            let r = l.load_whisper();
            match caught(l, r)? {
                Ok(m) => m,
                Err(e2) => {
                    l.emit_error(format!("model load failed: {e2}"))?;
                    return Ok((None, engine));
                }
            }
        }
    };
    let warmup_s = l.warmup(&m)?;
    let device = l.device(&m)?;
    let load_s = l.clock()? - t0 - warmup_s;
    l.log(format!(
        "{engine} model ready on {device} (load {load_s:.2}s, warmup {warmup_s:.2}s)"
    ))?;
    Ok((Some(m), engine))
}

/// Load + warm one specific engine (also used for idle-unload reloads).
pub fn load_named<L: Loader>(l: &mut L, engine: &str) -> Result<L::M, L::Err> {
    let m = if engine == CLOUD_ENGINE {
        l.load_cloud()?
    } else if is_parakeet(engine) {
        l.load_parakeet()?
    } else {
        l.load_whisper()?
    };
    l.warmup(&m)?;
    Ok(m)
}

/// The Parakeet backends of [`load_parakeet`].
pub trait ParakeetLoader: Loader {
    /// parakeet.cpp + Vulkan (`_load_parakeet_vulkan`).
    fn load_vulkan(&mut self) -> Result<Self::M, Self::Err>;
    /// Fetch the CUDA provider on NVIDIA machines (binary builds).
    fn ensure_cuda(&mut self) -> Result<(), Self::Err>;
    /// ONNX Runtime Parakeet on "cuda" or "cpu", loaded.
    fn load_onnx(&mut self, device: &str) -> Result<Self::M, Self::Err>;
}

/// Parakeet on the backend for this machine: ONNX Runtime + CUDA,
/// parakeet.cpp + Vulkan, or ONNX Runtime on the CPU. A Vulkan failure (no
/// loader, download, no usable GPU) falls back to the CPU so dictation
/// still works.
pub fn load_parakeet<L: ParakeetLoader>(l: &mut L, model: &str) -> Result<L::M, L::Err> {
    let mut backend = l.parakeet_backend()?;
    if backend == "vulkan" {
        let r = l.load_vulkan();
        match caught(l, r)? {
            Ok(m) => return Ok(m),
            Err(e) => {
                l.emit_error(format!("Vulkan engine unavailable, using the CPU: {e}"))?;
                l.notify("Vulkan engine unavailable. Dictation uses the CPU.")?;
                backend = "cpu".into();
            }
        }
    }
    if backend == "cuda" {
        l.ensure_cuda()?;
    }
    l.log(format!("loading parakeet model '{model}'..."))?;
    l.load_onnx(if backend == "cpu" { "cpu" } else { "cuda" })
}

/// `_load_cloud`: the cloud transcriber, or an error naming where the key
/// goes. `make` is `make_cloud_transcriber(cfg.cloud)`.
pub fn load_cloud<L: Loader>(
    l: &mut L,
    s: &Settings,
    model: &str,
    base_url: &str,
    make: impl FnOnce(&mut L) -> Result<Option<L::M>, L::Err>,
) -> Result<L::M, L::Err> {
    let Some(m) = make(l)? else {
        let msg = format!(
            "no cloud API key: set ${} or write it to {}",
            s.api_key_env, s.api_key_file
        );
        return Err(l.runtime_error(msg));
    };
    l.log(format!(
        "transcription: cloud ({model} at {base_url}); audio of each utterance is sent to this API"
    ))?;
    Ok(m)
}

/// CTranslate2 has no Vulkan backend: "vulkan" means auto for Whisper.
pub fn whisper_device(device: &str) -> &str {
    if device == "vulkan" { "auto" } else { device }
}

/// `_load_whisper` messages: the resolved model's note, then "loading".
pub fn whisper_messages(model: &str, note: &str) -> Vec<String> {
    let mut out = vec![];
    if !note.is_empty() {
        out.push(format!("transcription: {note}"));
    }
    out.push(format!("loading whisper model '{model}'..."));
    out
}

/// Device index for `name` (indices drift); `fallback` when no device has
/// that name (`resolve` raised ValueError). `fallback` is shown as Python
/// would (`None` or the index).
pub fn resolve_by_name<L: Loader, D>(
    l: &mut L,
    name: &str,
    fallback: D,
    shown: &str,
    resolve: impl FnOnce(&mut L) -> Result<D, L::Err>,
) -> Result<D, L::Err> {
    match resolve(l) {
        Ok(d) => Ok(d),
        Err(e) if l.is_value_error(&e) => {
            let msg = format!(
                "device {} not found by name; using index {shown}",
                py_repr(name)
            );
            l.log(msg)?;
            Ok(fallback)
        }
        Err(e) => Err(e),
    }
}

/// `_pin_gpu` messages: `Ok(label)` → "using {label}", `Err(id)` → not
/// found (the config falls back to automatic).
pub fn pin_message(found: Result<&str, &str>) -> String {
    match found {
        Ok(label) => format!("using {label}"),
        Err(id) => format!("chosen GPU {id} not found; using automatic"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        cuda: bool,
        backend: &'static str,
        key: bool,
        fail: Vec<&'static str>,
        out: Vec<String>,
        t: f64,
    }

    impl Fake {
        fn load(&mut self, what: &'static str) -> Result<String, String> {
            self.out.push(format!("load {what}"));
            if self.fail.contains(&what) {
                Err(format!("{what} broke"))
            } else {
                Ok(what.into())
            }
        }
    }

    impl Loader for Fake {
        type Err = String;
        type M = String;
        fn is_value_error(&self, _e: &String) -> bool {
            true
        }
        fn runtime_error(&self, msg: String) -> String {
            msg
        }
        fn emit_error(&mut self, msg: String) -> Result<(), String> {
            self.out.push(format!("error {msg}"));
            Ok(())
        }
        fn log(&mut self, msg: String) -> Result<(), String> {
            self.out.push(format!("log {msg}"));
            Ok(())
        }
        fn notify(&mut self, msg: &str) -> Result<(), String> {
            self.out.push(format!("notify {msg}"));
            Ok(())
        }
        fn clock(&mut self) -> Result<f64, String> {
            self.t += 1.5;
            Ok(self.t)
        }
        fn cuda_available(&mut self) -> Result<bool, String> {
            Ok(self.cuda)
        }
        fn parakeet_backend(&mut self) -> Result<String, String> {
            Ok(self.backend.into())
        }
        fn has_cloud_key(&mut self) -> Result<bool, String> {
            Ok(self.key)
        }
        fn load_cloud(&mut self) -> Result<String, String> {
            self.load("cloud")
        }
        fn load_parakeet(&mut self) -> Result<String, String> {
            self.load("parakeet")
        }
        fn load_whisper(&mut self) -> Result<String, String> {
            self.load("whisper")
        }
        fn warmup(&mut self, _m: &String) -> Result<f64, String> {
            Ok(0.25)
        }
        fn device(&mut self, _m: &String) -> Result<String, String> {
            Ok("cuda".into())
        }
    }

    impl ParakeetLoader for Fake {
        fn load_vulkan(&mut self) -> Result<String, String> {
            self.load("vulkan")
        }
        fn ensure_cuda(&mut self) -> Result<(), String> {
            self.out.push("ensure_cuda".into());
            Ok(())
        }
        fn load_onnx(&mut self, device: &str) -> Result<String, String> {
            Ok(format!("onnx-{device}"))
        }
    }

    fn settings(engine: &str) -> Settings {
        Settings {
            engine: engine.into(),
            device: "auto".into(),
            cloud_fallback: true,
            api_key_env: "GROQ_API_KEY".into(),
            api_key_file: "k".into(),
        }
    }

    #[test]
    fn picks_cloud_only_without_gpu_and_with_key() {
        let mut f = Fake {
            key: true,
            ..Fake::default()
        };
        assert_eq!(pick_engine(&mut f, &settings("parakeet")).unwrap(), "cloud");
        f.cuda = true;
        assert_eq!(
            pick_engine(&mut f, &settings("parakeet")).unwrap(),
            "parakeet"
        );
        let mut f = Fake {
            backend: "vulkan",
            key: true,
            ..Fake::default()
        };
        assert_eq!(
            pick_engine(&mut f, &settings("parakeet")).unwrap(),
            "parakeet"
        );
        assert_eq!(pick_engine(&mut f, &settings("whisper")).unwrap(), "cloud");
    }

    #[test]
    fn falls_back_cloud_to_parakeet_to_whisper() {
        let mut f = Fake {
            fail: vec!["cloud", "parakeet"],
            ..Fake::default()
        };
        let (m, engine) = load_engine(&mut f, &settings("cloud")).unwrap();
        assert_eq!(
            (m.as_deref(), engine.as_str()),
            (Some("whisper"), "whisper")
        );
        assert_eq!(
            f.out.last().unwrap(),
            "log whisper model ready on cuda (load 1.25s, warmup 0.25s)"
        );
        let mut f = Fake {
            fail: vec!["whisper"],
            ..Fake::default()
        };
        assert_eq!(load_engine(&mut f, &settings("whisper")).unwrap().0, None);
    }

    #[test]
    fn vulkan_failure_uses_cpu() {
        let mut f = Fake {
            backend: "vulkan",
            fail: vec!["vulkan"],
            ..Fake::default()
        };
        assert_eq!(load_parakeet(&mut f, "m").unwrap(), "onnx-cpu");
        let mut f = Fake {
            backend: "cuda",
            ..Fake::default()
        };
        assert_eq!(load_parakeet(&mut f, "m").unwrap(), "onnx-cuda");
        assert_eq!(f.out[0], "ensure_cuda");
    }
}
