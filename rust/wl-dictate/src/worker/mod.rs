//! `wl-dictate --worker` (`wldictate/worker.py`): load the speech model,
//! report `ready`, then act on the tray's stdin commands until `quit` or
//! EOF. Startup order, the command loop and the messages are
//! `wldictate-core::worker::run`; this module supplies the objects.
//!
//! Ported so far: startup (config, GPU pin, contextual profile pick, engine
//! load + warmup, mic pre-open), the command loop, live (streaming)
//! sessions in standard and contextual mode, parakeet-batch sessions,
//! hands-free wake word and stop phrase, and idle model unload.

mod batch;
mod coord;
mod emit;
mod handsfree;
mod live;
mod llm;
mod load;
mod managed;
mod model;
pub(crate) mod proc;
mod render;
mod transformer;

use std::io::{BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use wldictate_core::config::raw::{Map, Raw};
use wldictate_core::ipc::{self, Command, Device};
use wldictate_core::pycompat::{py_repr, strip};
use wldictate_core::worker::capture::{Capture as CaptureT, CaptureManager};
use wldictate_core::worker::engine::{BATCH_ENGINE, pin_message};
use wldictate_core::worker::run::{self as core, Boot, Launch, Next, Settings, Worker};
use wldictate_core::worker::session_join_timeout;
use wldictate_engines::gpus::{DRM, NVIDIA_INFO, cuda_visible_devices, find, list_gpus};
use wldictate_engines::hardware::{probe, select_profile};
use wldictate_io::audio::{self, Capture};
use wldictate_io::config_file::{legacy_paths, load as load_config};

use crate::cfg::{bool_at, device_at, f64_at, str_at};
use managed::Managed;
use model::Model;
use transformer::Transformer;

pub const NOTIFY_TITLE: &str = "Dictation Tool";
pub const NOTIFY_MS: u32 = 3000;
/// `hardware._AUTOSELECT_ENV`: "1" turns the contextual profile pick off.
const AUTOSELECT_ENV: &str = "WL_DICTATE_NO_AUTOSELECT";
/// Poll step while joining a session thread.
const JOIN_POLL: Duration = Duration::from_millis(10);

/// parakeet.cpp + Vulkan was loaded (kept for diagnostics; the worker now
/// always skips C++ static teardown, see [`main`]).
pub static VULKAN_LOADED: AtomicBool = AtomicBool::new(false);

/// Event lines on stdout, one writer at a time (`_emit`).
#[derive(Clone, Default)]
pub struct Out(Arc<Mutex<()>>);

impl Out {
    pub fn emit(&self, ev: &str, text: Option<&str>, msg: Option<&str>) {
        let _g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = std::io::stdout().lock();
        // A closed stdout means the tray is gone; EOF on stdin ends us.
        let _ = writeln!(out, "{}", ipc::format_event(ev, text, msg));
        let _ = out.flush();
    }

    pub fn log(&self, msg: &str) {
        self.emit("log", None, Some(msg));
    }
}

/// The mic stream the capture manager owns (shared with the session).
pub struct Mic(pub Arc<Capture>);

pub(super) fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The stop flag for the next thread generation (session or wake
/// listener), installed in `slot`. Always a NEW flag: a thread left running
/// after a join timeout still holds the old one, and clearing that would
/// revive it beside its successor (two readers splitting one mic's frames,
/// text typed twice).
pub(super) fn fresh_flag(slot: &mut Arc<AtomicBool>) -> Arc<AtomicBool> {
    *slot = Arc::new(AtomicBool::new(false));
    slot.clone()
}

impl CaptureT for Mic {
    type Err = String;
    type Device = Option<i64>;
    fn active(&self) -> Result<bool, String> {
        Ok(self.0.active())
    }
    fn has_name(&self, name: &str) -> Result<bool, String> {
        Ok(self.0.device_name().as_deref() == Some(name))
    }
    fn is_device(&self, device: &Option<i64>) -> Result<bool, String> {
        Ok(self.0.device().map(i64::from) == *device)
    }
    fn flush(&self) -> Result<(), String> {
        self.0.flush();
        Ok(())
    }
    fn stop(&self) -> Result<(), String> {
        self.0.stop();
        Ok(())
    }
}

fn open_capture(device: &Option<i64>) -> Result<Mic, String> {
    let device = device.map(c_int_device).transpose()?;
    let c = Capture::new(device);
    c.start()?;
    Ok(Mic(Arc::new(c)))
}

/// PyO3's `i32` extraction of a Python int (the audio layer's device).
fn c_int_device(d: i64) -> Result<i32, String> {
    i32::try_from(d).map_err(|_| {
        let side = if d < 0 { "small" } else { "large" };
        format!("number too {side} to fit in target type")
    })
}

/// Python's `int(s)` for a device string (saturating at the `i64` ends,
/// which overflow the audio layer's `i32` the same way a bigger int
/// does): surrounding whitespace, one sign, `_` between digits.
fn py_int(s: &str) -> Option<i64> {
    let s = strip(s);
    let (neg, digits) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let ok = !digits.is_empty()
        && !digits.starts_with('_')
        && !digits.ends_with('_')
        && !digits.contains("__")
        && digits.bytes().all(|b| b.is_ascii_digit() || b == b'_');
    if !ok {
        return None;
    }
    let mut v: i64 = 0;
    for b in digits.bytes().filter(|b| *b != b'_') {
        v = v.saturating_mul(10).saturating_add(i64::from(b - b'0'));
    }
    Some(if neg { -v } else { v })
}

/// A command's device as `int | None` (a bool counts as 0/1). A JSON
/// int beyond the `i64` range saturates (it overflows the audio layer).
fn device_of(d: Option<&Device>) -> Option<i64> {
    match d? {
        Device::Int(s) => py_int(s),
        Device::Bool(b) => Some(i64::from(*b)),
    }
}

/// `audio.resolve_device(name)`: an index, or Err (Python's ValueError).
fn resolve_name(name: &str) -> Result<Option<i64>, String> {
    if let Some(i) = py_int(name) {
        return Ok(Some(i));
    }
    match audio::resolve_name(name) {
        Ok(Some(i)) => Ok(Some(i64::from(i))),
        Ok(None) => Err(format!("no matching input device for: {}", py_repr(name))),
        Err(e) => Err(format!("cannot query audio devices: {e}")),
    }
}

/// Stdin lines to commands; `None` at EOF (the tray died).
fn read_commands(tx: Sender<Option<Command>>, out: Out) {
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        match ipc::parse_command(&line) {
            Ok(Some(cmd)) => {
                if tx.send(Some(cmd)).is_err() {
                    return;
                }
            }
            Ok(None) if !strip(&line).is_empty() => {
                out.log(&format!(
                    "ignoring malformed command: {}",
                    py_repr(strip(&line))
                ));
            }
            Ok(None) => {}
            Err(_) => break, // the Python reader stops on a parse exception
        }
    }
    let _ = tx.send(None);
}

struct Run {
    cfg: Map,
    warnings: Vec<String>,
    out: Out,
    /// The model as loaded at boot, until `manage_model` wraps it.
    loaded: Option<Model>,
    model: Option<Arc<Managed>>,
    captures: Arc<Mutex<CaptureManager<Mic>>>,
    stop: Arc<AtomicBool>,
    session: Option<JoinHandle<()>>,
    mic: Arc<Mutex<(Option<i64>, Option<String>)>>,
    handsfree: Option<handsfree::HandsFree>,
    commands: Option<Receiver<Option<Command>>>,
}

impl Run {
    fn new(cfg: Map, warnings: Vec<String>) -> Self {
        let persistent = bool_at(&cfg, &["audio", "persistent_capture"], true);
        let mic = (
            device_at(&cfg, &["input_device"]).map(i64::from),
            Some(str_at(&cfg, &["input_device_name"]).to_owned()).filter(|s| !s.is_empty()),
        );
        Self {
            cfg,
            warnings,
            out: Out::default(),
            loaded: None,
            model: None,
            captures: Arc::new(Mutex::new(CaptureManager::new(persistent))),
            stop: Arc::default(),
            session: None,
            mic: Arc::new(Mutex::new(mic)),
            handsfree: None,
            commands: None,
        }
    }

    fn set_str(&mut self, path: &[&str], value: &str) {
        let (last, sections) = path.split_last().expect("non-empty path");
        let mut cur = &mut self.cfg;
        for name in sections {
            match cur.iter_mut().find(|(k, _)| k.text == *name) {
                Some((_, Raw::Map(m))) => cur = m,
                _ => return,
            }
        }
        if let Some((_, v)) = cur.iter_mut().find(|(k, _)| k.text == *last) {
            *v = Raw::str(value);
        }
    }

    fn spawn(&mut self, body: impl FnOnce() + Send + 'static) -> Result<(), String> {
        let t = std::thread::Builder::new()
            .name("audio-session".into())
            .spawn(body)
            .map_err(|e| e.to_string())?;
        self.session = Some(t);
        Ok(())
    }

    fn contextual_profiles(&self) -> Vec<wldictate_engines::hardware::Profile> {
        crate::check_models::profiles(&self.cfg)
    }
}

impl Boot for Run {
    type Err = String;
    fn log(&mut self, msg: String) -> Result<(), String> {
        self.out.log(&msg);
        Ok(())
    }
    fn config_warnings(&mut self) -> Result<Vec<String>, String> {
        Ok(std::mem::take(&mut self.warnings))
    }
    fn pin_gpu(&mut self) -> Result<(), String> {
        let pci = str_at(&self.cfg, &["gpu"]).to_owned();
        if pci.is_empty() {
            return Ok(());
        }
        let gpus = list_gpus(Path::new(DRM), Path::new(NVIDIA_INFO));
        let Some(gpu) = find(&pci, &gpus) else {
            self.out.log(&pin_message(Err(&pci)));
            self.set_str(&["gpu"], "");
            return Ok(());
        };
        // SAFETY: boot runs before any other thread of this process starts.
        unsafe {
            std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            std::env::set_var("CUDA_VISIBLE_DEVICES", cuda_visible_devices(gpu, &gpus));
        }
        self.out.log(&pin_message(Ok(&gpu.label())));
        Ok(())
    }
    fn autoselect_profile(&mut self) -> Result<Vec<String>, String> {
        if !bool_at(&self.cfg, &["contextual", "auto_select"], true)
            || std::env::var(AUTOSELECT_ENV).as_deref() == Ok("1")
        {
            return Ok(vec![]);
        }
        let current = str_at(&self.cfg, &["contextual", "profile"]).to_owned();
        let (chosen, reason) = select_profile(&current, &self.contextual_profiles(), &probe());
        let Some(reason) = reason else {
            return Ok(vec![]);
        };
        self.set_str(&["contextual", "profile"], &chosen);
        Ok(vec![reason])
    }
    fn load_engine(&mut self) -> Result<Option<String>, String> {
        let out = self.out.clone();
        let (m, engine) = load::load_engine(&mut load::Host::new(&self.cfg, &out))?;
        self.loaded = m;
        Ok(self.loaded.is_some().then_some(engine))
    }
    fn set_engine(&mut self, engine: &str) -> Result<(), String> {
        self.set_str(&["engine"], engine);
        Ok(())
    }
    fn manage_model(&mut self, engine: &str, idle_unload: bool) -> Result<(), String> {
        let loaded = self.loaded.take().ok_or("no model loaded")?;
        let (cfg, out, engine) = (self.cfg.clone(), self.out.clone(), engine.to_owned());
        let loader = Box::new(move || load::load_named(&mut load::Host::new(&cfg, &out), &engine));
        let idle_s = if idle_unload {
            f64_at(&self.cfg, &["model_idle_unload_s"], 0.0)
        } else {
            0.0
        };
        let m = Managed::new(loader, idle_s, loaded.live_decodes(), self.out.clone());
        m.adopt(loaded);
        self.model = Some(Arc::new(m));
        Ok(())
    }
    fn emit_ready(&mut self) -> Result<(), String> {
        self.out.emit("ready", None, None);
        Ok(())
    }
    fn resolve_mic(&mut self) -> Result<(), String> {
        let name = str_at(&self.cfg, &["input_device_name"]).to_owned();
        if !name.is_empty() {
            let fallback = lock(&self.mic).0;
            let device = self.resolve_by_name(&name, fallback)?;
            lock(&self.mic).0 = device;
        }
        Ok(())
    }
    fn preopen(&mut self) -> Result<bool, String> {
        if !bool_at(&self.cfg, &["audio", "persistent_capture"], true) {
            return Ok(false);
        }
        let (device, name) = lock(&self.mic).clone();
        lock(&self.captures).acquire(&device, name.as_deref(), true, open_capture)?;
        Ok(true)
    }
    fn start_inputs(&mut self) -> Result<(), String> {
        self.handsfree = Some(handsfree::HandsFree::new(
            &self.cfg,
            self.out.clone(),
            self.captures.clone(),
            self.mic.clone(),
        ));
        let (tx, rx) = channel();
        let out = self.out.clone();
        std::thread::Builder::new()
            .name("stdin-reader".into())
            .spawn(move || read_commands(tx, out))
            .map_err(|e| e.to_string())?;
        self.commands = Some(rx);
        Ok(())
    }
}

impl Worker for Run {
    type Err = String;
    type D = Option<i64>;
    type T = Arc<Transformer>;
    fn transform_unavailable(&self, _e: &String) -> bool {
        true
    }
    fn log(&mut self, msg: String) -> Result<(), String> {
        self.out.log(&msg);
        Ok(())
    }
    fn emit_error(&mut self, msg: String) -> Result<(), String> {
        self.out.emit("error", None, Some(&msg));
        Ok(())
    }
    fn notify(&mut self, msg: String) -> Result<(), String> {
        wldictate_io::notify::notify(&msg, NOTIFY_TITLE, NOTIFY_MS);
        Ok(())
    }
    fn next(&mut self, timeout: f64) -> Result<Next<Option<i64>>, String> {
        let rx = self.commands.as_ref().ok_or("stdin reader not started")?;
        let cmd = match rx.recv_timeout(Duration::from_secs_f64(timeout)) {
            Ok(Some(c)) => c,
            Err(RecvTimeoutError::Timeout) => return Ok(Next::Empty),
            Ok(None) | Err(RecvTimeoutError::Disconnected) => return Ok(Next::Quit),
        };
        Ok(match cmd.cmd.as_str() {
            "quit" => Next::Quit,
            "stop" => Next::Stop,
            "wake_on" | "wake_off" => Next::Wake(cmd.cmd == "wake_on"),
            "start" => Next::Start {
                device: device_of(cmd.device.as_ref()),
                mode: cmd.mode,
                device_name: cmd.device_name,
            },
            _ => Next::Other,
        })
    }
    fn session_running(&mut self) -> Result<bool, String> {
        Ok(self.session.as_ref().is_some_and(|t| !t.is_finished()))
    }
    fn idle(&mut self) -> Result<(), String> {
        if let Some(m) = &self.model {
            m.maybe_unload();
            m.release_after_load();
        }
        if let Some(h) = self.handsfree.as_mut() {
            h.idle_tick();
        }
        Ok(())
    }
    fn set_wake(&mut self, on: bool) -> Result<(), String> {
        if let Some(h) = self.handsfree.as_mut() {
            h.set_enabled(on);
        }
        Ok(())
    }
    fn has_session(&mut self) -> Result<bool, String> {
        Ok(self.session.is_some())
    }
    fn stop_and_join(&mut self, timeout: f64) -> Result<bool, String> {
        self.stop.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
        let Some(t) = self.session.as_ref() else {
            return Ok(false);
        };
        while !t.is_finished() && Instant::now() < deadline {
            std::thread::sleep(JOIN_POLL);
        }
        if !t.is_finished() {
            return Ok(true); // left running, as a Python daemon thread
        }
        if let Some(t) = self.session.take() {
            let _ = t.join();
        }
        Ok(false)
    }
    fn reap(&mut self) -> Result<(), String> {
        self.session = None;
        if let Some(m) = &self.model {
            m.touch(); // idle time counts from the end of dictation
        }
        Ok(())
    }
    fn make_transformer(&mut self) -> Result<Arc<Transformer>, String> {
        Transformer::new(&self.cfg).map(Arc::new)
    }
    fn resolve_by_name(
        &mut self,
        name: &str,
        fallback: Option<i64>,
    ) -> Result<Option<i64>, String> {
        let out = self.out.clone();
        let shown = fallback.map_or_else(|| "None".to_owned(), |d| d.to_string());
        let mut host = load::Host::new(&self.cfg, &out);
        wldictate_core::worker::engine::resolve_by_name(&mut host, name, fallback, &shown, |_| {
            resolve_name(name)
        })
    }
    fn set_mic(&mut self, device: &Option<i64>, name: Option<&str>) -> Result<(), String> {
        *lock(&self.mic) = (*device, name.map(str::to_owned));
        Ok(())
    }
    fn pause_wake(&mut self) -> Result<bool, String> {
        Ok(self
            .handsfree
            .as_mut()
            .is_some_and(handsfree::HandsFree::pause))
    }
    fn start(&mut self, launch: Launch<Option<i64>, Arc<Transformer>>) -> Result<(), String> {
        let model = self.model.clone().ok_or("no model loaded")?;
        let stop = fresh_flag(&mut self.stop);
        if launch.batch {
            let spec = batch::Spec {
                cfg: self.cfg.clone(),
                model,
                captures: self.captures.clone(),
                device: launch.device,
                device_name: launch.device_name,
                stop,
                out: self.out.clone(),
            };
            return self.spawn(move || batch::run(spec));
        }
        let spec = live::Spec {
            cfg: self.cfg.clone(),
            model,
            captures: self.captures.clone(),
            device: launch.device,
            device_name: launch.device_name,
            stop,
            keep_buffer: launch.woke,
            transformer: launch.transformer.filter(|_| launch.mode == "contextual"),
            out: self.out.clone(),
            spotter: self
                .handsfree
                .as_ref()
                .and_then(handsfree::HandsFree::session_spotter),
        };
        self.spawn(move || live::run(spec))
    }
    fn shutdown_captures(&mut self) -> Result<(), String> {
        lock(&self.captures).shutdown()
    }
}

fn run() -> Result<u8, String> {
    let loaded = load_config(&legacy_paths());
    let mut r = Run::new(loaded.config, loaded.warnings);
    let contextual =
        crate::experimental::contextual() && bool_at(&r.cfg, &["contextual", "enabled"], false);
    if !core::boot(&mut r, contextual)? {
        return Ok(1);
    }
    let engine = str_at(&r.cfg, &["engine"]);
    let s = Settings {
        contextual_enabled: contextual,
        batch_engine: engine == BATCH_ENGINE,
        join_timeout_s: session_join_timeout(
            f64_at(&r.cfg, &["contextual", "timeout_s"], 10.0),
            engine == BATCH_ENGINE,
        ),
    };
    core::command_loop(&mut r, &s)?;
    Ok(0)
}

pub fn main() -> ExitCode {
    let code = run().unwrap_or_else(|e| {
        Out::default().emit("error", None, Some(&format!("worker crashed: {e}")));
        1
    });
    wldictate_io::notify::flush(Duration::from_secs(2));
    // Always end without C++ static destructors: ggml's Vulkan cleanup
    // segfaults, and a still-building `kws-prepare` thread (sherpa's own
    // onnxruntime copy) would otherwise race onnxruntime's global
    // destructors run by `exit()` (SIGSEGV / bogus "invalid model" error
    // when `quit` lands during the wake-word build).
    let _ = std::io::stdout().flush();
    // SAFETY: nothing after this point needs Rust or C++ destructors.
    unsafe { libc::_exit(i32::from(code)) }
}

#[cfg(test)]
mod device_tests {
    use super::*;

    #[test]
    fn py_int_matches_python_int() {
        assert_eq!(py_int(" 5 "), Some(5));
        assert_eq!(py_int("+3"), Some(3));
        assert_eq!(py_int("-7"), Some(-7));
        assert_eq!(py_int("1_0"), Some(10));
        for bad in ["", " ", "_1", "1_", "1__0", "--1", "1.0", "x", "-"] {
            assert_eq!(py_int(bad), None, "{bad:?}");
        }
        assert_eq!(py_int("99999999999999999999999"), Some(i64::MAX));
        assert_eq!(py_int("-99999999999999999999999"), Some(-i64::MAX));
    }

    #[test]
    fn out_of_range_device_errors_like_pyo3() {
        assert_eq!(c_int_device(i64::from(i32::MAX)), Ok(i32::MAX));
        assert_eq!(c_int_device(i64::from(i32::MIN)), Ok(i32::MIN));
        let big = c_int_device(i64::from(i32::MAX) + 1).unwrap_err();
        assert_eq!(big, "number too large to fit in target type");
        let small = c_int_device(i64::from(i32::MIN) - 1).unwrap_err();
        assert_eq!(small, "number too small to fit in target type");
    }

    /// A thread left running after a join timeout keeps its flag: the next
    /// generation's flag must never clear it (it would resume beside its
    /// successor and split the mic's frames with it).
    #[test]
    fn fresh_flag_keeps_detached_thread_stopped() {
        let mut slot = Arc::new(AtomicBool::new(false));
        let old = fresh_flag(&mut slot);
        old.store(true, Ordering::SeqCst); // stop_and_join timed out: detached
        let new = fresh_flag(&mut slot);
        assert!(old.load(Ordering::SeqCst), "detached thread was revived");
        assert!(!new.load(Ordering::SeqCst));
        slot.store(true, Ordering::SeqCst); // stopping the new one reaches it
        assert!(new.load(Ordering::SeqCst));
    }
}
