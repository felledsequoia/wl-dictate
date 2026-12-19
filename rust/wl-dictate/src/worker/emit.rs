//! Text emitters (`wldictate/emitter.py`): the wtype / virtual-keyboard
//! device, debug devices, and the correcting wrapper that rewrites
//! tentative text in place. Device logic is `wldictate-io::wtype`; the
//! correcting diff is `wldictate-core::regions`.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use wldictate_core::pycompat::{py_repr, strip};
use wldictate_core::regions::{self, MAX_BACKSPACES, Regions};
use wldictate_io::hypr::{FocusTracker, instance_dir, parse_activewindow_reply};
use wldictate_io::vkbd::{self, Connection, is_display_name, socket_path};
use wldictate_io::wtype::{self as io, Config, Keyboard, RunError, RunOutcome};

use super::proc::{self, Fail};

/// `WL_DICTATE_EMIT`: device override (wtype | stdout | null).
const EMIT_ENV: &str = "WL_DICTATE_EMIT";
const CLIPBOARD_TIMEOUT_S: f64 = 1.0;
const VKBD_CONNECT_TIMEOUT_S: f64 = 3.0;
/// The hyprctl fallback spawns at most once per this many seconds.
const FOCUS_FALLBACK_TTL_S: f64 = 2.0;

pub(super) type Env = HashMap<String, String>;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fill WAYLAND_DISPLAY / XDG_RUNTIME_DIR from the runtime dir when unset
/// (`_guess_wayland_env`).
pub(super) fn guess_wayland_env(env: &mut Env) {
    let set = |k: &str, env: &Env| env.get(k).is_some_and(|v| !v.is_empty());
    if set("WAYLAND_DISPLAY", env) && set("XDG_RUNTIME_DIR", env) {
        return;
    }
    let mut candidates = vec![];
    if let Some(r) = env.get("XDG_RUNTIME_DIR").filter(|r| !r.is_empty()) {
        candidates.push(r.clone());
    }
    candidates.push(format!("/run/user/{}", rustix::process::getuid().as_raw()));
    for dir in candidates {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut sockets: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| is_display_name(n))
            .collect();
        sockets.sort();
        if let Some(first) = sockets.into_iter().next() {
            env.insert("XDG_RUNTIME_DIR".into(), dir);
            env.insert("WAYLAND_DISPLAY".into(), first);
            return;
        }
    }
}

// ── Focused window ──────────────────────────────────────────────────────────

static TRACKER: OnceLock<Option<FocusTracker>> = OnceLock::new();
static FALLBACK: Mutex<Option<(Instant, (String, String))>> = Mutex::new(None);

/// (class, title) of the focused window; ("", "") if unknown / not Hyprland.
pub(super) fn focused_window(env: &Env) -> (String, String) {
    let tracker = TRACKER.get_or_init(|| {
        let d = instance_dir(env)?;
        Some(FocusTracker::new(
            d.join(".socket2.sock"),
            d.join(".socket.sock"),
        ))
    });
    if let Some(t) = tracker.as_ref().filter(|t| t.ok()) {
        return t.focused();
    }
    if let Some((at, r)) = lock(&FALLBACK).as_ref()
        && at.elapsed().as_secs_f64() < FOCUS_FALLBACK_TTL_S
    {
        return r.clone();
    }
    let argv = ["hyprctl", "-j", "activewindow"].map(String::from);
    let result = match proc::run(&argv, None, env, 1.0) {
        Ok(d) if d.code == 0 => parse_activewindow_reply(d.stdout.as_bytes()).unwrap_or_default(),
        _ => Default::default(),
    };
    *lock(&FALLBACK) = Some((Instant::now(), result.clone()));
    result
}

// ── Virtual keyboard cache ──────────────────────────────────────────────────

type Shared = Arc<Mutex<Connection>>;
type Cache = Mutex<HashMap<(String, String), Option<Shared>>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(Cache::default)
}

fn cache_key(env: &Env) -> (String, String) {
    let get = |k: &str| env.get(k).cloned().unwrap_or_default();
    (get("XDG_RUNTIME_DIR"), get("WAYLAND_DISPLAY"))
}

fn vkbd_text(e: &vkbd::Error) -> String {
    match e {
        vkbd::Error::Unavailable(m) | vkbd::Error::Runtime(m) => m.clone(),
    }
}

/// The shared per-display connection; None (cached) when unavailable.
fn get_virtual_keyboard(env: &Env) -> Option<Shared> {
    let mut c = lock(cache());
    c.entry(cache_key(env))
        .or_insert_with(|| {
            let only: Env = ["WAYLAND_DISPLAY", "XDG_RUNTIME_DIR"]
                .iter()
                .filter_map(|k| env.get(*k).map(|v| ((*k).to_owned(), v.clone())))
                .collect();
            let conn =
                socket_path(&only).and_then(|p| Connection::connect(&p, VKBD_CONNECT_TIMEOUT_S));
            match conn {
                Ok(c) => Some(Arc::new(Mutex::new(c))),
                Err(e) => {
                    eprintln!(
                        "virtual keyboard unavailable ({}); falling back to wtype",
                        vkbd_text(&e)
                    );
                    None
                }
            }
        })
        .clone()
}

/// Drop the cached connection (runtime failure): the next call reconnects.
fn invalidate(env: &Env) {
    let vk = lock(cache()).remove(&cache_key(env)).flatten();
    if let Some(vk) = vk {
        lock(&vk).close();
    }
}

pub struct Kb(Shared);

impl Kb {
    fn with(
        &self,
        f: impl FnOnce(&mut Connection) -> Result<(), vkbd::Error>,
    ) -> Result<(), String> {
        f(&mut lock(&self.0)).map_err(|e| vkbd_text(&e))
    }
}

fn delay(ms: i64) -> u64 {
    u64::try_from(ms).unwrap_or(0)
}

impl Keyboard<Infallible> for Kb {
    fn keys_sent(&mut self) -> Result<u64, Infallible> {
        Ok(lock(&self.0).keys_sent)
    }
    fn type_backspaces(&mut self, count: i64, delay_ms: i64) -> Result<(), String> {
        self.with(|c| c.type_backspaces(count, delay(delay_ms)))
    }
    fn type_text(&mut self, text: &str, delay_ms: i64) -> Result<(), String> {
        self.with(|c| c.type_text(text, delay(delay_ms)))
    }
    fn press_named(&mut self, keysym: &str) -> Result<(), String> {
        self.with(|c| c.press_named(keysym, 0))
    }
    fn ctrl_tap(&mut self, ch: &str) -> Result<(), String> {
        let ch = ch.chars().next().ok_or("empty chord key")?;
        self.with(|c| c.ctrl_tap(ch))
    }
}

// ── Devices ─────────────────────────────────────────────────────────────────

/// `WtypeEmitter`: the virtual keyboard, else the wtype subprocess.
pub struct Wtype {
    timeout_s: f64,
    cfg: Config,
    backend: String,
    env: Arc<Env>,
}

impl Wtype {
    fn write_clipboard(env: &Env, text: &str) -> bool {
        let argv = ["wl-copy".to_owned()];
        proc::run(&argv, Some(text), env, CLIPBOARD_TIMEOUT_S).is_ok_and(|d| d.code == 0)
    }
}

impl io::Host for Wtype {
    type Err = Infallible;
    type Kb = Kb;
    fn vkbd(&mut self) -> Result<Option<Kb>, Infallible> {
        if !matches!(self.backend.as_str(), "auto" | "vkbd") {
            return Ok(None);
        }
        Ok(get_virtual_keyboard(&self.env).map(Kb))
    }
    fn vkbd_failed(&mut self, err: &str) -> Result<(), Infallible> {
        eprintln!("virtual keyboard error: {err}");
        invalidate(&self.env);
        Ok(())
    }
    fn run(
        &mut self,
        argv: &[String],
        input: Option<&str>,
    ) -> Result<RunOutcome<Infallible>, Infallible> {
        Ok(match proc::run(argv, input, &self.env, self.timeout_s) {
            Ok(d) => Ok((d.code, d.stderr)),
            Err(Fail::Timeout(m)) => Err(RunError::Timeout(m)),
            Err(Fail::NotFound(m)) => Err(RunError::NotFound(m)),
            Err(Fail::Os(m)) => Err(RunError::Os(m)),
        })
    }
    fn focused_class(&mut self) -> Result<String, Infallible> {
        Ok(focused_window(&self.env).0)
    }
    fn read_clipboard(&mut self) -> Result<Option<String>, Infallible> {
        let argv = ["wl-paste", "--no-newline"].map(String::from);
        Ok(
            match proc::run(&argv, None, &self.env, CLIPBOARD_TIMEOUT_S) {
                Ok(d) if d.code == 0 => Some(d.stdout),
                _ => None,
            },
        )
    }
    fn write_clipboard(&mut self, text: &str) -> Result<bool, Infallible> {
        Ok(Self::write_clipboard(&self.env, text))
    }
    fn restore_clipboard_later(&mut self, previous: String) -> Result<(), Infallible> {
        let env = self.env.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs_f64(io::CLIPBOARD_RESTORE_DELAY_S));
            Self::write_clipboard(&env, &previous);
        });
        Ok(())
    }
    fn log(&mut self, msg: &str) -> Result<(), Infallible> {
        eprintln!("{msg}");
        Ok(())
    }
}

pub enum Device {
    /// Discards text (benchmarks).
    Null,
    /// Prints to stderr (stdout is the IPC channel).
    Stdout,
    Wtype(Box<Wtype>),
}

fn ok<T>(r: Result<T, Infallible>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => match e {},
    }
}

impl Device {
    fn emit(&mut self, text: &str) -> bool {
        match self {
            Device::Null => true,
            Device::Stdout => {
                eprintln!("[emit] {}", py_repr(text));
                true
            }
            Device::Wtype(_) => text.is_empty() || self.rewrite(0, text).is_some(),
        }
    }

    fn rewrite(&mut self, backspaces: i64, text: &str) -> Option<String> {
        match self {
            Device::Null => Some(text.to_owned()),
            Device::Stdout => {
                eprintln!("[rewrite] -{backspaces} +{}", py_repr(text));
                Some(text.to_owned())
            }
            Device::Wtype(w) => {
                let cfg = w.cfg.clone();
                ok(io::rewrite(w.as_mut(), &cfg, backspaces, text))
            }
        }
    }

    fn rewrite_bulk(&mut self, backspaces: i64, text: &str) -> Option<String> {
        match self {
            Device::Wtype(w) => {
                let cfg = w.cfg.clone();
                ok(io::rewrite_bulk(w.as_mut(), &cfg, backspaces, text))
            }
            _ => self.rewrite(backspaces, text),
        }
    }

    fn press_key(&mut self, keysym: &str) -> bool {
        match self {
            Device::Wtype(w) => {
                let cfg = w.cfg.clone();
                ok(io::press_key(w.as_mut(), &cfg, keysym))
            }
            _ => false,
        }
    }

    fn set_clipboard(&mut self, text: &str) -> bool {
        match self {
            Device::Wtype(w) => Wtype::write_clipboard(&w.env, text),
            _ => false,
        }
    }
}

/// A device, optionally wrapped in the correcting (rewrite-in-place) layer.
pub enum Emitter {
    Plain(Device),
    Correcting(Device, Regions),
}

impl Emitter {
    pub fn correcting(&self) -> bool {
        matches!(self, Emitter::Correcting(..))
    }

    pub fn emit(&mut self, text: &str) -> bool {
        match self {
            Emitter::Plain(d) => d.emit(text),
            Emitter::Correcting(_, r) => {
                if text.is_empty() {
                    return true;
                }
                let desired = format!("{}{text}", r.logical());
                self.sync(&desired, None, false)
            }
        }
    }

    /// Make the screen show `desired` for this utterance's region. Plain
    /// devices cannot rewrite (Python has no `sync` there): false.
    pub fn sync(&mut self, desired: &str, max_backspaces: Option<i64>, bulk: bool) -> bool {
        let Emitter::Correcting(device, regions) = self else {
            return false;
        };
        let p = match regions.plan(desired, max_backspaces.unwrap_or(MAX_BACKSPACES)) {
            regions::Sync::Frozen => return false,
            regions::Sync::Noop => return true,
            regions::Sync::Rewrite(p) => p,
        };
        if p.backspaces == 0 && p.suffix.is_empty() {
            return true;
        }
        let typed = if bulk {
            device.rewrite_bulk(p.backspaces, &p.suffix)
        } else {
            device.rewrite(p.backspaces, &p.suffix)
        };
        match typed {
            Some(t) => {
                regions.commit(p.keep, &t);
                true
            }
            None => {
                regions.freeze(); // some keys may have landed: state unknown
                false
            }
        }
    }

    fn device(&mut self) -> &mut Device {
        match self {
            Emitter::Plain(d) | Emitter::Correcting(d, _) => d,
        }
    }

    pub fn press_key(&mut self, keysym: &str) -> bool {
        self.device().press_key(keysym)
    }

    pub fn set_clipboard(&mut self, text: &str) -> bool {
        self.device().set_clipboard(text)
    }

    pub fn begin_utterance(&mut self, carry: bool) {
        if let Emitter::Correcting(_, r) = self {
            r.begin_utterance(carry);
        }
    }

    pub fn merge_previous(&mut self) -> bool {
        match self {
            Emitter::Correcting(_, r) => r.merge_previous(),
            Emitter::Plain(_) => false,
        }
    }

    pub fn reset_regions(&mut self) {
        if let Emitter::Correcting(_, r) = self {
            r.reset_regions();
        }
    }

    /// The current utterance region's text (`emitter.logical`).
    pub fn logical(&self) -> String {
        match self {
            Emitter::Correcting(_, r) => r.logical().to_owned(),
            Emitter::Plain(_) => String::new(),
        }
    }

    pub fn previous_logical(&self) -> String {
        match self {
            Emitter::Correcting(_, r) => r.previous_logical().to_owned(),
            Emitter::Plain(_) => String::new(),
        }
    }

    pub fn close(&mut self) {}
}

/// Typing settings (`TypingConfig`).
pub struct Typing {
    pub mode: String,
    pub backend: String,
    pub timeout_s: f64,
    pub delay_ms: i64,
    pub press_delay_ms: i64,
    pub electron_workaround: bool,
    pub electron_classes: Vec<String>,
}

/// `make_emitter`: `mode` "correcting" wraps the device; `WL_DICTATE_EMIT`
/// overrides the device.
pub fn make_emitter(t: &Typing) -> Emitter {
    let over = std::env::var(EMIT_ENV).unwrap_or_default();
    let over = strip(&over).to_lowercase();
    let choice = if !over.is_empty() {
        over.as_str()
    } else if matches!(t.mode.as_str(), "commit" | "correcting" | "settled") {
        "wtype"
    } else {
        t.mode.as_str()
    };
    let device = match choice {
        "null" | "none" => Device::Null,
        "stdout" => Device::Stdout,
        _ => {
            let mut env: Env = super::proc::process_env();
            guess_wayland_env(&mut env);
            Device::Wtype(Box::new(Wtype {
                timeout_s: t.timeout_s,
                cfg: Config {
                    delay_ms: t.delay_ms.max(0),
                    press_delay_ms: t.press_delay_ms.max(0),
                    electron_workaround: t.electron_workaround,
                    electron_classes: t
                        .electron_classes
                        .iter()
                        .map(|c| c.to_lowercase())
                        .collect(),
                },
                backend: t.backend.clone(),
                env: Arc::new(env),
            }))
        }
    };
    if matches!(t.mode.as_str(), "correcting" | "settled") {
        Emitter::Correcting(device, Regions::default())
    } else {
        Emitter::Plain(device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stdout_correcting() -> Emitter {
        Emitter::Correcting(Device::Null, Regions::default())
    }

    #[test]
    fn correcting_rewrites_in_place() {
        let mut e = stdout_correcting();
        assert!(e.sync("hello wrld", None, false));
        assert!(e.sync("hello world", None, false));
        e.begin_utterance(false);
        assert_eq!(e.previous_logical(), "hello world");
        assert!(e.emit(" again"));
        assert!(e.merge_previous());
    }

    #[test]
    fn guesses_display_from_runtime_dir() {
        let dir = std::env::temp_dir().join(format!("wld-guess-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["wayland-1", "wayland-1-awww-daemon.sock", "wayland-0"] {
            std::fs::write(dir.join(n), b"").unwrap();
        }
        let mut env = Env::from([("XDG_RUNTIME_DIR".into(), dir.display().to_string())]);
        guess_wayland_env(&mut env);
        assert_eq!(env["WAYLAND_DISPLAY"], "wayland-0");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
