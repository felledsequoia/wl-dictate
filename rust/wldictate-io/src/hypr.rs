//! Hyprland focused-window tracking via the event socket (no subprocesses).
//! Port of `wldictate/hypr.py`; see its docstring for why.
//!
//! [`FocusTracker`] subscribes once to Hyprland's event socket (socket2)
//! and keeps the active window cached; reads are a lock-guarded copy. The
//! initial state (and a refresh after every reconnect) comes from the
//! request socket (socket1, the same IPC `hyprctl` uses).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

const EVENT_PREFIX: &str = "activewindow>>";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(1);
const BACKOFF_START_S: f64 = 0.5;
const BACKOFF_MAX_S: f64 = 30.0;
/// Sleep granularity of the reconnect wait, so `close()` is honored promptly.
const STOP_POLL: Duration = Duration::from_millis(50);
const RECV_CHUNK: usize = 65536;

/// The calling process's uid (`os.getuid()`), std only.
fn uid() -> u32 {
    std::fs::metadata("/proc/self")
        .map(|m| m.uid())
        .unwrap_or(0)
}

/// Directory holding Hyprland's IPC sockets, or None when not Hyprland.
pub fn instance_dir(env: &HashMap<String, String>) -> Option<PathBuf> {
    let sig = env
        .get("HYPRLAND_INSTANCE_SIGNATURE")
        .filter(|s| !s.is_empty())?;
    let runtime = match env.get("XDG_RUNTIME_DIR").filter(|s| !s.is_empty()) {
        Some(r) => r.clone(),
        None => format!("/run/user/{}", uid()),
    };
    [Path::new(&runtime).join("hypr"), PathBuf::from("/tmp/hypr")]
        .into_iter()
        .map(|base| base.join(sig))
        .find(|d| d.is_dir())
}

/// `activewindow>>CLASS,TITLE` -> (class, title); None for other events.
///
/// The class never contains a comma; the title may; split once. An empty
/// payload (`activewindow>>,`) means nothing is focused.
pub fn parse_activewindow_event(line: &str) -> Option<(String, String)> {
    let payload = line.strip_prefix(EVENT_PREFIX)?;
    let (cls, title) = payload.split_once(',').unwrap_or((payload, ""));
    Some((cls.to_string(), title.to_string()))
}

/// Python truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `str(v)` for the scalar values Hyprland sends. Containers (never
/// sent) render as JSON text, not Python repr.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => other.to_string(),
    }
}

/// `str(data.get(a) or data.get(b) or "")`.
fn first_truthy(data: &serde_json::Map<String, Value>, keys: &[&str]) -> String {
    keys.iter()
        .filter_map(|k| data.get(*k))
        .find(|v| truthy(v))
        .map(py_str)
        .unwrap_or_default()
}

/// Parse a `j/activewindow` reply; None when it is not a JSON object.
pub fn parse_activewindow_reply(raw: &[u8]) -> Option<(String, String)> {
    let raw = if raw.is_empty() {
        b"{}".as_slice()
    } else {
        raw
    };
    let data: Value = serde_json::from_slice(raw).ok()?;
    let obj = data.as_object()?;
    Some((
        first_truthy(obj, &["class", "initialClass"]),
        first_truthy(obj, &["title"]),
    ))
}

struct State {
    socket1: PathBuf,
    socket2: PathBuf,
    focused: Mutex<(String, String)>,
    connected: AtomicBool,
    stop: AtomicBool,
    sock: Mutex<Option<UnixStream>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Cached (class, title) of the focused window, fed by socket2 events.
pub struct FocusTracker {
    state: Arc<State>,
}

impl FocusTracker {
    pub fn new(socket2: impl Into<PathBuf>, socket1: impl Into<PathBuf>) -> Self {
        let state = Arc::new(State {
            socket1: socket1.into(),
            socket2: socket2.into(),
            focused: Mutex::new((String::new(), String::new())),
            connected: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            sock: Mutex::new(None),
        });
        let s = state.clone();
        thread::Builder::new()
            .name("hypr-events".into())
            .spawn(move || s.run())
            .expect("spawn hypr-events thread");
        Self { state }
    }

    /// True while the event subscription is live (cache is trustworthy).
    pub fn ok(&self) -> bool {
        self.state.connected.load(Ordering::SeqCst)
    }

    pub fn focused(&self) -> (String, String) {
        lock(&self.state.focused).clone()
    }

    pub fn close(&self) {
        self.state.stop.store(true, Ordering::SeqCst);
        if let Some(sock) = lock(&self.state.sock).as_ref() {
            let _ = sock.shutdown(Shutdown::Both);
        }
    }
}

impl State {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    fn set(&self, focus: (String, String)) {
        *lock(&self.focused) = focus;
    }

    /// One-shot `j/activewindow` request over socket1 (hyprctl's IPC).
    /// Failures are ignored: events correct the cache on the next change.
    fn refresh(&self) {
        let reply = (|| -> std::io::Result<Vec<u8>> {
            let mut s = UnixStream::connect(&self.socket1)?;
            s.set_read_timeout(Some(REQUEST_TIMEOUT))?;
            s.set_write_timeout(Some(REQUEST_TIMEOUT))?;
            s.write_all(b"j/activewindow")?;
            let mut out = Vec::new();
            s.read_to_end(&mut out)?;
            Ok(out)
        })();
        if let Some(focus) = reply.ok().and_then(|r| parse_activewindow_reply(&r)) {
            self.set(focus);
        }
    }

    fn run(&self) {
        let mut backoff = BACKOFF_START_S;
        while !self.stopped() {
            let Ok(sock) = UnixStream::connect(&self.socket2) else {
                if self.stopped() {
                    return;
                }
                self.stop_wait(backoff);
                backoff = (backoff * 2.0).min(BACKOFF_MAX_S);
                continue;
            };
            *lock(&self.sock) = sock.try_clone().ok();
            self.connected.store(true, Ordering::SeqCst);
            backoff = BACKOFF_START_S;
            self.refresh(); // events only fire on *changes*: seed the cache
            self.read_events(sock);
            self.connected.store(false, Ordering::SeqCst);
            *lock(&self.sock) = None;
        }
    }

    fn read_events(&self, mut sock: UnixStream) {
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = vec![0u8; RECV_CHUNK];
        while !self.stopped() {
            let n = match sock.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => n,
            };
            buf.extend_from_slice(&chunk[..n]);
            while let Some(i) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=i).collect();
                let text = String::from_utf8_lossy(&line[..line.len() - 1]);
                if let Some(focus) = parse_activewindow_event(&text) {
                    self.set(focus);
                }
            }
        }
    }

    fn stop_wait(&self, seconds: f64) {
        let deadline = Instant::now() + Duration::from_secs_f64(seconds);
        while !self.stopped() && Instant::now() < deadline {
            thread::sleep(STOP_POLL);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events() {
        let p = |s| parse_activewindow_event(s);
        assert_eq!(
            p("activewindow>>kitty,~ — zsh"),
            Some(("kitty".into(), "~ — zsh".into()))
        );
        assert_eq!(
            p("activewindow>>vesktop,#dev, general"),
            Some(("vesktop".into(), "#dev, general".into()))
        );
        assert_eq!(p("activewindow>>,"), Some((String::new(), String::new())));
        assert_eq!(
            p("activewindow>>nocomma"),
            Some(("nocomma".into(), String::new()))
        );
        assert_eq!(p("workspace>>3"), None);
    }

    #[test]
    fn parses_reply() {
        let r = |s: &str| parse_activewindow_reply(s.as_bytes());
        assert_eq!(
            r(r#"{"class":"kitty","title":"t"}"#),
            Some(("kitty".into(), "t".into()))
        );
        assert_eq!(
            r(r#"{"class":"","initialClass":"x"}"#),
            Some(("x".into(), String::new()))
        );
        assert_eq!(r(""), Some((String::new(), String::new())));
        assert_eq!(r("[]"), None);
        assert_eq!(r("not json"), None);
    }

    #[test]
    fn instance_dir_needs_signature() {
        let env = HashMap::from([("XDG_RUNTIME_DIR".to_string(), "/nonexistent".to_string())]);
        assert_eq!(instance_dir(&env), None);
    }
}
