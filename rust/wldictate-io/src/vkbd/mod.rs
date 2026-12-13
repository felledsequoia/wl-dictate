//! Persistent Wayland virtual keyboard (`zwp_virtual_keyboard_v1`), port
//! of `wldictate/vkbd.py`. Speaks the Wayland wire protocol directly (as
//! the Python did) and keeps one virtual keyboard alive for the worker's
//! lifetime. The compositor compiles the uploaded keymap text, so no
//! xkbcommon is needed here.
//!
//! Everything is best-effort: any failure is an [`Error`], and the emitter
//! falls back to the wtype subprocess path.

mod conn;
mod keymap;
mod wire;

use std::collections::HashMap;
use std::path::Path;

pub use conn::Connection;
pub use keymap::{DYN_CODES, Keymap, MOD_CONTROL, MOD_SHIFT, evdev_code, sym_for_char};
pub use wire::{Event, marshal_string, pad, parse_event};

/// Python `VkbdUnavailable` (setup impossible) / `VkbdError` (runtime).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Unavailable(String),
    Runtime(String),
}

/// Python's `str(OSError)`: "[Errno N] message".
pub fn py_oserror(e: &std::io::Error) -> String {
    match e.raw_os_error() {
        Some(n) => {
            let text = e.to_string();
            let msg = text.split(" (os error").next().unwrap_or(&text);
            format!("[Errno {n}] {msg}")
        }
        None => e.to_string(),
    }
}

/// True for a compositor socket name: `wayland-<N>` exactly. Other
/// programs put their own sockets next to it (`wayland-1-awww-daemon.sock`)
/// and the `.lock` files share the prefix.
pub fn is_display_name(name: &str) -> bool {
    name.strip_prefix("wayland-")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Compositor sockets in `dir`, lowest display name first.
fn wayland_sockets(dir: &str) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| is_display_name(n))
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|n| Path::new(dir).join(n).to_string_lossy().into_owned())
        .collect()
}

fn uid() -> u32 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata("/proc/self")
        .map(|m| m.uid())
        .unwrap_or(0)
}

/// The compositor socket for `env` (WAYLAND_DISPLAY, XDG_RUNTIME_DIR), or
/// the lowest `wayland-<N>` socket found when WAYLAND_DISPLAY is unset.
pub fn socket_path(env: &HashMap<String, String>) -> Result<String, Error> {
    let get = |k: &str| env.get(k).map(String::as_str).unwrap_or("");
    let (display, runtime) = (get("WAYLAND_DISPLAY"), get("XDG_RUNTIME_DIR"));
    if display.is_empty() {
        // Same best-effort discovery as the emitter's env guesser.
        let mut candidates = Vec::new();
        if !runtime.is_empty() {
            candidates.push(runtime.to_string());
        }
        candidates.push(format!("/run/user/{}", uid()));
        return candidates
            .iter()
            .find_map(|c| wayland_sockets(c).into_iter().next())
            .ok_or_else(|| Error::Unavailable("no Wayland display found".into()));
    }
    if display.starts_with('/') {
        return Ok(display.to_string());
    }
    if runtime.is_empty() {
        return Err(Error::Unavailable("XDG_RUNTIME_DIR not set".into()));
    }
    Ok(Path::new(runtime)
        .join(display)
        .to_string_lossy()
        .into_owned())
}

#[cfg(test)]
mod tests;
