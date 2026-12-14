//! `--toggle`, `--toggle-contextual`, `--hold-*` (`wldictate/toggle.py`):
//! send one verb to the tray over its Unix socket.

use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use wldictate_io::config_file::socket_path;
use wldictate_io::notify::{flush, notify};
use wldictate_io::vkbd::py_oserror;

const LEGACY_SOCKET: &str = ".dictation.sock";
/// `sock.settimeout(1.0)`.
const TIMEOUT: Duration = Duration::from_secs(1);
const NOTIFY_MS: u32 = 3000;
/// Longest the process waits at exit for its toast (`notify.py`).
const FLUSH_AT_EXIT: Duration = Duration::from_millis(1000);

/// The XDG socket, then the old one next to this executable.
fn candidates() -> Vec<PathBuf> {
    let mut paths = vec![socket_path()];
    let exe = std::env::current_exe().ok();
    if let Some(dir) = exe.as_deref().and_then(|p| p.parent()) {
        paths.push(dir.join(LEGACY_SOCKET));
    }
    paths
}

fn send(path: &PathBuf, verb: &str) -> std::io::Result<()> {
    let mut stream = UnixStream::connect(path)?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    stream.write_all(verb.as_bytes())
}

pub fn main(verb: &str) -> ExitCode {
    let mut last_error = None;
    for path in candidates().iter().filter(|p| p.exists()) {
        match send(path, verb) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(e) => last_error = Some(e),
        }
    }
    match last_error {
        Some(e) => notify(
            &format!("Dictation toggle failed: {}", py_oserror(&e)),
            "Dictation Error",
            NOTIFY_MS,
        ),
        None => notify("Tray app is not running", "Dictation", NOTIFY_MS),
    }
    flush(FLUSH_AT_EXIT);
    ExitCode::FAILURE
}
