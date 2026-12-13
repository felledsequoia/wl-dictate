//! wl-dictate-toggle: send one command to the running wl-dictate tray.
//!
//! Same job as `wl-dictate --toggle` (wldictate/toggle.py), without starting
//! Python or unpacking the one-file binary, so a key press reaches the tray
//! in about a millisecond. Standard library only.
//!
//! Protocol: connect to the tray's Unix socket, write the verb, close. The
//! tray reads up to 64 bytes and acts on: toggle, toggle-contextual,
//! hold-start, hold-start-contextual, hold-stop.

use std::env;
use std::fs;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::time::Duration;

const APP_NAME: &str = "wl-dictate";
const LEGACY_SOCKET: &str = ".dictation.sock";
const WRITE_TIMEOUT: Duration = Duration::from_secs(1);
const NOTIFY_TIMEOUT_MS: &str = "3000";
const VERBS: [&str; 5] = [
    "toggle",
    "toggle-contextual",
    "hold-start",
    "hold-start-contextual",
    "hold-stop",
];
const USAGE: &str = "usage: wl-dictate-toggle [--toggle|--toggle-contextual|--hold-start|--hold-start-contextual|--hold-stop]";

/// Parse the command line into a verb. No argument means "toggle".
fn parse_verb(args: &[String]) -> Result<&'static str, String> {
    match args {
        [] => Ok(VERBS[0]),
        [one] => {
            let name = one.trim_start_matches('-');
            VERBS
                .iter()
                .copied()
                .find(|v| *v == name)
                .ok_or_else(|| format!("unknown command: {one}\n{USAGE}"))
        }
        _ => Err(USAGE.to_string()),
    }
}

/// Same rule as config.runtime_dir(): $XDG_RUNTIME_DIR if it is a directory,
/// else a per-user folder in /tmp.
fn runtime_dir(xdg: Option<String>, uid: u32) -> PathBuf {
    match xdg {
        Some(dir) if !dir.is_empty() && fs::metadata(&dir).is_ok_and(|m| m.is_dir()) => {
            PathBuf::from(dir)
        }
        _ => PathBuf::from(format!("/tmp/{APP_NAME}-{uid}")),
    }
}

fn current_uid() -> u32 {
    // The owner of /proc/self is the real user: no libc crate needed.
    fs::metadata("/proc/self").map(|m| m.uid()).unwrap_or(0)
}

/// Main socket first, then the old one next to this executable.
fn candidate_sockets() -> Vec<PathBuf> {
    let mut paths = vec![
        runtime_dir(env::var("XDG_RUNTIME_DIR").ok(), current_uid())
            .join(format!("{APP_NAME}.sock")),
    ];
    if let Some(dir) = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
    {
        paths.push(dir.join(LEGACY_SOCKET));
    }
    paths
}

fn send(path: &PathBuf, verb: &str) -> std::io::Result<()> {
    let mut stream = UnixStream::connect(path)?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    stream.write_all(verb.as_bytes())
}

/// Best effort, like notify.notify(): never blocks, never fails the exit code.
fn notify(title: &str, message: &str) {
    let _ = Command::new("notify-send")
        .args(["-t", NOTIFY_TIMEOUT_MS, title, message])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if matches!(args.as_slice(), [a] if a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let verb = match parse_verb(&args) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let mut last_error = None;
    for path in candidate_sockets().iter().filter(|p| p.exists()) {
        match send(path, verb) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(e) => last_error = Some(e),
        }
    }
    match last_error {
        Some(e) => notify("Dictation Error", &format!("Dictation toggle failed: {e}")),
        None => notify("Dictation", "Tray app is not running"),
    }
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::os::unix::net::UnixListener;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_argument_is_toggle() {
        assert_eq!(parse_verb(&[]), Ok("toggle"));
    }

    #[test]
    fn every_python_flag_maps_to_its_verb() {
        for verb in VERBS {
            assert_eq!(parse_verb(&args(&[&format!("--{verb}")])), Ok(verb));
        }
    }

    #[test]
    fn unknown_and_extra_arguments_are_refused() {
        assert!(parse_verb(&args(&["--bogus"])).is_err());
        assert!(parse_verb(&args(&["--toggle", "--hold-stop"])).is_err());
    }

    #[test]
    fn runtime_dir_falls_back_when_xdg_missing_or_bad() {
        assert_eq!(runtime_dir(None, 7), PathBuf::from("/tmp/wl-dictate-7"));
        assert_eq!(
            runtime_dir(Some("/nonexistent/xdg".into()), 7),
            PathBuf::from("/tmp/wl-dictate-7")
        );
        assert_eq!(runtime_dir(Some("/tmp".into()), 7), PathBuf::from("/tmp"));
    }

    #[test]
    fn sends_the_verb_over_the_socket() {
        let dir = env::temp_dir().join(format!("wl-dictate-toggle-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.sock");
        let _ = fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        send(&path, "hold-stop").unwrap();
        let (mut conn, _) = listener.accept().unwrap();
        let mut got = String::new();
        conn.read_to_string(&mut got).unwrap();
        assert_eq!(got, "hold-stop");
        fs::remove_dir_all(&dir).unwrap();
    }
}
