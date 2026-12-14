//! Small child processes the tray starts: sound cues, `xdg-open`, the
//! service restart, and its own helper windows.

use std::io::{BufRead, BufReader};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::Sender;
use std::thread;

use super::msg::{Child, Msg};

const CUE_START: &str = "/usr/share/sounds/freedesktop/stereo/power-plug.oga";
const CUE_STOP: &str = "/usr/share/sounds/freedesktop/stereo/power-unplug.oga";

/// Start a detached tool; a thread reaps it so no zombie is left.
fn detached(cmd: &mut Command) {
    let spawned = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    if let Ok(mut child) = spawned {
        thread::spawn(move || {
            let _ = child.wait();
        });
    }
}

/// `_play_cue`: "start" or "stop" through `paplay`, if the sound exists.
pub fn play_cue(kind: &str) {
    let path = if kind == "start" { CUE_START } else { CUE_STOP };
    if Path::new(path).exists() {
        detached(Command::new("paplay").arg(path));
    }
}

/// `open_log`: hand the file to the desktop's default viewer.
pub fn open_path(path: &Path) {
    detached(Command::new("xdg-open").arg(path));
}

/// `restart_service`: systemd relaunches the tray with fresh devices.
pub fn restart_service() {
    detached(
        Command::new("systemctl")
            .args(["--user", "restart", "wl-dictate.service"])
            .process_group(0),
    );
}

/// Does this helper stdout line report a save (`{"event":"saved",..}`
/// from `--settings`, `{"saved":true,..}` from `--wordfix-dialog`)?
pub fn is_saved_line(line: &str) -> bool {
    let Ok(serde_json::Value::Object(o)) = serde_json::from_str::<serde_json::Value>(line) else {
        return false;
    };
    o.get("event").and_then(|v| v.as_str()) == Some("saved")
        || o.get("saved").and_then(|v| v.as_bool()) == Some(true)
}

/// `{"event":"capture","on":true}` from `--settings`: the window is waiting
/// for a hotkey press (`on`), or stopped waiting.
pub fn capture_line(line: &str) -> Option<bool> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    (v.get("event")?.as_str()? == "capture")
        .then(|| v.get("on")?.as_bool())
        .flatten()
}

/// Run a helper window; each save it reports is announced as it happens
/// ([`Msg::ChildSaved`], like Python's `saved` signal), and the end too.
pub fn wait_for(cmd: &mut Command, kind: Child, tx: Sender<Msg>) -> std::io::Result<()> {
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).spawn()?;
    let out = child.stdout.take();
    thread::spawn(move || {
        for line in out.map(BufReader::new).into_iter().flat_map(BufRead::lines) {
            let Ok(line) = line else { break };
            println!("{line}");
            if is_saved_line(&line) {
                let _ = tx.send(Msg::ChildSaved);
            }
            if let Some(on) = capture_line(&line) {
                let _ = tx.send(Msg::HotkeyCapture(on));
            }
        }
        let _ = child.wait();
        let _ = tx.send(Msg::ChildExited(kind));
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{capture_line, is_saved_line};

    #[test]
    fn capture_lines() {
        assert_eq!(capture_line(r#"{"event":"capture","on":true}"#), Some(true));
        assert_eq!(
            capture_line(r#"{"event":"capture","on":false}"#),
            Some(false)
        );
        assert_eq!(capture_line(r#"{"event":"saved"}"#), None);
        assert_eq!(capture_line("nope"), None);
    }

    #[test]
    fn settings_and_wordfix_save_lines() {
        assert!(is_saved_line(
            r#"{"event":"saved","changed":["a"],"restart":true}"#
        ));
        assert!(is_saved_line(r#"{"saved":true,"heard":"x","wanted":"y"}"#));
    }

    #[test]
    fn other_lines_are_not_saves() {
        assert!(!is_saved_line(r#"{"saved":false,"heard":"","wanted":""}"#));
        assert!(!is_saved_line(r#"{"event":"other"}"#));
        assert!(!is_saved_line("saved"));
        assert!(!is_saved_line("[1]"));
        assert!(!is_saved_line(""));
    }
}
