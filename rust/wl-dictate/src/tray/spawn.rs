//! Small child processes the tray starts: sound cues, `xdg-open`, the
//! service restart, and its own helper windows.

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

/// Run a helper window and report when it ends.
pub fn wait_for(cmd: &mut Command, kind: Child, tx: Sender<Msg>) -> std::io::Result<()> {
    let mut child = cmd.stdin(Stdio::null()).spawn()?;
    thread::spawn(move || {
        let _ = child.wait();
        let _ = tx.send(Msg::ChildExited(kind));
    });
    Ok(())
}
