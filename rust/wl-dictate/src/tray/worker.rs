//! The dictation worker process: this same executable with `--worker`,
//! driven over stdin/stdout JSON lines (`_ensure_worker_process`,
//! `_WorkerRelay`, `_WorkerMonitor`).

use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use wldictate_core::ipc;

use super::msg::Msg;
use super::wlog::WorkerLog;

/// Env vars dropped from the worker's environment when empty.
const SESSION_VARS: [&str; 4] = [
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XDG_RUNTIME_DIR",
    "XDG_CURRENT_DESKTOP",
];
const QUIT_WAIT: Duration = Duration::from_secs(3);
const KILL_WAIT: Duration = Duration::from_secs(2);

pub struct Worker {
    pid: u32,
    stdin: Mutex<ChildStdin>,
    alive: Arc<AtomicBool>,
}

/// Exit code as Python reports it: `-N` when killed by signal N.
pub fn exit_code(status: std::process::ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| -status.signal().unwrap_or(0))
}

fn command() -> std::io::Result<Command> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg("--worker");
    for var in SESSION_VARS {
        if std::env::var_os(var).is_none_or(|v| v.is_empty()) {
            cmd.env_remove(var);
        }
    }
    Ok(cmd)
}

/// Worker stdout: tee every raw line to the log, forward parsed events.
fn relay(out: impl std::io::Read, serial: u64, tx: Sender<Msg>, log: WorkerLog) {
    let mut reader = BufReader::new(out);
    let mut raw = Vec::new();
    while reader.read_until(b'\n', &mut raw).is_ok_and(|n| n > 0) {
        let line = String::from_utf8_lossy(&raw).into_owned();
        raw.clear();
        log.write(&line);
        if let Ok(Some(ev)) = ipc::parse_event(&line)
            && tx.send(Msg::Event(serial, ev)).is_err()
        {
            return;
        }
    }
}

impl Worker {
    pub fn spawn(serial: u64, tx: Sender<Msg>, log: &WorkerLog) -> std::io::Result<Self> {
        // One pipe for stdout and stderr, like `stderr=subprocess.STDOUT`.
        let (reader, writer) = std::io::pipe()?;
        let mut child: Child = command()?
            .stdin(Stdio::piped())
            .stdout(writer.try_clone()?)
            .stderr(writer)
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| std::io::Error::other("no stdin"))?;
        let (pid, alive) = (child.id(), Arc::new(AtomicBool::new(true)));
        let (relay_tx, relay_log) = (tx.clone(), log.clone());
        thread::Builder::new()
            .name("worker-relay".into())
            .spawn(move || relay(reader, serial, relay_tx, relay_log))?;
        let flag = alive.clone();
        thread::Builder::new()
            .name("worker-monitor".into())
            .spawn(move || {
                let code = child.wait().map_or(-1, exit_code);
                flag.store(false, Ordering::SeqCst);
                let _ = tx.send(Msg::Exit(serial, code));
            })?;
        Ok(Self {
            pid,
            stdin: Mutex::new(stdin),
            alive,
        })
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    /// `_send_worker_command`: one JSON line to the worker's stdin.
    pub fn send(&self, line: &str) -> Result<(), String> {
        let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
        writeln!(stdin, "{line}")
            .and_then(|()| stdin.flush())
            .map_err(|e| format!("dictation worker is not running ({e})"))
    }

    fn wait_dead(&self, limit: Duration) -> bool {
        let end = Instant::now() + limit;
        while self.is_alive() && Instant::now() < end {
            thread::sleep(Duration::from_millis(10));
        }
        !self.is_alive()
    }

    /// Shutdown: ask politely, then SIGKILL after the grace period.
    pub fn stop(&self) {
        if !self.is_alive() {
            return;
        }
        let quit = ipc::format_command("quit", None, None, None);
        if self.send(&quit).is_ok() && self.wait_dead(QUIT_WAIT) {
            return;
        }
        // SAFETY: plain kill(2) on the child we spawned.
        unsafe { libc::kill(self.pid as i32, libc::SIGKILL) };
        self.wait_dead(KILL_WAIT);
    }
}
