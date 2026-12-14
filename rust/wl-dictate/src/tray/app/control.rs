//! Effects of the core's decisions: perform [`Act`]s, talk to the worker,
//! start dictation (`DictationTrayApp` start/stop plumbing).

use std::time::Instant;

use wldictate_core::ipc;

use super::App;
use crate::tray::core::{Act, Mode};
use crate::tray::worker::Worker;
use crate::tray::{mic, toast};

impl App {
    pub fn perform(&mut self, acts: Vec<Act>) {
        for act in acts {
            match act {
                Act::Notify(t) => toast(&t),
                Act::Log(t) => self.log.write(&t),
                Act::Start { mode, hold } => self.start_dictation(mode, hold),
                Act::SendStop => {
                    let _ = self.send(&ipc::format_command("stop", None, None, None));
                }
                Act::SendQuit => {
                    if self
                        .send(&ipc::format_command("quit", None, None, None))
                        .is_err()
                    {
                        let acts = self.core.quit_failed();
                        self.perform(acts);
                    }
                }
                Act::Cue(kind) => crate::tray::spawn::play_cue(kind),
                Act::RestartAfter(d) => self.restart_at = Some(Instant::now() + d),
                Act::RestartNow => self.ensure_worker(),
                Act::Redraw => self.redraw(),
            }
        }
    }

    pub fn send(&self, line: &str) -> Result<(), String> {
        match &self.worker {
            Some(w) => w.send(line),
            None => Err("dictation worker is not running".into()),
        }
    }

    pub(super) fn prewarm(&mut self) {
        let stamp = crate::tray::timestamp();
        self.log
            .write(&format!("\n--- worker prewarm at {stamp} ---\n"));
        self.ensure_worker();
    }

    pub fn ensure_worker(&mut self) {
        if self.worker.as_ref().is_some_and(Worker::is_alive) {
            return;
        }
        self.serial += 1;
        match Worker::spawn(self.serial, self.tx.clone(), &self.log) {
            Ok(w) => {
                self.worker = Some(w);
                self.core.spawned(Instant::now());
            }
            Err(e) => self.log.write(&format!("worker restart failed: {e}\n")),
        }
    }

    pub(super) fn start_dictation(&mut self, mode: Mode, hold: bool) {
        if self.core.is_dictating() {
            return;
        }
        let (resolved, changed) = mic::resolve_start_device(&mut self.config);
        if changed {
            self.save_config();
        }
        let dev = match resolved {
            Ok(d) => d,
            Err(msg) => return toast(msg),
        };
        let stamp = crate::tray::timestamp();
        self.log.write(&format!(
            "\n--- dictation started ({}) at {stamp} (device {}: {}) ---\n",
            mode.as_str(),
            dev.idx,
            dev.name
        ));
        let was_ready = self.core.worker_ready;
        self.ensure_worker();
        let idx = dev.idx.to_string();
        let line = ipc::format_command("start", Some(&idx), Some(&dev.name), Some(mode.as_str()));
        if let Err(e) = self.send(&line) {
            return toast(&format!("Failed to start dictation: {e}"));
        }
        let acts = self
            .core
            .started(mode, hold, was_ready, dev.notice, Instant::now());
        self.perform(acts);
    }
}
