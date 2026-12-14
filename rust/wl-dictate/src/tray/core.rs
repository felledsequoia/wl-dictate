//! The tray's pure state machine (`DictationTrayApp` minus Qt, I/O and
//! timers): what a worker event, a toggle verb or a worker exit means.
//! Methods return [`Act`]s; `app.rs` performs them. No clocks, sockets or
//! processes in here, so every rule is unit tested.

use std::time::{Duration, Instant};

use wldictate_core::ipc::Event;
use wldictate_core::wordfix_recent::{MAX_RECENT, RecentWords};

use super::backoff::Backoff;
use super::notices::{KeyLabel, stop_hint, with_hint};

/// Toast when contextual dictation is switched off in the config.
pub const CONTEXTUAL_OFF: &str = "Contextual dictation is disabled (contextual.enabled)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Standard,
    Contextual,
}

impl Mode {
    /// The wire name (`ipc.VALID_MODES`).
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Standard => "standard",
            Mode::Contextual => "contextual",
        }
    }
}

/// A side effect the app must perform, in order.
#[derive(Debug, PartialEq, Eq)]
pub enum Act {
    Notify(String),
    /// Text for `worker.log`.
    Log(String),
    /// Resolve the device, tell the worker `start`, then call `started`.
    Start {
        mode: Mode,
        hold: bool,
    },
    SendStop,
    SendQuit,
    /// `ui.sound_cues`: "start" or "stop".
    Cue(&'static str),
    /// Spawn the worker if none runs, after this delay.
    RestartAfter(Duration),
    /// Spawn the worker if none runs, now.
    RestartNow,
    /// Icon, tooltip, menu and pill need a refresh.
    Redraw,
}

/// Config values the rules read (kept in sync by the app).
#[derive(Clone, Copy, Debug)]
pub struct Live {
    pub contextual_enabled: bool,
    pub sound_cues: bool,
    pub idle_stop_s: f64,
}

pub struct Core {
    pub live: Live,
    pub worker_ready: bool,
    pub active_mode: Option<Mode>,
    pub recent: RecentWords,
    pub shutting_down: bool,
    /// The configured key per mode (standard, contextual), for the "how to
    /// stop" part of the notices.
    pub hints: [Option<KeyLabel>; 2],
    hold_session: bool,
    listening_notified: bool,
    settings_restart: bool,
    announce_ready: bool,
    restart_pending: bool,
    last_activity: Instant,
    spawned_at: Instant,
    backoff: Backoff,
}

impl Core {
    pub fn new(live: Live, now: Instant) -> Self {
        Self {
            live,
            worker_ready: false,
            active_mode: None,
            recent: RecentWords::new(MAX_RECENT),
            shutting_down: false,
            hints: [None, None],
            hold_session: false,
            listening_notified: false,
            settings_restart: false,
            announce_ready: false,
            restart_pending: false,
            last_activity: now,
            spawned_at: now,
            backoff: Backoff::default(),
        }
    }

    /// How to stop a session of `mode`, from the configured key.
    fn stop_hint(&self, mode: Mode) -> Option<String> {
        let label = self.hints[mode as usize].as_ref();
        stop_hint(label, self.hold_session)
    }

    pub fn is_dictating(&self) -> bool {
        self.active_mode.is_some()
    }

    /// A worker process was spawned.
    pub fn spawned(&mut self, now: Instant) {
        self.worker_ready = false;
        self.spawned_at = now;
    }

    /// `start_dictation` succeeded: the worker got `start`.
    pub fn started(
        &mut self,
        mode: Mode,
        hold: bool,
        was_ready: bool,
        notice: Option<&str>,
        now: Instant,
    ) -> Vec<Act> {
        self.listening_notified = false;
        self.active_mode = Some(mode);
        self.hold_session = hold;
        self.last_activity = now;
        let mut acts = vec![Act::Redraw];
        if self.live.sound_cues {
            acts.push(Act::Cue("start"));
        }
        match notice {
            Some(n) => acts.push(Act::Notify(n.to_owned())),
            None if !was_ready => {
                acts.push(Act::Notify(with_hint(
                    "Warming up dictation…",
                    self.stop_hint(mode),
                )));
            }
            None => {}
        }
        acts
    }

    /// `stop_dictation`: no-op unless dictating.
    pub fn stop(&mut self) -> Vec<Act> {
        if !self.is_dictating() {
            return vec![];
        }
        self.active_mode = None;
        self.hold_session = false;
        self.listening_notified = false;
        let mut acts = vec![Act::SendStop, Act::Redraw];
        if !self.shutting_down {
            if self.live.sound_cues {
                acts.push(Act::Cue("stop"));
            }
            acts.push(Act::Notify("Dictation stopped".into()));
        }
        acts
    }

    fn gate(&self, mode: Mode) -> Option<Vec<Act>> {
        (mode == Mode::Contextual && !self.live.contextual_enabled).then(|| {
            let text = if crate::experimental::contextual() {
                CONTEXTUAL_OFF
            } else {
                crate::experimental::UNAVAILABLE
            };
            vec![Act::Notify(text.into())]
        })
    }

    /// Toggle verb: stop if this mode runs, switch if the other does.
    pub fn toggle(&mut self, mode: Mode) -> Vec<Act> {
        if let Some(refused) = self.gate(mode) {
            return refused;
        }
        if self.active_mode == Some(mode) {
            return self.stop();
        }
        let mut acts = self.stop();
        acts.push(Act::Start { mode, hold: false });
        acts
    }

    /// Push-to-talk press: no-op if already in this mode.
    pub fn hold_start(&mut self, mode: Mode) -> Vec<Act> {
        if let Some(refused) = self.gate(mode) {
            return refused;
        }
        if self.active_mode == Some(mode) {
            return vec![];
        }
        let mut acts = self.stop();
        acts.push(Act::Start { mode, hold: true });
        acts
    }

    /// Push-to-talk release: only ends a session the press started.
    pub fn hold_stop(&mut self) -> Vec<Act> {
        if !self.hold_session {
            return vec![];
        }
        self.hold_session = false;
        self.stop()
    }

    /// One worker event.
    pub fn on_event(&mut self, ev: &Event, now: Instant) -> Vec<Act> {
        match ev.ev.as_str() {
            "ready" => {
                self.worker_ready = true;
                self.backoff.reset();
                let mut acts = vec![Act::Redraw];
                if std::mem::take(&mut self.announce_ready) {
                    acts.push(Act::Notify("Settings applied. Dictation is ready.".into()));
                }
                acts
            }
            "listening" if self.is_dictating() && !self.listening_notified => {
                self.listening_notified = true;
                let hint = self.active_mode.and_then(|m| self.stop_hint(m));
                vec![Act::Notify(with_hint(
                    "Dictation is ready. Speak now.",
                    hint,
                ))]
            }
            "wake" if !self.is_dictating() => {
                vec![Act::Start {
                    mode: Mode::Standard,
                    hold: false,
                }]
            }
            "voice_stop" => self.stop(),
            "error" => {
                let msg = ev.msg.as_deref().unwrap_or("None");
                vec![Act::Log(format!("worker error: {msg}\n"))]
            }
            "commit" => {
                self.last_activity = now;
                // PopEmpty only for a negative limit; the limit is a constant.
                let _ = self.recent.add_text(ev.text.as_deref().unwrap_or(""));
                vec![]
            }
            _ => vec![], // stopped, log, repeats: informational
        }
    }

    /// Idle auto-stop (mic privacy): no committed speech for `idle_stop_s`.
    pub fn tick(&mut self, now: Instant) -> Vec<Act> {
        let idle = self.live.idle_stop_s;
        let quiet = now
            .saturating_duration_since(self.last_activity)
            .as_secs_f64();
        if self.is_dictating() && idle > 0.0 && quiet > idle {
            let mut acts = self.stop();
            acts.push(Act::Notify("Dictation auto-stopped (idle)".into()));
            return acts;
        }
        vec![]
    }

    /// The worker process ended (`-15` is our own terminate).
    pub fn on_exit(&mut self, code: i32, now: Instant) -> Vec<Act> {
        self.worker_ready = false;
        if self.shutting_down {
            return vec![];
        }
        if std::mem::take(&mut self.settings_restart) {
            let line = "worker restarting to apply settings\n".to_owned();
            return vec![Act::Log(line), Act::RestartNow];
        }
        let was_dictating = self.is_dictating();
        let mut acts = Vec::new();
        if was_dictating {
            self.active_mode = None;
            acts.push(Act::Redraw);
        }
        let uptime = now.saturating_duration_since(self.spawned_at);
        let delay = self.backoff.next_delay(uptime);
        acts.push(Act::Log(format!(
            "worker exited (code {code}); restarting in {:.0}s\n",
            delay.as_secs_f64()
        )));
        if was_dictating || ![0, -15].contains(&code) {
            let toast = format!("Dictation worker died (code {code}); restarting…");
            acts.push(Act::Notify(toast));
        }
        if !self.restart_pending {
            self.restart_pending = true;
            acts.push(Act::RestartAfter(delay));
        }
        acts
    }

    /// The scheduled respawn is due: true when the worker should start.
    pub fn restart_due(&mut self) -> bool {
        self.restart_pending = false;
        !self.shutting_down
    }

    /// `_restart_worker_for_settings`: stop, then quit the worker so the
    /// new settings load; respawn without backoff once it exits.
    pub fn restart_for_settings(&mut self, worker_alive: bool) -> Vec<Act> {
        let mut acts = self.stop();
        if !worker_alive {
            acts.push(Act::RestartNow);
            return acts;
        }
        self.settings_restart = true;
        self.announce_ready = true;
        let toast = "Applying settings. The dictation engine is restarting.";
        acts.push(Act::Notify(toast.into()));
        acts.push(Act::SendQuit);
        acts
    }

    /// The `quit` command could not be sent: respawn the dead worker.
    pub fn quit_failed(&mut self) -> Vec<Act> {
        self.settings_restart = false;
        vec![Act::RestartNow]
    }

    /// Menu status line.
    pub fn status_text(&self, wake_word: bool, phrase: &str) -> String {
        if !self.worker_ready {
            return "wl-dictate: starting".into();
        }
        match self.active_mode {
            Some(Mode::Contextual) => "wl-dictate: dictating (contextual)".into(),
            Some(Mode::Standard) => "wl-dictate: dictating".into(),
            None if wake_word => format!("wl-dictate: say \u{201c}{phrase}\u{201d}"),
            None => "wl-dictate: idle".into(),
        }
    }
}
#[cfg(test)]
mod tests;
