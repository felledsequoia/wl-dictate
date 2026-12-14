//! The tray's pure state machine (`DictationTrayApp` minus Qt, I/O and
//! timers): what a worker event, a toggle verb or a worker exit means.
//! Methods return [`Act`]s; `app.rs` performs them. No clocks, sockets or
//! processes in here, so every rule is unit tested.

use std::time::{Duration, Instant};

use wldictate_core::ipc::Event;
use wldictate_core::wordfix_recent::{MAX_RECENT, RecentWords};

use super::backoff::Backoff;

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
            None if !was_ready => acts.push(Act::Notify("Warming up dictation…".into())),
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
        (mode == Mode::Contextual && !self.live.contextual_enabled)
            .then(|| vec![Act::Notify(CONTEXTUAL_OFF.into())])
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
                vec![Act::Notify("Dictation is ready. Speak now.".into())]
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
mod tests {
    use super::*;

    fn core() -> (Core, Instant) {
        let now = Instant::now();
        let live = Live {
            contextual_enabled: true,
            sound_cues: false,
            idle_stop_s: 0.0,
        };
        (Core::new(live, now), now)
    }

    fn ev(name: &str) -> Event {
        Event {
            ev: name.into(),
            text: None,
            msg: None,
        }
    }

    fn dictating(c: &mut Core, mode: Mode, now: Instant) {
        c.started(mode, false, true, None, now);
    }

    fn start(mode: Mode) -> Act {
        Act::Start { mode, hold: false }
    }

    #[test]
    fn toggle_starts_stops_and_switches() {
        let (mut c, now) = core();
        assert_eq!(c.toggle(Mode::Standard), vec![start(Mode::Standard)]);
        dictating(&mut c, Mode::Standard, now);
        let switch = c.toggle(Mode::Contextual);
        assert_eq!(switch.last(), Some(&start(Mode::Contextual)));
        assert!(switch.contains(&Act::SendStop));
        dictating(&mut c, Mode::Contextual, now);
        assert_eq!(c.toggle(Mode::Contextual)[0], Act::SendStop);
        assert!(!c.is_dictating());
    }

    #[test]
    fn contextual_off_is_refused() {
        let (mut c, _) = core();
        c.live.contextual_enabled = false;
        let refused = vec![Act::Notify(CONTEXTUAL_OFF.into())];
        assert_eq!(c.toggle(Mode::Contextual), refused);
        assert_eq!(c.hold_start(Mode::Contextual), refused);
    }

    #[test]
    fn hold_stop_only_ends_a_hold_session() {
        let (mut c, now) = core();
        c.started(Mode::Standard, false, true, None, now);
        assert!(c.hold_stop().is_empty());
        assert!(c.hold_start(Mode::Standard).is_empty());
        c.stop();
        c.started(Mode::Standard, true, true, None, now);
        assert!(c.hold_stop().contains(&Act::SendStop));
        assert!(!c.is_dictating());
    }

    #[test]
    fn listening_toast_once_per_session() {
        let (mut c, now) = core();
        assert!(c.on_event(&ev("listening"), now).is_empty());
        dictating(&mut c, Mode::Standard, now);
        assert_eq!(c.on_event(&ev("listening"), now).len(), 1);
        assert!(c.on_event(&ev("listening"), now).is_empty());
    }

    #[test]
    fn wake_starts_and_voice_stop_stops() {
        let (mut c, now) = core();
        assert_eq!(c.on_event(&ev("wake"), now), vec![start(Mode::Standard)]);
        dictating(&mut c, Mode::Standard, now);
        assert!(c.on_event(&ev("wake"), now).is_empty());
        assert!(c.on_event(&ev("voice_stop"), now).contains(&Act::SendStop));
    }

    #[test]
    fn commit_feeds_recent_words() {
        let (mut c, now) = core();
        let text = Some("hello wibble".to_string());
        c.on_event(
            &Event {
                ev: "commit".into(),
                text,
                msg: None,
            },
            now,
        );
        assert!(c.recent.words().contains(&"wibble".to_string()));
    }

    #[test]
    fn error_event_is_logged() {
        let (mut c, now) = core();
        let e = Event {
            ev: "error".into(),
            text: None,
            msg: Some("boom".into()),
        };
        assert_eq!(
            c.on_event(&e, now),
            vec![Act::Log("worker error: boom\n".into())]
        );
    }

    #[test]
    fn idle_auto_stop() {
        let (mut c, now) = core();
        c.live.idle_stop_s = 10.0;
        dictating(&mut c, Mode::Standard, now);
        assert!(c.tick(now + Duration::from_secs(5)).is_empty());
        let acts = c.tick(now + Duration::from_secs(11));
        assert!(acts.contains(&Act::Notify("Dictation auto-stopped (idle)".into())));
        assert!(!c.is_dictating());
    }

    #[test]
    fn crash_restarts_with_doubling_backoff_and_ready_resets() {
        let (mut c, now) = core();
        let delay = |acts: &[Act]| {
            acts.iter().find_map(|a| match a {
                Act::RestartAfter(d) => Some(d.as_secs()),
                _ => None,
            })
        };
        let a = c.on_exit(1, now);
        assert_eq!(delay(&a), Some(1));
        assert!(a.iter().any(|x| matches!(x, Act::Notify(_))));
        assert!(c.restart_due());
        assert_eq!(delay(&c.on_exit(1, now)), Some(2));
        c.restart_due();
        c.on_event(&ev("ready"), now);
        assert_eq!(delay(&c.on_exit(0, now)), Some(1));
    }

    #[test]
    fn clean_exit_is_quiet_and_pending_restart_is_not_doubled() {
        let (mut c, now) = core();
        let a = c.on_exit(0, now);
        assert!(!a.iter().any(|x| matches!(x, Act::Notify(_))));
        let b = c.on_exit(0, now);
        assert!(!b.iter().any(|x| matches!(x, Act::RestartAfter(_))));
    }

    #[test]
    fn dictating_when_worker_dies_notifies() {
        let (mut c, now) = core();
        dictating(&mut c, Mode::Standard, now);
        let acts = c.on_exit(0, now);
        let toast = "Dictation worker died (code 0); restarting…";
        assert!(acts.contains(&Act::Notify(toast.into())));
        assert!(!c.is_dictating());
    }

    #[test]
    fn settings_restart_skips_backoff_and_announces_ready() {
        let (mut c, now) = core();
        let acts = c.restart_for_settings(true);
        assert!(acts.contains(&Act::SendQuit));
        assert_eq!(c.on_exit(0, now)[1], Act::RestartNow);
        let ready = c.on_event(&ev("ready"), now);
        let toast = "Settings applied. Dictation is ready.";
        assert!(ready.contains(&Act::Notify(toast.into())));
        assert_eq!(c.restart_for_settings(false), vec![Act::RestartNow]);
    }

    #[test]
    fn shutting_down_never_restarts() {
        let (mut c, now) = core();
        c.shutting_down = true;
        assert!(c.on_exit(1, now).is_empty());
        assert!(!c.restart_due());
    }

    #[test]
    fn status_line() {
        let (mut c, now) = core();
        assert_eq!(c.status_text(false, "hey"), "wl-dictate: starting");
        c.on_event(&ev("ready"), now);
        assert_eq!(c.status_text(false, "hey"), "wl-dictate: idle");
        assert_eq!(
            c.status_text(true, "hey dictate"),
            "wl-dictate: say “hey dictate”"
        );
        dictating(&mut c, Mode::Contextual, now);
        assert_eq!(
            c.status_text(true, "x"),
            "wl-dictate: dictating (contextual)"
        );
    }
}
