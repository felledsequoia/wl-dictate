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

fn label(mode: super::super::binds::HotkeyMode, key: &str) -> Option<KeyLabel> {
    Some(KeyLabel {
        mode,
        key: key.into(),
    })
}

#[test]
fn notices_name_the_configured_key() {
    use super::super::binds::HotkeyMode::{Hold, Toggle};
    let (mut c, now) = core();
    c.hints = [label(Toggle, "Ctrl+Alt+F"), label(Hold, "Pause")];
    // Toggle key: the ready notice says how to stop.
    c.started(Mode::Standard, false, true, None, now);
    let heard = c.on_event(&ev("listening"), now);
    assert_eq!(
        heard,
        [Act::Notify(
            "Dictation is ready. Speak now. Press Ctrl+Alt+F to stop.".into()
        )]
    );
    // Hold key, session started by holding it.
    c.stop();
    let acts = c.started(Mode::Contextual, true, false, None, now);
    assert!(acts.contains(&Act::Notify(
        "Warming up dictation… Release Pause to stop.".into()
    )));
    // Hold key but started from the tray menu: no key hint.
    c.stop();
    c.started(Mode::Contextual, false, true, None, now);
    let heard = c.on_event(&ev("listening"), now);
    assert_eq!(
        heard,
        [Act::Notify("Dictation is ready. Speak now.".into())]
    );
}
