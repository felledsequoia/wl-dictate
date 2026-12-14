//! Wording about hotkeys, always built from the configured binds so a
//! notice never promises a key the user has changed. [EDC]

use super::binds::{ApplyReport, Bind, HotkeyMode};

/// The key of one dictation mode, as shown in messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyLabel {
    pub mode: HotkeyMode,
    pub key: String,
}

/// The key text of `b`: what the desktop reported binding, else the config's.
fn key_text(b: &Bind, report: &ApplyReport) -> String {
    let shown = report.shown.iter().find(|(id, _)| *id == b.id);
    shown.map_or_else(|| b.trigger.display(), |(_, key)| key.clone())
}

/// Labels for `[standard, contextual]` dictation, from the active binds.
pub fn labels(binds: &[Bind], report: &ApplyReport) -> [Option<KeyLabel>; 2] {
    let find = |id: &str| {
        binds.iter().find(|b| b.id == id).map(|b| KeyLabel {
            mode: b.mode,
            key: key_text(b, report),
        })
    };
    [find("dictation"), find("contextual")]
}

/// How to stop, from the key that drives the session. `held`: the session
/// was started by holding that key. None when no hotkey applies (started
/// from the tray menu, or no key set).
pub fn stop_hint(label: Option<&KeyLabel>, held: bool) -> Option<String> {
    let label = label?;
    match (label.mode, held) {
        (HotkeyMode::Toggle, _) => Some(format!("Press {} to stop.", label.key)),
        (HotkeyMode::Hold, true) => Some(format!("Release {} to stop.", label.key)),
        (HotkeyMode::Hold, false) => None,
    }
}

/// `text` followed by the stop hint, when there is one.
pub fn with_hint(text: &str, hint: Option<String>) -> String {
    match hint {
        Some(h) => format!("{text} {h}"),
        None => text.to_owned(),
    }
}

fn phrase(b: &Bind, report: &ApplyReport) -> String {
    let key = key_text(b, report);
    match (b.id, b.mode) {
        ("contextual", HotkeyMode::Toggle) => format!("{key} toggles contextual dictation"),
        ("contextual", HotkeyMode::Hold) => format!("hold {key} for contextual dictation"),
        (_, HotkeyMode::Toggle) => format!("{key} toggles dictation"),
        (_, HotkeyMode::Hold) => format!("hold {key} to talk"),
    }
}

/// One line listing the active hotkeys (`prefix` is "Hotkeys" or
/// "Hotkeys updated"), and any key that could not be bound.
pub fn summary(prefix: &str, binds: &[Bind], report: &ApplyReport) -> String {
    let skipped = |b: &Bind| report.skipped.iter().any(|(id, _)| *id == b.id);
    let live: Vec<String> = binds
        .iter()
        .filter(|b| !skipped(b))
        .map(|b| phrase(b, report))
        .collect();
    let taken: Vec<String> = binds
        .iter()
        .filter(|b| skipped(b))
        .map(|b| format!("{} is unavailable", b.trigger.display()))
        .collect();
    let mut text = if live.is_empty() {
        "No hotkeys set: Settings > Hotkeys".to_owned()
    } else {
        format!("{prefix}: {}", live.join(" · "))
    };
    if !taken.is_empty() {
        text = format!("{text} ({}; pick another in Settings)", taken.join(", "));
    }
    text
}

#[cfg(test)]
mod tests {
    use wldictate_core::hotkey::KeySpec;

    use super::*;

    fn bind(id: &'static str, key: &str, mode: HotkeyMode) -> Bind {
        let trigger = KeySpec::parse(key).unwrap();
        Bind { id, trigger, mode }
    }

    #[test]
    fn stop_hint_follows_the_configured_key() {
        let toggle = KeyLabel {
            mode: HotkeyMode::Toggle,
            key: "Ctrl+Alt+F".into(),
        };
        let hold = KeyLabel {
            mode: HotkeyMode::Hold,
            key: "Pause".into(),
        };
        assert_eq!(
            stop_hint(Some(&toggle), false).unwrap(),
            "Press Ctrl+Alt+F to stop."
        );
        assert_eq!(
            stop_hint(Some(&hold), true).unwrap(),
            "Release Pause to stop."
        );
        assert_eq!(stop_hint(Some(&hold), false), None); // started from the menu
        assert_eq!(stop_hint(None, false), None);
        assert_eq!(
            with_hint(
                "Dictation is ready. Speak now.",
                stop_hint(Some(&hold), true)
            ),
            "Dictation is ready. Speak now. Release Pause to stop."
        );
        assert_eq!(
            with_hint("Warming up dictation…", None),
            "Warming up dictation…"
        );
    }

    #[test]
    fn labels_come_from_binds() {
        let b = [bind("contextual", "alt + F9", HotkeyMode::Hold)];
        let [std, ctx] = labels(&b, &ApplyReport::default());
        assert_eq!(std, None);
        assert_eq!(
            ctx,
            Some(KeyLabel {
                mode: HotkeyMode::Hold,
                key: "Alt+F9".into()
            })
        );
    }

    #[test]
    fn summary_lists_only_active_keys() {
        let ok = ApplyReport::default();
        let b = [
            bind("dictation", "CTRL + ALT + F", HotkeyMode::Toggle),
            bind("contextual", "Pause", HotkeyMode::Hold),
        ];
        assert_eq!(
            summary("Hotkeys", &b, &ok),
            "Hotkeys: Ctrl+Alt+F toggles dictation · hold Pause for contextual dictation"
        );
        let hold = [bind("dictation", "Pause", HotkeyMode::Hold)];
        assert_eq!(
            summary("Hotkeys updated", &hold, &ok),
            "Hotkeys updated: hold Pause to talk"
        );
        assert_eq!(
            summary("Hotkeys", &[], &ok),
            "No hotkeys set: Settings > Hotkeys"
        );
    }

    #[test]
    fn summary_says_when_a_key_was_skipped() {
        let b = [
            bind("dictation", "CTRL + ALT + F", HotkeyMode::Toggle),
            bind("contextual", "Pause", HotkeyMode::Hold),
        ];
        let report = ApplyReport {
            bound: vec!["dictation"],
            skipped: vec![("contextual", "key already bound".into())],
            ..ApplyReport::default()
        };
        assert_eq!(
            summary("Hotkeys", &b, &report),
            "Hotkeys: Ctrl+Alt+F toggles dictation (Pause is unavailable; pick another in Settings)"
        );
    }

    #[test]
    fn notices_show_the_key_the_desktop_bound() {
        let b = [bind("dictation", "CTRL + ALT + F", HotkeyMode::Toggle)];
        let report = ApplyReport {
            shown: vec![("dictation", "Ctrl+Shift+F".into())],
            ..ApplyReport::default()
        };
        assert_eq!(
            summary("Hotkeys", &b, &report),
            "Hotkeys: Ctrl+Shift+F toggles dictation"
        );
        let [std, _] = labels(&b, &report);
        assert_eq!(std.unwrap().key, "Ctrl+Shift+F");
    }
}
