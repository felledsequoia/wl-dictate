//! The tray's right-click menu as plain data (`tray_menu.py`): built from a
//! [`MenuState`] snapshot, converted to ksni items by `item.rs`. Keeping it
//! data makes the layout unit-testable without D-Bus.

use wldictate_core::config::raw::Raw;

use super::core::Mode;
use super::schema::ENGINE_CHOICES;

pub const IDLE_UNLOAD_CHOICES: [(f64, &str); 6] = [
    (0.0, "Never"),
    (300.0, "After 5 minutes"),
    (900.0, "After 15 minutes"),
    (1800.0, "After 30 minutes"),
    (3600.0, "After 1 hour"),
    (7200.0, "After 2 hours"),
];
pub const TYPING_CHOICES: [(&str, &str); 3] = [
    ("correcting", "Live correcting"),
    ("settled", "Settled words"),
    ("commit", "Append only"),
];
pub const TOGGLES: [(&str, &str); 4] = [
    ("ui.osd", "Show dictating pill"),
    ("ui.sound_cues", "Start/stop sounds"),
    ("audio.persistent_capture", "Keep microphone open"),
    ("streaming.enabled", "Type while I talk"),
];

/// What a menu click asks the app to do.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Toggle(Mode),
    SetWake(bool),
    /// `apply_change(path, value)`.
    Apply(String, Raw),
    SetDevice(i32),
    ReloadDevices,
    OpenSettings,
    OpenWordFix,
    OpenLog,
    RestartService,
    /// Check for a new release, or install the one found.
    Update,
    Quit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    Item {
        label: String,
        icon: &'static str,
        enabled: bool,
        action: Option<Action>,
    },
    Check {
        label: String,
        icon: &'static str,
        checked: bool,
        on: Action,
        off: Action,
    },
    /// One radio group; `selected` None when no option matches.
    Radio {
        options: Vec<(String, Action)>,
        selected: Option<usize>,
    },
    Sub {
        label: String,
        icon: &'static str,
        items: Vec<Entry>,
    },
    Sep,
}

/// One input device row: index, name, default rate.
pub type Device = (i32, String, i64);

/// Everything the menu shows, copied out of the config and the core.
#[derive(Clone, Debug)]
pub struct MenuState {
    pub status: String,
    pub mode: Option<Mode>,
    pub contextual_enabled: bool,
    pub wake_phrase: String,
    pub wake_word: bool,
    pub engine: String,
    pub typing_mode: String,
    pub idle_unload_s: f64,
    pub toggles: [bool; 4],
    pub devices: Vec<Device>,
    pub input_device: Option<i32>,
    /// Update entry: label, clickable.
    pub update: (String, bool),
}

fn item(label: &str, icon: &'static str, action: Action) -> Entry {
    Entry::Item {
        label: label.into(),
        icon,
        enabled: true,
        action: Some(action),
    }
}

fn apply(path: &str, value: Raw) -> Action {
    Action::Apply(path.into(), value)
}

fn radio_str(path: &str, choices: &[(&str, &str)], current: &str) -> Entry {
    let options = choices
        .iter()
        .map(|(v, l)| ((*l).to_owned(), apply(path, Raw::str(v))));
    Entry::Radio {
        options: options.collect(),
        selected: choices.iter().position(|(v, _)| *v == current),
    }
}

fn quick(s: &MenuState) -> Vec<Entry> {
    let sub = |label: &str, e: Entry| Entry::Sub {
        label: label.into(),
        icon: "",
        items: vec![e],
    };
    let idle = IDLE_UNLOAD_CHOICES.iter();
    let idle_opts = idle.clone().map(|(v, l)| {
        (
            (*l).to_owned(),
            apply("model_idle_unload_s", Raw::Float(*v)),
        )
    });
    let mut out = vec![
        sub("Engine", radio_str("engine", &ENGINE_CHOICES, &s.engine)),
        sub(
            "Typing",
            radio_str("typing.mode", &TYPING_CHOICES, &s.typing_mode),
        ),
        sub(
            "Unload Model When Idle",
            Entry::Radio {
                options: idle_opts.collect(),
                selected: idle.clone().position(|(v, _)| *v == s.idle_unload_s),
            },
        ),
        Entry::Sep,
    ];
    for ((path, label), checked) in TOGGLES.iter().zip(s.toggles) {
        out.push(Entry::Check {
            label: (*label).into(),
            icon: "",
            checked,
            on: apply(path, Raw::Bool(true)),
            off: apply(path, Raw::Bool(false)),
        });
    }
    out
}

/// `reload_devices`: one radio row per input device, then "Reload Devices".
fn device_menu(s: &MenuState) -> Vec<Entry> {
    let note = |t: &str| Entry::Item {
        label: t.into(),
        icon: "",
        enabled: false,
        action: None,
    };
    if s.devices.is_empty() {
        return vec![note("No input devices found")];
    }
    let rows = s.devices.iter().map(|(idx, name, sr)| {
        let sr = if *sr > 0 { sr.to_string() } else { "??".into() };
        (format!("{idx}: {name} ({sr} Hz)"), Action::SetDevice(*idx))
    });
    vec![
        Entry::Radio {
            options: rows.collect(),
            selected: s.devices.iter().position(|d| Some(d.0) == s.input_device),
        },
        Entry::Sep,
        item("Reload Devices", "", Action::ReloadDevices),
    ]
}

/// The full menu (`TrayMenu._build` + `refresh`).
pub fn build(s: &MenuState) -> Vec<Entry> {
    let running = |m| s.mode == Some(m);
    let verb = |m, on: &str, off: &str| (if running(m) { off } else { on }).to_owned();
    let mut out = vec![
        Entry::Item {
            label: s.status.clone(),
            icon: "",
            enabled: false,
            action: None,
        },
        Entry::Sep,
        Entry::Item {
            label: verb(Mode::Standard, "Start Dictation", "Stop Dictation"),
            icon: "media-record",
            enabled: true,
            action: Some(Action::Toggle(Mode::Standard)),
        },
    ];
    if s.contextual_enabled {
        out.push(Entry::Item {
            label: verb(Mode::Contextual, "Start Contextual", "Stop Contextual"),
            icon: "accessories-text-editor",
            enabled: true,
            action: Some(Action::Toggle(Mode::Contextual)),
        });
    }
    out.push(Entry::Check {
        label: format!("Wake Word (\u{201c}{}\u{201d})", s.wake_phrase),
        icon: "audio-input-microphone-high",
        checked: s.wake_word,
        on: Action::SetWake(true),
        off: Action::SetWake(false),
    });
    out.push(Entry::Sep);
    out.push(Entry::Sub {
        label: "Quick Settings".into(),
        icon: "preferences-system",
        items: quick(s),
    });
    out.push(Entry::Sub {
        label: "Input Device".into(),
        icon: "audio-input-microphone",
        items: device_menu(s),
    });
    out.extend([
        Entry::Sep,
        item("Settings…", "configure", Action::OpenSettings),
        item("Add word fix…", "edit-find-replace", Action::OpenWordFix),
        item("Open Log", "text-x-generic", Action::OpenLog),
        item("Restart wl-dictate", "view-refresh", Action::RestartService),
        Entry::Item {
            label: s.update.0.clone(),
            icon: "system-software-update",
            enabled: s.update.1,
            action: Some(Action::Update),
        },
        Entry::Sep,
        item("Quit", "application-exit", Action::Quit),
    ]);
    out
}
#[cfg(test)]
mod tests;
