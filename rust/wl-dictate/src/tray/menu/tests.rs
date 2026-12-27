use super::*;

fn state() -> MenuState {
    MenuState {
        status: "wl-dictate: idle".into(),
        mode: None,
        contextual_enabled: false,
        wake_phrase: "hey dictate".into(),
        wake_word: false,
        engine: "whisper".into(),
        typing_mode: "commit".into(),
        idle_unload_s: 900.0,
        toggles: [true, false, true, false],
        devices: vec![(2, "Mic".into(), 48000), (5, "Pad".into(), 0)],
        input_device: Some(5),
        update: ("Check for Updates".into(), true),
    }
}

fn labels(entries: &[Entry]) -> Vec<String> {
    entries
        .iter()
        .map(|e| match e {
            Entry::Item { label, .. } | Entry::Check { label, .. } | Entry::Sub { label, .. } => {
                label.clone()
            }
            Entry::Radio { .. } => "<radio>".into(),
            Entry::Sep => "---".into(),
        })
        .collect()
}

#[test]
fn top_level_layout_matches_the_python_menu() {
    let got = labels(&build(&state()));
    let want = [
        "wl-dictate: idle",
        "---",
        "Start Dictation",
        "Wake Word (“hey dictate”)",
        "---",
        "Quick Settings",
        "Input Device",
        "---",
        "Settings…",
        "Add word fix…",
        "Open Log",
        "Restart wl-dictate",
        "Check for Updates",
        "---",
        "Quit",
    ];
    assert_eq!(got, want);
}

#[test]
fn contextual_entry_and_stop_labels_follow_state() {
    let mut s = state();
    s.contextual_enabled = true;
    s.mode = Some(Mode::Contextual);
    let got = labels(&build(&s));
    assert_eq!(&got[2..4], ["Start Dictation", "Stop Contextual"]);
    s.mode = Some(Mode::Standard);
    assert_eq!(labels(&build(&s))[2], "Stop Dictation");
}

#[test]
fn quick_settings_radios_select_the_current_value() {
    let menu = build(&state());
    let Entry::Sub { items, .. } = &menu[5] else {
        panic!("quick settings")
    };
    let sel = |i: usize| match &items[i] {
        Entry::Sub { items, .. } => match &items[0] {
            Entry::Radio { selected, .. } => *selected,
            _ => panic!("radio"),
        },
        _ => panic!("sub"),
    };
    // typing "commit" is the third choice (after correcting, settled).
    assert_eq!((sel(0), sel(1), sel(2)), (Some(1), Some(2), Some(2)));
    let checks: Vec<bool> = items
        .iter()
        .filter_map(|e| {
            if let Entry::Check { checked, .. } = e {
                Some(*checked)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(checks, [true, false, true, false]);
}

#[test]
fn device_rows_show_index_name_and_rate() {
    let menu = build(&state());
    let Entry::Sub { items, .. } = &menu[6] else {
        panic!("devices")
    };
    let Entry::Radio { options, selected } = &items[0] else {
        panic!("radio")
    };
    assert_eq!(options[0].0, "2: Mic (48000 Hz)");
    assert_eq!(options[1].0, "5: Pad (?? Hz)");
    assert_eq!(*selected, Some(1));
    assert_eq!(options[1].1, Action::SetDevice(5));
    let mut s = state();
    s.devices.clear();
    let Entry::Sub { items, .. } = &build(&s)[6] else {
        panic!("devices")
    };
    assert_eq!(labels(items), ["No input devices found"]);
}

#[test]
fn check_items_carry_both_directions() {
    let menu = build(&state());
    let Entry::Sub { items, .. } = &menu[5] else {
        panic!("quick")
    };
    let Entry::Check { on, off, .. } = &items[4] else {
        panic!("check")
    };
    assert_eq!(*on, Action::Apply("ui.osd".into(), Raw::Bool(true)));
    assert_eq!(*off, Action::Apply("ui.osd".into(), Raw::Bool(false)));
}
