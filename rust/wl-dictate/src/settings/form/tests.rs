use std::path::PathBuf;

use wldictate_core::config::defaults;
use wldictate_io::config_file::{load_from, save_to};

use super::*;

const IN: &str = include_str!("../../../tests/fixtures/config_roundtrip_in.json");
const OUT: &str = include_str!("../../../tests/fixtures/config_roundtrip_out.json");

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wld-form-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("config.json")
}

fn files() -> Files {
    Files {
        config: "/c/config.json".into(),
        log: "/s/worker.log".into(),
    }
}

fn form_from(path: &std::path::Path) -> Form {
    let dynamic = Dynamic {
        devices: vec!["Mic A".into(), "Mic B".into()],
        gpus: vec![("0000:0a:00.0".into(), "GPU 0: Test (0a:00.0)".into())],
    };
    Form::new(
        load_from(path, &[]).config,
        defaults::config(),
        &dynamic,
        files(),
    )
}

fn id(form: &Form, path: &str) -> i32 {
    form.fields.iter().position(|f| f.s.path == path).unwrap() as i32
}

#[test]
fn load_then_save_is_byte_identical_to_python() {
    let path = tmp("bytes");
    std::fs::write(&path, IN).unwrap();
    let loaded = load_from(&path, &[]);
    save_to(&path, &loaded.config).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), OUT);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn no_edits_means_no_changes_and_no_write() {
    for text in [IN, "{}"] {
        let path = tmp("noedit");
        std::fs::write(&path, text).unwrap();
        let mut form = form_from(&path);
        assert_eq!(form.status(), (NO_CHANGES.into(), false));
        assert!(changed_paths(&form.original, &form.current()).is_empty());
        assert_eq!(form.save(&path), SaveResult::NothingToSave);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
fn one_edit_changes_only_that_line() {
    let path = tmp("edit");
    std::fs::write(&path, IN).unwrap();
    let mut form = form_from(&path);
    let osd = id(&form, "ui.sound_cues");
    form.toggled(osd, true);
    let (text, can_save) = form.status();
    assert!(can_save);
    assert_eq!(text, "1 unsaved change(s). Applied instantly.");
    let SaveResult::Saved(saved) = form.save(&path) else {
        panic!("not saved");
    };
    assert_eq!(saved.changed, ["ui.sound_cues"]);
    let want = OUT.replace("\"sound_cues\": false", "\"sound_cues\": true");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), want);
    assert!(!form.status().1);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn engine_change_needs_restart_and_invalid_input_blocks_save() {
    let path = tmp("restart");
    std::fs::write(&path, "{}").unwrap();
    let mut form = form_from(&path);
    let engine = id(&form, "engine");
    let cloud = form.fields[engine as usize]
        .choices
        .iter()
        .position(|(v, _)| v.as_deref() == Some("cloud"))
        .unwrap();
    assert_eq!(form.chosen(engine, cloud as i32), Effect::None);
    assert!(form.status().0.contains("restarts the dictation engine"));
    // A phrase the validator rejects must block the save with its warning.
    let phrase = id(&form, "hands_free.wake_phrase");
    form.text_edited(phrase, "  ");
    let SaveResult::Failed(msg) = form.save(&path) else {
        panic!("saved an invalid phrase");
    };
    assert!(msg.starts_with("Not saved: "), "{msg}");
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn reset_page_restores_defaults_but_not_the_microphone() {
    let path = tmp("reset");
    std::fs::write(&path, IN).unwrap();
    let mut form = form_from(&path);
    form.reset_page(0); // General
    let cur = form.current();
    assert_eq!(get_path(&cur, "engine"), Some(&Raw::str("parakeet")));
    assert_eq!(get_path(&cur, "model"), Some(&Raw::str("large-v3-turbo")));
    assert_eq!(
        get_path(&cur, "input_device_name"),
        Some(&Raw::str("Blue Yeti – Mono"))
    );
    // Another page is untouched.
    assert_eq!(get_path(&cur, "vad.min_silence_ms"), Some(&Raw::Int(1200)));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn device_picker_keeps_an_unplugged_saved_mic() {
    let path = tmp("device");
    std::fs::write(&path, IN).unwrap();
    let mut form = form_from(&path);
    let view = form.view(0);
    let device = view
        .groups
        .iter()
        .flat_map(|g| &g.rows)
        .find(|r| r.label == "Input device")
        .unwrap();
    assert_eq!(
        device.choices,
        ["System default", "Mic A", "Mic B", "Blue Yeti – Mono"]
    );
    assert_eq!(device.index, 3);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn contextual_page_edits_and_adds_endpoints() {
    let path = tmp("profiles");
    std::fs::write(&path, IN).unwrap();
    let mut form = form_from(&path);
    let n = form.fields.len() as i32;
    let page = pages().position(|p| p.key == "contextual").unwrap();
    let view = form.view(page);
    let card = view.groups.last().unwrap();
    assert_eq!(card.title, "LLM endpoints");
    let picker = card.rows.iter().find(|r| r.kind == "pickeradd").unwrap();
    assert_eq!(picker.id, n + X_PICKER as i32);
    assert_eq!(
        picker.choices,
        ["local", "openrouter", "local35", "anthropic", "mine"]
    );
    assert_eq!(picker.index, 4);
    let model = card.rows.iter().find(|r| r.label == "Model").unwrap();
    assert_eq!(model.text, "claude-haiku-4-5");
    form.text_edited(model.id, " claude-sonnet-4-5 ");
    assert_eq!(form.pressed(picker.id + 1), Effect::AskName);
    assert_eq!(form.add_profile("  "), Effect::None);
    assert_eq!(form.add_profile("mine"), Effect::None); // taken
    assert_eq!(form.add_profile(" extra "), Effect::Rebuild);
    let paths = changed_paths(&form.original, &form.current());
    assert!(paths.contains(&"contextual.profiles.mine.model".to_owned()));
    assert!(
        paths
            .iter()
            .any(|p| p.starts_with("contextual.profiles.extra"))
    );
    let SaveResult::Saved(_) = form.save(&path) else {
        panic!("not saved");
    };
    let got = load_from(&path, &[]).config;
    let profiles = get_path(&got, "contextual.profiles").unwrap();
    let Raw::Map(m) = profiles else { panic!() };
    assert_eq!(m.len(), 6);
    assert_eq!(
        get_path(&got, "contextual.profiles.mine.model"),
        Some(&Raw::str("claude-sonnet-4-5"))
    );
    // The new endpoint is offered by the "LLM endpoint" choice.
    let view = form.view(page);
    let endpoint = view
        .groups
        .iter()
        .flat_map(|g| &g.rows)
        .find(|r| r.label == "LLM endpoint")
        .unwrap();
    assert_eq!(endpoint.choices.len(), 6);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn cloud_key_goes_to_a_private_file_not_the_config() {
    let path = tmp("key");
    std::fs::write(&path, "{}").unwrap();
    let key_path = path.with_file_name("provider.key");
    let mut form = form_from(&path);
    let n = form.fields.len() as i32;
    form.text_edited(id(&form, "cloud.api_key_file"), key_path.to_str().unwrap());
    assert_eq!(form.pressed(n + X_STORE as i32), Effect::Rebuild);
    assert_eq!(form.key_note, KEY_HINT);
    form.text_edited(n + X_KEY as i32, "  sk-test  ");
    assert_eq!(form.pressed(n + X_STORE as i32), Effect::Rebuild);
    assert!(
        form.key_note.ends_with("Restart applies it."),
        "{}",
        form.key_note
    );
    assert_eq!(std::fs::read_to_string(&key_path).unwrap(), "sk-test\n");
    assert!(form.key_input.is_empty());
    let SaveResult::Saved(_) = form.save(&path) else {
        panic!("path edit not saved");
    };
    assert!(!std::fs::read_to_string(&path).unwrap().contains("sk-test"));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn every_page_renders_rows_with_unique_ids() {
    let path = tmp("render");
    std::fs::write(&path, "{}").unwrap();
    let mut form = form_from(&path);
    let mut ids = Vec::new();
    for page in 0..=pages().count() {
        let view = form.view(page);
        assert!(!view.title.is_empty() && !view.groups.is_empty());
        ids.extend(
            view.groups
                .iter()
                .flat_map(|g| &g.rows)
                .filter(|r| r.kind != "note")
                .map(|r| r.id),
        );
    }
    let n = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), n);
    let nav = form.nav();
    assert_eq!(nav.last().unwrap(), "About");
    assert_eq!(nav.len(), pages().count() + 1);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn words_file_buttons_open_browse_reset_and_save() {
    let path = tmp("words");
    std::fs::write(&path, "{}").unwrap();
    let dir = path.parent().unwrap().to_owned();
    let mut form = form_from(&path);
    let n = form.fields.len() as i32;
    let setting = |form: &Form| get_path(&form.current(), "lexicon.mined_path").cloned();
    assert_eq!(setting(&form), Some(Raw::str("")));

    // Open creates the (default or chosen) file, empty, and opens it.
    let mine = dir.join("deep/mine.txt");
    assert_eq!(
        form.words_file_picked(mine.to_str().unwrap()),
        Effect::Rebuild
    );
    assert_eq!(setting(&form), Some(Raw::str(mine.to_str().unwrap())));
    assert_eq!(
        get_path(&form.current(), "lexicon.use_mined"),
        Some(&Raw::Bool(true))
    );
    assert!(!mine.exists());
    let open = form.pressed(n + X_LEX_OPEN as i32);
    assert_eq!(open, Effect::Open(mine.display().to_string()));
    assert_eq!(std::fs::read_to_string(&mine).unwrap(), "");

    // Browse starts in the file's folder; the row shows the path and count.
    assert_eq!(
        form.pressed(n + X_LEX_BROWSE as i32),
        Effect::Browse(mine.parent().unwrap().display().to_string())
    );
    std::fs::write(&mine, "alpha\nbeta\n").unwrap();
    let view = form.view(2);
    let row = view.groups[0]
        .rows
        .iter()
        .find(|r| r.kind == "file")
        .unwrap();
    assert_eq!(row.id, n + X_LEX_OPEN as i32);
    assert_eq!(row.help, format!("{}\n2 words", mine.display()));

    // It is saved, and Reset goes back to the default.
    let SaveResult::Saved(saved) = form.save(&path) else {
        panic!("not saved");
    };
    assert_eq!(saved.changed, ["lexicon.mined_path"]);
    assert!(!saved.restart); // live: no worker restart
    assert_eq!(form.pressed(n + X_LEX_RESET as i32), Effect::Rebuild);
    assert_eq!(setting(&form), Some(Raw::str("")));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn hotkey_rows_capture_clear_and_validate() {
    let path = tmp("hotkeys");
    std::fs::write(&path, "{}").unwrap();
    let mut form = form_from(&path);
    let key = id(&form, "hotkeys.dictation");
    assert_eq!(form.fields[key as usize].text(), "CTRL + ALT + F");
    assert_eq!(form.pressed(key), Effect::CaptureKey(key as usize));
    assert_eq!(form.hotkey_captured(key as usize, "Pause"), Effect::Rebuild);
    let mode = id(&form, "hotkeys.dictation_mode");
    assert_eq!(form.chosen(mode, 1), Effect::None); // Hold to talk
    let ctx = id(&form, "hotkeys.contextual");
    assert_eq!(form.chosen(ctx, 0), Effect::Rebuild); // Clear
    assert_eq!(form.fields[ctx as usize].text(), "");
    let SaveResult::Saved(saved) = form.save(&path) else {
        panic!("not saved");
    };
    assert_eq!(
        saved.changed,
        [
            "hotkeys.contextual",
            "hotkeys.dictation",
            "hotkeys.dictation_mode"
        ]
    );
    assert!(!saved.restart); // live: no worker restart
    let text = std::fs::read_to_string(&path).unwrap();
    for want in [
        "\"dictation\": \"Pause\"",
        "\"dictation_mode\": \"hold\"",
        "\"contextual\": \"\"",
    ] {
        assert!(text.contains(want), "{want}: {text}");
    }
    // Typed text that is not a combo blocks the save with the warning.
    form.text_edited(key, "CTRL + + x");
    let SaveResult::Failed(msg) = form.save(&path) else {
        panic!("saved a bad combo");
    };
    assert!(msg.contains("invalid hotkeys.dictation"), "{msg}");
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn contextual_is_hidden_unless_unlocked() {
    crate::experimental::test_force::set(false);
    let path = tmp("locked");
    let mut form = form_from(&path);
    let nav = form.nav();
    assert!(!nav.iter().any(|t| t == "Contextual"), "{nav:?}");
    let all: Vec<&str> = pages().map(|p| p.title).collect();
    for (shown, title) in nav.iter().enumerate().take(nav.len() - 1) {
        let view = form.view(shown);
        assert_eq!(&view.title, title, "page {shown} of {all:?}");
        let text = format!("{:?}", view.groups);
        assert!(
            !text.contains("Contextual dictation key"),
            "{title}: {text}"
        );
    }
    // The Whisper vocabulary stays editable on the Typing page.
    let typing = nav.iter().position(|t| t == "Typing").unwrap();
    assert!(format!("{:?}", form.view(typing).groups).contains("Vocabulary"));
    crate::experimental::test_force::set(true);
    assert!(form.nav().iter().any(|t| t == "Contextual"));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn about_links_press_open_the_exact_urls() {
    let path = tmp("links");
    std::fs::write(&path, "{}").unwrap();
    let mut form = form_from(&path);
    let n = form.fields.len() as i32;
    let urls = [
        "https://ixud.org/",
        "https://x.com/felledsequoia",
        "https://github.com/felledsequoia",
    ];
    for (i, url) in urls.iter().enumerate() {
        let effect = form.pressed(n + X_LINKS as i32 + i as i32);
        assert_eq!(effect, Effect::Open((*url).to_owned()));
    }
    assert_eq!(form.pressed(n + X_LINKS as i32 + 3), Effect::None);
    let about = form.view(form.page_start.len());
    let author = &about.groups[1];
    assert_eq!(author.rows[0].kind, "links");
    assert_eq!(author.rows[0].id, n + X_LINKS as i32);
    assert!(author.rows[1].label.ends_with("by felledsequoia"));
}
