use std::slice::from_ref;

use serde_json::json;
use wldictate_core::hotkey::KeySpec;

use super::hypr::{OWNED, Slot, bind_taken, classify, long_string, lua_bind, lua_unbind};
use super::*;

fn combo(s: &str) -> KeySpec {
    KeySpec::parse(s).unwrap()
}

fn bind(id: &'static str, key: &str, mode: HotkeyMode) -> Bind {
    Bind {
        id,
        trigger: combo(key),
        mode,
    }
}

#[test]
fn lua_bind_text_uses_a_long_bracket() {
    let t = lua_bind(
        "ctrl+alt+Tab",
        "/bin/x --hold-start",
        false,
        "wl-dictate: push-to-talk",
    );
    assert_eq!(
        t.unwrap(),
        "hl.bind(\"CTRL + ALT + Tab\", hl.dsp.exec_cmd([==[/bin/x --hold-start]==]), { description = \"wl-dictate: push-to-talk\" })"
    );
    let r = lua_bind("Pause", "x", true, "d").unwrap();
    assert!(r.contains("{ release = true, description = \"d\" }"));
    assert_eq!(
        lua_unbind("alt + CONTROL + f").unwrap(),
        "hl.unbind(\"CTRL + ALT + F\")"
    );
}

#[test]
fn lua_text_rejects_unsafe_input() {
    assert!(lua_bind("CTRL + F", "a]==]os.execute('x')--", false, "d").is_err());
    assert!(lua_bind("CTRL + F", "a\nb", false, "d").is_err());
    assert!(lua_bind("CTRL + F\"), os.exit() --", "x", false, "d").is_err());
    assert!(lua_unbind("F\"; boom").is_err());
    // A lone `]` or `]=]` inside is harmless in a level-2 bracket.
    assert_eq!(long_string("a]=]b]").unwrap(), "[==[a]=]b]]==]");
}

#[test]
fn bind_taken_tells_ours_from_others() {
    let binds = json!([
        {"key": "F", "modmask": 72, "release": false, "description": "screenshot", "arg": "105"},
        {"key": "F", "modmask": 12, "release": false, "description": "Toggle wl-dictate", "arg": "283"},
        {"key": "Tab", "modmask": 8, "release": false, "description": "Cycle", "arg": "274"},
        {"key": "Pause", "modmask": 0, "release": true, "description": "wl-dictate: push-to-talk", "arg": "9"},
        {"key": "d", "modmask": 12, "release": false, "description": "", "arg": "/x/wl-dictate-toggle --toggle-contextual"},
        {"key": "x", "modmask": 12, "release": true, "description": "other", "arg": "1"}
    ]);
    assert_eq!(classify(&binds, &combo("CTRL + ALT + F")), Slot::Theirs);
    assert_eq!(classify(&binds, &combo("ALT + Tab")), Slot::Taken);
    assert_eq!(classify(&binds, &combo("Pause")), Slot::Stale);
    assert_eq!(classify(&binds, &combo("ctrl + alt + D")), Slot::Theirs); // classic arg
    assert_eq!(classify(&binds, &combo("CTRL + ALT + G")), Slot::Free);
    assert_eq!(classify(&binds, &combo("SUPER + F")), Slot::Free); // other mask
    assert!(bind_taken(&binds, &combo("ALT + Tab")));
    assert!(!bind_taken(&binds, &combo("CTRL + ALT + F")));
    // A release bind of somebody else blocks the key as well.
    assert!(bind_taken(&binds, &combo("CTRL + ALT + X")));
}

#[test]
fn wanted_follows_the_config() {
    let w = wanted(
        ("CTRL + ALT + F", "toggle"),
        ("CTRL + ALT + D", "hold"),
        false,
    );
    assert_eq!(w, [bind("dictation", "CTRL + ALT + F", HotkeyMode::Toggle)]);
    let w = wanted(("Pause", "hold"), ("CTRL + ALT + D", "hold"), true);
    assert_eq!(
        w,
        [
            bind("dictation", "Pause", HotkeyMode::Hold),
            bind("contextual", "CTRL + ALT + D", HotkeyMode::Hold)
        ]
    );
    assert!(wanted(("", "toggle"), ("x + + y", "toggle"), true).is_empty());
    // The same key twice: the first keeps it.
    let w = wanted(
        ("alt + ctrl + f", "toggle"),
        ("CTRL + ALT + F", "toggle"),
        true,
    );
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].id, "dictation");
}

#[test]
fn diff_unbinds_old_and_binds_new() {
    let a = bind("dictation", "CTRL + ALT + F", HotkeyMode::Toggle);
    let b = bind("dictation", "Pause", HotkeyMode::Hold);
    let c = bind("contextual", "CTRL + ALT + D", HotkeyMode::Toggle);
    let both = [a.clone(), c.clone()];
    assert_eq!(
        diff(&both, &[b.clone(), c.clone()]),
        (vec![a.clone()], vec![b.clone()])
    );
    assert_eq!(diff(&[], from_ref(&a)), (vec![], vec![a.clone()]));
    assert_eq!(diff(from_ref(&a), &[]), (vec![a.clone()], vec![]));
    assert_eq!(diff(from_ref(&a), from_ref(&a)), (vec![], vec![]));
    // Same key, new mode: the old is removed first, then the new bound.
    let hold = bind("dictation", "CTRL + ALT + F", HotkeyMode::Hold);
    assert_eq!(diff(from_ref(&a), from_ref(&hold)), (vec![a], vec![hold]));
}

#[test]
fn binds_map_to_tray_verbs() {
    let hold = bind("dictation", "Pause", HotkeyMode::Hold);
    assert_eq!(hold.press().verb(), "hold-start");
    assert_eq!(hold.release().map(HotkeyAction::verb), Some("hold-stop"));
    let toggle = bind("dictation", "F", HotkeyMode::Toggle);
    assert_eq!((toggle.press().verb(), toggle.release()), ("toggle", None));
    let ctx = bind("contextual", "F", HotkeyMode::Toggle);
    assert_eq!(ctx.press().verb(), "toggle-contextual");
    let ctx_hold = bind("contextual", "F", HotkeyMode::Hold);
    assert_eq!(ctx_hold.press().verb(), "hold-start-contextual");
    for b in [hold, toggle, ctx, ctx_hold] {
        assert!(b.description().starts_with(OWNED));
    }
}

#[test]
fn unsupported_session_reports_why() {
    let mut u = Unsupported {
        reason: "Hotkeys need Hyprland for now".into(),
    };
    assert_eq!(
        u.apply(&[]),
        Err("Hotkeys need Hyprland for now".to_owned())
    );
    assert!(u.unsupported().is_some());
}
