use wldictate_core::hotkey::KeySpec;

use super::*;
use crate::tray::binds::HotkeyMode;

fn bind(id: &'static str, key: &str, mode: HotkeyMode) -> Bind {
    let trigger = KeySpec::parse(key).unwrap();
    Bind { id, trigger, mode }
}

fn verb(m: Option<Msg>) -> Option<String> {
    match m {
        Some(Msg::Verb(v)) => Some(v),
        Some(other) => panic!("unexpected {other:?}"),
        None => None,
    }
}

#[test]
fn ids_and_modes_map_to_the_socket_verbs() {
    let binds = [
        bind("dictation", "Ctrl+Alt+F", HotkeyMode::Toggle),
        bind("contextual", "Pause", HotkeyMode::Hold),
    ];
    let v = |id, pressed| verb(msg_for(&binds, id, pressed));
    assert_eq!(v("dictation", true).as_deref(), Some("toggle"));
    assert_eq!(v("dictation", false), None); // toggle ignores the release
    assert_eq!(
        v("contextual", true).as_deref(),
        Some("hold-start-contextual")
    );
    assert_eq!(v("contextual", false).as_deref(), Some("hold-stop"));
    assert_eq!(v("nope", true), None);

    let hold = [bind("dictation", "F9", HotkeyMode::Hold)];
    assert_eq!(
        verb(msg_for(&hold, "dictation", true)).as_deref(),
        Some("hold-start")
    );
    let ctx = [bind("contextual", "F9", HotkeyMode::Toggle)];
    assert_eq!(
        verb(msg_for(&ctx, "contextual", true)).as_deref(),
        Some("toggle-contextual")
    );
}

#[test]
fn specs_carry_the_xdg_trigger_and_description() {
    let binds = [
        bind("dictation", "ctrl + super + F", HotkeyMode::Toggle),
        bind("contextual", "Pause", HotkeyMode::Hold),
    ];
    let specs = shortcut_specs(&binds);
    assert_eq!(specs[0].0, "dictation");
    assert_eq!(specs[0].1, "wl-dictate: toggle dictation");
    assert_eq!(specs[0].2, "LOGO+CTRL+F");
    assert_eq!(specs[1].1, "wl-dictate: contextual push-to-talk");
    assert_eq!(specs[1].2, "Pause");
}

#[test]
fn report_uses_what_the_portal_accepted() {
    let binds = [
        bind("dictation", "Ctrl+Alt+F", HotkeyMode::Toggle),
        bind("contextual", "Pause", HotkeyMode::Hold),
    ];
    let accepted = [("dictation".to_owned(), "Shift+Ctrl+F".to_owned())];
    let r = report_for(&binds, &accepted);
    assert_eq!(r.bound, ["dictation"]);
    assert_eq!(r.shown, [("dictation", "Shift+Ctrl+F".to_owned())]);
    assert_eq!(r.skipped, [("contextual", "not confirmed".to_owned())]);
    assert_eq!(r.pending, None);
    // Listed but without a key (GNOME: "Disabled"): not bound.
    let blank = [("dictation".to_owned(), String::new())];
    let r = report_for(&binds[..1], &blank);
    assert!(r.bound.is_empty() && r.shown.is_empty());
    assert_eq!(r.skipped, [("dictation", "no key assigned".to_owned())]);
}
