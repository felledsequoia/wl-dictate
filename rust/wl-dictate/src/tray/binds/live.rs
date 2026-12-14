//! Ignored: drives the real Hyprland session with throwaway keys
//! (CTRL+ALT+SHIFT+F22/F23/F24, command `true`). Run by hand:
//! `cargo test -p wl-dictate live_hyprland -- --ignored --nocapture`.

use std::sync::mpsc::channel;
use std::time::Duration;

use serde_json::Value;
use wldictate_core::hotkey::KeySpec;

use super::hypr::text_of;
use super::*;
use crate::tray::{events, hypripc, hyprland, msg::Msg};

type Row = (String, u64, bool, String);

fn command(action: HotkeyAction) -> String {
    format!("true {}", action.verb())
}

fn throwaway(binds: &Value) -> Vec<Row> {
    let all = binds.as_array().cloned().unwrap_or_default();
    let mut rows: Vec<Row> = all
        .iter()
        .filter(|b| matches!(text_of(b, "key"), "F22" | "F23" | "F24"))
        .map(|b| {
            (
                text_of(b, "key").to_owned(),
                b["modmask"].as_u64().unwrap_or(0),
                b["release"].as_bool().unwrap_or(false),
                text_of(b, "description").to_owned(),
            )
        })
        .collect();
    rows.sort();
    rows
}

fn snapshot(label: &str) -> Vec<Row> {
    let binds = hypripc::json("binds").expect("hyprctl binds");
    let rows = throwaway(&binds);
    println!("{label}: {rows:?}");
    rows
}

fn row(key: &str, mask: u64, release: bool, desc: &str) -> Row {
    (key.into(), mask, release, desc.into())
}

fn bind(id: &'static str, key: &str, mode: HotkeyMode) -> Bind {
    Bind {
        id,
        trigger: KeySpec::parse(key).unwrap(),
        mode,
    }
}

#[test]
#[ignore = "drives the live Hyprland session"]
fn live_hyprland_bind_change_reload_cleanup() {
    assert!(
        hypripc::is_lua(),
        "this test needs a Lua-configured Hyprland"
    );
    assert!(snapshot("start").is_empty(), "throwaway keys already bound");
    let mut b = HyprlandBackend::with_command(command);
    let a = [
        bind("dictation", "CTRL + ALT + SHIFT + F23", HotkeyMode::Toggle),
        bind("contextual", "CTRL + ALT + SHIFT + F24", HotkeyMode::Hold),
    ];
    let report = b.apply(&a).unwrap();
    assert_eq!(report.bound, ["dictation", "contextual"]);
    let (t, h) = (
        "wl-dictate: toggle dictation",
        "wl-dictate: contextual push-to-talk",
    );
    assert_eq!(
        snapshot("bound"),
        [
            row("F23", 13, false, t),
            row("F24", 13, false, h),
            row("F24", 13, true, h)
        ]
    );

    // Settings change: dictation becomes hold, contextual moves keys.
    let c = [
        bind("dictation", "CTRL + ALT + SHIFT + F23", HotkeyMode::Hold),
        bind(
            "contextual",
            "SUPER + CTRL + ALT + SHIFT + F24",
            HotkeyMode::Toggle,
        ),
    ];
    b.apply(&c).unwrap();
    let (t2, h2) = ("wl-dictate: push-to-talk", "wl-dictate: contextual toggle");
    assert_eq!(
        snapshot("changed"),
        [
            row("F23", 13, false, t2),
            row("F23", 13, true, t2),
            row("F24", 77, false, h2)
        ]
    );

    // A key somebody else bound is left alone.
    assert!(hypripc::lua_call(
        "hl.bind(\"CTRL + ALT + SHIFT + F22\", hl.dsp.exec_cmd(\"true\"), { description = \"foreign\" })"
    ));
    let mut d = c.to_vec();
    d.push(bind(
        "extra",
        "CTRL + ALT + SHIFT + F22",
        HotkeyMode::Toggle,
    ));
    let report = b.apply(&d).unwrap();
    assert_eq!(report.skipped.len(), 1);
    let rows = snapshot("with foreign");
    assert!(rows.contains(&row("F22", 13, false, "foreign")));
    assert!(
        !rows
            .iter()
            .any(|r| r.0 == "F22" && r.3.starts_with("wl-dictate"))
    );

    // `hyprctl reload`: the listener hears it; then re-apply.
    let (tx, rx) = channel();
    events::spawn_reload_listener(tx);
    std::thread::sleep(Duration::from_millis(300));
    hyprland::hyprctl(&["reload"]).expect("hyprctl reload");
    let msg = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("configreloaded event");
    assert!(matches!(msg, Msg::ConfigReloaded));
    std::thread::sleep(Duration::from_millis(500));
    snapshot("after reload (before re-apply)");
    b.reapply(&c).unwrap();
    let rows = snapshot("after re-apply");
    assert!(rows.contains(&row("F23", 13, true, t2)));
    assert!(rows.contains(&row("F24", 77, false, h2)));

    // Cleanup: ours off, the throwaway foreign bind off.
    b.clear();
    assert!(b.installed().is_empty());
    assert!(hypripc::lua_call("hl.unbind(\"CTRL + ALT + SHIFT + F22\")"));
    assert!(snapshot("cleaned").is_empty());
}
