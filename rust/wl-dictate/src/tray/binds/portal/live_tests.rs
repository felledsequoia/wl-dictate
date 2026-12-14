//! Ignored: drives the REAL portal of the session it runs in (a desktop
//! shows its confirmation dialog). Meant for a throwaway nested session:
//! `cargo test -p wl-dictate live_portal -- --ignored --nocapture`.
//! It only binds one throwaway key (Ctrl+Alt+Shift+F20) and prints what the
//! portal answered; `WLD_LIVE_WAIT` seconds (default 60) bound the wait.

use std::sync::mpsc::channel;
use std::time::Duration;

use wldictate_core::hotkey::KeySpec;

use super::*;
use crate::tray::binds::HotkeyMode;

#[test]
#[ignore = "talks to the session's real shortcuts portal"]
fn live_portal_binds_a_throwaway_key() {
    let secs = std::env::var("WLD_LIVE_WAIT")
        .ok()
        .and_then(|v| v.parse().ok());
    eprintln!("portal available: {}", available());
    let (tx, rx) = channel();
    let mut backend = PortalBackend::new(tx);
    let key = std::env::var("WLD_LIVE_KEY").unwrap_or_else(|_| "Ctrl+Alt+Shift+F20".into());
    let trigger = KeySpec::parse(&key).unwrap();
    let binds = [Bind {
        id: "dictation",
        trigger,
        mode: HotkeyMode::Toggle,
    }];
    eprintln!("apply -> {:?}", backend.apply(&binds));
    let answer = rx.recv_timeout(Duration::from_secs(secs.unwrap_or(60)));
    eprintln!("answer -> {answer:?}");
    backend.clear();
}
