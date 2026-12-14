//! Ported from the removed `tests/test_ipc.py`: the JSON-lines protocol
//! between tray and worker tolerates junk and drops mistyped fields. [IV][REH]

use wldictate_core::ipc::{Device, format_command, format_event, parse_command, parse_event};

fn cmd(line: &str) -> wldictate_core::ipc::Command {
    parse_command(line).unwrap().expect("a command")
}

#[test]
fn command_roundtrip() {
    let c = cmd(&format_command("start", Some("3"), None, None));
    assert_eq!(
        (c.cmd.as_str(), c.device),
        ("start", Some(Device::Int("3".into())))
    );
    assert_eq!((c.device_name, c.mode.as_str()), (None, "standard"));
}

#[test]
fn command_without_device() {
    let c = cmd(&format_command("stop", None, None, None));
    assert_eq!(
        (c.cmd.as_str(), c.device, c.device_name),
        ("stop", None, None)
    );
}

#[test]
fn command_junk_tolerated() {
    for junk in [
        "",
        "hello world",
        r#"{"cmd": "reboot"}"#,
        r#"{"cmd": 5}"#,
        "{broken json",
        "[1, 2]",
    ] {
        assert_eq!(parse_command(junk), Ok(None), "{junk:?}");
    }
}

#[test]
fn command_bad_device_dropped() {
    let c = cmd(r#"{"cmd": "start", "device": "abc"}"#);
    assert_eq!((c.cmd.as_str(), c.device), ("start", None));
}

#[test]
fn command_device_name_roundtrip() {
    let name = "HD Pro Webcam C920 Analog Stereo";
    let c = cmd(&format_command("start", Some("17"), Some(name), None));
    assert_eq!(c.device, Some(Device::Int("17".into())));
    assert_eq!(c.device_name.as_deref(), Some(name));
}

#[test]
fn command_bad_device_name_dropped() {
    let c = cmd(r#"{"cmd": "start", "device": 3, "device_name": 42}"#);
    assert_eq!(
        (c.device, c.device_name),
        (Some(Device::Int("3".into())), None)
    );
}

#[test]
fn event_roundtrip() {
    let e = parse_event(&format_event("commit", Some("hello world"), None))
        .unwrap()
        .unwrap();
    assert_eq!(
        (e.ev.as_str(), e.text.as_deref()),
        ("commit", Some("hello world"))
    );
}

#[test]
fn event_junk_returns_none() {
    for junk in ["Loading model...", r#"{"ev": "unknown-event"}"#, ""] {
        assert_eq!(parse_event(junk), Ok(None), "{junk:?}");
    }
}

#[test]
fn event_non_string_fields_dropped() {
    let e = parse_event(r#"{"ev": "error", "msg": 42}"#)
        .unwrap()
        .unwrap();
    assert_eq!(e.msg, None);
}

#[test]
fn command_mode_round_trip() {
    let c = cmd(&format_command(
        "start",
        Some("3"),
        Some("Mic"),
        Some("contextual"),
    ));
    assert_eq!(
        (c.mode.as_str(), c.device),
        ("contextual", Some(Device::Int("3".into())))
    );
}

#[test]
fn command_mode_defaults_and_junk() {
    assert_eq!(cmd(r#"{"cmd": "start"}"#).mode, "standard");
    assert_eq!(cmd(r#"{"cmd": "start", "mode": "chaos"}"#).mode, "standard");
    // The mode key is omitted from the wire format when not set (old workers).
    assert!(!format_command("start", None, None, None).contains(r#""mode""#));
}
