//! JSON-lines protocol between the tray and the worker
//! (`wldictate/ipc.py`). Non-JSON or unknown lines parse as `None` (the
//! caller treats them as log text).

use crate::pycompat::strip;
use crate::pyjson::{Json, LoadError, dumps_obj, dumps_str, loads};

pub const VALID_COMMANDS: [&str; 5] = ["start", "stop", "quit", "wake_on", "wake_off"];
pub const VALID_EVENTS: [&str; 8] = [
    "ready",
    "listening",
    "stopped",
    "commit",
    "error",
    "log",
    "wake",
    "voice_stop",
];
pub const VALID_MODES: [&str; 2] = ["standard", "contextual"];
pub const DEFAULT_MODE: &str = "standard";

/// A command's device: an integer (any size, as written) or a bool
/// (Python's `isinstance(True, int)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Device {
    Int(String),
    Bool(bool),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Command {
    pub cmd: String,
    pub device: Option<Device>,
    /// Authoritative device identity (indices drift as streams come and go).
    pub device_name: Option<String>,
    /// Unknown/absent values parse as "standard".
    pub mode: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub ev: String,
    pub text: Option<String>,
    pub msg: Option<String>,
}

/// `Err` only for nesting too deep (Python's RecursionError escapes).
fn parse_obj(line: &str) -> Result<Option<Json>, LoadError> {
    let line = strip(line);
    if !line.starts_with('{') {
        return Ok(None);
    }
    match loads(line) {
        Ok(v) => Ok(Some(v).filter(|v| matches!(v, Json::Obj(_)))),
        Err(LoadError::Invalid) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The string at `key` if it is one of `valid`.
fn one_of<'a>(obj: &'a Json, key: &str, valid: &[&str]) -> Option<&'a str> {
    obj.get(key)?.as_str().filter(|s| valid.contains(s))
}

fn string(obj: &Json, key: &str) -> Option<String> {
    obj.get(key)?.as_str().map(str::to_owned)
}

/// Parse a command line; `None` for junk/unknown input.
pub fn parse_command(line: &str) -> Result<Option<Command>, LoadError> {
    Ok(parse_obj(line)?.and_then(|obj| command(&obj)))
}

fn command(obj: &Json) -> Option<Command> {
    let cmd = one_of(obj, "cmd", &VALID_COMMANDS)?.to_owned();
    let device = match obj.get("device") {
        Some(Json::Int(i)) => Some(Device::Int(i.clone())),
        Some(Json::Bool(b)) => Some(Device::Bool(*b)),
        _ => None,
    };
    let mode = one_of(obj, "mode", &VALID_MODES).unwrap_or(DEFAULT_MODE);
    Some(Command {
        cmd,
        device,
        device_name: string(obj, "device_name"),
        mode: mode.to_owned(),
    })
}

/// Parse an event line; `None` for non-JSON/unknown lines (log text).
pub fn parse_event(line: &str) -> Result<Option<Event>, LoadError> {
    Ok(parse_obj(line)?.and_then(|obj| event(&obj)))
}

fn event(obj: &Json) -> Option<Event> {
    Some(Event {
        ev: one_of(obj, "ev", &VALID_EVENTS)?.to_owned(),
        text: string(obj, "text"),
        msg: string(obj, "msg"),
    })
}

impl Device {
    /// The JSON text of this device.
    pub fn json(&self) -> String {
        match self {
            Device::Int(i) => i.clone(),
            Device::Bool(b) => b.to_string(),
        }
    }
}

/// `device_json` is the device value already as JSON text.
pub fn format_command(
    cmd: &str,
    device_json: Option<&str>,
    device_name: Option<&str>,
    mode: Option<&str>,
) -> String {
    let mut f = vec![("cmd", dumps_str(cmd))];
    f.extend(device_json.map(|d| ("device", d.to_owned())));
    f.extend(device_name.map(|n| ("device_name", dumps_str(n))));
    f.extend(mode.map(|m| ("mode", dumps_str(m))));
    dumps_obj(&f)
}

pub fn format_event(ev: &str, text: Option<&str>, msg: Option<&str>) -> String {
    let mut f = vec![("ev", dumps_str(ev))];
    f.extend(text.map(|t| ("text", dumps_str(t))));
    f.extend(msg.map(|m| ("msg", dumps_str(m))));
    dumps_obj(&f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_junk() {
        let line = format_command("start", Some("3"), Some("Mic"), Some("contextual"));
        assert_eq!(
            line,
            r#"{"cmd": "start", "device": 3, "device_name": "Mic", "mode": "contextual"}"#
        );
        let c = parse_command(&line).unwrap().unwrap();
        assert_eq!(
            (c.device, c.mode.as_str()),
            (Some(Device::Int("3".into())), "contextual")
        );
        let c =
            parse_command(r#" {"cmd": "start", "device": true, "mode": "x", "device_name": 4} "#)
                .unwrap()
                .unwrap();
        assert_eq!(
            (c.device, c.device_name, c.mode.as_str()),
            (Some(Device::Bool(true)), None, "standard")
        );
        for bad in [
            "",
            "hello",
            r#"{"cmd": 5}"#,
            "[1]",
            "{broken",
            r#"{"cmd": "reboot"}"#,
        ] {
            assert_eq!(parse_command(bad), Ok(None));
        }
        let e = parse_event(r#"{"ev": "error", "msg": 42, "text": "t"}"#)
            .unwrap()
            .unwrap();
        assert_eq!((e.msg, e.text.as_deref()), (None, Some("t")));
        assert_eq!(
            format_event("commit", Some("é"), None),
            r#"{"ev": "commit", "text": "\u00e9"}"#
        );
    }
}
