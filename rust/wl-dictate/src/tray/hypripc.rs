//! Hyprland placement for the OSD pill (`wldictate/osd.py`): a client
//! cannot position its own Wayland window, so the pill is moved through
//! Hyprland's request socket (socket1, the one `hyprctl` uses). Every call
//! fails soft (None / false): outside Hyprland the pill keeps its default
//! placement.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use serde_json::Value;
use wldictate_io::hypr::instance_dir;

/// Per-request timeout; the callers run on UI-adjacent threads.
const IPC_TIMEOUT: Duration = Duration::from_millis(500);

pub(super) fn request(cmd: &str) -> Option<Vec<u8>> {
    let env: HashMap<String, String> = crate::worker::proc::process_env();
    let sock = instance_dir(&env)?.join(".socket.sock");
    let mut s = UnixStream::connect(sock).ok()?;
    s.set_read_timeout(Some(IPC_TIMEOUT)).ok()?;
    s.set_write_timeout(Some(IPC_TIMEOUT)).ok()?;
    s.write_all(cmd.as_bytes()).ok()?;
    let mut out = Vec::new();
    s.read_to_end(&mut out).ok()?;
    Some(out)
}

pub(super) fn json(cmd: &str) -> Option<Value> {
    serde_json::from_slice(&request(&format!("j/{cmd}"))?).ok()
}

fn pair(v: &Value) -> Option<(i64, i64)> {
    let a = v.as_array().filter(|a| a.len() == 2)?;
    Some((a[0].as_f64()? as i64, a[1].as_f64()? as i64))
}

/// Global top-left of the mapped window titled exactly `title`.
pub fn position_in(clients: &Value, title: &str) -> Option<(i64, i64)> {
    clients.as_array()?.iter().find_map(|c| {
        let mapped = c.get("mapped").and_then(Value::as_bool).unwrap_or(true);
        (c.get("title")?.as_str()? == title && mapped).then(|| pair(c.get("at")?))?
    })
}

pub fn window_position(title: &str) -> Option<(i64, i64)> {
    position_in(&json("clients")?, title)
}

pub fn cursor_position() -> Option<(i64, i64)> {
    let pos = json("cursorpos")?;
    Some((
        pos.get("x")?.as_f64()? as i64,
        pos.get("y")?.as_f64()? as i64,
    ))
}

/// Monitor size in layout pixels: scaled, swapped for 90/270 degree
/// transforms (Hyprland reports the unrotated mode size).
fn logical_size(m: &Value) -> Option<(i64, i64)> {
    let scale = m
        .get("scale")
        .and_then(Value::as_f64)
        .filter(|s| *s != 0.0)
        .unwrap_or(1.0);
    let w = (m.get("width")?.as_f64()? / scale) as i64;
    let h = (m.get("height")?.as_f64()? / scale) as i64;
    let rotated = m.get("transform").and_then(Value::as_i64).unwrap_or(0) % 2 != 0;
    Some(if rotated { (h, w) } else { (w, h) })
}

fn origin(m: &Value) -> Option<(i64, i64)> {
    Some((m.get("x")?.as_i64()?, m.get("y")?.as_i64()?))
}

/// True when (x, y) lies on a connected monitor.
pub fn on_monitor(monitors: &Value, x: i64, y: i64) -> bool {
    monitors.as_array().is_some_and(|ms| {
        ms.iter().any(|m| match (origin(m), logical_size(m)) {
            (Some((mx, my)), Some((w, h))) => mx <= x && x < mx + w && my <= y && y < my + h,
            _ => false,
        })
    })
}

pub fn on_some_monitor(x: i64, y: i64) -> bool {
    json("monitors").is_some_and(|m| on_monitor(&m, x, y))
}

/// Bottom-center of the monitor holding the window titled `title`,
/// `gap` px above the edge.
pub fn default_in(clients: &Value, monitors: &Value, title: &str, gap: i64) -> Option<(i64, i64)> {
    let win = clients
        .as_array()?
        .iter()
        .find(|c| c.get("title").and_then(Value::as_str) == Some(title))?;
    let monitor = monitors
        .as_array()?
        .iter()
        .find(|m| m.get("id") == win.get("monitor"))?;
    let (mx, my) = origin(monitor)?;
    let (w, h) = logical_size(monitor)?;
    let (ww, wh) = pair(win.get("size")?)?;
    Some((mx + (w - ww) / 2, my + h - wh - gap))
}

pub fn default_position(title: &str, gap: i64) -> Option<(i64, i64)> {
    default_in(&json("clients")?, &json("monitors")?, title, gap)
}

/// Run a dispatcher: Lua form (Hyprland >= 0.55 evaluates dispatch
/// arguments as Lua), else the classic form.
fn dispatch(lua: &str, classic: &str) -> bool {
    [lua, classic]
        .iter()
        .any(|cmd| request(&format!("dispatch {cmd}")).is_some_and(|r| r.trim_ascii() == b"ok"))
}

/// Lua-configured Hyprland? `eval` exists only there (`hyprctl keyword`
/// answers `unknown request` on it), and the probe changes nothing.
pub fn is_lua() -> bool {
    request("eval local _ = 1").is_some_and(|r| r.trim_ascii() == b"ok")
}

/// Run Lua statements through the dispatch socket (`function() ... end`,
/// the wrapper that returns `ok`; a bare call binds but reports an error).
pub fn lua_call(body: &str) -> bool {
    request(&format!("dispatch function() {body} end")).is_some_and(|r| r.trim_ascii() == b"ok")
}

/// The event socket (socket2), when running under Hyprland.
pub fn event_socket() -> Option<std::path::PathBuf> {
    let env: HashMap<String, String> = crate::worker::proc::process_env();
    Some(instance_dir(&env)?.join(".socket2.sock"))
}

pub fn move_window(title: &str, x: i64, y: i64) -> bool {
    let selector = format!("title:^({title})$");
    dispatch(
        &format!("hl.dsp.window.move({{ window = \"{selector}\", x = {x}, y = {y} }})"),
        &format!("movewindowpixel exact {x} {y},{selector}"),
    )
}

/// Address of the window that held focus before the one titled `title`
/// took it; None when `title` is not the focused window.
pub fn previous_focus(clients: &Value, title: &str) -> Option<String> {
    let mut ranked: Vec<&Value> = clients
        .as_array()?
        .iter()
        .filter(|c| {
            c.get("focusHistoryID")
                .and_then(Value::as_i64)
                .unwrap_or(-1)
                >= 0
        })
        .collect();
    ranked.sort_by_key(|c| c["focusHistoryID"].as_i64());
    if ranked.len() < 2 || ranked[0].get("title")?.as_str()? != title {
        return None;
    }
    Some(ranked[1].get("address")?.as_str()?.to_owned())
}

/// Hand keyboard focus back after a click on the pill focused it (dictated
/// text would land in the pill); the cursor stays where it is.
pub fn refocus_previous(title: &str) -> bool {
    let Some(address) = json("clients").and_then(|c| previous_focus(&c, title)) else {
        return false;
    };
    let cursor = cursor_position();
    let focused = dispatch(
        &format!("hl.dsp.focus({{ window = \"address:{address}\" }})"),
        &format!("focuswindow address:{address}"),
    );
    if let (true, Some((x, y))) = (focused, cursor) {
        dispatch(
            &format!("hl.dsp.cursor.move({{ x = {x}, y = {y} }})"),
            &format!("movecursor {x} {y}"),
        );
    }
    focused
}

/// Focus the window titled exactly `title` (a second "Settings" click).
pub fn focus_title(title: &str) -> bool {
    let selector = format!("title:^({title})$");
    dispatch(
        &format!("hl.dsp.focus({{ window = \"{selector}\" }})"),
        &format!("focuswindow {selector}"),
    )
}

/// Runtime rule: windows titled exactly `title` map floating, centred,
/// `w`x`h` (Lua config, Hyprland >= 0.55; a no-op elsewhere).
pub fn float_rule(name: &str, title: &str, w: u32, h: u32) -> bool {
    let pattern = format!("^({})$", title.replace('(', "\\(").replace(')', "\\)"));
    let lua = format!(
        "hl.window_rule({{ name = \"{name}\", match = {{ title = \"{pattern}\" }}, float = true, center = true, size = \"{w} {h}\" }})"
    );
    request(&format!("eval {lua}")).is_some_and(|r| r.trim_ascii() == b"ok")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn monitors() -> Value {
        json!([
            {"id": 0, "x": 0, "y": 0, "width": 3840, "height": 2160, "scale": 2.0, "transform": 0},
            {"id": 1, "x": 1920, "y": 0, "width": 1080, "height": 1920, "scale": 1.0, "transform": 1}
        ])
    }

    #[test]
    fn scale_and_rotation_give_layout_size() {
        let m = monitors();
        assert_eq!(logical_size(&m[0]), Some((1920, 1080)));
        assert_eq!(logical_size(&m[1]), Some((1920, 1080)));
    }

    #[test]
    fn monitor_hit_test() {
        let m = monitors();
        assert!(on_monitor(&m, 10, 10));
        assert!(on_monitor(&m, 3000, 500));
        assert!(!on_monitor(&m, 5000, 10));
        assert!(!on_monitor(&m, -1, 0));
    }

    #[test]
    fn default_is_bottom_center_of_the_windows_monitor() {
        let clients = json!([{"title": "pill", "monitor": 0, "size": [200, 40], "at": [0, 0]}]);
        assert_eq!(
            default_in(&clients, &monitors(), "pill", 48),
            Some((860, 992))
        );
        assert_eq!(default_in(&clients, &monitors(), "other", 48), None);
    }

    #[test]
    fn position_skips_unmapped_and_other_titles() {
        let clients = json!([
            {"title": "pill", "mapped": false, "at": [1, 1]},
            {"title": "x", "at": [2, 2]},
            {"title": "pill", "at": [30, 40]}
        ]);
        assert_eq!(position_in(&clients, "pill"), Some((30, 40)));
    }

    #[test]
    fn previous_focus_needs_the_pill_on_top() {
        let clients = json!([
            {"title": "pill", "address": "0xa", "focusHistoryID": 0},
            {"title": "term", "address": "0xb", "focusHistoryID": 1},
            {"title": "old", "address": "0xc", "focusHistoryID": 2},
            {"title": "hidden", "address": "0xd", "focusHistoryID": -1}
        ]);
        assert_eq!(previous_focus(&clients, "pill").as_deref(), Some("0xb"));
        assert_eq!(previous_focus(&clients, "term"), None);
    }
}
