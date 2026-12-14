//! Hyprland setup at tray start (`_ensure_wayland_hotkey_binding`,
//! `_ensure_osd_rules`, `_ensure_bind`): runtime key binds for the toggle
//! verbs, and the sourced window-rules file for the pill. Both leave
//! anything the user already has untouched.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

use serde_json::Value;
use wldictate_io::config_file::{APP_NAME, config_dir};

use super::osd::TITLE;

/// Longest a `hyprctl` call may take (`timeout=3`).
const HYPRCTL_TIMEOUT: Duration = Duration::from_secs(3);
/// Native toggle client, preferred over `wl-dictate --toggle` (1 ms vs a
/// full process start; `toggle.fast_tool`).
const FAST_TOOL: &str = "wl-dictate-toggle";
/// modmask CTRL(4) | ALT(8).
const CTRL_ALT: i64 = 12;
/// Pill gap above the monitor's bottom edge in the map-time rule.
const RULE_GAP: u32 = 48;

/// Set to any value to skip the bind and rule setup (tests that must not
/// touch the live session).
const SKIP_SETUP_ENV: &str = "WL_DICTATE_NO_HYPR_SETUP";

/// Binds and rules are installed only on Hyprland, unless opted out.
fn setup_wanted() -> bool {
    std::env::var("XDG_CURRENT_DESKTOP").is_ok_and(|d| d == "Hyprland")
        && std::env::var_os(SKIP_SETUP_ENV).is_none()
}

pub fn hyprctl(args: &[&str]) -> Option<Output> {
    let child = Command::new("hyprctl")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let (tx, rx) = channel();
    thread::spawn(move || {
        let _ = tx.send(child.wait_with_output());
    });
    rx.recv_timeout(HYPRCTL_TIMEOUT).ok()?.ok()
}

/// The command a bind runs: the fast client next to us or on PATH, else
/// this executable (`_get_toggle_command`).
pub fn toggle_command(flag: &str) -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    let beside = exe
        .parent()
        .map(|d| d.join(FAST_TOOL))
        .filter(|p| p.is_file());
    let on_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|d| d.join(FAST_TOOL))
            .find(|p| p.is_file())
    });
    let tool = beside.or(on_path).unwrap_or(exe);
    format!("{} {flag}", tool.display())
}

/// Is Ctrl+Alt+`key` (press or release form) already bound?
pub fn bind_taken(binds: &Value, key: &str, release: bool) -> bool {
    binds.as_array().is_some_and(|all| {
        all.iter().any(|b| {
            let same_key = b
                .get("key")
                .and_then(Value::as_str)
                .is_some_and(|k| k.eq_ignore_ascii_case(key));
            let mask = b.get("modmask").and_then(Value::as_i64) == Some(CTRL_ALT);
            let rel = b.get("release").and_then(Value::as_bool).unwrap_or(false) == release;
            same_key && mask && rel
        })
    })
}

fn ensure_bind(binds: &Value, key: &str, flag: &str, release: bool, label: Option<&str>) {
    if bind_taken(binds, key, release) {
        return;
    }
    let keyword = if release { "bindr" } else { "bind" };
    let spec = format!(
        "CTRL ALT, {}, exec, {}",
        key.to_uppercase(),
        toggle_command(flag)
    );
    let ok = hyprctl(&["keyword", keyword, &spec]).is_some_and(|o| o.status.success());
    if let (true, Some(label)) = (ok, label) {
        super::toast(&format!("Installed Hyprland {label}"));
    }
}

/// Ctrl+Alt+F toggle, Ctrl+Alt+D contextual (if enabled), Ctrl+Alt+Tab
/// push-to-talk (press + release pair).
pub fn ensure_binds(contextual: bool) {
    if !setup_wanted() {
        return;
    }
    let Some(out) = hyprctl(&["-j", "binds"]).filter(|o| o.status.success()) else {
        return;
    };
    let Ok(binds) = serde_json::from_slice::<Value>(&out.stdout) else {
        return;
    };
    ensure_bind(
        &binds,
        "f",
        "--toggle",
        false,
        Some("Ctrl+Alt+F dictation toggle"),
    );
    if contextual {
        ensure_bind(
            &binds,
            "d",
            "--toggle-contextual",
            false,
            Some("Ctrl+Alt+D contextual dictation toggle"),
        );
    }
    ensure_bind(
        &binds,
        "tab",
        "--hold-start",
        false,
        Some("Ctrl+Alt+Tab push-to-talk"),
    );
    ensure_bind(&binds, "tab", "--hold-stop", true, None);
}

/// Content of `hyprland-osd.conf`. Fields are space-separated; an "=" in a
/// field is treated as part of its value and the rule matches nothing.
pub fn osd_rules() -> String {
    format!(
        "# Managed by wl-dictate: status pill (OSD) window rules.\n\
         windowrule = match:title ^({TITLE})$, float yes, pin yes, no_initial_focus yes, no_follow_mouse yes\n\
         windowrule = match:title ^({TITLE})$, move 50%-w/2 100%-h-{RULE_GAP}\n"
    )
}

fn xdg_config_home() -> PathBuf {
    match std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        Some(v) => PathBuf::from(v),
        None => config_dir()
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default(),
    }
}

/// Rules file + one marker-guarded `source =` line in hyprland.conf, then a
/// reload when anything changed. Lua configs (no hyprland.conf) are left
/// alone: reloading the desktop on every tray start would be rude.
pub fn ensure_osd_rules() {
    if !setup_wanted() {
        return;
    }
    if let Err(e) = install_rules() {
        eprintln!("could not install OSD window rules: {e}");
    }
}

fn install_rules() -> std::io::Result<()> {
    let rules_path = xdg_config_home().join(APP_NAME).join("hyprland-osd.conf");
    let rules = osd_rules();
    let fresh = std::fs::read_to_string(&rules_path).map_or(true, |t| t != rules);
    if fresh {
        std::fs::create_dir_all(rules_path.parent().unwrap_or(Path::new(".")))?;
        std::fs::write(&rules_path, &rules)?;
    }
    let conf = xdg_config_home().join("hypr/hyprland.conf");
    if !conf.exists() {
        return Ok(());
    }
    let line = format!("source = {}", rules_path.display());
    let sourced = std::fs::read_to_string(&conf)?.contains(&line);
    if !sourced {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(&conf)?;
        write!(f, "\n# wl-dictate OSD rules (auto-added)\n{line}\n")?;
        super::toast("Added wl-dictate OSD window rules to hyprland.conf");
    }
    if fresh || !sourced {
        hyprctl(&["reload"]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn existing_ctrl_alt_binds_are_respected_per_press_or_release() {
        let binds = json!([
            {"key": "F", "modmask": 12, "release": false},
            {"key": "tab", "modmask": 12, "release": false},
            {"key": "d", "modmask": 8, "release": false}
        ]);
        assert!(bind_taken(&binds, "f", false));
        assert!(!bind_taken(&binds, "f", true));
        assert!(bind_taken(&binds, "tab", false));
        assert!(!bind_taken(&binds, "tab", true));
        assert!(!bind_taken(&binds, "d", false)); // other modifiers
    }

    #[test]
    fn rules_text_matches_the_python_file() {
        let t = osd_rules();
        assert!(t.contains("windowrule = match:title ^(wl-dictate-osd)$, float yes, pin yes, no_initial_focus yes, no_follow_mouse yes\n"));
        assert!(t.ends_with("move 50%-w/2 100%-h-48\n"));
    }

    #[test]
    fn toggle_command_ends_with_the_flag() {
        assert!(toggle_command("--hold-stop").ends_with(" --hold-stop"));
    }
}
