//! Applying setting changes (`apply_change`, `apply_settings`,
//! `_apply_live`, `set_wake_word`, `set_input_device`) and the helper
//! windows that produce them.

use std::process::Command;

use wldictate_core::config::{
    normalize,
    raw::{Map, Raw, get_mut, set as set_key},
};
use wldictate_core::ipc;
use wldictate_io::config_file::{self, legacy_paths};

use super::app::App;
use super::binds::{ApplyReport, Bind, wanted};
use super::msg::Child;
use super::notices::{labels, summary};
use super::schema::{changed_paths, get_path, needs_worker_restart, set_path};
use super::{hypripc, hyprland, mic, spawn, toast, view};

/// Hyprland runtime rule name and window title of the settings window.
const SETTINGS_RULE: &str = "wl-dictate-settings";
const SETTINGS_TITLE: &str = "wl-dictate Settings";
const SETTINGS_SIZE: (u32, u32) = (980, 700);

/// Copy the changed paths of `after` over `live` (other changes made
/// meanwhile, a dragged pill or a device pick, survive).
fn merge(live: &Map, before: &Map, after: &Map) -> Map {
    let mut merged = live.clone();
    for path in changed_paths(before, after) {
        if path.starts_with("contextual.profiles.") {
            let profiles = get_path(after, "contextual.profiles").cloned();
            if let (Some(p), Some(Raw::Map(ctx))) = (profiles, get_mut(&mut merged, "contextual")) {
                set_key(ctx, "profiles", p);
            }
        } else if let Some(v) = get_path(after, &path) {
            set_path(&mut merged, &path, v.clone());
        }
    }
    merged
}

/// Log what the hotkey backend could not do.
fn report_hotkeys(result: Result<ApplyReport, String>) {
    match result {
        Ok(r) => r
            .skipped
            .iter()
            .for_each(|(id, why)| eprintln!("hotkey {id} not bound: {why}")),
        Err(why) => eprintln!("hotkeys: {why}"),
    }
}

/// The toast after (re)binding: the portal's wait note, the bound keys, or why not.
fn sync_notice(prefix: &str, binds: &[Bind], result: &Result<ApplyReport, String>) -> String {
    match result {
        Ok(ApplyReport {
            pending: Some(note),
            ..
        }) => note.clone(),
        Ok(report) => summary(prefix, binds, report),
        Err(why) => why.clone(),
    }
}

impl App {
    /// One setting changed from the tray menu.
    pub fn apply_change(&mut self, path: &str, value: Raw) {
        let before = self.config.clone();
        let mut after = self.config.clone();
        set_path(&mut after, path, value);
        self.apply_settings(&before, &after);
    }

    /// Merge, save, apply live where possible, else restart the worker.
    pub fn apply_settings(&mut self, before: &Map, after: &Map) {
        let old = self.config.clone();
        let mut new_cfg = normalize(&Raw::Map(merge(&old, before, after))).config;
        if view::text(&new_cfg, "input_device_name") != view::text(&old, "input_device_name") {
            set_path(&mut new_cfg, "input_device", Raw::None); // re-resolved by name
        }
        self.config = new_cfg;
        self.save_config();
        self.core.live = view::live(&self.config);
        self.apply_live(&old);
        if needs_worker_restart(&old, &self.config) {
            let alive = self.worker.as_ref().is_some_and(|w| w.is_alive());
            let acts = self.core.restart_for_settings(alive);
            self.perform(acts);
        }
        self.redraw();
    }

    fn apply_live(&mut self, old: &Map) {
        let changed = changed_paths(old, &self.config);
        let has = |p: &str| changed.iter().any(|c| c == p);
        let osd_on = view::flag(&self.config, "ui.osd");
        if has("ui.osd") && osd_on && !self.pill.enabled {
            self.pill.enabled = true;
            hyprland::ensure_osd_rules();
        } else if has("ui.osd") && !osd_on && self.pill.enabled {
            self.pill.destroy();
        }
        if changed
            .iter()
            .any(|c| c.starts_with("hotkeys.") || c == "contextual.enabled")
        {
            self.sync_binds(Some("Hotkeys updated"));
        }
        if has("input_device_name") {
            self.devices = mic::devices();
        }
        let wake = view::flag(&self.config, "hands_free.wake_word");
        if has("hands_free.wake_word") && !needs_worker_restart(old, &self.config) {
            let cmd = if wake { "wake_on" } else { "wake_off" };
            let _ = self.send(&ipc::format_command(cmd, None, None, None)); // worker reads the file at start
        }
    }

    /// The binds the config asks for (capture state ignored).
    fn config_binds(&self) -> Vec<Bind> {
        let key = |p: &str| view::text(&self.config, p);
        let ctx = view::flag(&self.config, "contextual.enabled");
        wanted(
            (key("hotkeys.dictation"), key("hotkeys.dictation_mode")),
            (key("hotkeys.contextual"), key("hotkeys.contextual_mode")),
            ctx,
        )
    }

    /// Make the session's hotkeys match the config (live, no restart);
    /// none while a key is being captured. `toast_prefix` announces the
    /// result ("Hotkeys" at start, "Hotkeys updated" on a change).
    pub fn sync_binds(&mut self, toast_prefix: Option<&str>) {
        let all = self.config_binds();
        if let Some(why) = self.hotkeys.unsupported() {
            eprintln!("hotkeys: {why}");
            self.core.hints = [None, None];
            return;
        }
        let kept = self.hotkeys.set_muted(self.capturing);
        let want = if self.capturing && !kept {
            Vec::new()
        } else {
            all.clone()
        };
        let result = self.hotkeys.apply(&want);
        let empty = ApplyReport::default();
        let report = result.as_ref().unwrap_or(&empty);
        self.core.hints = match &report.pending {
            Some(_) => [None, None], // keys not confirmed yet
            None => labels(&all, report),
        };
        if let Some(prefix) = toast_prefix {
            toast(&sync_notice(prefix, &all, &result));
        }
        report_hotkeys(result);
    }

    /// The desktop answered the key confirmation (portal backends): show
    /// the keys it ACTUALLY bound. Stale answers (config moved on) are dropped.
    pub fn hotkeys_bound(&mut self, binds: &[Bind], result: Result<ApplyReport, String>) {
        if binds != self.config_binds() {
            return;
        }
        match &result {
            Ok(report) => {
                self.core.hints = labels(binds, report);
                toast(&summary("Hotkeys", binds, report));
            }
            Err(why) => {
                self.core.hints = [None, None];
                toast(why);
            }
        }
        report_hotkeys(result);
    }

    /// The compositor reloaded its config: our runtime binds are gone.
    pub fn rebind_after_reload(&mut self) {
        let want = if self.capturing {
            Vec::new()
        } else {
            self.config_binds()
        };
        report_hotkeys(self.hotkeys.reapply(&want));
    }

    /// The settings window starts / ends capturing a key: lift our binds
    /// so one of them cannot swallow the press, then restore them.
    pub fn set_capturing(&mut self, on: bool) {
        if self.capturing != on {
            self.capturing = on;
            self.sync_binds(None);
        }
    }

    /// Tray toggle: persist, then tell the running worker.
    pub fn set_wake_word(&mut self, on: bool) {
        self.apply_change("hands_free.wake_word", Raw::Bool(on));
        let phrase = view::text(&self.config, "hands_free.wake_phrase");
        toast(&if on {
            format!("Wake word on: say \u{201c}{phrase}\u{201d}")
        } else {
            "Wake word off".into()
        });
    }

    pub fn set_input_device(&mut self, idx: i32) {
        let Some(info) = mic::input_info(idx) else {
            return toast(&format!("Input device {idx} is unavailable"));
        };
        mic::remember(&mut self.config, Some(idx), Some(&info.name));
        self.save_config();
        self.redraw();
        toast(&format!("Input device set to: {}", info.name));
    }

    /// A helper window ended: take whatever it saved to the config file.
    pub fn reload_from_disk(&mut self) {
        let loaded = config_file::load(&legacy_paths());
        for w in &loaded.warnings {
            eprintln!("config: {w}");
        }
        let before = self.config.clone();
        self.apply_settings(&before, &loaded.config);
    }

    /// `--settings`: one window; raised when already open.
    pub fn open_settings(&mut self) {
        if self.children[Child::Settings as usize] {
            hypripc::focus_title(SETTINGS_TITLE);
            return;
        }
        hypripc::float_rule(
            SETTINGS_RULE,
            SETTINGS_TITLE,
            SETTINGS_SIZE.0,
            SETTINGS_SIZE.1,
        );
        self.spawn_child(Child::Settings, &["--settings"]);
    }

    /// `--wordfix-dialog WORD [RECENT...]`: the most recent word first.
    pub fn open_word_fix(&mut self) {
        let mut args = vec!["--wordfix-dialog".to_owned()];
        let words = self.core.recent.words();
        args.push(words.first().cloned().unwrap_or_default());
        args.extend(words.into_iter().skip(1));
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        self.spawn_child(Child::WordFix, &refs);
    }

    fn spawn_child(&mut self, kind: Child, args: &[&str]) {
        let exe = std::env::current_exe().unwrap_or_default();
        match spawn::wait_for(Command::new(exe).args(args), kind, self.tx.clone()) {
            Ok(()) => self.children[kind as usize] = true,
            Err(e) => toast(&format!("Could not open {}: {e}", args[0])),
        }
    }
}
