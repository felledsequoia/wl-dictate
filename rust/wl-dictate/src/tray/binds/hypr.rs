//! Hyprland backend: runtime key binds, so nobody edits their Hyprland
//! config. Lua-configured Hyprland (>= 0.55, `hyprctl keyword` answers
//! `unknown request`) is driven through `hl.bind` / `hl.unbind` dispatches;
//! older ones through `keyword bind` / `keyword unbind`. [REH][SFT]

use std::collections::BTreeSet;
use std::sync::mpsc::Sender;

use serde_json::Value;
use wldictate_core::hotkey::KeySpec;

use super::{ApplyReport, Bind, HotkeyAction, HotkeyBackend, diff};
use crate::tray::msg::Msg;
use crate::tray::{events, hypripc, hyprland, toast};

/// Prefix of the description of every bind we install; it marks a bind
/// as ours to replace (Lua keeps no command text we could read back).
pub const OWNED: &str = "wl-dictate:";
/// Brand name: a bind mentioning it (description or command) is already a
/// wl-dictate bind, e.g. a hand-written one.
const BRAND: &str = "wl-dictate";
/// Lua long-bracket closer the command must not contain.
const BRACKET_END: &str = "]==]";

/// Escape `command` for a Lua long string; Err when it cannot be.
pub fn long_string(command: &str) -> Result<String, String> {
    if command.contains(BRACKET_END) || command.contains(['\n', '\r', '\0']) {
        return Err(format!("unsafe command text: {command:?}"));
    }
    Ok(format!("[==[{command}]==]"))
}

/// Lua source (a function body) that binds `combo` to `command`.
pub fn lua_bind(combo: &str, command: &str, release: bool, desc: &str) -> Result<String, String> {
    let combo = KeySpec::parse(combo)?.to_hyprland();
    let cmd = long_string(command)?;
    let rel = if release { "release = true, " } else { "" };
    Ok(format!(
        "hl.bind(\"{combo}\", hl.dsp.exec_cmd({cmd}), {{ {rel}description = \"{desc}\" }})"
    ))
}

/// Lua source that removes every bind on `combo` (press and release).
pub fn lua_unbind(combo: &str) -> Result<String, String> {
    Ok(format!(
        "hl.unbind(\"{}\")",
        KeySpec::parse(combo)?.to_hyprland()
    ))
}

/// What the compositor already has on a combo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Slot {
    Free,
    /// Left by an earlier run of ours: replace it.
    Stale,
    /// A hand-written wl-dictate bind: leave it, it does the job.
    Theirs,
    /// Somebody else's bind: do not touch.
    Taken,
}

pub fn text_of<'a>(b: &'a Value, field: &str) -> &'a str {
    b.get(field).and_then(Value::as_str).unwrap_or("")
}

fn same_combo(b: &Value, combo: &KeySpec) -> bool {
    let mask = b.get("modmask").and_then(Value::as_u64);
    mask == Some(u64::from(combo.modmask())) && text_of(b, "key").eq_ignore_ascii_case(&combo.key)
}

/// Classify the binds on `combo` (press or release alike).
pub fn classify(binds: &Value, combo: &KeySpec) -> Slot {
    let mut slot = Slot::Free;
    let all = binds.as_array().map_or(&[][..], Vec::as_slice);
    for b in all.iter().filter(|b| same_combo(b, combo)) {
        let (desc, arg) = (text_of(b, "description"), text_of(b, "arg"));
        if desc.starts_with(OWNED) {
            slot = slot.max(Slot::Stale);
        } else if desc.contains(BRAND) || arg.contains(BRAND) {
            slot = slot.max(Slot::Theirs);
        } else {
            return Slot::Taken;
        }
    }
    slot
}

/// Is `combo` bound to something that is not wl-dictate's?
pub fn bind_taken(binds: &Value, combo: &KeySpec) -> bool {
    classify(binds, combo) == Slot::Taken
}

/// Installs and removes binds through Hyprland's IPC.
pub struct HyprlandBackend {
    installed: Vec<Bind>,
    warned: BTreeSet<String>,
    lua: Option<bool>,
    /// Builds the command line for an action.
    command: fn(HotkeyAction) -> String,
}

fn exec_command(action: HotkeyAction) -> String {
    hyprland::toggle_command(&format!("--{}", action.verb()))
}

impl HyprlandBackend {
    /// For the tray: also listens for Hyprland config reloads, which drop
    /// every runtime bind, and reports them on `tx`.
    pub fn new(tx: Sender<Msg>) -> Self {
        events::spawn_reload_listener(tx);
        Self::with_command(exec_command)
    }

    pub fn with_command(command: fn(HotkeyAction) -> String) -> Self {
        Self {
            installed: Vec::new(),
            warned: BTreeSet::new(),
            lua: None,
            command,
        }
    }

    #[cfg(test)]
    pub fn installed(&self) -> &[Bind] {
        &self.installed
    }

    /// Lua-configured Hyprland? Probed once (`eval` only exists there).
    fn is_lua(&mut self) -> bool {
        *self.lua.get_or_insert_with(hypripc::is_lua)
    }

    fn install(&mut self, binds: &Value, b: Bind, report: &mut ApplyReport) {
        let combo = b.trigger.clone();
        if bind_taken(binds, &combo) {
            self.warn_taken(&combo.to_hyprland());
            report.skipped.push((b.id, "key already bound".into()));
            return;
        }
        let slot = classify(binds, &combo);
        if slot == Slot::Theirs {
            return report.bound.push(b.id);
        }
        if slot == Slot::Stale {
            self.unbind(&combo);
        }
        if self.bind(&b) {
            report.bound.push(b.id);
            self.installed.push(b);
        } else {
            report
                .skipped
                .push((b.id, "Hyprland refused the bind".into()));
        }
    }

    fn warn_taken(&mut self, combo: &str) {
        if self.warned.insert(combo.to_owned()) {
            toast(&format!(
                "{combo} is already bound in Hyprland; pick another key in Settings"
            ));
        }
    }

    fn bind(&mut self, b: &Bind) -> bool {
        let combo = b.trigger.to_hyprland();
        let ok = self.bind_one(&combo, b.press(), false, b.description());
        match (ok, b.release()) {
            (true, Some(release)) => self.bind_one(&combo, release, true, b.description()),
            _ => ok,
        }
    }

    fn bind_one(&mut self, combo: &str, action: HotkeyAction, release: bool, desc: &str) -> bool {
        let command = (self.command)(action);
        if self.is_lua() {
            let Ok(body) = lua_bind(combo, &command, release, desc) else {
                return false;
            };
            return hypripc::lua_call(&body);
        }
        let Ok(c) = KeySpec::parse(combo) else {
            return false;
        };
        let keyword = if release { "bindr" } else { "bind" };
        let spec = format!("{}, exec, {command}", c.classic());
        hyprland::hyprctl(&["keyword", keyword, &spec]).is_some_and(|o| o.status.success())
    }

    fn unbind(&mut self, combo: &KeySpec) {
        if self.is_lua() {
            if let Ok(body) = lua_unbind(&combo.to_hyprland()) {
                hypripc::lua_call(&body);
            }
        } else {
            hyprland::hyprctl(&["keyword", "unbind", &combo.classic()]);
        }
    }
}

impl HotkeyBackend for HyprlandBackend {
    fn apply(&mut self, wanted: &[Bind]) -> Result<ApplyReport, String> {
        let (gone, new) = diff(&self.installed, wanted);
        for b in &gone {
            self.unbind(&b.trigger);
            self.installed.retain(|i| i != b);
        }
        let mut report = ApplyReport::default();
        if new.is_empty() {
            return Ok(report);
        }
        let binds = hypripc::json("binds").unwrap_or(Value::Null);
        for b in new {
            self.install(&binds, b, &mut report);
        }
        Ok(report)
    }

    /// Hyprland dropped its runtime binds: start over.
    fn reapply(&mut self, wanted: &[Bind]) -> Result<ApplyReport, String> {
        self.installed.clear();
        self.apply(wanted)
    }

    fn clear(&mut self) {
        let _ = self.apply(&[]);
    }
}
