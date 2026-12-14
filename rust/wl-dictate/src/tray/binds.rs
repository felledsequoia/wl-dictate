//! Global hotkeys as app ACTIONS, not shell commands. The tray asks a
//! [`HotkeyBackend`] to make a list of [`Bind`]s live; each backend turns
//! them into whatever its session offers:
//!
//! - Hyprland (`hypr`): runtime exec binds running `wl-dictate-toggle --verb`.
//! - KDE Plasma 6 and GNOME (`portal`): the XDG GlobalShortcuts portal. The
//!   desktop asks the user to confirm the keys; Activated / Deactivated
//!   become the same verbs the socket delivers (see `App::verb`).
//!
//! [REH][CA]

mod hypr;
mod portal;

use std::collections::BTreeSet;
use std::sync::mpsc::Sender;

use wldictate_core::hotkey::KeySpec;

use super::core::Mode;
use super::msg::Msg;

pub use hypr::HyprlandBackend;
pub use portal::{PortalBackend, available as portal_available};

/// What a hotkey does when pressed or released.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyAction {
    Toggle(Mode),
    HoldStart(Mode),
    HoldStop,
}

impl HotkeyAction {
    /// The tray verb (what `App::verb` and the toggle socket understand).
    pub fn verb(self) -> &'static str {
        match self {
            HotkeyAction::Toggle(Mode::Standard) => "toggle",
            HotkeyAction::Toggle(Mode::Contextual) => "toggle-contextual",
            HotkeyAction::HoldStart(Mode::Standard) => "hold-start",
            HotkeyAction::HoldStart(Mode::Contextual) => "hold-start-contextual",
            HotkeyAction::HoldStop => "hold-stop",
        }
    }
}

/// How a key drives its action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyMode {
    /// Press to start, press again to stop.
    Toggle,
    /// Hold to dictate, release to stop.
    Hold,
}

impl HotkeyMode {
    /// From the config text; anything unknown is a toggle.
    pub fn parse(text: &str) -> Self {
        if text == "hold" {
            Self::Hold
        } else {
            Self::Toggle
        }
    }
}

/// One hotkey to have live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bind {
    /// Stable shortcut id: "dictation" or "contextual".
    pub id: &'static str,
    pub trigger: KeySpec,
    pub mode: HotkeyMode,
}

impl Bind {
    fn dictation_mode(&self) -> Mode {
        if self.id == "contextual" {
            Mode::Contextual
        } else {
            Mode::Standard
        }
    }

    /// Action on key press.
    pub fn press(&self) -> HotkeyAction {
        let mode = self.dictation_mode();
        match self.mode {
            HotkeyMode::Toggle => HotkeyAction::Toggle(mode),
            HotkeyMode::Hold => HotkeyAction::HoldStart(mode),
        }
    }

    /// Action on key release (hold mode only).
    pub fn release(&self) -> Option<HotkeyAction> {
        (self.mode == HotkeyMode::Hold).then_some(HotkeyAction::HoldStop)
    }

    /// Shown wherever the compositor lists shortcuts. Always starts with
    /// "wl-dictate:" (how the Hyprland backend recognises its own binds).
    pub fn description(&self) -> &'static str {
        match (self.id, self.mode) {
            ("contextual", HotkeyMode::Hold) => "wl-dictate: contextual push-to-talk",
            ("contextual", HotkeyMode::Toggle) => "wl-dictate: contextual toggle",
            (_, HotkeyMode::Hold) => "wl-dictate: push-to-talk",
            (_, HotkeyMode::Toggle) => "wl-dictate: toggle dictation",
        }
    }
}

/// The config's hotkeys as binds. Contextual only while enabled; a key
/// already used by an earlier bind is dropped; empty or invalid = off.
pub fn wanted(dictation: (&str, &str), contextual: (&str, &str), contextual_on: bool) -> Vec<Bind> {
    let mut out: Vec<Bind> = Vec::new();
    let mut seen = BTreeSet::new();
    for (id, (key, mode), on) in [
        ("dictation", dictation, true),
        ("contextual", contextual, contextual_on),
    ] {
        let Ok(trigger) = KeySpec::parse(key) else {
            continue;
        };
        if on && seen.insert((trigger.modmask(), trigger.key.to_ascii_lowercase())) {
            out.push(Bind {
                id,
                trigger,
                mode: HotkeyMode::parse(mode),
            });
        }
    }
    out
}

/// `(remove, add)`: what turns the `installed` binds into `wanted`.
pub fn diff(installed: &[Bind], wanted: &[Bind]) -> (Vec<Bind>, Vec<Bind>) {
    let gone = installed.iter().filter(|b| !wanted.contains(b));
    let new = wanted.iter().filter(|b| !installed.contains(b));
    (gone.cloned().collect(), new.cloned().collect())
}

/// What an `apply` did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ApplyReport {
    /// Ids now live.
    pub bound: Vec<&'static str>,
    /// `(id, why)` for binds left out (key taken, compositor refused).
    pub skipped: Vec<(&'static str, String)>,
    /// `(id, key text)` as the desktop ACTUALLY bound it (the user may have
    /// picked another key in the system dialog); empty = as configured.
    pub shown: Vec<(&'static str, String)>,
    /// The desktop still waits for the user: this text is the notice
    /// (the final report follows as `Msg::HotkeysBound`).
    pub pending: Option<String>,
}

/// Makes hotkeys live in one kind of session.
pub trait HotkeyBackend {
    /// Bring the live binds to exactly `binds` (unbind old, bind new).
    fn apply(&mut self, binds: &[Bind]) -> Result<ApplyReport, String>;

    /// The compositor dropped its runtime binds (config reload): put
    /// `binds` back. Backends that keep their own registration can leave
    /// the default.
    fn reapply(&mut self, binds: &[Bind]) -> Result<ApplyReport, String> {
        self.apply(binds)
    }

    /// The settings window is capturing a key. A backend that can stay
    /// registered meanwhile (and just ignores presses) returns `true`; the
    /// default `false` makes the tray lift every bind instead.
    fn set_muted(&mut self, _muted: bool) -> bool {
        false
    }

    /// Remove everything this backend installed (tray exit).
    fn clear(&mut self);

    /// Why hotkeys cannot work here; `None` when they can.
    fn unsupported(&self) -> Option<&str> {
        None
    }
}

/// Session without a hotkey backend yet: reports why.
pub struct Unsupported {
    reason: String,
}

impl HotkeyBackend for Unsupported {
    fn apply(&mut self, _: &[Bind]) -> Result<ApplyReport, String> {
        Err(self.reason.clone())
    }

    fn clear(&mut self) {}

    fn unsupported(&self) -> Option<&str> {
        Some(&self.reason)
    }
}

/// Is this a Hyprland session? Those use runtime binds, never the portal
/// (which there needs a hand-written config line).
pub fn is_hyprland_session() -> bool {
    let set = |k: &str| std::env::var_os(k).is_some_and(|v| !v.is_empty());
    let desktop = std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default();
    set("HYPRLAND_INSTANCE_SIGNATURE") || desktop.split(':').any(|d| d == "Hyprland")
}

/// Shown when the session has neither Hyprland nor a shortcuts portal.
pub const NO_PORTAL: &str = "This desktop has no global shortcuts portal; use the tray menu";

/// The backend for this session: Hyprland runtime binds there (the reload
/// listener starts with it), else the GlobalShortcuts portal when the
/// desktop offers it, else [`Unsupported`].
pub fn backend_for_session(tx: Sender<Msg>) -> Box<dyn HotkeyBackend> {
    if is_hyprland_session() {
        if super::hyprland::setup_wanted() {
            return Box::new(HyprlandBackend::new(tx));
        }
        let reason = "Hotkeys need Hyprland for now".to_owned();
        return Box::new(Unsupported { reason });
    }
    if portal_available() {
        return Box::new(PortalBackend::new(tx));
    }
    Box::new(Unsupported {
        reason: NO_PORTAL.to_owned(),
    })
}

#[cfg(test)]
mod live;
#[cfg(test)]
mod tests;
