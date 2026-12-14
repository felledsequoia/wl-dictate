//! KDE Plasma 6 / GNOME backend: the XDG Desktop Portal `GlobalShortcuts`
//! interface. The desktop shows its own confirmation dialog the first time
//! a set of keys is bound; the key it reports back (the user may have chosen
//! another one) is what the notices show. Portals cannot rebind a live
//! session reliably, so a changed set closes the session and opens a new
//! one. The D-Bus side lives on its own thread (`wire`). [REH][SFT][CA]

mod appinfo;
mod wire;

#[cfg(test)]
mod live_tests;
#[cfg(test)]
mod mock_tests;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use super::{ApplyReport, Bind, HotkeyBackend};
use crate::tray::msg::Msg;

pub use wire::available;

/// Toast while the desktop's dialog is open.
pub const CONFIRM_NOTICE: &str = "Confirm the shortcuts in the system dialog";

/// What the session thread found out; shared with the backend.
pub type Outcome = Arc<Mutex<Option<Result<ApplyReport, String>>>>;

/// The tray message for key `id` going down (`pressed`) or up, if any.
pub fn msg_for(binds: &[Bind], id: &str, pressed: bool) -> Option<Msg> {
    let b = binds.iter().find(|b| b.id == id)?;
    let action = if pressed {
        Some(b.press())
    } else {
        b.release()
    };
    action.map(|a| Msg::Verb(a.verb().into()))
}

/// `(id, {description, preferred_trigger})` for `BindShortcuts`.
pub fn shortcut_specs(binds: &[Bind]) -> Vec<(&'static str, String, String)> {
    let spec = |b: &Bind| (b.id, b.description().to_owned(), b.trigger.to_xdg_trigger());
    binds.iter().map(spec).collect()
}

/// The report for what the portal bound: `accepted` is `(id, trigger text)`.
/// A shortcut the desktop lists with no key (GNOME shows it "Disabled" when
/// it cannot use the preferred trigger) is not bound.
pub fn report_for(binds: &[Bind], accepted: &[(String, String)]) -> ApplyReport {
    let mut report = ApplyReport::default();
    for b in binds {
        match accepted.iter().find(|(id, _)| id == b.id) {
            Some((_, text)) if !text.is_empty() => {
                report.bound.push(b.id);
                report.shown.push((b.id, text.clone()));
            }
            Some(_) => report.skipped.push((b.id, "no key assigned".into())),
            None => report.skipped.push((b.id, "not confirmed".into())),
        }
    }
    report
}

/// Registers the binds with the desktop's shortcuts portal.
pub struct PortalBackend {
    tx: Sender<Msg>,
    current: Vec<Bind>,
    worker: Option<wire::Worker>,
    outcome: Outcome,
    muted: Arc<AtomicBool>,
}

impl PortalBackend {
    pub fn new(tx: Sender<Msg>) -> Self {
        Self {
            tx,
            current: Vec::new(),
            worker: None,
            outcome: Outcome::default(),
            muted: Arc::new(AtomicBool::new(false)),
        }
    }

    fn stop(&mut self) {
        if let Some(w) = self.worker.take() {
            w.stop();
        }
        self.current.clear();
    }

    fn state(&self) -> Result<ApplyReport, String> {
        let known = self.outcome.lock().ok().and_then(|o| o.clone());
        known.unwrap_or_else(|| Ok(pending()))
    }
}

fn pending() -> ApplyReport {
    ApplyReport {
        pending: Some(CONFIRM_NOTICE.into()),
        ..ApplyReport::default()
    }
}

impl HotkeyBackend for PortalBackend {
    fn apply(&mut self, binds: &[Bind]) -> Result<ApplyReport, String> {
        if self.worker.is_some() && binds == self.current {
            return self.state();
        }
        self.stop();
        if binds.is_empty() {
            return Ok(ApplyReport::default());
        }
        self.outcome = Outcome::default();
        let job = wire::Job {
            binds: binds.to_vec(),
            tx: self.tx.clone(),
            muted: self.muted.clone(),
            outcome: self.outcome.clone(),
        };
        self.worker = Some(wire::start(job)?);
        self.current = binds.to_vec();
        Ok(pending())
    }

    fn set_muted(&mut self, muted: bool) -> bool {
        self.muted.store(muted, Ordering::Relaxed);
        true
    }

    fn clear(&mut self) {
        self.stop();
    }
}
