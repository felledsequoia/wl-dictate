//! Shared test doubles: a scripted decoder, a screen-modelling device and
//! `CorrectingEmitter` over `Regions` (what `wldictate/emitter.py`'s
//! `CorrectingEmitter` did, minus the real keyboard). [CA]
#![allow(dead_code)]

pub mod harness;
pub mod synth;

use wldictate_core::regions::{MAX_BACKSPACES, Regions, Sync};

/// Fake output device: records `(backspaces, text)` ops and models the
/// screen; can be told to fail.
#[derive(Default)]
pub struct Device {
    pub ops: Vec<(i64, String)>,
    pub screen: String,
    pub fail: bool,
}

impl Device {
    /// `rewrite(backspaces, text)`; `None` = the device failed.
    pub fn rewrite(&mut self, backspaces: i64, text: &str) -> Option<String> {
        if self.fail {
            return None;
        }
        self.ops.push((backspaces, text.to_owned()));
        let keep = self.screen.chars().count() as i64 - backspaces;
        let kept: String = self.screen.chars().take(keep.max(0) as usize).collect();
        self.screen = kept + text;
        Some(text.to_owned())
    }
}

/// `CorrectingEmitter` over a [`Device`].
#[derive(Default)]
pub struct Correcting {
    pub device: Device,
    pub regions: Regions,
}

impl Correcting {
    pub fn begin_utterance(&mut self, carry: bool) {
        self.regions.begin_utterance(carry);
    }

    /// `sync(desired, max_backspaces=cap)`.
    pub fn sync_cap(&mut self, desired: &str, cap: i64) -> bool {
        let plan = match self.regions.plan(desired, cap) {
            Sync::Frozen => return false,
            Sync::Noop => return true,
            Sync::Rewrite(p) => p,
        };
        match self.device.rewrite(plan.backspaces, &plan.suffix) {
            None => {
                self.regions.freeze();
                false
            }
            Some(typed) => {
                self.regions.commit(plan.keep, &typed);
                true
            }
        }
    }

    pub fn sync(&mut self, desired: &str) -> bool {
        self.sync_cap(desired, MAX_BACKSPACES)
    }

    /// Append-only compatibility path.
    pub fn emit(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        let desired = format!("{}{text}", self.regions.logical());
        self.sync(&desired)
    }
}
