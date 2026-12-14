//! Controller side of the recording pill (`set_icon`'s OSD half,
//! `_place_osd`, `_remember_osd_position`): when to show and hide it, where
//! it goes, and saving where the user dragged it.

use std::time::{Duration, Instant};

use wldictate_core::config::raw::{Map, Raw};

use super::core::Mode;
use super::schema::set_path;
use super::{hypripc, osd, view};

/// The pill maps asynchronously after show(): poll Hyprland for it.
const PLACE_DELAY: Duration = Duration::from_millis(60);
const PLACE_RETRIES: u32 = 8;
/// Default pill gap above the bottom edge of its monitor (px).
const BOTTOM_GAP: i64 = 48;

#[derive(Default)]
pub struct Pill {
    pub enabled: bool,
    visible: bool,
    placed_at: Option<(i64, i64)>,
    place_due: Option<(Instant, u32)>,
}

/// The text on the pill.
pub fn label(mode: Mode) -> String {
    match mode {
        Mode::Standard => "🎤 Dictating".into(),
        Mode::Contextual => "🎤 Dictating · contextual".into(),
    }
}

impl Pill {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn show(&mut self, mode: Mode, now: Instant) {
        if !self.enabled {
            return;
        }
        let was_visible = std::mem::replace(&mut self.visible, true);
        osd::show(label(mode));
        if !was_visible {
            self.place_due = Some((now + PLACE_DELAY, 0));
        }
    }

    /// Hide the pill; true when the user had moved it (config changed).
    pub fn hide(&mut self, cfg: &mut Map) -> bool {
        if !self.enabled {
            return false;
        }
        let moved = self.remember_position(cfg);
        self.visible = false;
        self.place_due = None;
        osd::hide();
        moved
    }

    pub fn destroy(&mut self) {
        self.enabled = false;
        self.visible = false;
        self.place_due = None;
        osd::destroy();
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        self.place_due.map(|(t, _)| t)
    }

    pub fn tick(&mut self, now: Instant, cfg: &Map) {
        if let Some((_, attempt)) = self.place_due.filter(|(t, _)| *t <= now) {
            self.place_due = None;
            self.place(attempt, now, cfg);
        }
    }

    /// Move the freshly mapped pill to the saved spot (or the default) and
    /// note where it ended up, so a later drag can be detected.
    fn place(&mut self, attempt: u32, now: Instant, cfg: &Map) {
        if !self.visible {
            return;
        }
        let Some(mut current) = hypripc::window_position(osd::TITLE) else {
            if attempt < PLACE_RETRIES {
                self.place_due = Some((now + PLACE_DELAY, attempt + 1));
            }
            return;
        };
        let saved = (number(cfg, "ui.osd_x"), number(cfg, "ui.osd_y"));
        let usable = saved.0 >= 0 && saved.1 >= 0 && hypripc::on_some_monitor(saved.0, saved.1);
        let target = if usable {
            Some(saved)
        } else {
            hypripc::default_position(osd::TITLE, BOTTOM_GAP)
        };
        if let Some(t) = target.filter(|t| *t != current)
            && hypripc::move_window(osd::TITLE, t.0, t.1)
        {
            current = t;
        }
        self.placed_at = Some(current);
    }

    /// Persist the pill's position if the user dragged it.
    fn remember_position(&mut self, cfg: &mut Map) -> bool {
        if !self.visible {
            return false;
        }
        let Some(current) = hypripc::window_position(osd::TITLE) else {
            return false;
        };
        if Some(current) == self.placed_at || current.0 < 0 || current.1 < 0 {
            return false; // negative layout coords collide with "unset"
        }
        set_path(cfg, "ui.osd_x", Raw::Int(current.0.into()));
        set_path(cfg, "ui.osd_y", Raw::Int(current.1.into()));
        self.placed_at = Some(current);
        true
    }
}

fn number(cfg: &Map, path: &str) -> i64 {
    view::number(cfg, path) as i64
}
