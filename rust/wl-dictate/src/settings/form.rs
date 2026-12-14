//! The settings form: all editor state plus the Python window's logic
//! (`SettingsWindow._current/_load/_reset_page/_mark_dirty/_save`).

use std::path::Path;

use wldictate_core::config::raw::{Map, Raw, get};

use super::extras::{
    BACKENDS, PROFILE_FIELDS, Profiles, effective_words_path, ensure_words_file, key_status,
    words_file_status, write_key_file,
};
use super::fields::{Choice, Field, Val};
use super::links;
use super::model::{changed_paths, get_path, needs_worker_restart, set_path};
use super::save::{Saved, persist, problems};
use super::schema::{Kind, Page, page_shown, pages, shown_index};

pub const ABOUT: &str = "About";
const NO_CHANGES: &str = "No unsaved changes.";
const KEY_HINT: &str = "Enter a key and a key file path first.";
const SPEC_NOTE: &str = "Edit any endpoint; the one used is chosen above.";

// Ids of the rows that are not one setting each, after the fields' ids.
// A row with a button after its control presses `id + 1`.
const X_PICKER: usize = 0;
const X_ADD: usize = 1; // "Add endpoint", the picker row's button
const X_BACKEND: usize = 2;
const X_FIELD: usize = 3; // 4 profile text fields
const X_KEY: usize = 7;
const X_STORE: usize = 8; // "Store key", the key row's button
const X_OPEN: usize = 9; // config file
const X_LOG: usize = 10; // worker log
// The words-file row: its buttons press `X_LEX_OPEN`, `+ 1` and `+ 2`.
const X_LEX_OPEN: usize = 11;
const X_LEX_BROWSE: usize = 12;
const X_LEX_RESET: usize = 13;
// The icon links row: its buttons press `X_LINKS` + 0..3.
const X_LINKS: usize = 14;
const LEX_PATH: &str = "lexicon.mined_path";
const LEX_SWITCH: &str = "lexicon.use_mined";

/// Runtime options for the device and GPU pickers.
#[derive(Debug, Clone, Default)]
pub struct Dynamic {
    pub devices: Vec<String>,
    /// `(pci address, label)`.
    pub gpus: Vec<(String, String)>,
}

/// Files listed on the About page.
#[derive(Debug, Clone)]
pub struct Files {
    pub config: String,
    pub log: String,
}

/// What the UI layer must do after an edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    None,
    /// Re-render the current page (state changed that widgets cannot show).
    Rebuild,
    /// Open this path with the desktop's handler.
    Open(String),
    /// Pick a words file (the portal dialog); starts in this folder.
    Browse(String),
    /// Ask for a new endpoint name (Python's `QInputDialog`).
    AskName,
    /// Capture the next key press for this hotkey field.
    CaptureKey(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub enum SaveResult {
    NothingToSave,
    Saved(Saved),
    Failed(String),
}

pub struct Form {
    original: Map,
    defaults: Map,
    fields: Vec<Field>,
    page_start: Vec<usize>,
    prof: Profiles,
    key_input: String,
    key_note: String,
    /// Why the words file could not be created, shown under the row.
    lex_note: String,
    files: Files,
}

fn device_choices(names: &[String], saved: Option<&str>) -> Vec<Choice> {
    let mut all: Vec<String> = names.to_vec();
    if let Some(s) = saved.filter(|s| !s.is_empty() && !names.iter().any(|n| n == s)) {
        all.push(s.to_owned()); // unplugged now; keep the choice visible
    }
    let mut out: Vec<Choice> = vec![(None, "System default".into())];
    out.extend(all.into_iter().map(|n| (Some(n.clone()), n)));
    out
}

fn gpu_choices(gpus: &[(String, String)]) -> Vec<Choice> {
    let mut out: Vec<Choice> = vec![(Some(String::new()), "Automatic".into())];
    out.extend(gpus.iter().map(|(p, l)| (Some(p.clone()), l.clone())));
    out
}

impl Form {
    pub fn new(original: Map, defaults: Map, dynamic: &Dynamic, files: Files) -> Self {
        let saved = get(&original, "input_device_name").and_then(|r| match r {
            Raw::Str(s) => Some(s.as_str()),
            _ => None,
        });
        let (mut fields, mut page_start) = (Vec::new(), Vec::new());
        for page in pages() {
            page_start.push(fields.len());
            for s in page.groups.iter().flat_map(|g| g.settings) {
                let choices = match s.kind {
                    Kind::Device => Some(device_choices(&dynamic.devices, saved)),
                    Kind::Gpu => Some(gpu_choices(&dynamic.gpus)),
                    _ => None,
                };
                fields.push(Field::new(s, choices));
            }
        }
        let mut form = Self {
            original: original.clone(),
            defaults,
            fields,
            page_start,
            prof: Profiles::default(),
            key_input: String::new(),
            key_note: String::new(),
            lex_note: String::new(),
            files,
        };
        form.load(&original);
        form
    }

    pub fn nav(&self) -> Vec<String> {
        let mut nav: Vec<String> = pages()
            .filter(|p| page_shown(p))
            .map(|p| p.title.to_owned())
            .collect();
        nav.push(ABOUT.to_owned());
        nav
    }

    fn xid(&self, x: usize) -> usize {
        self.fields.len() + x
    }

    // ── Data ─────────────────────────────────────────────────────────────

    fn load(&mut self, data: &Map) {
        for f in &mut self.fields {
            f.set(get_path(data, f.s.path));
        }
        self.prof.load(data);
        self.refresh_profile_choices();
        self.key_note = key_status(&cloud_of(data));
    }

    /// `_current`: the original with every editor's value applied.
    pub fn current(&self) -> Map {
        let mut data = self.original.clone();
        set_path(
            &mut data,
            "contextual.profiles",
            Raw::Map(self.prof.map.clone()),
        );
        for f in &self.fields {
            set_path(&mut data, f.s.path, f.get());
        }
        data
    }

    fn refresh_profile_choices(&mut self) {
        let labels = self.prof.labels();
        for f in self.fields.iter_mut().filter(|f| f.s.kind == Kind::Profile) {
            let current = f.get();
            f.choices = labels
                .iter()
                .map(|(n, l)| (Some(n.clone()), l.clone()))
                .collect();
            let hit = f
                .choices
                .iter()
                .position(|(v, _)| matches!((v, &current), (Some(a), Raw::Str(b)) if a == b));
            f.val = Val::Pick(hit.unwrap_or(0));
        }
    }

    /// `_mark_dirty`: the footer text and whether Save is enabled.
    pub fn status(&self) -> (String, bool) {
        let changed = changed_paths(&self.original, &self.current());
        if changed.is_empty() {
            return (NO_CHANGES.to_owned(), false);
        }
        let n = changed.len();
        let tail = if needs_worker_restart(&changed) {
            "Saving restarts the dictation engine (a few seconds)."
        } else {
            "Applied instantly."
        };
        (format!("{n} unsaved change(s). {tail}"), true)
    }

    /// `_reset_page`: the page's settings back to defaults (not the
    /// microphone: "default" for a device is meaningless).
    pub fn reset_page(&mut self, shown: usize) {
        let Some(p) = pages().nth(shown_index(shown)) else {
            return;
        };
        let mut data = self.current();
        for s in p.groups.iter().flat_map(|g| g.settings) {
            if s.kind == Kind::Device {
                continue;
            }
            if let Some(d) = get_path(&self.defaults, s.path) {
                set_path(&mut data, s.path, d.clone());
            }
        }
        self.load(&data);
    }

    /// `_save`: validate, merge into the file, remember the new baseline.
    pub fn save(&mut self, path: &Path) -> SaveResult {
        let data = self.current();
        if changed_paths(&self.original, &data).is_empty() {
            return SaveResult::NothingToSave;
        }
        let bad = problems(&data);
        if !bad.is_empty() {
            return SaveResult::Failed(format!("Not saved: {}", bad.join("; ")));
        }
        match persist(path, &self.original, &data) {
            Ok(saved) => {
                self.original = data;
                SaveResult::Saved(saved)
            }
            Err(e) => SaveResult::Failed(format!("Could not save the config: {e}")),
        }
    }
}

fn cloud_of(data: &Map) -> Map {
    match get_path(data, "cloud") {
        Some(Raw::Map(m)) => m.clone(),
        _ => Map::new(),
    }
}

mod edit;
mod render;

#[cfg(test)]
mod tests;
