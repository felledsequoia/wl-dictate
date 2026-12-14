//! The settings form: all editor state plus the Python window's logic
//! (`SettingsWindow._current/_load/_reset_page/_mark_dirty/_save`).

use std::path::Path;

use wldictate_core::config::raw::{Map, Raw, get};

use super::extras::{BACKENDS, PROFILE_FIELDS, Profiles, key_status, write_key_file};
use super::fields::{Choice, Field, Val};
use super::model::{changed_paths, get_path, needs_worker_restart, set_path};
use super::save::{Saved, persist, problems};
use super::schema::{Kind, Page, pages};
use super::view::{GroupView, PageView, RowView};

pub const ABOUT: &str = "About";
const NO_CHANGES: &str = "No unsaved changes.";
const KEY_HINT: &str = "Enter a key and a key file path first.";
const SPEC_NOTE: &str = "Edit any endpoint; the one used is chosen above.";

// Ids of the rows that are not one setting each, after the fields' ids.
const X_PICKER: usize = 0;
const X_BACKEND: usize = 1;
const X_FIELD: usize = 2; // 4 profile text fields
const X_NAME: usize = 6;
const X_ADD: usize = 7;
const X_KEY: usize = 8;
const X_STORE: usize = 9;
const X_OPEN: usize = 10; // config file
const X_LOG: usize = 11; // worker log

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
    new_name: String,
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
            new_name: String::new(),
            files,
        };
        form.load(&original);
        form
    }

    pub fn nav(&self) -> Vec<String> {
        let mut nav: Vec<String> = pages().map(|p| p.title.to_owned()).collect();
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
    pub fn reset_page(&mut self, page: usize) {
        let Some(p) = pages().nth(page) else { return };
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

    // ── Edits ────────────────────────────────────────────────────────────

    fn field_mut(&mut self, id: i32) -> Option<&mut Field> {
        self.fields.get_mut(usize::try_from(id).ok()?)
    }

    pub fn toggled(&mut self, id: i32, on: bool) {
        if let Some(f) = self.field_mut(id) {
            f.val = Val::Bool(on);
        }
    }

    pub fn number_edited(&mut self, id: i32, text: &str) {
        if let Some(f) = self.field_mut(id) {
            f.edit_number(text);
        }
    }

    pub fn number_commit(&mut self, id: i32, text: &str) -> String {
        self.field_mut(id)
            .map_or_else(String::new, |f| f.commit_number(text))
    }

    pub fn number_step(&mut self, id: i32, dir: i32) -> String {
        self.field_mut(id).map_or_else(String::new, |f| f.step(dir))
    }

    pub fn text_edited(&mut self, id: i32, text: &str) {
        let Ok(id) = usize::try_from(id) else { return };
        if id < self.fields.len() {
            self.fields[id].val = Val::Text(text.to_owned());
            return;
        }
        match id - self.fields.len() {
            x if (X_FIELD..X_FIELD + PROFILE_FIELDS.len()).contains(&x) => {
                self.prof.set(PROFILE_FIELDS[x - X_FIELD].0, text);
            }
            X_NAME => self.new_name = text.to_owned(),
            X_KEY => self.key_input = text.to_owned(),
            _ => {}
        }
    }

    pub fn chosen(&mut self, id: i32, index: i32) -> Effect {
        let (Ok(id), Ok(i)) = (usize::try_from(id), usize::try_from(index)) else {
            return Effect::None;
        };
        if id < self.fields.len() {
            return self.choose_field(id, i);
        }
        match id - self.fields.len() {
            X_PICKER if i < self.prof.map.len() => {
                self.prof.shown = i;
                Effect::Rebuild
            }
            X_BACKEND if i < BACKENDS.len() => {
                self.prof.set("backend", BACKENDS[i].0);
                Effect::None
            }
            _ => Effect::None,
        }
    }

    fn choose_field(&mut self, id: usize, i: usize) -> Effect {
        let f = &mut self.fields[id];
        let Some((value, label)) = f.choices.get(i).cloned() else {
            return Effect::None;
        };
        if f.s.kind == Kind::Combo {
            f.val = Val::Text(value.unwrap_or(label));
            return Effect::Rebuild;
        }
        f.val = Val::Pick(i);
        Effect::None
    }

    pub fn pressed(&mut self, id: i32) -> Effect {
        let Ok(id) = usize::try_from(id) else {
            return Effect::None;
        };
        match id.checked_sub(self.fields.len()) {
            Some(X_ADD) => self.add_profile(),
            Some(X_STORE) => self.store_key(),
            Some(x @ X_OPEN) | Some(x @ 11) => {
                let path = if x == X_OPEN {
                    &self.files.config
                } else {
                    &self.files.log
                };
                Effect::Open(path.clone())
            }
            _ => Effect::None,
        }
    }

    fn add_profile(&mut self) -> Effect {
        let name = self.new_name.clone();
        if !self.prof.add(&name) {
            return Effect::None;
        }
        self.new_name.clear();
        self.refresh_profile_choices();
        Effect::Rebuild
    }

    fn store_key(&mut self) -> Effect {
        let cloud = cloud_of(&self.current());
        let file = get(&cloud, "api_key_file")
            .map_or("", Raw::as_str)
            .to_owned();
        let key = self.key_input.trim().to_owned();
        if key.is_empty() || file.is_empty() {
            self.key_note = KEY_HINT.to_owned();
        } else if let Err(e) = write_key_file(&file, &key) {
            let why = e.to_string();
            let why = why.split(" (os error").next().unwrap_or(&why).to_owned();
            self.key_note = format!("Could not write the key file: {why}");
        } else {
            self.key_input.clear(); // never keep a typed secret around
            self.key_note = format!("{} Restart applies it.", key_status(&cloud));
        }
        Effect::Rebuild
    }

    // ── Rendering ────────────────────────────────────────────────────────

    pub fn view(&mut self, page: usize) -> PageView {
        self.refresh_profile_choices();
        let Some(p) = pages().nth(page) else {
            return self.about_view();
        };
        let mut view = PageView {
            title: p.title.into(),
            subtitle: p.subtitle.into(),
            groups: self.setting_groups(p, self.page_start[page]),
        };
        match p.key {
            "contextual" => view.groups.push(self.endpoint_group()),
            "cloud" => view.groups.push(self.key_group()),
            _ => {}
        }
        view
    }

    fn setting_groups(&self, page: &Page, start: usize) -> Vec<GroupView> {
        let mut next = start;
        let mut out = Vec::new();
        for g in page.groups {
            let mut rows = Vec::new();
            for _ in g.settings {
                rows.push(field_row(next, &self.fields[next]));
                next += 1;
            }
            out.push(GroupView {
                title: g.title.into(),
                rows,
            });
        }
        out
    }

    fn endpoint_group(&self) -> GroupView {
        let names = self.prof.names();
        let mut rows = vec![
            RowView::new(0, "note", SPEC_NOTE),
            RowView::new(self.xid(X_PICKER), "choice", "Endpoint")
                .choices(names.clone(), self.prof.shown),
            RowView::new(self.xid(X_NAME), "linebutton", "New endpoint")
                .placeholder("Endpoint name")
                .text(&self.new_name)
                .caption("Add endpoint"),
        ];
        if !names.is_empty() {
            let backends = BACKENDS.iter().map(|(_, l)| (*l).to_owned()).collect();
            rows.push(
                RowView::new(self.xid(X_BACKEND), "choice", "API type")
                    .choices(backends, self.prof.backend_index()),
            );
            for (i, (key, label, hint)) in PROFILE_FIELDS.iter().enumerate() {
                rows.push(
                    RowView::new(self.xid(X_FIELD + i), "line", label)
                        .placeholder(hint)
                        .text(self.prof.field(key)),
                );
            }
        }
        GroupView {
            title: "LLM endpoints".into(),
            rows,
        }
    }

    fn key_group(&self) -> GroupView {
        let hint = "Paste API key (saved to the key file, mode 600)";
        let mut store = RowView::new(self.xid(X_KEY), "linebutton", "API key")
            .placeholder(hint)
            .caption("Store key");
        store.secret = true;
        GroupView {
            title: "Store API key".into(),
            rows: vec![RowView::new(0, "note", &self.key_note), store],
        }
    }

    fn about_view(&self) -> PageView {
        let file = |x: usize, label: &str, path: &str| {
            RowView::new(self.xid(x), "button", label)
                .help(path)
                .caption("Open")
        };
        PageView {
            title: ABOUT.into(),
            subtitle: "Files and diagnostics".into(),
            groups: vec![GroupView {
                title: "Files".into(),
                rows: vec![
                    file(X_OPEN, "Config file", &self.files.config),
                    file(X_LOG, "Worker log", &self.files.log),
                ],
            }],
        }
    }
}

fn cloud_of(data: &Map) -> Map {
    match get_path(data, "cloud") {
        Some(Raw::Map(m)) => m.clone(),
        _ => Map::new(),
    }
}

fn field_row(id: usize, f: &Field) -> RowView {
    let s = f.s;
    let row = RowView::new(id, "line", s.label)
        .help(s.help)
        .placeholder(s.placeholder);
    match s.kind {
        Kind::Bool => RowView {
            kind: "bool",
            on: matches!(f.val, Val::Bool(true)),
            ..row
        },
        Kind::Int | Kind::Float => RowView {
            kind: "number",
            text: f.number_text(),
            suffix: f.suffix_shown(),
            ..row
        },
        Kind::Choice | Kind::Device | Kind::Profile | Kind::Gpu => {
            let index = if let Val::Pick(i) = f.val { i } else { 0 };
            let mut row = row.choices(f.choices.iter().map(|c| c.1.clone()).collect(), index);
            row.kind = "choice";
            row
        }
        Kind::Combo => {
            let mut row = row.text(f.text());
            row.choices = f.choices.iter().map(|c| c.1.clone()).collect();
            row.kind = "combo";
            row
        }
        Kind::Text | Kind::List | Kind::Map | Kind::Fixes => row.text(f.text()).with_kind("text"),
        Kind::Str => row.text(f.text()),
    }
}

impl RowView {
    fn with_kind(mut self, kind: &'static str) -> Self {
        self.kind = kind;
        self
    }
}

#[cfg(test)]
mod tests;
