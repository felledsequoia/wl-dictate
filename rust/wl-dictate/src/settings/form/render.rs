//! Rendering: the form's state as `PageView`s for the slint side.

use super::*;
use crate::settings::duration;
use crate::settings::schema::{setting_shown, shown_index};
use crate::settings::view::{GroupView, PageView, RowView};

/// Title of the schema group holding the hotkey rows.
const HOTKEYS_GROUP: &str = "Hotkeys";
const CONFIRM_KEYS: &str = "Your desktop will ask you to confirm these keys once.";
const NO_PORTAL: &str = "This desktop has no global shortcuts portal; use the tray menu.";

/// What to tell the user about hotkeys here: nothing on Hyprland (bound
/// directly, see `tray::binds`), a confirmation hint where the desktop's
/// shortcuts portal is, else why they do not work. The portal check talks
/// to D-Bus, so it is done once.
fn hotkeys_note() -> Option<&'static str> {
    static NOTE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *NOTE.get_or_init(|| {
        if crate::tray::binds::is_hyprland_session() {
            None
        } else if crate::tray::binds::portal_available() {
            Some(CONFIRM_KEYS)
        } else {
            Some(NO_PORTAL)
        }
    })
}

impl Form {
    /// `shown` counts visible pages only (`schema::shown_index`).
    pub fn view(&mut self, shown: usize) -> PageView {
        self.refresh_profile_choices();
        let page = shown_index(shown);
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
            for s in g.settings {
                let f = &self.fields[next];
                if !setting_shown(s.path) {
                    next += 1;
                    continue;
                }
                rows.push(match f.s.kind {
                    Kind::File => self.words_file_row(f),
                    _ => field_row(next, f),
                });
                next += 1;
            }
            if let (HOTKEYS_GROUP, Some(note)) = (g.title, hotkeys_note()) {
                rows.insert(0, RowView::new(0, "note", note));
            }
            out.push(GroupView {
                title: g.title.into(),
                rows,
                plain: false,
            });
        }
        out
    }

    /// The words-file row: the path in use, how many words it holds, and
    /// the Open / Browse / Reset buttons (ids `X_LEX_OPEN` + 0..3).
    fn words_file_row(&self, f: &Field) -> RowView {
        let mut help = words_file_status(f.text());
        if !self.lex_note.is_empty() {
            help = format!("{help}\n{}", self.lex_note);
        }
        RowView::new(self.xid(X_LEX_OPEN), "file", f.s.label).help(&help)
    }

    fn endpoint_group(&self) -> GroupView {
        let names = self.prof.names();
        let backends = BACKENDS.iter().map(|(_, l)| (*l).to_owned()).collect();
        let mut rows = vec![
            RowView::new(0, "note", SPEC_NOTE),
            RowView::new(self.xid(X_PICKER), "pickeradd", "")
                .choices(names, self.prof.shown)
                .caption("Add endpoint"),
            RowView::new(self.xid(X_BACKEND), "choice", "API type")
                .choices(backends, self.prof.backend_index()),
        ];
        for (i, (key, label, hint)) in PROFILE_FIELDS.iter().enumerate() {
            rows.push(
                RowView::new(self.xid(X_FIELD + i), "line", label)
                    .placeholder(hint)
                    .text(self.prof.field(key)),
            );
        }
        GroupView {
            title: "LLM endpoints".into(),
            rows,
            plain: true,
        }
    }

    fn key_group(&self) -> GroupView {
        let hint = "Paste API key (saved to the key file, mode 600)";
        let mut store = RowView::new(self.xid(X_KEY), "linebutton", "")
            .placeholder(hint)
            .caption("Store key");
        store.secret = true;
        GroupView {
            title: "Store API key".into(),
            rows: vec![RowView::new(0, "note", &self.key_note), store],
            plain: true,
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
            groups: vec![
                GroupView {
                    plain: false,
                    title: "Files".into(),
                    rows: vec![
                        file(X_OPEN, "Config file", &self.files.config),
                        file(X_LOG, "Worker log", &self.files.log),
                    ],
                },
                self.links_group(),
            ],
        }
    }

    /// Icon links to the author plus the version line.
    fn links_group(&self) -> GroupView {
        let labels = links::LINKS.iter().map(|l| l.0.to_owned()).collect();
        GroupView {
            plain: true,
            title: "Author".into(),
            rows: vec![
                RowView::new(self.xid(X_LINKS), "links", "").choices(labels, 0),
                RowView::new(0, "note", &links::author_line()),
            ],
        }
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
            text: f.shown(),
            ..row
        },
        Kind::Choice | Kind::Device | Kind::Profile | Kind::Gpu => {
            let index = if let Val::Pick(i) = f.val { i } else { 0 };
            let mut row = row.choices(f.choices.iter().map(|c| c.1.clone()).collect(), index);
            row.kind = "choice";
            row
        }
        Kind::Duration => {
            let mut row = row.text(&duration::format(f.num())).placeholder("minutes");
            row.choices = f.choices.iter().map(|c| c.1.clone()).collect();
            row.kind = "combo";
            row
        }
        Kind::Combo => {
            let mut row = row.text(f.text());
            row.choices = f.choices.iter().map(|c| c.1.clone()).collect();
            row.kind = "combo";
            row
        }
        Kind::Text | Kind::List | Kind::Map | Kind::Fixes => row.text(f.text()).with_kind("text"),
        Kind::Hotkey => row.text(f.text()).placeholder("Off").with_kind("hotkey"),
        Kind::Str | Kind::File => row.text(f.text()),
    }
}

impl RowView {
    fn with_kind(mut self, kind: &'static str) -> Self {
        self.kind = kind;
        self
    }
}
