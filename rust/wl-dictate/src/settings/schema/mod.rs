//! Declarative description of every setting (port of
//! `wldictate/settings_schema.py`; the `page_*` tables are generated from
//! it by `utils/dump_settings_schema.py`).

mod page_cloud;
mod page_contextual;
mod page_detection;
mod page_general;
mod page_handsfree;
mod page_interface;
mod page_streaming;
mod page_typing;

/// What editor a setting gets (`Setting.kind` in Python).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bool,
    Int,
    Float,
    Str,
    Choice,
    /// Editable choice.
    Combo,
    Text,
    /// One item per line.
    List,
    /// `key: value` lines.
    Map,
    /// Input microphone.
    Device,
    /// Contextual profile name.
    Profile,
    /// Graphics card, by PCI address.
    Gpu,
    /// Word fixes, `a -> b` lines.
    Fixes,
    /// A file path with Open / Browse / Reset buttons.
    File,
    /// A Hyprland key combo with Set… (capture) and Clear buttons.
    Hotkey,
    /// Seconds, shown and typed as "Never" / "45 min" / "2 hours"; preset
    /// `choices` are `(seconds, label)`.
    Duration,
}

/// One editable value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Setting {
    pub path: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    pub help: &'static str,
    /// `(value, label)`.
    pub choices: &'static [(&'static str, &'static str)],
    pub minimum: f64,
    pub maximum: f64,
    pub step: f64,
    pub decimals: u32,
    pub suffix: &'static str,
    /// Shown instead of the number at 0 (e.g. "Never").
    pub special_zero: &'static str,
    /// Applied without restarting the worker.
    pub live: bool,
    pub placeholder: &'static str,
}

pub const DEFAULT: Setting = Setting {
    path: "",
    label: "",
    kind: Kind::Str,
    help: "",
    choices: &[],
    minimum: 0.0,
    maximum: 0.0,
    step: 1.0,
    decimals: 2,
    suffix: "",
    special_zero: "",
    live: false,
    placeholder: "",
};

#[derive(Debug, Clone, Copy)]
pub struct Group {
    pub title: &'static str,
    pub settings: &'static [Setting],
}

#[derive(Debug, Clone, Copy)]
pub struct Page {
    pub key: &'static str,
    pub title: &'static str,
    pub subtitle: &'static str,
    pub groups: &'static [Group],
}

/// Every page, in sidebar order.
pub fn pages() -> impl Iterator<Item = &'static Page> {
    PAGES.iter().copied()
}

/// Pages hidden behind `crate::experimental` stay out of the window.
pub fn page_shown(p: &Page) -> bool {
    p.key != "contextual" || crate::experimental::contextual()
}

/// The schema index of the `shown`-th visible page (`usize::MAX` past the
/// end, so `pages().nth()` gives `None`: the About page).
pub fn shown_index(shown: usize) -> usize {
    pages()
        .enumerate()
        .filter(|(_, p)| page_shown(p))
        .nth(shown)
        .map_or(usize::MAX, |(i, _)| i)
}

/// A row is hidden with its feature (the contextual hotkey rows).
pub fn setting_shown(path: &str) -> bool {
    !crate::experimental::is_contextual_path(path) || crate::experimental::contextual()
}

static PAGES: [&Page; 8] = [
    &page_general::PAGE,
    &page_handsfree::PAGE,
    &page_typing::PAGE,
    &page_detection::PAGE,
    &page_streaming::PAGE,
    &page_contextual::PAGE,
    &page_cloud::PAGE,
    &page_interface::PAGE,
];

/// Dict settings whose keys are user data, not setting names.
pub const OPAQUE_MAPS: &[&str] = &["app_hints", "word_fixes"];

/// Paths only the tray uses (or forwards to the worker without a restart):
/// the `live` settings plus these three.
pub const EXTRA_LIVE: &[&str] = &["input_device", "ui.osd_x", "ui.osd_y"];

/// `LIVE_PATHS`.
pub fn is_live(path: &str) -> bool {
    EXTRA_LIVE.contains(&path)
        || pages()
            .flat_map(|p| p.groups)
            .flat_map(|g| g.settings)
            .any(|s| s.live && s.path == path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixture() -> Value {
        let text = include_str!("../../../tests/fixtures/settings_schema.json");
        serde_json::from_str(text).unwrap()
    }

    fn kind_name(k: Kind) -> &'static str {
        match k {
            Kind::Bool => "bool",
            Kind::Int => "int",
            Kind::Float => "float",
            Kind::Str => "str",
            Kind::Choice => "choice",
            Kind::Combo => "combo",
            Kind::Text => "text",
            Kind::List => "list",
            Kind::Map => "map",
            Kind::Device => "device",
            Kind::Profile => "profile",
            Kind::Gpu => "gpu",
            Kind::Fixes => "fixes",
            Kind::File => "file",
            Kind::Hotkey => "hotkey",
            Kind::Duration => "duration",
        }
    }

    fn check_setting(s: &Setting, j: &Value) {
        let at = |k: &str| &j[k];
        assert_eq!(at("path"), s.path);
        assert_eq!(at("label"), s.label, "{}", s.path);
        assert_eq!(at("kind"), kind_name(s.kind), "{}", s.path);
        assert_eq!(at("help"), s.help, "{}", s.path);
        assert_eq!(at("suffix"), s.suffix, "{}", s.path);
        assert_eq!(at("special_zero"), s.special_zero, "{}", s.path);
        assert_eq!(at("placeholder"), s.placeholder, "{}", s.path);
        assert_eq!(at("live"), s.live, "{}", s.path);
        assert_eq!(at("decimals"), s.decimals, "{}", s.path);
        for (key, got) in [
            ("minimum", s.minimum),
            ("maximum", s.maximum),
            ("step", s.step),
        ] {
            assert_eq!(at(key).as_f64(), Some(got), "{} {key}", s.path);
        }
        let choices: Vec<(&str, &str)> = at("choices")
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c[0].as_str().unwrap(), c[1].as_str().unwrap()))
            .collect();
        assert_eq!(choices, s.choices, "{}", s.path);
    }

    #[test]
    fn schema_matches_python() {
        let j = fixture();
        let want = j["pages"].as_array().unwrap();
        let got: Vec<&Page> = pages().collect();
        assert_eq!(want.len(), got.len());
        for (p, jp) in got.iter().zip(want) {
            assert_eq!(jp["key"], p.key);
            assert_eq!(jp["title"], p.title);
            assert_eq!(jp["subtitle"], p.subtitle);
            let jg = jp["groups"].as_array().unwrap();
            assert_eq!(jg.len(), p.groups.len(), "{}", p.key);
            for (g, jg) in p.groups.iter().zip(jg) {
                assert_eq!(jg["title"], g.title);
                let js = jg["settings"].as_array().unwrap();
                assert_eq!(js.len(), g.settings.len(), "{}", g.title);
                for (s, js) in g.settings.iter().zip(js) {
                    check_setting(s, js);
                }
            }
        }
    }

    #[test]
    fn live_paths_match_python() {
        let j = fixture();
        let want: Vec<&str> = j["live_paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let mut got: Vec<&str> = pages()
            .flat_map(|p| p.groups)
            .flat_map(|g| g.settings)
            .filter(|s| s.live)
            .map(|s| s.path)
            .chain(EXTRA_LIVE.iter().copied())
            .collect();
        got.sort_unstable();
        assert_eq!(got, want);
        assert!(is_live("ui.osd") && !is_live("engine"));
    }
}
