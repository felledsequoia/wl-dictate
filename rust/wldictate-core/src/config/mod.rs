//! `Config.from_dict`: merge user JSON over the defaults with type checks
//! ("bad value: warn and keep the default"), then validate ranges.
//! Port of `wldictate/config.py`; paths, load and save stay in Python.

mod contextual;
pub mod defaults;
pub mod dump;
pub mod raw;
mod validate;

pub use validate::normalize_phrase;

use defaults::NESTED;
use raw::{Key, Map, Raw};

/// Clean config (in `Config.to_dict()` shape) plus warnings, in order.
pub struct Normalized {
    pub config: Map,
    pub warnings: Vec<String>,
}

/// `Config.from_dict(raw)`, as a dict.
pub fn normalize(raw: &Raw) -> Normalized {
    let mut out = Normalized {
        config: defaults::config(),
        warnings: Vec::new(),
    };
    let Raw::Map(items) = raw else {
        out.warn("config root is not an object; using defaults");
        return out;
    };
    for (key, value) in items {
        out.merge_root(key, value);
    }
    validate::all(&mut out.config, &mut out.warnings);
    out
}

impl Normalized {
    fn warn(&mut self, msg: impl Into<String>) {
        self.warnings.push(msg.into());
    }

    fn merge_root(&mut self, key: &Key, value: &Raw) {
        let name = key.is_str.then_some(key.text.as_str());
        if name == Some("contextual") {
            match value {
                Raw::Map(m) => {
                    let ctx = raw::section(&mut self.config, "contextual");
                    contextual::apply(ctx, m, &mut self.warnings);
                }
                _ => self.warn("invalid section contextual; keeping defaults"),
            }
        } else if let Some(sec) = name.filter(|n| NESTED.contains(n)) {
            let Raw::Map(m) = value else {
                return self.warn(format!("invalid section {sec}; keeping defaults"));
            };
            let target = raw::section(&mut self.config, sec);
            for (k, v) in m {
                assign(
                    target,
                    k,
                    v,
                    &format!("{sec}.{}", k.text),
                    &mut self.warnings,
                );
            }
        } else {
            let mut root = std::mem::take(&mut self.config);
            assign(&mut root, key, value, &key.text, &mut self.warnings);
            self.config = root;
        }
    }
}

/// Set `obj[key] = value` if it has the field's type, else warn.
fn assign(obj: &mut Map, key: &Key, value: &Raw, path: &str, warnings: &mut Vec<String>) {
    // `contextual` is a section at the root only; `hotkeys.contextual` is a key.
    let section = path == key.text && key.text == "contextual";
    let known = key.is_str && !NESTED.contains(&key.text.as_str()) && !section;
    let Some(current) = raw::get(obj, &key.text).filter(|_| known) else {
        warnings.push(format!("unknown config key ignored: {path}"));
        return;
    };
    match accept(&key.text, current, value) {
        Some(v) => raw::set(obj, &key.text, v),
        None => warnings.push(format!("invalid value for {path}; keeping default")),
    }
}

/// The value to store, or None when `value` has the wrong type.
fn accept(key: &str, current: &Raw, value: &Raw) -> Option<Raw> {
    let ok = match (key, current) {
        // bool is an int subclass in Python, so it passes here.
        ("input_device", _) => {
            matches!(
                value,
                Raw::None | Raw::Int(_) | Raw::BigInt(_) | Raw::Bool(_)
            )
        }
        ("input_device_name", _) => matches!(value, Raw::None | Raw::Str(_)),
        (_, Raw::Bool(_)) => matches!(value, Raw::Bool(_)),
        (_, Raw::Int(_)) => matches!(value, Raw::Int(_) | Raw::BigInt(_)),
        (_, Raw::Float(_)) => return value.as_number().map(Raw::Float),
        (_, Raw::Str(_)) => matches!(value, Raw::Str(_)),
        (_, Raw::Map(_)) => value.is_str_map(),
        (_, Raw::List(_)) => value.is_str_list(),
        _ => false,
    };
    ok.then(|| value.clone())
}

#[cfg(test)]
mod tests {
    use super::raw::{get, map, num, text};
    use super::*;

    fn norm(items: Vec<(&str, Raw)>) -> Normalized {
        normalize(&Raw::Map(map(items)))
    }

    #[test]
    fn defaults_round_trip() {
        let d = Raw::Map(defaults::config());
        let n = normalize(&d);
        assert!(n.warnings.is_empty(), "{:?}", n.warnings);
        assert_eq!(Raw::Map(n.config), d);
    }

    #[test]
    fn hotkeys_normalize_off_and_invalid() {
        let sec = |k: &str, v: &str| Raw::Map(map(vec![(k, Raw::str(v))]));
        let got = |n: &Normalized, k: &str| match get(&n.config, "hotkeys") {
            Some(Raw::Map(h)) => text(h, k).to_owned(),
            _ => panic!(),
        };
        let n = norm(vec![("hotkeys", sec("dictation", "alt+control+pause"))]);
        assert!(n.warnings.is_empty(), "{:?}", n.warnings);
        assert_eq!(got(&n, "dictation"), "CTRL + ALT + pause");
        assert_eq!(got(&n, "dictation_mode"), "toggle");
        let n = norm(vec![("hotkeys", sec("dictation_mode", "hold"))]);
        assert!(n.warnings.is_empty());
        assert_eq!(got(&n, "dictation_mode"), "hold");
        let n = norm(vec![("hotkeys", sec("contextual_mode", "tap"))]);
        assert_eq!(
            n.warnings,
            ["invalid hotkeys.contextual_mode 'tap'; using 'toggle'"]
        );
        assert_eq!(got(&n, "contextual_mode"), "toggle");
        let n = norm(vec![("hotkeys", sec("dictation", ""))]);
        assert!(n.warnings.is_empty());
        assert_eq!(got(&n, "dictation"), "");
        let n = norm(vec![("hotkeys", sec("contextual", "CTRL + + D"))]);
        assert_eq!(n.warnings.len(), 1);
        assert!(n.warnings[0].starts_with("invalid hotkeys.contextual"));
        assert_eq!(got(&n, "contextual"), "CTRL + ALT + D");
        let n = norm(vec![("hotkeys", sec("dictation", "CTRL"))]);
        assert_eq!(got(&n, "dictation"), "CTRL + ALT + F");
    }

    #[test]
    fn lexicon_words_default_validate_round_trip() {
        let d = defaults::config();
        let Some(Raw::Map(lex)) = get(&d, "lexicon") else {
            panic!()
        };
        assert_eq!(get(lex, "words"), Some(&Raw::List(vec![])));
        let good = Raw::List(vec![Raw::str("Liedenbrock"), Raw::str("Hyprland")]);
        let n = norm(vec![(
            "lexicon",
            Raw::Map(map(vec![("words", good.clone())])),
        )]);
        assert!(n.warnings.is_empty(), "{:?}", n.warnings);
        let Some(Raw::Map(lex)) = get(&n.config, "lexicon") else {
            panic!()
        };
        assert_eq!(get(lex, "words"), Some(&good));
        let n = norm(vec![(
            "lexicon",
            Raw::Map(map(vec![("words", Raw::Int(3))])),
        )]);
        assert!(n.warnings.iter().any(|w| w.contains("lexicon.words")));
    }

    #[test]
    fn lexicon_mined_path_default_validate_round_trip() {
        let d = defaults::config();
        let Some(Raw::Map(lex)) = get(&d, "lexicon") else {
            panic!()
        };
        assert_eq!(get(lex, "mined_path"), Some(&Raw::str("")));
        let mine = Raw::str("~/words/mine.txt");
        let n = norm(vec![(
            "lexicon",
            Raw::Map(map(vec![("mined_path", mine.clone())])),
        )]);
        assert!(n.warnings.is_empty(), "{:?}", n.warnings);
        let Some(Raw::Map(lex)) = get(&n.config, "lexicon") else {
            panic!()
        };
        assert_eq!(get(lex, "mined_path"), Some(&mine));
        let n = norm(vec![(
            "lexicon",
            Raw::Map(map(vec![("mined_path", Raw::Int(3))])),
        )]);
        assert!(n.warnings.iter().any(|w| w.contains("lexicon.mined_path")));
        let Some(Raw::Map(lex)) = get(&n.config, "lexicon") else {
            panic!()
        };
        assert_eq!(get(lex, "mined_path"), Some(&Raw::str("")));
    }

    #[test]
    fn bad_types_and_unknown_keys_warn() {
        let n = norm(vec![
            ("model", Raw::Int(5)),
            ("nope", Raw::Int(1)),
            ("warnings", Raw::List(vec![])),
            ("vad", Raw::Map(map(vec![("bogus", Raw::Bool(true))]))),
        ]);
        assert_eq!(
            n.warnings,
            [
                "invalid value for model; keeping default",
                "unknown config key ignored: nope",
                "unknown config key ignored: warnings",
                "unknown config key ignored: vad.bogus",
            ]
        );
        assert_eq!(text(&n.config, "model"), "large-v3-turbo");
    }

    #[test]
    fn ranges_reset() {
        let s = Raw::Map(map(vec![("infer_interval_s", Raw::Int(99))]));
        let n = norm(vec![("streaming", s), ("engine", Raw::str("vosk"))]);
        let streaming = match get(&n.config, "streaming") {
            Some(Raw::Map(m)) => m.clone(),
            _ => unreachable!(),
        };
        assert_eq!(num(&streaming, "infer_interval_s"), 0.5);
        assert_eq!(text(&n.config, "engine"), "parakeet");
        assert_eq!(n.warnings.len(), 2);
    }

    #[test]
    fn root_not_object() {
        let n = normalize(&Raw::List(vec![]));
        assert_eq!(n.warnings, ["config root is not an object; using defaults"]);
    }
}
