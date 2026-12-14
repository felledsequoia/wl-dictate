//! Dotted-path access, change detection and the text <-> value parsers
//! (port of the pure half of `wldictate/settings_schema.py`).

use std::collections::BTreeMap;

use wldictate_core::config::raw::{Key, Map, Raw, get};
use wldictate_core::pycompat::{splitlines, strip};

use super::schema::{OPAQUE_MAPS, is_live};

/// `get_path`: `None` when a part is missing (Python raises KeyError).
pub fn get_path<'a>(data: &'a Map, path: &str) -> Option<&'a Raw> {
    let mut node = data;
    let mut parts = path.split('.').peekable();
    while let Some(part) = parts.next() {
        let value = get(node, part)?;
        if parts.peek().is_none() {
            return Some(value);
        }
        match value {
            Raw::Map(inner) => node = inner,
            _ => return None,
        }
    }
    None
}

/// `set_path`; returns false (and changes nothing) when a parent is missing.
pub fn set_path(data: &mut Map, path: &str, value: Raw) -> bool {
    let Some((parents, leaf)) = path.rsplit_once('.') else {
        return set_key(data, path, value);
    };
    let mut node = data;
    for part in parents.split('.') {
        let slot = node.iter_mut().find(|(k, _)| k.is_str && k.text == part);
        match slot {
            Some((_, Raw::Map(inner))) => node = inner,
            _ => return false,
        }
    }
    set_key(node, leaf, value)
}

fn set_key(node: &mut Map, key: &str, value: Raw) -> bool {
    match node.iter_mut().find(|(k, _)| k.is_str && k.text == key) {
        Some((_, slot)) => *slot = value,
        None => node.push((Key::str(key), value)),
    }
    true
}

/// Python `==` for config values: ints equal floats, dicts ignore order.
pub fn raw_eq(a: &Raw, b: &Raw) -> bool {
    match (a, b) {
        (Raw::Map(x), Raw::Map(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| get(y, &k.text).is_some_and(|w| raw_eq(v, w)))
        }
        (Raw::List(x), Raw::List(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| raw_eq(p, q))
        }
        (Raw::Bool(_), Raw::Bool(_)) | (Raw::Str(_), Raw::Str(_)) | (Raw::None, Raw::None) => {
            a == b
        }
        (Raw::Bool(_), _) | (_, Raw::Bool(_)) => false,
        _ => match (a.as_number(), b.as_number()) {
            (Some(x), Some(y)) => x == y,
            _ => a == b,
        },
    }
}

fn flatten<'a>(data: &'a Map, prefix: &str, out: &mut BTreeMap<String, &'a Raw>) {
    for (key, value) in data {
        let path = format!("{prefix}{}", key.text);
        match value {
            Raw::Map(inner) if !OPAQUE_MAPS.contains(&key.text.as_str()) => {
                flatten(inner, &format!("{path}."), out);
            }
            _ => {
                out.insert(path, value);
            }
        }
    }
}

/// `changed_paths`: dotted paths whose value differs.
pub fn changed_paths(old: &Map, new: &Map) -> Vec<String> {
    let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
    flatten(old, "", &mut a);
    flatten(new, "", &mut b);
    let mut paths: Vec<&String> = a.keys().chain(b.keys()).collect();
    paths.sort_unstable();
    paths.dedup();
    paths
        .into_iter()
        .filter(|p| match (a.get(*p), b.get(*p)) {
            (Some(x), Some(y)) => !raw_eq(x, y),
            _ => true,
        })
        .cloned()
        .collect()
}

/// True when a change touches anything the worker reads at startup.
pub fn needs_worker_restart(changed: &[String]) -> bool {
    changed.iter().any(|p| !is_live(p))
}

/// `parse_map`: `key: value` lines; blank or invalid lines are skipped.
pub fn parse_map(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in splitlines(text) {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let (key, value) = (strip(key), strip(value));
        if key.is_empty() || value.is_empty() {
            continue;
        }
        match out.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value.to_owned(),
            None => out.push((key.to_owned(), value.to_owned())),
        }
    }
    out
}

pub fn format_map(items: &[(String, String)]) -> String {
    let lines: Vec<String> = items.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    lines.join("\n")
}

/// `parse_list`: one stripped, non-empty item per line.
pub fn parse_list(text: &str) -> Vec<String> {
    splitlines(text)
        .into_iter()
        .map(|l| strip(l).to_owned())
        .filter(|l| !l.is_empty())
        .collect()
}

/// A string-to-string `Raw::Map`.
pub fn str_map(items: Vec<(String, String)>) -> Raw {
    Raw::Map(
        items
            .into_iter()
            .map(|(k, v)| (Key::str(&k), Raw::Str(v)))
            .collect(),
    )
}

/// The `(key, value)` strings of a string map (other values skipped).
pub fn map_pairs(raw: Option<&Raw>) -> Vec<(String, String)> {
    match raw {
        Some(Raw::Map(m)) => m
            .iter()
            .map(|(k, v)| (k.text.clone(), v.as_str().to_owned()))
            .collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wldictate_core::config::defaults;

    #[test]
    fn paths_round_trip() {
        let mut cfg = defaults::config();
        assert_eq!(get_path(&cfg, "vad.onset"), Some(&Raw::Float(0.5)));
        assert!(set_path(&mut cfg, "vad.onset", Raw::Float(0.6)));
        assert_eq!(get_path(&cfg, "vad.onset"), Some(&Raw::Float(0.6)));
        assert!(!set_path(&mut cfg, "nope.x", Raw::None));
        assert_eq!(get_path(&cfg, "vad.nope"), None);
    }

    #[test]
    fn python_equality() {
        assert!(raw_eq(&Raw::Int(0), &Raw::Float(0.0)));
        assert!(!raw_eq(&Raw::Bool(true), &Raw::Int(1)));
        let a = str_map(vec![("a".into(), "1".into()), ("b".into(), "2".into())]);
        let b = str_map(vec![("b".into(), "2".into()), ("a".into(), "1".into())]);
        assert!(raw_eq(&a, &b));
    }

    #[test]
    fn changes_and_restart() {
        let old = defaults::config();
        let mut new = old.clone();
        set_path(&mut new, "model_idle_unload_s", Raw::Int(0));
        assert!(changed_paths(&old, &new).is_empty());
        set_path(&mut new, "ui.osd", Raw::Bool(false));
        let live = changed_paths(&old, &new);
        assert_eq!(live, ["ui.osd"]);
        assert!(!needs_worker_restart(&live));
        set_path(&mut new, "engine", Raw::str("whisper"));
        let both = changed_paths(&old, &new);
        assert_eq!(both, ["engine", "ui.osd"]);
        assert!(needs_worker_restart(&both));
        set_path(
            &mut new,
            "word_fixes",
            str_map(vec![("a".into(), "b".into())]),
        );
        assert!(changed_paths(&old, &new).contains(&"word_fixes".to_owned()));
    }

    #[test]
    fn text_parsers_match_python() {
        assert_eq!(parse_list(" a \n\n b\r\nc "), ["a", "b", "c"]);
        let m = parse_map("x: 1\nbad\n: v\nk:\ny : two: three\nx: 9");
        assert_eq!(
            m,
            [("x".into(), "9".into()), ("y".into(), "two: three".into())]
        );
        assert_eq!(format_map(&m), "x: 9\ny: two: three");
    }
}
