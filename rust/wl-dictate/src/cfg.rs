//! Typed reads from the clean config map (`Config.to_dict()` shape).

use wldictate_core::config::raw::{Map, Raw, get};

/// The value at `path` (`["contextual", "profile"]`).
pub fn at<'a>(m: &'a Map, path: &[&str]) -> Option<&'a Raw> {
    let (last, sections) = path.split_last()?;
    let mut cur = m;
    for name in sections {
        match get(cur, name) {
            Some(Raw::Map(inner)) => cur = inner,
            _ => return None,
        }
    }
    get(cur, last)
}

/// A string setting; "" when absent or not a string.
pub fn str_at<'a>(m: &'a Map, path: &[&str]) -> &'a str {
    at(m, path).map_or("", Raw::as_str)
}

/// A section map; empty when absent.
pub fn map_at<'a>(m: &'a Map, path: &[&str]) -> &'a [(wldictate_core::config::raw::Key, Raw)] {
    match at(m, path) {
        Some(Raw::Map(inner)) => inner,
        _ => &[],
    }
}

/// A bool setting; `default` when absent or not a bool.
pub fn bool_at(m: &Map, path: &[&str], default: bool) -> bool {
    match at(m, path) {
        Some(Raw::Bool(b)) => *b,
        _ => default,
    }
}

/// A number setting (int or float); `default` when absent or not a number.
pub fn f64_at(m: &Map, path: &[&str], default: f64) -> f64 {
    match at(m, path) {
        Some(Raw::Float(f)) => *f,
        Some(Raw::Int(i)) => *i as f64,
        _ => default,
    }
}

/// An optional device index (`input_device`): None when absent, null or
/// out of range.
pub fn device_at(m: &Map, path: &[&str]) -> Option<i32> {
    match at(m, path) {
        Some(Raw::Int(i)) => i32::try_from(*i).ok(),
        Some(Raw::Bool(b)) => Some(i32::from(*b)),
        _ => None,
    }
}

/// An int setting (a bool counts as 0/1); `default` when absent.
pub fn i64_at(m: &Map, path: &[&str], default: i64) -> i64 {
    match at(m, path) {
        Some(Raw::Int(i)) => i64::try_from(*i).unwrap_or(default),
        Some(Raw::Bool(b)) => i64::from(*b),
        _ => default,
    }
}

/// The strings of a list setting.
pub fn strs_at(m: &Map, path: &[&str]) -> Vec<String> {
    match at(m, path) {
        Some(Raw::List(items)) => items
            .iter()
            .filter_map(|r| match r {
                Raw::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => vec![],
    }
}

/// The path of a `contextual.*` setting.
pub fn ctx_key(k: &str) -> [&str; 2] {
    ["contextual", k]
}
