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
