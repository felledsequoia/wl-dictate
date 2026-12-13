//! JSON-shaped values as Python's `json.load` gives them, plus "anything
//! else" so type checks behave like Python's `isinstance`.

use crate::pycompat::py_repr;

/// A mapping key. JSON keys are always strings; a Python caller can pass
/// other keys, which only ever show up in warnings.
#[derive(Debug, Clone, PartialEq)]
pub struct Key {
    /// `str(key)`.
    pub text: String,
    /// `repr(key)`.
    pub repr: String,
    pub is_str: bool,
}

impl Key {
    pub fn str(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            repr: py_repr(text),
            is_str: true,
        }
    }
}

/// An ordered mapping (Python dicts keep insertion order).
pub type Map = Vec<(Key, Raw)>;

#[derive(Debug, Clone, PartialEq)]
pub enum Raw {
    None,
    Bool(bool),
    Int(i128),
    /// A Python int beyond i128, as decimal text.
    BigInt(String),
    Float(f64),
    Str(String),
    List(Vec<Raw>),
    Map(Map),
    /// Any other Python type: fails every type check.
    Other,
}

impl Raw {
    pub fn str(s: &str) -> Self {
        Self::Str(s.to_owned())
    }

    /// A list of strings (`list[str]` fields).
    pub fn is_str_list(&self) -> bool {
        matches!(self, Raw::List(v) if v.iter().all(|x| matches!(x, Raw::Str(_))))
    }

    /// A dict of strings to strings (`dict[str, str]` fields).
    pub fn is_str_map(&self) -> bool {
        matches!(self, Raw::Map(m) if m.iter().all(|(k, v)| k.is_str && matches!(v, Raw::Str(_))))
    }

    /// Number as float, as Python's `float(value)` for int or float.
    pub fn as_number(&self) -> Option<f64> {
        match self {
            Raw::Int(i) => Some(*i as f64),
            Raw::Float(f) => Some(*f),
            Raw::BigInt(s) => s.parse().ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Raw::Str(s) => s,
            _ => "",
        }
    }
}

/// Build a string-keyed map.
pub fn map(items: Vec<(&str, Raw)>) -> Map {
    items.into_iter().map(|(k, v)| (Key::str(k), v)).collect()
}

/// Value of string key `key`.
pub fn get<'a>(m: &'a Map, key: &str) -> Option<&'a Raw> {
    m.iter()
        .find(|(k, _)| k.is_str && k.text == key)
        .map(|(_, v)| v)
}

pub fn get_mut<'a>(m: &'a mut Map, key: &str) -> Option<&'a mut Raw> {
    m.iter_mut()
        .find(|(k, _)| k.is_str && k.text == key)
        .map(|(_, v)| v)
}

/// Set string key `key` (append when new).
pub fn set(m: &mut Map, key: &str, value: Raw) {
    match get_mut(m, key) {
        Some(slot) => *slot = value,
        None => m.push((Key::str(key), value)),
    }
}

/// The section map at `key`. Panics if absent: sections are built in.
pub fn section<'a>(m: &'a mut Map, key: &str) -> &'a mut Map {
    match get_mut(m, key) {
        Some(Raw::Map(s)) => s,
        _ => unreachable!("built-in section {key}"),
    }
}

/// Float field value (fields keep their type after validation).
pub fn num(m: &Map, key: &str) -> f64 {
    get(m, key).and_then(Raw::as_number).unwrap_or(f64::NAN)
}

pub fn text<'a>(m: &'a Map, key: &str) -> &'a str {
    get(m, key).map_or("", Raw::as_str)
}
