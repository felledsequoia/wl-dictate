//! Python `str` and `re` semantics the ported modules rely on, so the Rust
//! versions match the Python ones character for character.
//!
//! Python 3.14 uses Unicode 16; the Rust standard library may be newer.
//! Characters assigned after Unicode 16 can classify differently.

use unicode_general_category::{GeneralCategory as Gc, get_general_category};

/// `str.isspace()` and `re`'s `\s`: Unicode White_Space plus 0x1c-0x1f.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `re`'s `\w` for str patterns: `str.isalnum()` or underscore, i.e. a
/// letter (L*) or a number (Nd, Nl, No). Unlike Rust's `is_alphanumeric`,
/// combining marks and circled letters are not word characters.
pub fn is_word(c: char) -> bool {
    c == '_'
        || matches!(
            get_general_category(c),
            Gc::UppercaseLetter
                | Gc::LowercaseLetter
                | Gc::TitlecaseLetter
                | Gc::ModifierLetter
                | Gc::OtherLetter
                | Gc::DecimalNumber
                | Gc::LetterNumber
                | Gc::OtherNumber
        )
}

/// `str.split()` with no argument.
pub fn split(s: &str) -> impl Iterator<Item = &str> {
    s.split(is_space).filter(|w| !w.is_empty())
}

/// `" ".join(s.split())`.
pub fn collapse_spaces(s: &str) -> String {
    split(s).collect::<Vec<_>>().join(" ")
}

/// `str.strip()` with no argument.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `str.rstrip()` with no argument.
pub fn rstrip(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// `str.splitlines()` (separators dropped).
pub fn splitlines(s: &str) -> Vec<&str> {
    const BREAKS: &[char] = &[
        '\n', '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}',
        '\u{2029}',
    ];
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.find(BREAKS) {
        out.push(&rest[..i]);
        let sep_len = if rest[i..].starts_with("\r\n") {
            2
        } else {
            rest[i..].chars().next().map_or(1, char::len_utf8)
        };
        rest = &rest[i + sep_len..];
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

/// Titlecase letters (Lt), which make `str.isupper()` false.
fn is_titlecase(c: char) -> bool {
    get_general_category(c) == Gc::TitlecaseLetter
}

/// `str.isupper()`: at least one uppercase character and no lowercase or
/// titlecase one.
pub fn is_upper(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_lowercase() || is_titlecase(c) {
            return false;
        }
        cased |= c.is_uppercase();
    }
    cased
}

/// `re`'s per-character lowercase (`_PyUnicode_ToLowercase`): the first
/// character of the full lowercase mapping.
fn re_lower(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

/// Lowercase characters `re` treats as equal under IGNORECASE although
/// their lowercase forms differ (CPython `Lib/re/_casefix.py`).
const EXTRA_CASES: &[(u32, &[u32])] = &[
    (0x0069, &[0x0131]),
    (0x0073, &[0x017f]),
    (0x00b5, &[0x03bc]),
    (0x0131, &[0x0069]),
    (0x017f, &[0x0073]),
    (0x0345, &[0x03b9, 0x1fbe]),
    (0x0390, &[0x1fd3]),
    (0x03b0, &[0x1fe3]),
    (0x03b2, &[0x03d0]),
    (0x03b5, &[0x03f5]),
    (0x03b8, &[0x03d1]),
    (0x03b9, &[0x0345, 0x1fbe]),
    (0x03ba, &[0x03f0]),
    (0x03bc, &[0x00b5]),
    (0x03c0, &[0x03d6]),
    (0x03c1, &[0x03f1]),
    (0x03c2, &[0x03c3]),
    (0x03c3, &[0x03c2]),
    (0x03c6, &[0x03d5]),
    (0x03d0, &[0x03b2]),
    (0x03d1, &[0x03b8]),
    (0x03d5, &[0x03c6]),
    (0x03d6, &[0x03c0]),
    (0x03f0, &[0x03ba]),
    (0x03f1, &[0x03c1]),
    (0x03f5, &[0x03b5]),
    (0x0432, &[0x1c80]),
    (0x0434, &[0x1c81]),
    (0x043e, &[0x1c82]),
    (0x0441, &[0x1c83]),
    (0x0442, &[0x1c84, 0x1c85]),
    (0x044a, &[0x1c86]),
    (0x0463, &[0x1c87]),
    (0x1c80, &[0x0432]),
    (0x1c81, &[0x0434]),
    (0x1c82, &[0x043e]),
    (0x1c83, &[0x0441]),
    (0x1c84, &[0x0442, 0x1c85]),
    (0x1c85, &[0x0442, 0x1c84]),
    (0x1c86, &[0x044a]),
    (0x1c87, &[0x0463]),
    (0x1c88, &[0xa64b]),
    (0x1e61, &[0x1e9b]),
    (0x1e9b, &[0x1e61]),
    (0x1fbe, &[0x0345, 0x03b9]),
    (0x1fd3, &[0x0390]),
    (0x1fe3, &[0x03b0]),
    (0xa64b, &[0x1c88]),
    (0xfb05, &[0xfb06]),
    (0xfb06, &[0xfb05]),
];

/// Whether text character `c` matches pattern character `p` under
/// `re.IGNORECASE`.
pub fn ignorecase_eq(c: char, p: char) -> bool {
    let (lc, lp) = (re_lower(c), re_lower(p));
    if lc == lp {
        return true;
    }
    EXTRA_CASES
        .binary_search_by_key(&(lp as u32), |(k, _)| *k)
        .is_ok_and(|i| EXTRA_CASES[i].1.contains(&(lc as u32)))
}

/// `str.isprintable()` for one character.
fn is_printable(c: char) -> bool {
    c == ' '
        || !matches!(
            get_general_category(c),
            Gc::Control
                | Gc::Format
                | Gc::Surrogate
                | Gc::PrivateUse
                | Gc::Unassigned
                | Gc::LineSeparator
                | Gc::ParagraphSeparator
                | Gc::SpaceSeparator
        )
}

/// `repr(s)` for a str.
pub fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c if c.is_ascii() || is_printable(c) => out.push(c),
            c if (c as u32) <= 0xff => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) <= 0xffff => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(quote);
    out
}

/// `repr(float)`: shortest round-trip digits, exponent outside 1e-4..1e16.
pub fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf" } else { "-inf" }.into();
    }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{f:e}");
        let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
        let (sign, digits) = exp.strip_prefix('-').map_or(("+", exp), |d| ("-", d));
        return format!("{mant}e{sign}{digits:0>2}");
    }
    let s = format!("{f}");
    if s.contains('.') { s } else { s + ".0" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_and_space_classes() {
        assert!(is_word('a') && is_word('_') && is_word('9') && is_word('²'));
        assert!(!is_word('\u{301}') && !is_word('ⓐ') && !is_word('-'));
        assert!(is_space('\u{1c}') && is_space('\u{a0}') && !is_space('x'));
    }

    #[test]
    fn str_methods() {
        assert_eq!(collapse_spaces("  a \t b\n"), "a b");
        assert_eq!(strip("\u{1f} x \u{3000}"), "x");
        assert_eq!(splitlines("a\r\nb\rc\n"), ["a", "b", "c"]);
        assert_eq!(splitlines("a\n\nb"), ["a", "", "b"]);
        assert!(is_upper("NASA 2") && !is_upper("NaSA") && !is_upper("12"));
        assert!(!is_upper("ǅA"));
    }

    #[test]
    fn repr() {
        assert_eq!(py_repr("ab"), "'ab'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("'\""), "'\\'\"'");
        assert_eq!(
            py_repr("a\\\n\u{0}\u{a0}é\u{200b}"),
            "'a\\\\\\n\\x00\\xa0é\\u200b'"
        );
    }

    #[test]
    fn ignorecase() {
        assert!(ignorecase_eq('S', 's') && ignorecase_eq('ſ', 's'));
        assert!(ignorecase_eq('\u{212a}', 'k') && ignorecase_eq('İ', 'i'));
        assert!(ignorecase_eq('Σ', 'ς') && !ignorecase_eq('a', 'b'));
        assert!(EXTRA_CASES.windows(2).all(|w| w[0].0 < w[1].0));
    }
}
