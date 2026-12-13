//! Text helpers of `wldictate/streaming.py`, with Python `str` semantics.

use unicode_normalization::UnicodeNormalization;

use super::casefold_table::CASEFOLD;
use crate::pycompat::{is_space, rstrip, strip};

/// Characters `_normalize` strips after case folding.
const NORM_STRIP: &[char] = &[
    '.', ',', '!', '?', ';', ':', '"', '\'', '(', ')', '[', ']', '{', '}', '…', '-', '–', '—',
];

/// Python `str.casefold()` (full case folding, Unicode 16 table).
pub fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match CASEFOLD.binary_search_by_key(&c, |&(k, _)| k) {
            Ok(i) => out.push_str(CASEFOLD[i].1),
            Err(_) => out.push(c),
        }
    }
    out
}

/// `_normalize`: compare words by content, not rendering.
pub fn normalize(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let folded = casefold(strip(&nfkc));
    folded.trim_matches(NORM_STRIP).to_string()
}

/// `_RE_HELD_STOP.search(raw)`, i.e. `(?:\.|…)+\s*$`: byte index where a
/// trailing run of full stops / ellipses (then only whitespace) starts.
pub fn held_stop_start(raw: &str) -> Option<usize> {
    let body = raw.trim_end_matches(is_space);
    let run = body.trim_end_matches(['.', '…']);
    (run.len() < body.len()).then_some(run.len())
}

/// Python `s[-n:]` (code points).
pub fn tail_chars(s: &str, n: usize) -> &str {
    if n == 0 {
        return "";
    }
    match s.char_indices().rev().nth(n - 1) {
        Some((i, _)) => &s[i..],
        None => s,
    }
}

/// `text.rstrip().endswith((".", "!", "?"))`.
pub fn ends_sentence(text: &str) -> bool {
    rstrip(text).ends_with(super::SENTENCE_END_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_matches_python() {
        // Values from Python 3.14 `_normalize`.
        assert_eq!(normalize(" Hello,"), "hello");
        assert_eq!(normalize(" STRASSE."), "strasse");
        assert_eq!(normalize(" Straße"), "strasse");
        assert_eq!(normalize("\u{fb01}ne…"), "fine");
        assert_eq!(normalize(" \"(ok)\" "), "ok");
        assert_eq!(normalize(" -—–"), "");
        assert_eq!(normalize("\u{1c}x\u{1f}"), "x");
        assert_eq!(normalize("Ⅻ"), "xii");
    }

    #[test]
    fn held_stop() {
        assert_eq!(held_stop_start("hi."), Some(2));
        assert_eq!(held_stop_start("hi.. … \n"), Some(5));
        assert_eq!(held_stop_start("hi…. "), Some(2));
        assert_eq!(held_stop_start("hi?"), None);
        assert_eq!(held_stop_start("..."), Some(0));
        assert_eq!(held_stop_start(""), None);
    }

    #[test]
    fn tail() {
        assert_eq!(tail_chars("abcdé", 2), "dé");
        assert_eq!(tail_chars("ab", 5), "ab");
        assert_eq!(tail_chars("ab", 0), "");
    }
}
