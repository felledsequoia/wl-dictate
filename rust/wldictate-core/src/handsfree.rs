//! Hands-free phrase logic without I/O, port of the text half of
//! `wldictate/handsfree.py`: phrase normalization, the keyword lines the
//! spotter loads, and erasing a spoken stop phrase from typed text.

use crate::difflib::ratio;
use crate::pycompat::{is_space, rstrip};
use crate::spm;

pub const WAKE_KEY: &str = "WAKE";
pub const STOP_KEY: &str = "STOP";
/// Last-N-words similarity needed before a spotted stop phrase is erased
/// from the screen (guards against erasing real words when ASR mangled it).
pub const STRIP_MIN_RATIO: f64 = 0.5;

/// Lower-case words only; "" when the phrase has no usable words.
pub fn normalize_phrase(phrase: &str) -> String {
    let kept: String = phrase
        .to_lowercase()
        .chars()
        .filter(|&c| c.is_ascii_lowercase() || c == ' ')
        .collect();
    kept.split(' ')
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// `^[a-z]+( [a-z]+)*$`.
pub fn is_usable(phrase: &str) -> bool {
    !phrase.is_empty()
        && phrase
            .split(' ')
            .all(|w| !w.is_empty() && w.bytes().all(|b| b.is_ascii_lowercase()))
}

/// Normalized, usable phrases in input order; empty phrases are skipped.
pub fn usable_phrases(phrases: &[(String, String)]) -> Vec<(String, String)> {
    phrases
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (k.clone(), normalize_phrase(v)))
        .filter(|(_, v)| is_usable(v))
        .collect()
}

/// The spotter's keywords text: per phrase its BPE pieces then `@KEY`.
pub fn keywords_text(bpe: &spm::Model, phrases: &[(String, String)]) -> String {
    let lines: Vec<String> = phrases
        .iter()
        .map(|(key, text)| format!("{} @{key}", bpe.encode(&text.to_uppercase()).join(" ")))
        .collect();
    lines.join("\n") + "\n"
}

/// Remove a spoken stop phrase from the end of `text`.
///
/// Returns the remaining text, or None when the trailing words do not look
/// like the phrase (then the text is left alone rather than eating words).
pub fn strip_trailing_phrase(text: &str, phrase: &str) -> Option<String> {
    let target = normalize_phrase(phrase);
    if target.is_empty() {
        return None;
    }
    let n = target.split(' ').count();
    let starts = word_starts(text);
    if starts.len() < n {
        return None;
    }
    let tokens: Vec<&str> = text.split(is_space).filter(|t| !t.is_empty()).collect();
    let tail = normalize_phrase(&tokens[tokens.len() - n..].join(" "));
    if ratio(&tail, &target) < STRIP_MIN_RATIO {
        return None;
    }
    // Cut at the start of the n-th word from the end; keep what precedes it
    // (including its leading separator) untouched.
    Some(rstrip(&text[..starts[starts.len() - n]]).to_string())
}

/// Byte offsets where each `\S+` run starts.
fn word_starts(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev_space = true;
    for (i, c) in text.char_indices() {
        let space = is_space(c);
        if !space && prev_space {
            out.push(i);
        }
        prev_space = space;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize() {
        assert_eq!(normalize_phrase("  Hey, Dictate! "), "hey dictate");
        assert_eq!(normalize_phrase("123 ..."), "");
        assert!(is_usable("hey dictate"));
        assert!(!is_usable(""));
    }

    #[test]
    fn strip_cases() {
        let s = |t| strip_trailing_phrase(t, "stop dictation");
        assert_eq!(
            s(" Hello world. Stop dictation.").as_deref(),
            Some(" Hello world.")
        );
        assert_eq!(s("Stop dictation.").as_deref(), Some(""));
        assert_eq!(s(" Hello. Dop dictation.").as_deref(), Some(" Hello."));
        assert_eq!(s(" Hello. Stop tactic.").as_deref(), Some(" Hello."));
        assert_eq!(s(" I like green apples."), None);
        assert_eq!(s("dictation"), None);
    }
}
