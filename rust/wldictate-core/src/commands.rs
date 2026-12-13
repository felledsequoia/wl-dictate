//! LLM-free voice edit commands. Port of `wldictate/commands.py`.
//!
//! When a finalized utterance is EXACTLY one of the phrases (after
//! normalization), it is executed as an edit instead of being typed or
//! transformed. Deliberately exact-match: fuzzy matching would eat real
//! dictation.

use crate::pycompat::{is_space as is_py_space, is_word as is_py_word};

/// normalized phrase -> action id
const PHRASES: &[(&str, &str)] = &[
    ("scratch that", "scratch"),
    ("delete that", "scratch"),
    ("undo that", "scratch"),
    ("new line", "newline"),
    ("newline", "newline"),
    ("press enter", "enter"),
    ("hit enter", "enter"),
    ("press tab", "tab"),
    ("press escape", "escape"),
    ("copy that", "copy"),
];

/// The guard word for the verbatim escape (first letter either case).
const LITERAL_TAIL: &str = "iterally";

/// Action id when `text` is exactly a voice command, else None.
///
/// Normalization: lowercase, drop everything but `a-z` and space, collapse
/// runs of spaces.
pub fn match_command(text: &str) -> Option<&'static str> {
    let kept: String = text
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || *c == ' ')
        .collect();
    let normalized = kept.split_whitespace().collect::<Vec<_>>().join(" ");
    PHRASES
        .iter()
        .find(|(phrase, _)| *phrase == normalized)
        .map(|(_, action)| *action)
}

/// Verbatim escape: an utterance starting with "literally" bypasses the
/// contextual transform. Returns the text with the guard word removed
/// (leading separator kept), or None when the guard is absent or nothing
/// with a word character follows it.
pub fn strip_literal(text: &str) -> Option<String> {
    let lead_len = text.len() - text.trim_start_matches(is_py_space).len();
    let (lead, rest) = text.split_at(lead_len);
    let rest = rest
        .strip_prefix('L')
        .or_else(|| rest.strip_prefix('l'))?
        .strip_prefix(LITERAL_TAIL)?;
    // The guard word ends at a separator: "Literallyfoo" is not a guard.
    if !rest
        .chars()
        .next()
        .is_none_or(|c| c == ',' || c == '.' || is_py_space(c))
    {
        return None;
    }
    let rest = rest
        .strip_prefix(',')
        .or_else(|| rest.strip_prefix('.'))
        .unwrap_or(rest);
    // Same result as the regex's backtracking: when only separators
    // follow, no word character is left either way.
    let body = rest.trim_start_matches(is_py_space);
    if !body.chars().any(is_py_word) {
        return None;
    }
    Some(format!("{lead}{body}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_exact_commands_only() {
        assert_eq!(match_command("Scratch that. "), Some("scratch"));
        assert_eq!(match_command("scratch that"), Some("scratch"));
        assert_eq!(match_command("New line. "), Some("newline"));
        assert_eq!(match_command("Press enter. "), Some("enter"));
        assert_eq!(match_command("  COPY,   that!"), Some("copy"));
        assert_eq!(match_command("scratch that idea entirely"), None);
        assert_eq!(match_command("the new line of products"), None);
        assert_eq!(match_command(""), None);
    }

    #[test]
    fn tabs_are_dropped_not_spaces() {
        // Only ' ' survives normalization; a tab joins the words.
        assert_eq!(match_command("new\tline"), Some("newline"));
    }

    #[test]
    fn strips_literal_guard() {
        assert_eq!(
            strip_literal("Literally, scratch that. ").as_deref(),
            Some("scratch that. ")
        );
        assert_eq!(
            strip_literal(" Literally send the raw text.").as_deref(),
            Some(" send the raw text.")
        );
        assert_eq!(strip_literal("The literally best thing."), None);
        assert_eq!(strip_literal("Literally."), None);
        assert_eq!(strip_literal("Literally. "), None);
        assert_eq!(strip_literal("literally"), None);
        assert_eq!(strip_literal("LITERALLY x"), None);
        assert_eq!(strip_literal("Literallyfoo bar"), None);
        assert_eq!(strip_literal("Literally.foo").as_deref(), Some("foo"));
        assert_eq!(strip_literal("Literally.\n\nnext").as_deref(), Some("next"));
    }

    #[test]
    fn combining_mark_is_not_a_word_char() {
        // Python's \w excludes combining marks (Rust's is_alphanumeric does not).
        assert_eq!(strip_literal("Literally \u{301}"), None);
    }
}
