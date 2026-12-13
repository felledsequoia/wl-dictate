//! Personal lexicon: fix recognized words that merely *sound like* your
//! words. Port of `wldictate/lexicon.py` (`LexiconMatcher`, `letters`); the
//! common-words file is still read by Python and passed in.
//!
//! Parakeet takes no prompt, so a name or a project that is not ordinary
//! English ("harvestr", "wl-dictate") comes out as the nearest common words
//! ("harvester", "wild dictate"). Given a lexicon of your own words,
//! [`LexiconMatcher`] swaps such a word, or a run of two or three words, for
//! the lexicon entry that sounds like it and is spelled almost the same.
//!
//! Confidence rules, all of them required:
//!
//! * ordinary English (the `common` set) is never touched;
//! * a single word needs 5+ letters, a run of words 7+ letters joined and at
//!   least one word outside the `frequent` set;
//! * the sound-alike keys must be equal, or one edit apart for keys of 4+
//!   letters (then the first letters must also agree);
//! * the spelling must be similar enough ([`min_similarity`]);
//! * if two different entries are equally good, nothing is changed.
//!
//! Pure and deterministic: the live correcting mode re-renders the whole
//! draft on every update.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::phonetic::{phonetic_key, similarity};
use crate::pycompat::{collapse_spaces, is_space};

/// Words this frequent are ordinary English: never replaced.
pub const PROTECT_RANK: usize = 25_000;
/// A multi-word span must contain a word rarer than this.
pub const SPAN_RANK: usize = 8_000;
pub const MIN_WORD_LETTERS: usize = 5;
pub const MIN_SPAN_LETTERS: usize = 7;
/// Shorter sound keys must match exactly.
pub const MIN_NEAR_KEY: usize = 4;
pub const MAX_SPAN_WORDS: usize = 3;
/// Plural endings kept on the last word, longest first.
const PLURAL_ENDINGS: &[&str] = &["es", "s"];

/// Minimum spelling similarity by number of words in the heard span.
pub fn min_similarity(words: usize) -> f64 {
    if words == 1 { 0.75 } else { 0.8 }
}

/// `text` lowercased, letters a-z only.
pub fn letters(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(char::is_ascii_lowercase)
        .collect()
}

/// Indexed lexicon; [`LexiconMatcher::apply`] corrects text. Immutable.
#[derive(Debug, Default)]
pub struct LexiconMatcher {
    common: HashSet<String>,
    frequent: HashSet<String>,
    by_key: HashMap<String, Vec<String>>,
    /// One-deletion form -> keys.
    near: HashMap<String, BTreeSet<String>>,
    exact: HashSet<String>,
}

/// A token: byte range in the text and its text.
struct Token<'a> {
    start: usize,
    end: usize,
    text: &'a str,
}

impl LexiconMatcher {
    /// Index `entries`. `common`: words never replaced; `frequent`: words
    /// that alone cannot make a multi-word span.
    pub fn new<I, S>(entries: I, common: HashSet<String>, frequent: HashSet<String>) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let unique: BTreeSet<String> = entries
            .into_iter()
            .map(|e| collapse_spaces(e.as_ref()))
            .collect();
        let mut m = Self {
            common,
            frequent,
            ..Self::default()
        };
        for entry in unique {
            m.add(entry);
        }
        m
    }

    /// Number of distinct indexed spellings.
    pub fn size(&self) -> usize {
        self.exact.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }

    fn add(&mut self, entry: String) {
        let flat = letters(&entry);
        if flat.len() < MIN_WORD_LETTERS - 1 || entry.is_empty() {
            return;
        }
        let key = phonetic_key(&flat);
        self.exact.insert(flat);
        for form in forms(&key) {
            self.near.entry(form).or_default().insert(key.clone());
        }
        self.by_key.entry(key).or_default().push(entry);
    }

    /// Candidate entries for `key`: exact key first (distance 0), then keys
    /// one edit away in sorted order (distance 1).
    fn candidates(&self, key: &str) -> Vec<(u8, &str)> {
        let exact = self.by_key.get(key).into_iter().flatten();
        let mut found: Vec<(u8, &str)> = exact.map(|e| (0, e.as_str())).collect();
        if key.len() < MIN_NEAR_KEY {
            return found;
        }
        let mut near: BTreeSet<&str> = BTreeSet::new();
        for form in forms(key) {
            near.extend(
                self.near
                    .get(&form)
                    .into_iter()
                    .flatten()
                    .map(String::as_str),
            );
        }
        near.remove(key);
        for k in near {
            found.extend(self.by_key[k].iter().map(|e| (1, e.as_str())));
        }
        found
    }

    /// Best lexicon entry for `heard` (letters only, lowercase), or None.
    fn resolve(&self, heard: &str, words: usize) -> Option<&str> {
        let key = phonetic_key(heard);
        let mut scored: Vec<(u8, f64, &str)> = Vec::new();
        for (dist, entry) in self.candidates(&key) {
            let flat = letters(entry);
            if flat == heard && words == 1 {
                return None; // already the lexicon spelling
            }
            if dist == 1 && flat.chars().next() != heard.chars().next() {
                continue;
            }
            let sim = similarity(heard, &flat);
            if sim >= min_similarity(words) {
                scored.push((dist, -sim, entry));
            }
        }
        scored.sort_by(|a, b| {
            (a.0, a.1)
                .partial_cmp(&(b.0, b.1))
                .expect("similarity is never NaN")
                .then_with(|| a.2.cmp(b.2))
        });
        match scored.as_slice() {
            [] => None,
            [a, b, ..] if (a.0, a.1) == (b.0, b.1) && a.2 != b.2 => None, // ambiguous
            [a, ..] => Some(a.2),
        }
    }

    fn allowed(&self, parts: &[&str]) -> bool {
        let flat_len: usize = parts.iter().map(|p| letters(p).len()).sum();
        if let [only] = parts {
            let low = only.to_lowercase();
            return flat_len >= MIN_WORD_LETTERS
                && !self.common.contains(&low)
                && !low.contains('\'');
        }
        if flat_len < MIN_SPAN_LETTERS || parts.iter().any(|p| p.contains(['-', '\''])) {
            return false;
        }
        !parts
            .iter()
            .all(|p| self.frequent.contains(&p.to_lowercase()))
    }

    /// Correct `text`.
    pub fn apply(&self, text: &str) -> String {
        if self.is_empty() || text.is_empty() {
            return text.to_owned();
        }
        let tokens = tokenize(text);
        let mut out = String::with_capacity(text.len());
        let (mut pos, mut i) = (0, 0);
        while i < tokens.len() {
            let Some((used, entry)) = self.match_at(text, &tokens, i) else {
                i += 1;
                continue;
            };
            out.push_str(&text[pos..tokens[i].start]);
            out.push_str(&entry);
            pos = tokens[i + used - 1].end;
            i += used;
        }
        out.push_str(&text[pos..]);
        out
    }

    fn match_at(&self, text: &str, tokens: &[Token<'_>], i: usize) -> Option<(usize, String)> {
        for n in (1..=MAX_SPAN_WORDS.min(tokens.len() - i)).rev() {
            let run = &tokens[i..i + n];
            if !run
                .windows(2)
                .all(|w| plain_gap(&text[w[0].end..w[1].start]))
            {
                continue; // words must be separated by plain whitespace only
            }
            let parts: Vec<&str> = run.iter().map(|t| t.text).collect();
            if !self.allowed(&parts) {
                continue;
            }
            let heard: String = parts.iter().map(|p| letters(p)).collect();
            if let Some(entry) = self.resolve_plural(parts[n - 1], &heard, n) {
                return Some((n, entry));
            }
        }
        None
    }

    /// Resolve `heard`, keeping a plural ending ("s"/"es") of the last word.
    ///
    /// Without this a lexicon word's own plural is one edit from the
    /// singular and gets "corrected" to it, and a misheard plural loses its
    /// "s".
    fn resolve_plural(&self, last: &str, heard: &str, words: usize) -> Option<String> {
        if words == 1 && self.exact.contains(heard) {
            return None; // already a lexicon spelling
        }
        let endings = if words == 1 { PLURAL_ENDINGS } else { &[] };
        for ending in endings {
            if !last.to_lowercase().ends_with(ending)
                || heard.len() < MIN_WORD_LETTERS + ending.len()
            {
                continue;
            }
            let stem = &heard[..heard.len() - ending.len()];
            if self.exact.contains(stem) {
                return None; // plural of a lexicon word: leave it alone
            }
            if let Some(entry) = self.resolve(stem, words)
                && !letters(entry).ends_with(ending)
            {
                return Some(format!("{entry}{}", &last[last.len() - ending.len()..]));
            }
        }
        self.resolve(heard, words).map(str::to_owned)
    }
}

/// The key plus every one-letter deletion: keys within one edit share a
/// form. Keys are ASCII.
fn forms(key: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::from([key.to_owned()]);
    for i in 0..key.len() {
        out.insert(format!("{}{}", &key[..i], &key[i + 1..]));
    }
    out
}

/// `[A-Za-z][A-Za-z'’-]*[A-Za-z]|[A-Za-z]`, non-overlapping, left to right.
fn tokenize(text: &str) -> Vec<Token<'_>> {
    let joinable = |c: char| c.is_ascii_alphabetic() || matches!(c, '\'' | '’' | '-');
    let mut tokens = Vec::new();
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        if !c.is_ascii_alphabetic() {
            continue;
        }
        let mut end = start + c.len_utf8(); // after the last letter
        while let Some(&(j, d)) = chars.peek() {
            if !joinable(d) {
                break;
            }
            chars.next();
            if d.is_ascii_alphabetic() {
                end = j + d.len_utf8();
            }
        }
        // Trailing joiners are not part of the token; scanning resumes
        // after them, which is the same since a token starts with a letter.
        tokens.push(Token {
            start,
            end,
            text: &text[start..end],
        });
    }
    tokens
}

/// Python `bool(gap) and gap.isspace()`.
fn plain_gap(gap: &str) -> bool {
    !gap.is_empty() && gap.chars().all(is_space)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(entries: &[&str], common: &[&str]) -> LexiconMatcher {
        let set = |w: &[&str]| w.iter().map(|s| s.to_string()).collect();
        LexiconMatcher::new(entries, set(common), set(&["the", "only"]))
    }

    #[test]
    fn corrects_sound_alikes() {
        let m = matcher(&["harvestr", "wl-dictate", "Hyprland"], &[]);
        assert_eq!(m.apply("the harvester runs"), "the harvestr runs");
        assert_eq!(
            m.apply("wild dictate on Hyperland"),
            "wl-dictate on Hyprland"
        );
        assert_eq!(m.apply("two harvesters"), "two harvestrs");
        assert_eq!(m.size(), 3);
    }

    #[test]
    fn protects_common_and_ambiguous() {
        let m = matcher(&["harvestr"], &["harvester"]);
        assert_eq!(m.apply("the harvester"), "the harvester");
        let m = matcher(&["harvestor", "harvestar"], &[]);
        assert_eq!(m.apply("harvester"), "harvester");
        assert!(matcher(&[], &[]).is_empty());
    }

    #[test]
    fn tokens_match_python_regex() {
        let t: Vec<&str> = tokenize("don't x-ray- a ’b' -c-- é")
            .iter()
            .map(|t| t.text)
            .collect();
        assert_eq!(t, ["don't", "x-ray", "a", "b", "c"]);
    }
}
