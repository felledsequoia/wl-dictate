//! Incremental transcript cleanup and spacing. Port of
//! `wldictate/textproc.py`.
//!
//! The formatter owns all spacing state so text joins correctly across
//! commits and across utterances. Spacing is decided from *evidence*, not
//! guessed from character classes: a word token carries its own leading
//! space when it starts a new word (" hello") and not when it continues one
//! ("times" after " some"). The formatter honors that, tracks the last
//! emitted characters, and never emits two adjacent spaces or a space at the
//! start of a session.
//!
//! Regexes are the Python ones with Python's classes spelled out: `\s` is
//! `[\s\x1c-\x1f]` (Python counts 0x1c-0x1f as space), `\w` is
//! `[\p{L}\p{N}_]` (Python's `\w` has no marks), and a Python `$` without
//! MULTILINE is `(?=\n?\z)`. fancy-regex backtracks like Python's `re`.

use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};

use crate::pycompat::{is_space, is_word};

/// Python `\s`.
macro_rules! sp {
    () => {
        r"\s\x1c-\x1f"
    };
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex")
}

static RE_PARENS: LazyLock<Regex> = LazyLock::new(|| re(concat!(r"\([^)]*\)[", sp!(), "]*")));
static RE_BRACKETS: LazyLock<Regex> = LazyLock::new(|| re(concat!(r"\[[^\]]*\][", sp!(), "]*")));
static RE_DOTS: LazyLock<Regex> =
    LazyLock::new(|| re(concat!(r"(?:[", sp!(), r"]*\.[", sp!(), "]*){2,}")));
/// `(?!\d)`: a decimal point ("3.5", "$1.50") is not a sentence end.
static RE_SENTENCE_PERIOD: LazyLock<Regex> =
    LazyLock::new(|| re(concat!(r"(?<!\.)\.(?!\d)([", sp!(), r#"])?(?![."'’)\]}])"#)));
static RE_SENTENCE_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| re(concat!(r"([!?;:])([", sp!(), r#"])?(?!["'’)\]}])"#)));
static RE_COMMA_SPACE: LazyLock<Regex> = LazyLock::new(|| re(concat!(",([", sp!(), "])?")));
static RE_SPACE_BEFORE_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| re(concat!("[", sp!(), r"]+([.,!?;:])(?!\.)")));
static RE_WHITESPACE: LazyLock<Regex> = LazyLock::new(|| re(concat!("[", sp!(), "]+")));
static RE_LEADING_PUNCT_SPACE: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"^[.,!?;:](?![.,!?;:])[",
        sp!(),
        "\u{a0}\u{200b}\u{200c}\u{200d}\u{2060}]*"
    ))
});
/// The text ends a sentence (possibly inside closing quotes/brackets).
static RE_ENDS_SENTENCE: LazyLock<Regex> = LazyLock::new(|| re(r#"[.!?]["'’)\]}]*(?=\n?\z)"#));
static RE_TITLE_WORD: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?<![\p{L}\p{N}_'’])([A-Z][a-z'’]*[a-z])(?![\p{L}\p{N}_'’])"));

/// Characters that attach to the preceding text (never preceded by a space).
const BINDS_LEFT: &str = ".,!?;:%'’\")]}…";
/// Punctuation after which a following letter/digit must be spaced off (a
/// word glued onto sentence-final punctuation, e.g. "talk.And").
const SPACE_AFTER: &str = ".,!?;:…";
/// Before a capital, these characters mean a sentence or quote really starts.
const SENTENCE_OPENERS: &str = ".!?\"“(";
/// Emitted characters remembered for spacing decisions.
const TAIL_CHARS: usize = 8;

/// Words Whisper capitalizes after a pause even mid-sentence ("we should
/// Probably move"). They are never names, so a real proper noun ("Bob",
/// "Thursday") is never touched. Name-like words (will, may, mark, bill,
/// june, ...) are left out on purpose. Sorted for binary search.
const MIDSENTENCE_LOWER: &[&str] = &[
    "a",
    "about",
    "above",
    "actually",
    "after",
    "again",
    "against",
    "ah",
    "all",
    "almost",
    "also",
    "although",
    "always",
    "am",
    "an",
    "and",
    "another",
    "any",
    "anyway",
    "are",
    "aren't",
    "around",
    "as",
    "at",
    "basically",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "can't",
    "could",
    "couldn't",
    "did",
    "didn't",
    "do",
    "does",
    "doesn't",
    "doing",
    "don't",
    "done",
    "down",
    "during",
    "each",
    "either",
    "else",
    "even",
    "ever",
    "every",
    "for",
    "from",
    "further",
    "get",
    "gets",
    "getting",
    "go",
    "goes",
    "going",
    "gonna",
    "got",
    "had",
    "hadn't",
    "has",
    "hasn't",
    "have",
    "haven't",
    "having",
    "he",
    "he's",
    "her",
    "here",
    "hers",
    "him",
    "himself",
    "his",
    "how",
    "however",
    "if",
    "in",
    "into",
    "is",
    "isn't",
    "it",
    "it's",
    "its",
    "itself",
    "just",
    "kind",
    "least",
    "less",
    "let",
    "let's",
    "like",
    "likely",
    "maybe",
    "me",
    "might",
    "more",
    "most",
    "much",
    "must",
    "my",
    "myself",
    "never",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "oh",
    "ok",
    "okay",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "out",
    "over",
    "own",
    "perhaps",
    "please",
    "pretty",
    "probably",
    "quite",
    "rather",
    "really",
    "right",
    "same",
    "she",
    "she's",
    "should",
    "shouldn't",
    "since",
    "so",
    "some",
    "something",
    "sometimes",
    "somewhat",
    "still",
    "such",
    "sure",
    "than",
    "that",
    "that's",
    "the",
    "their",
    "theirs",
    "them",
    "then",
    "there",
    "there's",
    "these",
    "they",
    "they're",
    "they've",
    "thing",
    "things",
    "this",
    "those",
    "though",
    "through",
    "thus",
    "to",
    "too",
    "under",
    "until",
    "up",
    "upon",
    "us",
    "very",
    "via",
    "was",
    "wasn't",
    "we",
    "we're",
    "we've",
    "well",
    "were",
    "weren't",
    "what",
    "what's",
    "whatever",
    "when",
    "where",
    "whether",
    "which",
    "while",
    "who",
    "whom",
    "whose",
    "why",
    "with",
    "within",
    "without",
    "won't",
    "would",
    "wouldn't",
    "yeah",
    "yes",
    "yet",
    "you",
    "you'll",
    "you're",
    "you've",
    "your",
    "yours",
    "yourself",
];

/// `str.isalnum()` for one character.
fn is_alnum(c: char) -> bool {
    c != '_' && is_word(c)
}

/// `str.isalpha()` for one character: a letter (L*).
fn is_alpha(c: char) -> bool {
    is_alnum(c) && !c.is_numeric()
}

fn ends_sentence(text: &str) -> bool {
    RE_ENDS_SENTENCE.is_match(text).unwrap_or(false)
}

/// The last `n` characters of `s`.
fn last_chars(s: &str, n: usize) -> String {
    let skip = s.chars().count().saturating_sub(n);
    s.chars().skip(skip).collect()
}

fn sub(re: &Regex, text: &str, rep: &str) -> String {
    re.replace_all(text, rep).into_owned()
}

/// Lowercase common words that Whisper capitalized mid-sentence. `before`
/// is the already-emitted text preceding `text`.
fn lower_midsentence(text: &str, before: &str) -> String {
    RE_TITLE_WORD
        .replace_all(text, |m: &Captures<'_, str>| {
            let word = &m[1];
            let key = word.to_lowercase().replace('’', "'");
            if MIDSENTENCE_LOWER.binary_search(&key.as_str()).is_err() {
                return word.to_owned();
            }
            let start = m.get(0).map_or(0, |g| g.start());
            let prev = format!("{before}{}", &text[..start]);
            match prev.trim_end_matches(is_space).chars().last() {
                Some(c) if !SENTENCE_OPENERS.contains(c) => word.to_lowercase(),
                _ => word.to_owned(),
            }
        })
        .into_owned()
}

/// Upper-case the first alphabetic character, leaving leading spaces and
/// quotes: " and then" -> " And then"; "\"stop" -> "\"Stop"; a letter that
/// is already capital (or has no case) leaves the text as is.
fn capitalize_first_alpha(text: &str) -> String {
    let Some((i, ch)) = text.char_indices().find(|&(_, c)| is_alpha(c)) else {
        return text.to_owned();
    };
    let upper: String = ch.to_uppercase().collect();
    if upper == ch.to_string() {
        return text.to_owned();
    }
    format!("{}{upper}{}", &text[..i], &text[i + ch.len_utf8()..])
}

/// Would placing `curr` right after `prev` fuse two separate words?
/// ("talkAnd", or "talk.And" after sentence/clause punctuation.)
fn joins_words(prev: char, curr: char) -> bool {
    is_alnum(curr) && (is_alnum(prev) || SPACE_AFTER.contains(prev))
}

/// Normalize one chunk of raw transcript text.
pub fn clean_text(text: &str, utterance_start: bool) -> String {
    let text = sub(&RE_PARENS, text, "");
    let text = sub(&RE_BRACKETS, &text, "");
    // "word ," -> "word," (also puts stripped-annotation leftovers in reach
    // of the utterance-start leading-punct rule below).
    let text = crate::pycompat::strip(&sub(&RE_SPACE_BEFORE_PUNCT, &text, "${1}")).to_owned();
    let text = sub(&RE_COMMA_SPACE, &text, ", ");
    // Order matters: sentence periods BEFORE ellipsis normalization so a "."
    // is never inserted inside "...".
    let text = sub(&RE_SENTENCE_PERIOD, &text, ". ");
    let text = sub(&RE_DOTS, &text, "... ");
    let mut text = sub(&RE_SENTENCE_PUNCT, &text, "${1} ");
    if utterance_start {
        text = sub(&RE_LEADING_PUNCT_SPACE, &text, "");
    }
    crate::pycompat::strip(&sub(&RE_WHITESPACE, &text, " ")).to_owned()
}

/// Stands in for a dot inside a word while [`clean_text`] runs.
const INNER_DOT: char = '\u{e000}';

/// `raw` without the full stops that end sentences (`typing.full_stops`
/// off). Dots inside a word ("3.5", "notes.md") become [`INNER_DOT`];
/// ellipses and dotted abbreviations ("U.S.") are kept.
fn drop_full_stops(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let at = |i: Option<usize>| i.and_then(|i| chars.get(i)).copied().unwrap_or(' ');
    let mut out = String::with_capacity(raw.len());
    for (i, &c) in chars.iter().enumerate() {
        let (prev, next) = (at(i.checked_sub(1)), at(Some(i + 1)));
        if c != '.' || prev == '.' || next == '.' {
            out.push(c);
        } else if is_alnum(next) && !(prev.is_lowercase() && next.is_uppercase()) {
            out.push(INNER_DOT);
        } else if is_alpha(prev) && at(i.checked_sub(2)) == '.' {
            out.push(INNER_DOT); // the last dot of "U.S."
        } else if is_alnum(next) {
            out.push(' '); // two sentences glued together: "talk.And"
        }
    }
    out
}

/// Stateful formatter turning commit deltas into typeable text.
///
/// Guarantees: never a leading space on the first output of a session;
/// exactly one space between words, across commit and utterance boundaries;
/// no space before punctuation or word continuations, never a double space;
/// a single trailing space after sentence-final punctuation when an
/// utterance ends; annotations like `(coughs)` / `[music]` are stripped.
///
/// One instance per dictation session: spacing context must not leak across
/// toggles (the cursor may have moved anywhere in between).
#[derive(Debug, Clone)]
pub struct TextFormatter {
    sentence_trailing_space: bool,
    capitalize: bool,
    /// Last few emitted chars; "" = nothing emitted yet.
    tail: String,
    utterance_has_output: bool,
    /// Held punctuation typed in front of the next utterance's first output
    /// (a full stop the streaming engine held back at a pause).
    lead: String,
    /// `typing.final_full_stop`: false holds every trailing `.` until more
    /// text follows, so a dictation never ends with a full stop.
    final_stop: bool,
    /// `typing.full_stops`: false types no sentence-ending full stop at all.
    full_stops: bool,
    /// A trailing full stop held back (only when `final_stop` is false).
    held_stop: bool,
}

impl TextFormatter {
    pub fn new(sentence_trailing_space: bool, capitalize_sentences: bool) -> Self {
        Self {
            sentence_trailing_space,
            capitalize: capitalize_sentences,
            tail: String::new(),
            utterance_has_output: false,
            lead: String::new(),
            final_stop: true,
            full_stops: true,
            held_stop: false,
        }
    }

    /// `false`: never type the full stop that ends a dictation. Each
    /// trailing `.` is held and typed only in front of the next text, so
    /// sentences in the middle keep theirs; `?`, `!` and `...` are kept.
    #[must_use]
    pub fn with_final_stop(mut self, on: bool) -> Self {
        self.final_stop = on;
        self
    }

    /// `false`: type no full stops at sentence ends; `?`, `!`, `...` and
    /// dots inside words are kept.
    #[must_use]
    pub fn with_full_stops(mut self, on: bool) -> Self {
        self.full_stops = on;
        self
    }

    /// Strip one held-back trailing full stop from `text` (only when the
    /// final stop is off); ellipses and `..` runs are left alone.
    fn hold_trailing_stop(&mut self, text: String) -> String {
        if self.final_stop || !text.ends_with('.') || text.ends_with("..") {
            return text;
        }
        self.held_stop = true;
        text[..text.len() - 1].to_owned()
    }

    /// The full stop held before this output (`held`), as text to type in
    /// front of it.
    fn take_held_stop_before(&mut self, held: bool) -> String {
        if !held {
            return String::new();
        }
        self.push_tail(".");
        ".".into()
    }

    fn push_tail(&mut self, text: &str) {
        self.tail = last_chars(&(self.tail.clone() + text), TAIL_CHARS);
    }

    fn tail_ends_in_space(&self) -> bool {
        self.tail.chars().last().is_none_or(is_space)
    }

    pub fn on_utterance_start(&mut self) {
        self.utterance_has_output = false;
    }

    /// Set punctuation to prepend to the utterance's first output.
    pub fn set_lead(&mut self, lead: &str) {
        let drop = !self.full_stops && lead == ".";
        self.lead = if drop { "" } else { lead }.to_owned();
    }

    /// Typeable text that appends held sentence punctuation (plus the
    /// trailing space) to the emitted output; "" if nothing was emitted.
    pub fn terminal(&mut self, punct: &str) -> String {
        if self.tail_ends_in_space() || (!self.full_stops && punct == ".") {
            return String::new();
        }
        if !self.final_stop && punct == "." {
            self.held_stop = true;
            return String::new();
        }
        let space = if self.sentence_trailing_space {
            " "
        } else {
            ""
        };
        let text = format!("{punct}{space}");
        self.push_tail(&text);
        text
    }

    /// Format one commit delta; "" if nothing remains after cleanup. `fix`
    /// applies word fixes / lexicon correction to the cleaned text.
    pub fn format_delta<E>(
        &mut self,
        raw: &str,
        fix: impl FnOnce(String) -> Result<String, E>,
    ) -> Result<String, E> {
        let stopless = (!self.full_stops).then(|| drop_full_stops(raw));
        let raw = stopless.as_deref().unwrap_or(raw);
        // A token starting a new word carries leading whitespace; a
        // continuation token does not. Capture before cleanup.
        let starts_new_word = raw.chars().next().is_some_and(is_space);
        let first_of_utterance = !self.utterance_has_output;
        let mut text = clean_text(raw, first_of_utterance);
        if !self.full_stops {
            text = text.replace(INNER_DOT, ".");
        }
        let text = fix(text)?;
        let held_before = std::mem::take(&mut self.held_stop);
        let text = self.hold_trailing_stop(text);
        let Some(first) = text.chars().next() else {
            self.held_stop |= held_before;
            return Ok(String::new());
        };
        let lead = self.lead_text(held_before, first_of_utterance);
        let mut text = if self.needs_separator(starts_new_word, first_of_utterance, first) {
            format!(" {text}")
        } else {
            text
        };
        if self.capitalize {
            text = lower_midsentence(&text, &self.tail);
            if self.at_sentence_start() {
                text = capitalize_first_alpha(&text);
            }
        }
        let text = lead + &text;
        self.utterance_has_output = true;
        self.push_tail(&text);
        Ok(text)
    }

    /// Punctuation typed in front of this output: a held-back final full
    /// stop, else (first output of an utterance) the streaming engine's lead.
    fn lead_text(&mut self, held_before: bool, first_of_utterance: bool) -> String {
        let held = self.take_held_stop_before(held_before);
        if !held.is_empty() || !first_of_utterance || self.lead.is_empty() || self.tail.is_empty() {
            return held;
        }
        let lead = std::mem::take(&mut self.lead);
        self.push_tail(&lead);
        lead
    }

    fn needs_separator(
        &self,
        starts_new_word: bool,
        first_of_utterance: bool,
        first: char,
    ) -> bool {
        if self.tail_ends_in_space() {
            return false; // nothing emitted yet, or already spaced
        }
        if starts_new_word {
            return true; // the token carried its own leading space
        }
        if first_of_utterance {
            // New utterance whose first token lacks a leading space:
            // separate unless it begins with punctuation that attaches left.
            return !BINDS_LEFT.contains(first);
        }
        // Safety net: the leading-space hint was lost, but gluing here would
        // fuse two words ("talk.And", "thissucks").
        let prev = self.tail.chars().last().unwrap_or(' ');
        !is_space(first) && !BINDS_LEFT.contains(first) && joins_words(prev, first)
    }

    /// Make spacing state match `text` now ending the on-screen output
    /// (contextual mode replaced the utterance on screen).
    pub fn reseed(&mut self, text: &str) {
        self.tail = last_chars(text, TAIL_CHARS);
    }

    /// Format `raw` exactly as [`Self::format_delta`] would, without
    /// changing any state.
    pub fn peek<E>(
        &self,
        raw: &str,
        fix: impl FnOnce(String) -> Result<String, E>,
    ) -> Result<String, E> {
        self.clone().format_delta(raw, fix)
    }

    /// True when the next word begins a sentence: nothing emitted yet, or
    /// the tail ends with sentence-final punctuation.
    fn at_sentence_start(&self) -> bool {
        let tail = self.tail.trim_end_matches(is_space);
        tail.is_empty() || ends_sentence(tail)
    }

    /// Trailing output for a finished utterance ("" or a single space).
    pub fn end_utterance(&mut self) -> String {
        if self.sentence_trailing_space
            && self.utterance_has_output
            && !self.tail_ends_in_space()
            && ends_sentence(&self.tail)
        {
            self.push_tail(" ");
            return " ".into();
        }
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(f: &mut TextFormatter, raw: &str) -> String {
        f.format_delta(raw, Ok::<_, ()>).unwrap()
    }

    #[test]
    fn word_list_sorted() {
        assert!(MIDSENTENCE_LOWER.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn cleanup() {
        assert_eq!(
            clean_text(" (coughs) hello [music] world", true),
            "hello world"
        );
        assert_eq!(clean_text("a ,b .c", true), "a, b. c");
        assert_eq!(clean_text(", hello", true), "hello");
        assert_eq!(clean_text(", hello", false), ", hello");
        assert_eq!(clean_text("costs $1.50 now", true), "costs $1.50 now");
        assert_eq!(clean_text("well ... maybe", true), "well... maybe");
    }

    #[test]
    fn spacing_and_capitals() {
        let mut f = TextFormatter::new(true, true);
        assert_eq!(fmt(&mut f, " hello."), "Hello.");
        assert_eq!(fmt(&mut f, " and"), " And");
        assert_eq!(fmt(&mut f, " we should"), " we should");
        assert_eq!(fmt(&mut f, " Probably go"), " probably go");
        assert_eq!(f.end_utterance(), "");
        assert_eq!(fmt(&mut f, "."), ".");
        assert_eq!(f.end_utterance(), " ");
    }

    #[test]
    fn peek_keeps_state() {
        let mut f = TextFormatter::new(true, true);
        f.on_utterance_start();
        assert_eq!(f.peek(" Done.", Ok::<_, ()>).unwrap(), "Done.");
        assert_eq!(f.end_utterance(), "");
    }

    #[test]
    fn final_full_stop_off_holds_only_the_last_stop() {
        let mut f = TextFormatter::new(true, true).with_final_stop(false);
        f.on_utterance_start();
        assert_eq!(fmt(&mut f, " hello there."), "Hello there");
        assert_eq!(f.end_utterance(), "");
        f.on_utterance_start();
        assert_eq!(fmt(&mut f, " next one."), ". Next one");
        assert_eq!(fmt(&mut f, " really?"), ". Really?");
        assert_eq!(f.end_utterance(), " ");
        f.on_utterance_start();
        assert_eq!(fmt(&mut f, " wait..."), "Wait...");
        assert_eq!(f.terminal("."), "");
    }

    #[test]
    fn full_stops_off_types_none() {
        let mut f = TextFormatter::new(true, true).with_full_stops(false);
        f.on_utterance_start();
        assert_eq!(
            fmt(&mut f, " Hello there. And then."),
            "Hello there and then"
        );
        assert_eq!(fmt(&mut f, ". The end."), " the end");
        assert_eq!(fmt(&mut f, "."), "");
        assert_eq!(f.end_utterance(), "");
        assert_eq!(f.terminal("."), "");
        f.on_utterance_start();
        f.set_lead(".");
        assert_eq!(fmt(&mut f, " really?"), " really?");
        assert_eq!(fmt(&mut f, " Yes! Wait..."), " Yes! Wait...");
    }

    #[test]
    fn full_stops_off_keeps_dots_inside_words() {
        let one = |raw: &str| {
            let mut f = TextFormatter::new(true, false).with_full_stops(false);
            fmt(&mut f, raw)
        };
        assert_eq!(one(" costs $3.50."), "costs $3.50");
        assert_eq!(one(" edit notes.md. now"), "edit notes.md now");
        assert_eq!(one(" the U.S. army"), "the U.S. army");
        assert_eq!(one(" we talk.And go"), "we talk And go");
        assert_eq!(one(" he said \"go.\" twice"), "he said \"go\" twice");
    }

    #[test]
    fn final_full_stop_on_types_it() {
        let mut f = TextFormatter::new(true, true);
        f.on_utterance_start();
        assert_eq!(fmt(&mut f, " hello there."), "Hello there.");
        assert_eq!(f.end_utterance(), " ");
    }
}
