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

/// Byte index of the one full stop that ends `raw`; None for an ellipsis or
/// any other ending.
pub fn single_stop(raw: &str) -> Option<usize> {
    held_stop_start(raw).filter(|&i| raw[i..].trim_end_matches(is_space) == ".")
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

/// A word's letters and digits, case-folded: the same however a decode
/// splits or joins it ("well-established", "well established").
fn letters(text: &str) -> String {
    normalize(text)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Each word's letters, concatenated, and where each word ends in them
/// (`ends[k]`: after `k` words).
fn spelled<'a>(texts: impl IntoIterator<Item = &'a str>) -> (String, Vec<usize>) {
    let mut all = String::new();
    let mut ends = vec![0];
    for text in texts {
        all.push_str(&letters(text));
        ends.push(all.len());
    }
    (all, ends)
}

/// Index in `texts` (a newer hypothesis of the same audio) just past the
/// words of `done`. A decode may split or join words differently
/// ("well-established" / "well established", "cock robin" / "cockrobin"),
/// so the letters say where `done` ends. Past the last word end both spell
/// alike, the words a decode revised end where the spelling is closest
/// ("pearl grey" / "pearl-gray", see [`closest_end`]); letter-less words
/// after the last letters count one for one ("&" / "and").
pub fn aligned_end<'a, 'b>(
    done: impl IntoIterator<Item = &'a str>,
    texts: impl IntoIterator<Item = &'b str>,
) -> usize {
    let (want, done_ends) = spelled(done);
    let (have, ends) = spelled(texts);
    let common = want
        .bytes()
        .zip(have.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    let alike = |e: &&usize| **e <= common && ends.binary_search(e).is_ok();
    let sync = done_ends.iter().rev().find(alike).copied().unwrap_or(0);
    let words_before = |ends: &[usize]| ends.partition_point(|&e| e < sync);
    let (at, from) = (words_before(&ends), words_before(&done_ends));
    let words = done_ends.len() - 1;
    // Index after the last done word with letters.
    let lettered = (from..words)
        .rev()
        .find(|&k| done_ends[k + 1] > done_ends[k])
        .map_or(from, |k| k + 1);
    let mut end = at;
    if lettered > from {
        let rel: Vec<usize> = ends[at..].iter().map(|e| e - sync).collect();
        let revised = &want.as_bytes()[sync..done_ends[lettered]];
        end += closest_end(revised, &have.as_bytes()[sync..], &rel, lettered - from);
    }
    end + (words - lettered)
}

/// How many words of `have` (word `k` ends at `ends[k]`; `ends[0]` = 0)
/// spell `want`, the letters of `count` revised words, most alike: fewest
/// letter edits, then the closest word count, then the fewest words. When
/// over half of `want` must change, the spelling says nothing: `count`.
fn closest_end(want: &[u8], have: &[u8], ends: &[usize], count: usize) -> usize {
    // Matching more letters than this costs more than matching none.
    let limit = 2 * want.len() + count;
    let cols = ends.iter().copied().take_while(|&e| e <= limit).last();
    let have = &have[..cols.unwrap_or(0)];
    // Edit distance from `want` to each prefix of `have`.
    let mut row: Vec<usize> = (0..=have.len()).collect();
    for (i, &a) in want.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, &b) in have.iter().enumerate() {
            let next = (diag + usize::from(a != b))
                .min(row[j] + 1)
                .min(row[j + 1] + 1);
            diag = row[j + 1];
            row[j + 1] = next;
        }
    }
    let best = (0..ends.len())
        .take_while(|&k| ends[k] <= have.len())
        .min_by_key(|&k| (2 * row[ends[k]] + k.abs_diff(count), k))
        .unwrap_or(0);
    if 2 * row[ends[best]] > want.len() {
        return count;
    }
    best
}

/// Punctuation after a word's last letter or digit ("." of "end.").
fn trailing_punct(text: &str) -> &str {
    let body = text.trim_end_matches(is_space);
    let cut = body
        .char_indices()
        .rfind(|(_, c)| c.is_alphanumeric())
        .map_or(0, |(i, c)| i + c.len_utf8());
    &body[cut..]
}

/// Punctuation that `texts` (a newer hypothesis, up to the end of the
/// committed words) puts after `done`, whose last word was committed
/// without any. An interim decode drops a trailing full stop, so a word
/// agreed while it ended the hypothesis lacks the stop that later decodes,
/// with words after it, show. "" when the letters differ.
pub fn late_punct<'a>(done: &[&str], texts: &[&'a str]) -> &'a str {
    let (Some(last), Some(now)) = (done.last(), texts.last()) else {
        return "";
    };
    if letters(last).is_empty() || !trailing_punct(last).is_empty() {
        return "";
    }
    if spelled(done.iter().copied()).0 != spelled(texts.iter().copied()).0 {
        return "";
    }
    trailing_punct(now)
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
    fn one_stop() {
        assert_eq!(single_stop("hi. "), Some(2));
        assert_eq!(single_stop("."), Some(0));
        assert_eq!(single_stop("hi..."), None);
        assert_eq!(single_stop("hi…"), None);
        assert_eq!(single_stop("hi?"), None);
    }

    #[test]
    fn tail() {
        assert_eq!(tail_chars("abcdé", 2), "dé");
        assert_eq!(tail_chars("ab", 5), "ab");
        assert_eq!(tail_chars("ab", 0), "");
    }

    #[test]
    fn aligned_end_follows_the_letters() {
        let end = |done: &str, texts: &str| aligned_end(done.split(' '), texts.split(' '));
        assert_eq!(end("the first", "the first well"), 2);
        assert_eq!(end("well-established", "well established seat"), 2);
        assert_eq!(end("cock robin is", "cockrobin is to"), 2);
        assert_eq!(end("Latter-day Saints,", "latter day saints with"), 3);
        // Letter-less words count one for one past the letters.
        assert_eq!(end("a - b", "a - b c"), 3);
        assert_eq!(end("rock &", "rock & roll"), 2);
        assert_eq!(end("rock &", "rock and roll"), 2);
        assert_eq!(end("rock & roll", "rock and roll is"), 3);
        assert_eq!(end("rock and roll", "rock & roll is"), 3);
        assert_eq!(end("rock & roll", "rock & rolls is"), 3);
        assert_eq!(end("hello", "hello , world"), 1);
        assert_eq!(end("fishes the style", "fishes . The style and"), 4);
        assert_eq!(end("...", "... a"), 1);
        // Revised letters: count on from the last end both spell alike.
        let grey = end("sky, with pearl grey", "sky , with pear gray gloves");
        assert_eq!(grey, 5);
        let were = end("latter-day saints were", "latter day saints was here");
        assert_eq!(were, 4);
        assert_eq!(end("other two", "asked zarathustra vehemently"), 2);
        assert_eq!(end("well", "well-established seat"), 1);
        assert_eq!(end("the first", "the"), 2);
        // Revised with other word counts: the closest spelling. Counting
        // on skipped a word ("gloves", "and", "azure").
        assert_eq!(end("with pearl grey", "with pearl-gray gloves"), 2);
        let nearest = end("two out of the nearest", "two at the nearest and two");
        assert_eq!(nearest, 4);
        // Exactly half the letters change: still the closest spelling.
        assert_eq!(end("two out of the", "two at the nearest and two"), 3);
        let azure = end(
            "with pear gray gloves of",
            "with pearl-gray gloves of azure",
        );
        assert_eq!(azure, 4);
        assert_eq!(end("boot", "boots and"), 1);
    }

    #[test]
    fn late_punct_is_what_a_newer_decode_adds() {
        let late = |done: &str, texts: &str| {
            let done: Vec<&str> = done.split(' ').collect();
            let texts: Vec<&str> = texts.split(' ').collect();
            late_punct(&done, &texts).to_owned()
        };
        assert_eq!(late("religious assembly", "religious assembly."), ".");
        assert_eq!(late("pearl grey", "pearl grey,"), ",");
        assert_eq!(late("cock robin", "cockrobin?\""), "?\"");
        assert_eq!(late("religious assembly", "religious assembly"), "");
        // Committed with its own punctuation, revised, or letter-less.
        assert_eq!(late("religious assembly,", "religious assembly."), "");
        assert_eq!(late("pearl grey", "pear gray."), "");
        assert_eq!(late("it -", "it -."), "");
    }
}
