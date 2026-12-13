//! Sound-alike keys and edit distance. Port of `wldictate/phonetic.py`.
//!
//! [`phonetic_key`] is a Metaphone-style key: the consonant skeleton of how
//! a word is *said*, so "harvester" and "harvestr" (or "wild dictate" and
//! "wl-dictate" once spaces and hyphens are removed) land within one edit of
//! each other. Differences from textbook Metaphone, on purpose:
//!
//! * `W` is always kept and `Y` before a vowel: lexicon entries are often
//!   abbreviations ("wl", "vllm") whose letters are all pronounced.
//! * Only the key is compared, never shown; it need not be a real Metaphone.
//!
//! Chosen over Double Metaphone: one key per word keeps the index and the
//! tests small, and the spelling-similarity check does the disambiguation.

const VOWELS: &[u8] = b"AEIOU";
const SOFT: &[u8] = b"EIY";
const SKIP_START: &[&[u8]] = &[b"AE", b"GN", b"KN", b"PN", b"WR"];

fn is_vowel(c: Option<u8>) -> bool {
    c.is_some_and(|c| VOWELS.contains(&c))
}

fn is_soft(c: Option<u8>) -> bool {
    c.is_some_and(|c| SOFT.contains(&c))
}

fn plain(ch: u8) -> &'static str {
    match ch {
        b'B' => "B",
        b'F' | b'V' => "F",
        b'J' => "J",
        b'L' => "L",
        b'M' => "M",
        b'N' => "N",
        b'P' => "P",
        b'R' => "R",
        b'S' | b'Z' => "S",
        b'W' => "W",
        b'Q' => "K",
        b'X' => "KS",
        _ => "",
    }
}

fn initial(word: Vec<u8>) -> Vec<u8> {
    if SKIP_START.iter().any(|p| word.starts_with(p)) {
        return word[1..].to_vec();
    }
    if word.starts_with(b"X") {
        let mut w = word;
        w[0] = b'S';
        return w;
    }
    if word.starts_with(b"WH") {
        let mut w = vec![b'W'];
        w.extend_from_slice(&word[2..]);
        return w;
    }
    word
}

/// Letters of `w` from `start`, at most `n`, like Python's `w[start:start+n]`.
fn slice(w: &[u8], start: usize, n: usize) -> &[u8] {
    let from = start.min(w.len());
    &w[from..(start + n).min(w.len())]
}

/// Key and extra letters consumed for C.
fn letter_c(w: &[u8], i: usize, prev: Option<u8>, nxt: Option<u8>) -> (&'static str, usize) {
    if nxt == Some(b'H') {
        return (if prev == Some(b'S') { "K" } else { "X" }, 1);
    }
    if slice(w, i + 1, 2) == b"IA" {
        return ("X", 0);
    }
    if is_soft(nxt) {
        return (if prev == Some(b'S') { "" } else { "S" }, 0);
    }
    ("K", 0)
}

fn letter_g(w: &[u8], i: usize, prev: Option<u8>, nxt: Option<u8>) -> (&'static str, usize) {
    if nxt == Some(b'H') {
        return (
            if is_vowel(w.get(i + 2).copied()) {
                "K"
            } else {
                ""
            },
            1,
        );
    }
    if nxt == Some(b'N') {
        return (if i + 2 >= w.len() { "" } else { "K" }, 0);
    }
    if is_soft(nxt) && prev != Some(b'G') {
        return ("J", 0);
    }
    ("K", 0)
}

fn letter_t(w: &[u8], i: usize, nxt: Option<u8>) -> (&'static str, usize) {
    let next2 = slice(w, i + 1, 2);
    if next2 == b"IA" || next2 == b"IO" {
        return ("X", 0);
    }
    if nxt == Some(b'H') {
        return ("0", 1);
    }
    (if next2 == b"CH" { "" } else { "T" }, 0)
}

/// Key for `w[i]` and how many following letters it swallows.
fn letter(w: &[u8], i: usize) -> (&'static str, usize) {
    let ch = w[i];
    let prev = if i > 0 { Some(w[i - 1]) } else { None };
    let nxt = w.get(i + 1).copied();
    let next2 = slice(w, i + 1, 2);
    match ch {
        b'C' => letter_c(w, i, prev, nxt),
        b'G' => letter_g(w, i, prev, nxt),
        b'T' => letter_t(w, i, nxt),
        b'K' => (if prev == Some(b'C') { "" } else { "K" }, 0),
        b'B' if prev == Some(b'M') && i + 1 == w.len() => ("", 0),
        b'D' if nxt == Some(b'G') && is_soft(w.get(i + 2).copied()) => ("J", 1),
        b'D' => ("T", 0),
        b'H' => {
            let after_hard = prev.is_some_and(|p| b"CSPTG".contains(&p));
            (
                if is_vowel(nxt) && !after_hard {
                    "H"
                } else {
                    ""
                },
                0,
            )
        }
        b'P' if nxt == Some(b'H') => ("F", 1),
        b'S' if nxt == Some(b'H') => ("X", 1),
        b'S' if next2 == b"IO" || next2 == b"IA" => ("X", 0),
        b'Y' => (if is_vowel(nxt) { "Y" } else { "" }, 0),
        _ => (plain(ch), 0),
    }
}

/// Sound-alike key of `text` (letters only; case, spaces, hyphens ignored).
pub fn phonetic_key(text: &str) -> String {
    let upper: Vec<u8> = text
        .to_uppercase()
        .bytes()
        .filter(u8::is_ascii_uppercase)
        .collect();
    let word = initial(upper);
    let mut out = String::new();
    if is_vowel(word.first().copied()) {
        out.push('A'); // any initial vowel counts the same
    }
    let mut i = out.len();
    while i < word.len() {
        // Faithful to the Python: at i == 0, word[i - 1] is the LAST letter.
        let before = if i == 0 {
            word[word.len() - 1]
        } else {
            word[i - 1]
        };
        if word[i] == before && word[i] != b'C' {
            i += 1;
            continue;
        }
        let (key, skip) = letter(&word, i);
        out.push_str(key);
        i += 1 + skip;
    }
    out
}

/// Levenshtein distance over chars; returns `limit + 1` early once it must
/// exceed `limit`.
pub fn edit_distance(a: &str, b: &str, limit: Option<usize>) -> usize {
    let (mut a, mut b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    if let Some(l) = limit
        && a.len() - b.len() > l
    {
        return l + 1;
    }
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let sub = prev + usize::from(x != y);
            prev = row[j + 1];
            row[j + 1] = (row[j + 1] + 1).min(row[j] + 1).min(sub);
        }
        if let Some(l) = limit
            && row.iter().min().is_some_and(|&m| m > l)
        {
            return l + 1;
        }
    }
    row[b.len()]
}

/// Spelling similarity in [0, 1]: 1 - edit distance / longer length.
pub fn similarity(a: &str, b: &str) -> f64 {
    let longest = a.chars().count().max(b.chars().count());
    if longest == 0 {
        return 1.0;
    }
    1.0 - edit_distance(a, b, None) as f64 / longest as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_sound_alikes() {
        assert_eq!(phonetic_key("harvester"), phonetic_key("harvestr"));
        assert_eq!(phonetic_key("wild dictate"), phonetic_key("wl-dictate"));
        assert_eq!(phonetic_key("Hyperland"), phonetic_key("hyprland"));
        assert_eq!(phonetic_key("knight"), phonetic_key("night"));
        assert_eq!(phonetic_key("phone"), phonetic_key("fone"));
        assert_ne!(phonetic_key("harvestr"), phonetic_key("parakeet"));
    }

    #[test]
    fn edge_cases() {
        assert_eq!(phonetic_key(""), "");
        assert_eq!(phonetic_key("-- 12"), "");
        assert_eq!(phonetic_key("straße"), phonetic_key("strasse"));
        // Python quirk kept: first letter equal to the last one is skipped.
        assert_eq!(phonetic_key("bob"), "B");
    }

    #[test]
    fn levenshtein() {
        assert_eq!(edit_distance("kitten", "sitting", None), 3);
        assert_eq!(edit_distance("", "abc", None), 3);
        assert_eq!(edit_distance("abc", "abc", Some(0)), 0);
        assert_eq!(edit_distance("abcdef", "a", Some(2)), 3);
        assert_eq!(edit_distance("héllo", "hello", None), 1);
        assert!((similarity("", "") - 1.0).abs() < f64::EPSILON);
        assert!((similarity("abcd", "abce") - 0.75).abs() < 1e-12);
    }
}
