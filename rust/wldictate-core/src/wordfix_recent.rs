//! `wldictate/wordfix_recent.py`: recent dictated words for the "Add word
//! fix" dialog and word-fix rule merging. Words live in memory only.

use std::collections::VecDeque;

use crate::pycompat::{is_word, split, strip};

pub const MAX_RECENT: i64 = 20;
pub const BOTH_NEEDED: &str = "Both fields are needed.";

fn wordish(c: char) -> bool {
    is_word(c) || c == '\'' || c == '’'
}

/// `re.findall(r"[\w'’]+(?:-[\w'’]+)*", text)`.
pub fn find_words(text: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let run = |mut i: usize| {
        while i < cs.len() && wordish(cs[i].1) {
            i += 1;
        }
        i
    };
    let byte = |i: usize| cs.get(i).map_or(text.len(), |c| c.0);
    let mut out = vec![];
    let mut i = 0;
    while i < cs.len() {
        if !wordish(cs[i].1) {
            i += 1;
            continue;
        }
        let start = i;
        i = run(i);
        while i + 1 < cs.len() && cs[i].1 == '-' && wordish(cs[i + 1].1) {
            i = run(i + 1);
        }
        out.push(&text[byte(start)..byte(i)]);
    }
    out
}

/// The last few distinct words dictated, most recent first.
#[derive(Debug, Clone)]
pub struct RecentWords {
    limit: i64,
    words: VecDeque<String>,
}

/// `deque.pop()` on an empty deque (a negative limit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopEmpty;

impl RecentWords {
    pub fn new(limit: i64) -> Self {
        Self {
            limit,
            words: VecDeque::new(),
        }
    }

    pub fn add_text(&mut self, text: &str) -> Result<(), PopEmpty> {
        for word in find_words(text) {
            self.add(word)?;
        }
        Ok(())
    }

    fn add(&mut self, word: &str) -> Result<(), PopEmpty> {
        let key = word.to_lowercase();
        self.words.retain(|w| w.to_lowercase() != key);
        self.words.push_front(word.to_owned());
        while self.words.len() as i64 > self.limit {
            self.words.pop_back().ok_or(PopEmpty)?;
        }
        Ok(())
    }

    pub fn words(&self) -> Vec<String> {
        self.words.iter().cloned().collect()
    }

    pub fn last(&self) -> &str {
        self.words.front().map_or("", String::as_str)
    }
}

/// `" ".join(s.split())`.
fn squash(s: &str) -> String {
    split(s).collect::<Vec<_>>().join(" ")
}

/// Rule keys compare ignoring case and spacing.
pub fn norm(heard: &str) -> String {
    squash(heard).to_lowercase()
}

/// Index of the saved rule for `heard`, if any.
pub fn existing_rule<'a>(keys: impl IntoIterator<Item = &'a str>, heard: &str) -> Option<usize> {
    let key = norm(heard);
    keys.into_iter().position(|k| norm(k) == key)
}

/// For `merge_rule`: which existing rules to keep (by index) and the new
/// (heard, wanted) pair; `Err` for empty fields.
pub fn merge_rule<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    heard: &str,
    wanted: &str,
) -> Result<(Vec<usize>, String, String), &'static str> {
    let (heard, wanted) = (squash(heard), strip(wanted).to_owned());
    if heard.is_empty() || wanted.is_empty() {
        return Err(BOTH_NEEDED);
    }
    let key = norm(&heard);
    let keep = keys
        .into_iter()
        .enumerate()
        .filter(|(_, k)| norm(k) != key)
        .map(|(i, _)| i)
        .collect();
    Ok((keep, heard, wanted))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_like_python() {
        assert_eq!(
            find_words("don’t re-run x--y -a b- é_1"),
            ["don’t", "re-run", "x", "y", "a", "b", "é_1"]
        );
        let mut r = RecentWords::new(2);
        r.add_text("Hi hi there you").unwrap();
        assert_eq!(r.words(), ["you", "there"]);
        assert_eq!(RecentWords::new(-1).add_text("a"), Err(PopEmpty));
    }

    #[test]
    fn rules() {
        assert_eq!(existing_rule(["A  b", "c"], " a B "), Some(0));
        assert_eq!(
            merge_rule(["A  b", "c"], " a\tB", " x "),
            Ok((vec![1], "a B".into(), "x".into()))
        );
        assert_eq!(merge_rule(["c"], " ", "x"), Err(BOTH_NEEDED));
    }
}
