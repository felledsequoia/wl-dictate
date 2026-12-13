//! Word fixes: the user's own find-and-replace, applied after recognition.
//! Port of the pure part of `wldictate/wordfix.py` (`WordFixer`,
//! `parse_rules`, `format_rules`); the config reload stays in Python until
//! `config.py` is ported.
//!
//! Each rule matches a whole word or phrase, ignoring case; any run of
//! spaces in a phrase matches any run of spaces in the text. Longer rules
//! win over shorter ones that overlap. The replacement is written as given,
//! except that it takes a capital first letter when the matched text started
//! with one (not when it was all capitals).
//!
//! The Python version compiled one regex:
//! `(?<![\w'’-])(?P<core>longest|...|shortest)(?P<ending>'s|’s|es|s)?(?![\w'’-]|-\w)`
//! with IGNORECASE. [`WordFixer::apply`] walks the same alternatives in the
//! same order by hand, so leftmost-first backtracking gives the same result.

use crate::pycompat::{
    collapse_spaces, ignorecase_eq, is_space, is_upper, is_word, splitlines, strip,
};

/// Separator in the text form of the rules (`heard -> wanted`).
pub const RULE_SEP: &str = "->";
/// Endings carried over to the replacement, in regex alternation order;
/// the empty ending is tried last.
const ENDINGS: &[&str] = &["'s", "’s", "es", "s", ""];

/// Word characters plus joiners that make one token ("wl-dictate", "don't").
fn is_joined(c: char) -> bool {
    is_word(c) || matches!(c, '\'' | '’' | '-')
}

/// Compiled set of rules. Immutable; cheap to apply.
#[derive(Debug, Clone, Default)]
pub struct WordFixer {
    /// Normalized rules (`heard` lowercased, spaces collapsed), in insertion
    /// order.
    rules: Vec<(String, String)>,
    /// Indexes into `rules`, longest `heard` first (stable).
    order: Vec<usize>,
    /// Per rule: the words of `heard`, as chars.
    words: Vec<Vec<Vec<char>>>,
}

impl WordFixer {
    /// Build from `(heard, wanted)` pairs. Blank keys or values are dropped;
    /// a later duplicate key replaces the value but keeps the first position.
    pub fn new<I, H, W>(rules: I) -> Self
    where
        I: IntoIterator<Item = (H, W)>,
        H: AsRef<str>,
        W: AsRef<str>,
    {
        let mut clean: Vec<(String, String)> = Vec::new();
        for (heard, wanted) in rules {
            let key = collapse_spaces(heard.as_ref()).to_lowercase();
            let wanted = strip(wanted.as_ref());
            if key.is_empty() || wanted.is_empty() {
                continue;
            }
            match clean.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = wanted.to_owned(),
                None => clean.push((key, wanted.to_owned())),
            }
        }
        let mut order: Vec<usize> = (0..clean.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(clean[i].0.chars().count()));
        let words = clean
            .iter()
            .map(|(k, _)| k.split(' ').map(|w| w.chars().collect()).collect())
            .collect();
        Self {
            rules: clean,
            order,
            words,
        }
    }

    /// The normalized rules, in insertion order.
    pub fn rules(&self) -> &[(String, String)] {
        &self.rules
    }

    /// True when there are no rules (Python: `not fixer`).
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Replace every rule match in `text`.
    pub fn apply(&self, text: &str) -> String {
        if self.is_empty() || text.is_empty() {
            return text.to_owned();
        }
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut i = 0;
        while i < chars.len() {
            match self.match_at(&chars, i) {
                Some(m) => {
                    out.push_str(&self.replacement(&chars, i, &m));
                    i = m.end;
                }
                None => {
                    out.push(chars[i]);
                    i += 1;
                }
            }
        }
        out
    }

    /// First rule (longest first) and ending that match at `start`.
    fn match_at(&self, chars: &[char], start: usize) -> Option<Match> {
        if start > 0 && is_joined(chars[start - 1]) {
            return None;
        }
        self.order.iter().find_map(|&rule| {
            let core_end = match_words(chars, start, &self.words[rule])?;
            ENDINGS.iter().find_map(|ending| {
                let end = match_literal(chars, core_end, ending)?;
                let edge_ok = chars.get(end).is_none_or(|&c| !is_joined(c));
                edge_ok.then_some(Match {
                    rule,
                    core_end,
                    end,
                })
            })
        })
    }

    fn replacement(&self, chars: &[char], start: usize, m: &Match) -> String {
        let matched: String = chars[start..m.core_end].iter().collect();
        let ending: String = chars[m.core_end..m.end]
            .iter()
            .collect::<String>()
            .to_lowercase();
        // Faithful to the Python: the replacement is looked up by the
        // normalized matched text, which can differ from the rule that
        // matched ("İstanbul" matches rule "istanbul" but lowercases to
        // "i̇stanbul"). Python raised KeyError when no rule had that key;
        // here the matched rule is used instead.
        let key = collapse_spaces(&matched).to_lowercase();
        let wanted = self
            .rules
            .iter()
            .find(|(k, _)| *k == key)
            .map_or(&self.rules[m.rule].1, |(_, w)| w);
        let shouting = matched.chars().count() > 1 && is_upper(&matched);
        let first_upper = matched.chars().next().is_some_and(char::is_uppercase);
        let mut wanted_chars = wanted.chars();
        let wanted_first = wanted_chars.next();
        if first_upper && !shouting && wanted_first.is_some_and(char::is_lowercase) {
            let first: String = wanted_first
                .into_iter()
                .flat_map(char::to_uppercase)
                .collect();
            return first + wanted_chars.as_str() + &ending;
        }
        wanted.clone() + &ending
    }
}

/// A rule match: rule index, end of the core words, end incl. the ending.
struct Match {
    rule: usize,
    core_end: usize,
    end: usize,
}

/// Match `words` at `start` (any run of spaces between them). End index.
fn match_words(chars: &[char], start: usize, words: &[Vec<char>]) -> Option<usize> {
    let mut pos = start;
    for (n, word) in words.iter().enumerate() {
        if n > 0 {
            let spaces = chars[pos..].iter().take_while(|&&c| is_space(c)).count();
            if spaces == 0 {
                return None;
            }
            pos += spaces;
        }
        pos = match_chars(chars, pos, word.iter().copied())?;
    }
    Some(pos)
}

fn match_literal(chars: &[char], start: usize, lit: &str) -> Option<usize> {
    match_chars(chars, start, lit.chars())
}

fn match_chars(chars: &[char], start: usize, pat: impl Iterator<Item = char>) -> Option<usize> {
    let mut pos = start;
    for p in pat {
        let c = *chars.get(pos)?;
        if !ignorecase_eq(c, p) {
            return None;
        }
        pos += 1;
    }
    Some(pos)
}

/// `heard -> wanted` lines to pairs. Blank or invalid lines are skipped; a
/// later duplicate replaces the value in place (dict semantics).
pub fn parse_rules(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in splitlines(text) {
        let Some((heard, wanted)) = line.split_once(RULE_SEP) else {
            continue;
        };
        let (heard, wanted) = (collapse_spaces(heard), strip(wanted));
        if heard.is_empty() || wanted.is_empty() {
            continue;
        }
        match out.iter_mut().find(|(k, _)| *k == heard) {
            Some(slot) => slot.1 = wanted.to_owned(),
            None => out.push((heard, wanted.to_owned())),
        }
    }
    out
}

/// Pairs to `heard -> wanted` lines.
pub fn format_rules<H: AsRef<str>, W: AsRef<str>>(rules: &[(H, W)]) -> String {
    rules
        .iter()
        .map(|(h, w)| format!("{} {RULE_SEP} {}", h.as_ref(), w.as_ref()))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixer(rules: &[(&str, &str)]) -> WordFixer {
        WordFixer::new(rules.iter().copied())
    }

    #[test]
    fn whole_words_case_and_endings() {
        let f = fixer(&[("harvester", "harvestr"), ("wild dictate", "wl-dictate")]);
        assert_eq!(f.apply("Harvester runs"), "Harvestr runs");
        assert_eq!(f.apply("HARVESTER"), "harvestr");
        assert_eq!(
            f.apply("two harvesters, the harvester's log"),
            "two harvestrs, the harvestr's log"
        );
        assert_eq!(f.apply("say wild   dictate now"), "say wl-dictate now");
        assert_eq!(
            f.apply("harvester-x pre-harvester harvesterly"),
            "harvester-x pre-harvester harvesterly"
        );
    }

    #[test]
    fn longest_rule_wins() {
        let f = fixer(&[("new", "knew"), ("new york", "New York"), ("nasa", "NASA")]);
        assert_eq!(f.apply("new york is new"), "New York is knew");
        assert_eq!(f.apply("Nasa"), "NASA");
    }

    #[test]
    fn empty_and_blank_rules() {
        assert!(fixer(&[]).is_empty());
        assert!(fixer(&[("  ", "x"), ("y", " ")]).is_empty());
        assert_eq!(fixer(&[]).apply("same text"), "same text");
    }

    #[test]
    fn parse_and_format() {
        let r = parse_rules("a -> b\n\nbad line\n  wild   dictate ->  wl-dictate \na -> c");
        assert_eq!(
            r,
            [
                ("a".into(), "c".into()),
                ("wild dictate".into(), "wl-dictate".into())
            ]
        );
        assert_eq!(format_rules(&r), "a -> c\nwild dictate -> wl-dictate");
    }
}
