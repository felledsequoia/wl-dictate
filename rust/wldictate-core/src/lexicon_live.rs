//! `wldictate/lexicon_live.py`, the pure part: mined-file parsing, the
//! lexicon entry list for a config, and the fixer/corrector decision.
//! File reads and the reload cache live in `wldictate-io::lexicon_live`.
//!
//! The lexicon is the union of `lexicon.words` ("My words"), the "wanted" side of Word fixes,
//! `contextual.vocabulary` and the mined word list. With `lexicon.enabled`
//! off the result is the plain Word fixes object.

use std::collections::HashSet;

use crate::config::raw::{Map, Raw, get};
use crate::lexicon::LexiconMatcher;
use crate::pycompat::{splitlines, strip};
use crate::wordfix::WordFixer;

pub const MAX_MINED_ENTRIES: usize = 5000;
/// Words this frequent are ordinary English: never replaced.
pub const PROTECT_RANK: usize = 25_000;
/// A multi-word span must contain a word rarer than this.
pub const SPAN_RANK: usize = 8_000;

/// Non-blank lines of the mined file, capped.
pub fn mined_entries(text: &str) -> Vec<String> {
    splitlines(text)
        .into_iter()
        .filter(|w| !strip(w).is_empty())
        .take(MAX_MINED_ENTRIES)
        .map(str::to_owned)
        .collect()
}

/// `text.split("\n", limit)[:limit]` without empty lines: the `limit`
/// most frequent words of `common_words.txt`.
pub fn common_words(text: &str, limit: usize) -> HashSet<String> {
    text.split('\n')
        .take(limit)
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

fn section<'a>(cfg: &'a Map, name: &str) -> Option<&'a Map> {
    match get(cfg, name) {
        Some(Raw::Map(m)) => Some(m),
        _ => None,
    }
}

fn flag(cfg: &Map, name: &str, key: &str) -> bool {
    matches!(
        section(cfg, name).and_then(|s| get(s, key)),
        Some(Raw::Bool(true))
    )
}

fn strs(v: Option<&Raw>) -> impl Iterator<Item = String> + '_ {
    let items: &[Raw] = match v {
        Some(Raw::List(l)) => l,
        _ => &[],
    };
    items.iter().map(|x| x.as_str().to_owned())
}

/// `cfg.word_fixes` as (heard, wanted) pairs, in order.
pub fn word_fixes(cfg: &Map) -> Vec<(String, String)> {
    match get(cfg, "word_fixes") {
        Some(Raw::Map(m)) => m
            .iter()
            .map(|(k, v)| (k.text.clone(), v.as_str().to_owned()))
            .collect(),
        _ => vec![],
    }
}

pub fn enabled(cfg: &Map) -> bool {
    flag(cfg, "lexicon", "enabled")
}

pub fn use_mined(cfg: &Map) -> bool {
    flag(cfg, "lexicon", "use_mined")
}

/// Every lexicon entry for `cfg` (a `Config.to_dict()`-shaped map);
/// `mined` is only asked for when `lexicon.use_mined` is on.
pub fn entries_for<E>(
    cfg: &Map,
    mined: impl FnOnce() -> Result<Vec<String>, E>,
) -> Result<Vec<String>, E> {
    let mut out: Vec<String> =
        strs(section(cfg, "lexicon").and_then(|l| get(l, "words"))).collect();
    out.extend(word_fixes(cfg).into_iter().map(|(_, w)| w));
    out.extend(strs(
        section(cfg, "contextual").and_then(|c| get(c, "vocabulary")),
    ));
    if use_mined(cfg) {
        out.extend(mined()?);
    }
    let mut seen = HashSet::new();
    out.retain(|w| seen.insert(w.clone()));
    Ok(out)
}

/// What `TextFormatter(fixes=...)` is given.
pub enum Built {
    Fixer(WordFixer),
    /// Word fixes, then lexicon correction.
    Corrector(WordFixer, Box<LexiconMatcher>),
}

/// `build(cfg, mined)`. `common` gives (protected, frequent) word sets and
/// is only called when a matcher is built.
pub fn build<E>(
    cfg: &Map,
    mined: impl FnOnce() -> Result<Vec<String>, E>,
    common: impl FnOnce() -> (HashSet<String>, HashSet<String>),
) -> Result<Built, E> {
    let fixer = WordFixer::new(word_fixes(cfg));
    if !enabled(cfg) {
        return Ok(Built::Fixer(fixer));
    }
    let entries = entries_for(cfg, mined)?;
    let (protect, frequent) = common();
    let matcher = LexiconMatcher::new(entries, protect, frequent);
    Ok(if matcher.is_empty() {
        Built::Fixer(fixer)
    } else {
        Built::Corrector(fixer, Box::new(matcher))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::normalize;
    use crate::config::raw::{Key, map};

    fn cfg(lexicon: Vec<(&str, Raw)>, vocab: &[&str]) -> Map {
        let raw = Raw::Map(map(vec![
            (
                "word_fixes",
                Raw::Map(vec![(Key::str("foo"), Raw::str("bar"))]),
            ),
            ("lexicon", Raw::Map(map(lexicon))),
            (
                "contextual",
                Raw::Map(map(vec![(
                    "vocabulary",
                    Raw::List(vocab.iter().map(|v| Raw::str(v)).collect()),
                )])),
            ),
        ]));
        normalize(&raw).config
    }

    #[test]
    fn decides_like_python() {
        let none = || Ok::<_, ()>(vec!["Mined".to_owned()]);
        let empty = || (HashSet::new(), HashSet::new());
        let off = cfg(vec![], &["Hyprland"]);
        assert!(matches!(build(&off, none, empty), Ok(Built::Fixer(_))));
        let on = cfg(
            vec![
                ("enabled", Raw::Bool(true)),
                ("use_mined", Raw::Bool(false)),
            ],
            &["Hyprland"],
        );
        assert_eq!(
            entries_for(&on, none),
            Ok(vec!["bar".into(), "Hyprland".into()])
        );
        let Ok(Built::Corrector(f, m)) = build(&on, none, empty) else {
            panic!()
        };
        assert_eq!(m.apply(&f.apply("foo and Hyperland")), "bar and Hyprland");
        let mined = cfg(vec![("enabled", Raw::Bool(true))], &[]);
        assert_eq!(
            entries_for(&mined, none),
            Ok(vec!["bar".into(), "Mined".into()])
        );
        assert_eq!(mined_entries("a\r\n \n\u{2028}b\x0c"), ["a", "b"]);
        assert_eq!(
            common_words("a\n\nb\nc", 3),
            HashSet::from(["a".into(), "b".into()])
        );
    }

    fn with_words(enabled: bool, words: &[&str]) -> Map {
        let raw = Raw::Map(map(vec![
            (
                "lexicon",
                Raw::Map(map(vec![
                    ("enabled", Raw::Bool(enabled)),
                    ("use_mined", Raw::Bool(false)),
                    (
                        "words",
                        Raw::List(words.iter().map(|w| Raw::str(w)).collect()),
                    ),
                ])),
            ),
            (
                "contextual",
                Raw::Map(map(vec![(
                    "vocabulary",
                    Raw::List(vec![Raw::str("Hyprland")]),
                )])),
            ),
        ]));
        normalize(&raw).config
    }

    #[test]
    fn my_words_feed_the_lexicon_deduped() {
        let none = || Ok::<_, ()>(vec![]);
        let on = with_words(true, &["Liedenbrock", "Hyprland", "Liedenbrock"]);
        assert_eq!(
            entries_for(&on, none),
            Ok(vec!["Liedenbrock".into(), "Hyprland".into()])
        );
    }

    #[test]
    fn my_words_replace_sound_alikes_only_when_enabled() {
        let none = || Ok::<_, ()>(vec![]);
        let empty = || (HashSet::new(), HashSet::new());
        let on = with_words(true, &["Liedenbrock"]);
        let Ok(Built::Corrector(f, m)) = build(&on, none, empty) else {
            panic!("expected a corrector")
        };
        assert_eq!(
            m.apply(&f.apply("ask Lidenbrock now")),
            "ask Liedenbrock now"
        );
        let off = with_words(false, &["Liedenbrock"]);
        let Ok(Built::Fixer(f)) = build(&off, none, empty) else {
            panic!("expected a plain fixer")
        };
        assert_eq!(f.apply("ask Lidenbrock now"), "ask Lidenbrock now");
    }
}
