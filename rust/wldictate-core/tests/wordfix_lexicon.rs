//! Ported from the removed `tests/test_wordfix.py` and `tests/test_lexicon.py`
//! (matching, case, plural endings, sound-alike correction and its safety
//! rules). Live reload / config wiring cases live with their owners:
//! `wldictate-io::lexicon_live`, `wldictate-core::config`. [REH][CA]

use std::collections::HashSet;

use wldictate_core::lexicon::LexiconMatcher;
use wldictate_core::lexicon_live::{PROTECT_RANK, SPAN_RANK, common_words};
use wldictate_core::phonetic::{edit_distance, phonetic_key, similarity};
use wldictate_core::textproc::TextFormatter;
use wldictate_core::wordfix::{WordFixer, format_rules, parse_rules};

const COMMON_TXT: &str = include_str!("../../wl-dictate/assets/common_words.txt");

fn rules() -> WordFixer {
    WordFixer::new([
        ("wild dictate", "wl-dictate"),
        ("harvester", "harvestr"),
        ("colour", "color"),
    ])
}

#[test]
fn whole_words_and_phrases_ignore_case() {
    let fix = rules();
    assert_eq!(
        fix.apply("I use wild   dictate daily"),
        "I use wl-dictate daily"
    );
    assert_eq!(fix.apply("the HARVESTER ran"), "the harvestr ran");
    assert_eq!(
        fix.apply("colourful harvester-like harvestery"),
        "colourful harvester-like harvestery"
    );
    assert_eq!(fix.apply("wild dictated"), "wild dictated");
}

#[test]
fn plural_and_possessive_endings_carry_over() {
    let fix = rules();
    assert_eq!(
        fix.apply("two harvesters, the harvester's log"),
        "two harvestrs, the harvestr's log"
    );
    assert_eq!(fix.apply("Harvesters ran"), "Harvestrs ran");
    assert_eq!(fix.apply("colours"), "colors");
}

#[test]
fn punctuation_and_capital_first_letter() {
    let fix = rules();
    assert_eq!(
        fix.apply("Harvester, then wild dictate."),
        "Harvestr, then wl-dictate."
    );
    assert_eq!(fix.apply("is it colour?"), "is it color?");
}

#[test]
fn longest_rule_wins_and_replacement_kept_as_written() {
    let fix = WordFixer::new([("new", "knew"), ("new york", "New York"), ("nasa", "NASA")]);
    assert_eq!(fix.apply("in new york now"), "in New York now");
    assert_eq!(fix.apply("I new it, nasa said"), "I knew it, NASA said");
}

#[test]
fn empty_and_invalid_rules() {
    let none: [(&str, &str); 0] = [];
    assert!(WordFixer::new(none).is_empty());
    assert!(WordFixer::new([("  ", "x"), ("y", " ")]).is_empty());
    assert_eq!(WordFixer::new(none).apply("same text"), "same text");
}

#[test]
fn rule_text_round_trip() {
    let text = "wild dictate -> wl-dictate\nbad line\n -> nothing\nharvester->harvestr";
    let parsed = parse_rules(text);
    let want = vec![
        ("wild dictate".to_owned(), "wl-dictate".to_owned()),
        ("harvester".to_owned(), "harvestr".to_owned()),
    ];
    assert_eq!(parsed, want);
    assert_eq!(parse_rules(&format_rules(&parsed)), want);
}

#[test]
fn formatter_applies_fixes_to_whole_live_draft() {
    let fix = rules();
    let apply = |t: String| Ok::<_, ()>(fix.apply(&t));
    let mut f = TextFormatter::new(true, true);
    f.on_utterance_start();
    assert_eq!(f.peek(" wild", apply).unwrap(), "Wild");
    assert_eq!(f.peek(" wild dictate is", apply).unwrap(), "Wl-dictate is");
    assert_eq!(
        f.format_delta(" i like wild dictate.", apply).unwrap(),
        "I like wl-dictate."
    );
}

#[test]
fn formatter_without_fixes_is_unchanged() {
    let mut f = TextFormatter::new(true, true);
    f.on_utterance_start();
    assert_eq!(
        f.format_delta(" wild dictate", Ok::<_, ()>).unwrap(),
        "Wild dictate"
    );
}

// ── lexicon ─────────────────────────────────────────────────────────────

const ENTRIES: [&str; 6] = [
    "harvestr",
    "wl-dictate",
    "vLLM",
    "Hyprland",
    "Parakeet",
    "Kubernetes",
];

fn matcher(entries: &[&str]) -> LexiconMatcher {
    LexiconMatcher::new(
        entries.iter().copied(),
        common_words(COMMON_TXT, PROTECT_RANK),
        common_words(COMMON_TXT, SPAN_RANK),
    )
}

#[test]
fn phonetic_key_groups_sound_alikes() {
    assert_eq!(phonetic_key("harvester"), phonetic_key("harvestr"));
    assert_eq!(phonetic_key("wild dictate"), phonetic_key("wl-dictate"));
    assert_eq!(phonetic_key("Hyperland"), phonetic_key("hyprland"));
    assert_eq!(phonetic_key("knight"), phonetic_key("night"));
    assert_eq!(phonetic_key("phone"), phonetic_key("fone"));
    assert_ne!(phonetic_key("harvestr"), phonetic_key("parakeet"));
}

#[test]
fn edit_distance_and_similarity_basics() {
    assert_eq!(edit_distance("kitten", "sitting", None), 3);
    assert_eq!(edit_distance("abc", "abcdef", Some(1)), 2);
    assert_eq!(similarity("same", "same"), 1.0);
    assert_eq!(similarity("", ""), 1.0);
}

#[test]
fn sound_alikes_are_corrected() {
    let m = matcher(&ENTRIES);
    for (heard, fixed) in [
        ("I ran the harvester today.", "I ran the harvestr today."),
        ("Use wild dictate for this", "Use wl-dictate for this"),
        ("Hyperland is nice", "Hyprland is nice"),
        (
            "we deploy paraket and kuber nettys",
            "we deploy Parakeet and Kubernetes",
        ),
        ("Harvester is up", "harvestr is up"),
    ] {
        assert_eq!(m.apply(heard), fixed, "{heard}");
    }
}

#[test]
fn common_english_is_untouched() {
    let m = matcher(&ENTRIES);
    for text in [
        "The harvest was good and the wild dogs were quiet.",
        "Please dictate a letter to the new keeper.",
        "He took a parachute and a packet of crackers.",
        "Keep the cuber net and the hyper links.",
        "a v l l m server",
    ] {
        assert_eq!(m.apply(text), text);
    }
}

#[test]
fn common_words_are_protected_even_if_in_lexicon() {
    let m = matcher(&["Parakeets"]);
    assert_eq!(m.apply("the market is open"), "the market is open");
    let common: HashSet<String> = common_words(COMMON_TXT, PROTECT_RANK);
    assert!(!common.is_empty() && common.contains("the"));
}

#[test]
fn ambiguous_match_is_left_alone() {
    let m = matcher(&["harvestor", "harvestar"]);
    assert_eq!(m.apply("the harvester"), "the harvester");
}

#[test]
fn deterministic_and_idempotent() {
    let m = matcher(&ENTRIES);
    let text = "ask wild dictate about the harvester and Hyperland";
    let first = m.apply(text);
    assert!((0..20).all(|_| m.apply(text) == first));
    assert_eq!(m.apply(&first), first);
    let mut rev = ENTRIES;
    rev.reverse();
    assert_eq!(matcher(&rev).apply(text), first);
}

#[test]
fn words_must_be_adjacent_without_punctuation() {
    let m = matcher(&ENTRIES);
    assert_eq!(m.apply("wild, dictate"), "wild, dictate");
    assert_eq!(m.apply("wild.\ndictate"), "wild.\ndictate");
}

#[test]
fn empty_lexicon_is_a_noop() {
    let m = matcher(&[]);
    assert!(m.is_empty());
    assert_eq!(m.apply("harvester"), "harvester");
}

#[test]
fn formatter_uses_the_corrector() {
    let m = matcher(&ENTRIES);
    let mut f = TextFormatter::new(true, true);
    f.on_utterance_start();
    let out = f
        .format_delta(" ask wild dictate", |t| Ok::<_, ()>(m.apply(&t)))
        .unwrap();
    assert!(out.contains("wl-dictate"), "{out}");
}

#[test]
fn spans_of_ordinary_words_are_left_alone() {
    let m = matcher(&["Nothingnew", "Ratelimit"]);
    let text = "we found nothing new and hit the rate limit";
    assert_eq!(m.apply(text), text);
}

#[test]
fn plural_of_lexicon_word_is_kept_and_misheard_plural_keeps_s() {
    let m = LexiconMatcher::new(
        ["harvestr", "kubernetes"],
        HashSet::new(),
        common_words(COMMON_TXT, SPAN_RANK),
    );
    assert_eq!(m.apply("two harvestrs ran"), "two harvestrs ran");
    assert_eq!(m.apply("two harvesters ran"), "two harvestrs ran");
    assert_eq!(m.apply("one harvester ran"), "one harvestr ran");
    assert_eq!(m.apply("kubernetes"), "kubernetes");
}
