//! Ported from the removed `tests/test_textproc.py` (cleanup + spacing +
//! capitalisation of dictated text). [CA][REH]

use wldictate_core::textproc::{TextFormatter, clean_text};

/// `TextFormatter()` defaults: trailing space on, sentence capitals on.
fn fresh() -> TextFormatter {
    TextFormatter::new(true, true)
}

/// Capitalisation off, so spacing expectations stay about spacing.
fn nocap() -> TextFormatter {
    TextFormatter::new(true, false)
}

fn d(f: &mut TextFormatter, raw: &str) -> String {
    f.format_delta(raw, Ok::<_, ()>).unwrap()
}

fn p(f: &TextFormatter, raw: &str) -> String {
    f.peek(raw, Ok::<_, ()>).unwrap()
}

#[test]
fn clean_strips_annotations() {
    assert_eq!(
        clean_text(" (coughs) hello [music] world", true),
        "hello world"
    );
}

#[test]
fn clean_normalizes_punctuation_spacing() {
    assert_eq!(clean_text("a ,b .c", true), "a, b. c");
}

#[test]
fn clean_preserves_ellipsis() {
    let out = clean_text("well ... maybe", true);
    assert!(out.contains("..."));
    assert!(!out.contains(". . ."));
}

#[test]
fn clean_strips_leading_punct_only_at_utterance_start() {
    assert_eq!(clean_text(", hello", true), "hello");
    assert_eq!(clean_text(", hello", false), ", hello");
}

#[test]
fn formatter_spaces_across_commits() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " the quick"), "the quick");
    assert_eq!(d(&mut f, " brown fox"), " brown fox");
}

#[test]
fn formatter_no_space_before_punctuation() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " hello"), "hello");
    assert_eq!(d(&mut f, ", world"), ", world");
}

#[test]
fn formatter_spaces_across_utterances() {
    let mut f = fresh();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " First sentence."), "First sentence.");
    f.on_utterance_start();
    assert_eq!(d(&mut f, " Second one."), " Second one.");
}

#[test]
fn formatter_empty_after_cleanup() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " (coughs) "), "");
    assert_eq!(d(&mut f, " hi"), "hi");
}

#[test]
fn annotation_only_first_commit_keeps_leading_strip() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " [door slams] , yes"), "yes");
}

#[test]
fn fresh_session_never_starts_with_space() {
    let mut f = fresh();
    f.on_utterance_start();
    assert!(!d(&mut f, " Hello there.").starts_with(' '));
}

#[test]
fn word_tokens_never_glued_across_commits() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " some"), "some");
    assert_eq!(d(&mut f, "times"), " times");
}

#[test]
fn dropped_leading_space_still_separates_words() {
    let mut f = fresh();
    f.on_utterance_start();
    let toks = [
        "All", "you", "have", "to", "is", "just", "talk.", "And", "this", "sucks.",
    ];
    let out: String = toks.iter().map(|t| d(&mut f, t)).collect();
    assert_eq!(out, "All you have to is just talk. And this sucks.");
}

#[test]
fn word_glued_onto_sentence_punctuation_separates() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " talk."), "talk.");
    assert_eq!(d(&mut f, "And"), " And");
}

#[test]
fn attached_punctuation_still_glues() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " hello"), "hello");
    assert_eq!(d(&mut f, ","), ",");
    assert_eq!(d(&mut f, " world"), " world");
    let mut g = nocap();
    g.on_utterance_start();
    assert_eq!(d(&mut g, " it"), "it");
    assert_eq!(d(&mut g, "'s"), "'s");
}

#[test]
fn opening_quote_gets_separator() {
    let mut f = nocap();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " he said"), "he said");
    assert_eq!(d(&mut f, " \"stop"), " \"stop");
}

#[test]
fn capitalizes_session_start() {
    let mut f = fresh();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " hello there"), "Hello there");
}

#[test]
fn capitalizes_after_sentence_end() {
    let mut f = fresh();
    f.on_utterance_start();
    let out = d(&mut f, " all done.") + &d(&mut f, " and then more");
    assert_eq!(out, "All done. And then more");
}

#[test]
fn capitalizes_across_utterance_pause() {
    let mut f = fresh();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " talk."), "Talk.");
    assert_eq!(f.end_utterance(), " ");
    f.on_utterance_start();
    assert_eq!(d(&mut f, " and then"), "And then");
}

#[test]
fn does_not_capitalize_mid_sentence() {
    let mut f = fresh();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " the quick"), "The quick");
    assert_eq!(d(&mut f, " brown fox"), " brown fox");
}

#[test]
fn capitalize_can_be_disabled() {
    let mut f = nocap();
    f.on_utterance_start();
    let out = d(&mut f, " all done.") + &d(&mut f, " and more");
    assert_eq!(out, "all done. and more");
}

#[test]
fn trailing_space_after_sentence_end() {
    let mut f = fresh();
    f.on_utterance_start();
    d(&mut f, " First sentence.");
    assert_eq!(f.end_utterance(), " ");
    f.on_utterance_start();
    assert_eq!(d(&mut f, " Second."), "Second.");
}

#[test]
fn no_trailing_space_mid_sentence() {
    let mut f = fresh();
    f.on_utterance_start();
    d(&mut f, " trailing off and");
    assert_eq!(f.end_utterance(), "");
    f.on_utterance_start();
    assert_eq!(d(&mut f, " then continued"), " then continued");
}

#[test]
fn trailing_space_after_quoted_sentence_end() {
    let mut f = fresh();
    f.on_utterance_start();
    d(&mut f, " he said \"stop.\"");
    assert_eq!(f.end_utterance(), " ");
}

#[test]
fn end_utterance_idempotent_and_safe_when_empty() {
    let mut f = fresh();
    f.on_utterance_start();
    assert_eq!(f.end_utterance(), "");
    d(&mut f, " Done.");
    assert_eq!(f.end_utterance(), " ");
    assert_eq!(f.end_utterance(), "");
}

#[test]
fn trailing_space_configurable() {
    let mut f = TextFormatter::new(false, true);
    f.on_utterance_start();
    d(&mut f, " Done.");
    assert_eq!(f.end_utterance(), "");
}

#[test]
fn never_double_spaces_across_any_boundary() {
    let mut f = nocap();
    let mut out = String::new();
    let utterances: [&[&str]; 5] = [
        &[" One."],
        &[" two,", " three!"],
        &["(cough)"],
        &[" four"],
        &["...", " five."],
    ];
    for u in utterances {
        f.on_utterance_start();
        for delta in u {
            out += &d(&mut f, delta);
        }
        out += &f.end_utterance();
    }
    assert!(!out.contains("  "));
    assert!(!out.starts_with(' '));
    assert_eq!(out, "One. two, three! four... five. ");
}

#[test]
fn peek_matches_format_delta_without_mutating_state() {
    let mut f = fresh();
    f.on_utterance_start();
    let first = p(&f, " hello world.");
    assert_eq!(p(&f, " hello world."), first);
    assert_eq!(d(&mut f, " hello world."), first);
    assert_ne!(p(&f, " hello world."), first);
}

#[test]
fn peek_respects_cross_utterance_tail() {
    let mut f = fresh();
    f.on_utterance_start();
    d(&mut f, " First.");
    f.end_utterance();
    f.on_utterance_start();
    assert_eq!(p(&f, " and then"), "And then");
    assert_eq!(d(&mut f, " and then"), "And then");
}

#[test]
fn peek_does_not_flip_utterance_has_output() {
    let mut f = fresh();
    f.on_utterance_start();
    p(&f, " Done.");
    assert_eq!(f.end_utterance(), "");
}

#[test]
fn midsentence_capital_on_common_word_lowered() {
    let mut f = fresh();
    assert_eq!(
        d(&mut f, " we should Probably move"),
        "We should probably move"
    );
}

#[test]
fn midsentence_capital_on_name_kept() {
    let mut f = fresh();
    assert_eq!(
        d(&mut f, " talk to Bob on Thursday"),
        "Talk to Bob on Thursday"
    );
}

#[test]
fn capital_after_sentence_end_kept() {
    let mut f = fresh();
    assert_eq!(d(&mut f, " done. The end"), "Done. The end");
}

#[test]
fn continuation_utterance_capital_lowered() {
    let mut f = fresh();
    d(&mut f, " it works");
    f.end_utterance();
    f.on_utterance_start();
    assert_eq!(d(&mut f, " Also it"), " also it");
}

#[test]
fn lead_full_stop_prepended_and_capitalizes() {
    let mut f = fresh();
    d(&mut f, " it works");
    f.end_utterance();
    f.on_utterance_start();
    f.set_lead(".");
    assert_eq!(p(&f, " next"), ". Next");
    assert_eq!(d(&mut f, " next"), ". Next");
}
