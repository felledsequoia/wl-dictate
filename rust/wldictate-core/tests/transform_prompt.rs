//! Ported from the removed `tests/test_transform.py`: contextual-dictation
//! output cleaning and prompt assembly (no network). Context capture, key
//! resolution and backends are covered by the `wldictate-io`/`wl-dictate`
//! unit tests (`context.rs`, `worker/{llm,transformer}.rs`). [REH]

use wldictate_core::transform::prompt::{Context, build_user_message, clean_output};

#[test]
fn clean_strips_think_blocks() {
    assert_eq!(
        clean_output("<think>hmm\nokay</think>Hello there."),
        "Hello there."
    );
    assert_eq!(clean_output("a<think>x</think>b<think>y</think>c"), "abc");
}

#[test]
fn clean_strips_orphan_leading_think_close() {
    assert_eq!(
        clean_output("some reasoning...</think>\nFinal text."),
        "Final text."
    );
}

#[test]
fn clean_strips_code_fence() {
    assert_eq!(clean_output("```\nhello world\n```"), "hello world");
    assert_eq!(clean_output("```text\nhello\n```"), "hello");
}

#[test]
fn clean_strips_wrapping_quotes() {
    assert_eq!(clean_output("\"Hello there.\""), "Hello there.");
    assert_eq!(clean_output("“Hello.”"), "Hello.");
    assert_eq!(clean_output("He said \"hi\" to me"), "He said \"hi\" to me");
}

#[test]
fn clean_plain_text_passthrough() {
    assert_eq!(clean_output("  Fix the bug.  "), "Fix the bug.");
}

#[test]
fn clean_strips_announcement_preambles() {
    // The in-the-wild failure: a Chinese translation announced with a label.
    for (raw, want) in [
        (
            "这是中文翻译：它最终并五十年前已经分裂的China.",
            "它最终并五十年前已经分裂的China.",
        ),
        (
            "Here is the translation: Bonjour tout le monde.",
            "Bonjour tout le monde.",
        ),
        ("Translation: Hola.", "Hola."),
        (
            "Sure, here you go: The fixed sentence.",
            "The fixed sentence.",
        ),
        ("以下是翻译：你好。", "你好。"),
        ("Rewritten version: Better words.", "Better words."),
    ] {
        assert_eq!(clean_output(raw), want, "{raw}");
    }
}

#[test]
fn clean_preserves_legitimate_colons() {
    for text in [
        "Note: buy milk tomorrow",
        "TODO: fix the login bug",
        "Meeting at 3:30 pm works for me",
        "Dear team: the release slips a week.",
    ] {
        assert_eq!(clean_output(text), text);
    }
}

#[test]
fn clean_never_strips_to_nothing() {
    assert_eq!(clean_output("Translation:"), "Translation:");
}

#[test]
fn build_user_message_placeholders() {
    let msg = build_user_message(&Context::default(), "hello world");
    assert!(msg.contains("class=(unknown)"));
    assert!(msg.contains("PRIMARY SELECTION:\n(empty)"));
    assert!(msg.trim_end().ends_with("hello world"));
}
