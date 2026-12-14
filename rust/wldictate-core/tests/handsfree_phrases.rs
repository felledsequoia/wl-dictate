//! Ported from the removed `tests/test_handsfree.py`: phrase helpers. The
//! session-level cases (spotted stop erases only the phrase, ASR stop
//! command, wake start keeps queued audio) are `worker/session.rs` and
//! `worker/route.rs` unit tests; the wake listener lives in
//! `rust/wl-dictate/src/worker/handsfree.rs`. [REH]

use wldictate_core::handsfree::{normalize_phrase, strip_trailing_phrase};

#[test]
fn normalize() {
    assert_eq!(normalize_phrase("  Hey, Dictate! "), "hey dictate");
    assert_eq!(normalize_phrase("123 ..."), "");
}

#[test]
fn strip_trailing() {
    let cases: [(&str, Option<&str>); 6] = [
        (" Hello world. Stop dictation.", Some(" Hello world.")),
        ("Stop dictation.", Some("")),
        (" Hello. Dop dictation.", Some(" Hello.")), // ASR slip still recognised
        (" Hello. Stop tactic.", Some(" Hello.")),
        (" I like green apples.", None), // tail is not the phrase: keep
        ("dictation", None),             // fewer words than the phrase
    ];
    for (text, want) in cases {
        assert_eq!(
            strip_trailing_phrase(text, "stop dictation").as_deref(),
            want,
            "{text:?}"
        );
    }
}
