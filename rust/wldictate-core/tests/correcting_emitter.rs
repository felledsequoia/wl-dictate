//! Ported from the removed `tests/test_correcting_emitter.py`: the diffing
//! and state of the correcting emitter (`Regions`), driven by a fake device
//! with no real keyboard. [REH]

mod common;

use common::Correcting;

fn ops(c: &Correcting) -> Vec<(i64, &str)> {
    c.device.ops.iter().map(|(n, t)| (*n, t.as_str())).collect()
}

#[test]
fn growth_is_pure_append() {
    let mut c = Correcting::default();
    assert!(c.sync("hello"));
    assert!(c.sync("hello world"));
    assert_eq!(ops(&c), [(0, "hello"), (0, " world")]);
}

#[test]
fn suffix_fix_backspaces_divergence() {
    let mut c = Correcting::default();
    c.sync("hello word");
    c.sync("hello world");
    assert_eq!(ops(&c).last(), Some(&(1, "ld")));
}

#[test]
fn shrink_deletes_excess() {
    let mut c = Correcting::default();
    c.sync("hello world");
    c.sync("hello");
    assert_eq!(ops(&c).last(), Some(&(6, "")));
}

#[test]
fn sync_to_same_text_is_noop() {
    let mut c = Correcting::default();
    c.sync("hello");
    c.sync("hello");
    assert_eq!(ops(&c), [(0, "hello")]);
}

#[test]
fn clear_screen() {
    let mut c = Correcting::default();
    c.sync("oops");
    c.sync("");
    assert_eq!(ops(&c).last(), Some(&(4, "")));
}

#[test]
fn begin_utterance_resets_baseline() {
    let mut c = Correcting::default();
    c.sync("first utterance. ");
    c.begin_utterance(false);
    c.sync("second");
    assert_eq!(ops(&c).last(), Some(&(0, "second")));
    c.sync("sec");
    assert_eq!(ops(&c).last(), Some(&(3, "")));
}

#[test]
fn device_failure_freezes_until_next_utterance() {
    let mut c = Correcting::default();
    c.sync("hello");
    c.device.fail = true;
    assert!(!c.sync("hello world"));
    c.device.fail = false;
    assert!(!c.sync("hello there"));
    assert_eq!(ops(&c), [(0, "hello")]);
    c.begin_utterance(false);
    assert!(c.sync("fresh"));
    assert_eq!(ops(&c).last(), Some(&(0, "fresh")));
}

#[test]
fn backspace_cap_clamps_rewrite() {
    let mut c = Correcting::default();
    c.sync("abcdefghij");
    c.sync_cap("XYZ", 5);
    let (n, text) = c.device.ops.last().unwrap();
    assert_eq!(*n, 5);
    assert_eq!(text, "");
}

#[test]
fn emit_appends_and_is_tracked() {
    let mut c = Correcting::default();
    assert!(c.emit("hello"));
    assert!(c.emit(" world"));
    assert_eq!(ops(&c), [(0, "hello"), (0, " world")]);
    c.sync("hello word");
    assert_eq!(ops(&c).last(), Some(&(2, "d")));
}

#[test]
fn max_backspaces_override_allows_full_replacement() {
    let mut c = Correcting::default();
    c.sync(&"a".repeat(700));
    assert!(c.sync_cap("bbb", 4000));
    assert_eq!(ops(&c).last(), Some(&(700, "bbb")));
}

#[test]
fn begin_utterance_carry_accumulates_previous() {
    let mut c = Correcting::default();
    c.sync("chunk one. ");
    c.begin_utterance(true);
    c.sync("chunk two. ");
    c.begin_utterance(true);
    c.sync("chunk three.");
    assert_eq!(c.regions.previous_len(), "chunk one. chunk two. ".len());
    assert!(c.regions.merge_previous());
    assert_eq!(c.regions.logical(), "chunk one. chunk two. chunk three.");
    assert!(c.sync("All rewritten."));
    assert_eq!(
        c.device.ops.last().unwrap().0,
        "chunk one. chunk two. chunk three.".len() as i64
    );
}
