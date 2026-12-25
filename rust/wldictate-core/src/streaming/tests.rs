//! Session tests on a scripted host and the native executor (the Python
//! suite in tests/test_streaming.py and the replay recordings cover the
//! full behaviour through the PyO3 wrapper).

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use super::*;
use crate::textproc::TextFormatter;

struct Script(Mutex<VecDeque<Vec<Word>>>);

impl Decoder for Script {
    fn transcribe(&self, _: &[f32], _: bool, _: Option<&str>) -> DecodeResult {
        Ok(self.0.lock().unwrap().pop_front().unwrap_or_default())
    }
}

struct Clock;
impl Timer for Clock {
    fn monotonic(&self) -> Result<f64, String> {
        Ok(0.0)
    }
}

#[derive(Default)]
struct Out {
    now: f64,
    typed: String,
    errors: Vec<String>,
    fmt: Option<TextFormatter>,
}

impl Host for Out {
    type Err = Infallible;
    fn clock(&mut self) -> Result<f64, Infallible> {
        Ok(self.now)
    }
    fn fmt_on_utterance_start(&mut self) -> Result<(), Infallible> {
        self.fmt.as_mut().unwrap().on_utterance_start();
        Ok(())
    }
    fn fmt_set_lead(&mut self, lead: &str) -> Result<(), Infallible> {
        self.fmt.as_mut().unwrap().set_lead(lead);
        Ok(())
    }
    fn fmt_terminal(&mut self, p: &str) -> Result<String, Infallible> {
        Ok(self.fmt.as_mut().unwrap().terminal(p))
    }
    fn fmt_format_delta(&mut self, raw: &str) -> Result<String, Infallible> {
        self.fmt.as_mut().unwrap().format_delta(raw, Ok)
    }
    fn fmt_peek(&mut self, raw: &str) -> Result<String, Infallible> {
        self.fmt.as_ref().unwrap().peek(raw, Ok)
    }
    fn fmt_end_utterance(&mut self) -> Result<String, Infallible> {
        Ok(self.fmt.as_mut().unwrap().end_utterance())
    }
    fn emit(&mut self, text: &str) -> Result<bool, Infallible> {
        self.typed.push_str(text);
        Ok(true)
    }
    fn sync(&mut self, text: &str) -> Result<bool, Infallible> {
        self.typed = text.to_string();
        Ok(true)
    }
    fn begin_utterance(&mut self, _: bool) -> Result<(), Infallible> {
        Ok(())
    }
    fn publish(&mut self, _: &str) -> Result<bool, Infallible> {
        Ok(false)
    }
    fn on_commit(&mut self, _: &str) -> Result<(), Infallible> {
        Ok(())
    }
    fn on_error(&mut self, msg: &str) -> Result<(), Infallible> {
        self.errors.push(msg.to_string());
        Ok(())
    }
}

fn w(text: &str, start: f64, end: f64) -> Word {
    Word::new(text, start, end, 1.0)
}

fn session(script: Vec<Vec<Word>>, o: Options) -> Session<Out, ThreadExecutor> {
    let host = Out {
        fmt: Some(TextFormatter::new(true, false)),
        ..Out::default()
    };
    let dec = Arc::new(Script(Mutex::new(script.into())));
    Session::new(host, ThreadExecutor::new(), dec, Arc::new(Clock), &o).unwrap()
}

fn drain(s: &mut Session<Out, ThreadExecutor>) {
    if let Some((h, _)) = s.inflight() {
        h.wait(5.0).unwrap();
    }
    s.tick().unwrap();
}

#[test]
fn commits_agreed_prefix_then_finalizes() {
    let hyp = vec![w(" hello", 0.0, 0.3), w(" world", 0.3, 0.6)];
    let mut s = session(
        vec![hyp.clone(), hyp.clone(), hyp],
        Options {
            infer_interval_s: 0.0,
            min_new_audio_s: 0.0,
            ..Options::default()
        },
    );
    s.start_utterance(false).unwrap();
    s.feed_frame(&vec![0.1; 16000]);
    s.tick().unwrap();
    drain(&mut s);
    assert_eq!(s.host.typed, "");
    s.feed_frame(&[0.1; 160]);
    s.tick().unwrap();
    drain(&mut s);
    assert_eq!(s.host.typed, "hello world");
    s.finalize().unwrap();
    s.stop().unwrap();
    assert_eq!(s.host.typed, "hello world");
    assert!(s.host.errors.is_empty());
}

#[test]
fn short_utterance_is_dropped() {
    let mut s = session(vec![], Options::default());
    s.start_utterance(false).unwrap();
    s.feed_frame(&[0.0; 100]);
    assert_eq!(s.finalize().unwrap(), None);
    assert_eq!(s.host.typed, "");
}

#[test]
fn split_context_drops_context_and_echo() {
    let s = session(vec![], Options::default());
    let offset = 16000 + CONTEXT_JOIN_SAMPLES;
    let words = vec![
        w(" one.", 0.1, 0.5),
        w(" one", 1.16, 1.4),
        w(" two", 1.5, 1.8),
    ];
    let out = s
        .shared()
        .split_context(words, 7, offset, true, Some("one"));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, " two");
    assert_eq!(s.shared().verdict(), Some((7, Some(true))));
}

/// Live correcting rewrites an agreed word a later decode revises;
/// settled mode keeps it and lets only the unconfirmed tail change.
fn revised(settled: bool) -> (String, String) {
    let a = vec![w(" I", 0.0, 0.2), w(" scream", 0.2, 0.6)];
    let b = vec![
        w(" I", 0.0, 0.2),
        w(" scream", 0.2, 0.6),
        w(" for", 0.6, 0.8),
    ];
    let c = vec![
        w(" Ice", 0.0, 0.2),
        w(" cream", 0.2, 0.6),
        w(" four", 0.6, 0.8),
        w(" you", 0.8, 1.0),
    ];
    let mut s = session(
        [vec![a, b], vec![c; 8]].concat(),
        Options {
            infer_interval_s: 0.0,
            min_new_audio_s: 0.0,
            correcting: true,
            settled,
            tail_confidence_min: 0.0,
            ..Options::default()
        },
    );
    s.start_utterance(false).unwrap();
    for _ in 0..4 {
        s.feed_frame(&vec![0.1; 8000]);
        s.tick().unwrap();
        drain(&mut s);
    }
    let live = s.host.typed.clone();
    s.finalize().unwrap();
    (live, s.host.typed.clone())
}

#[test]
fn settled_mode_never_rewrites_agreed_words() {
    let (live, done) = revised(true);
    assert_eq!(live, "I scream four you");
    assert_eq!(done, "I scream four you");
    let (live, done) = revised(false);
    assert_eq!(live, "Ice cream four you");
    assert_eq!(done, "Ice cream four you");
}

/// Words 0.3 s apart.
fn words(texts: &str) -> Vec<Word> {
    let at = |i: usize| i as f64 * 0.3;
    texts
        .split(' ')
        .enumerate()
        .map(|(i, t)| w(&format!(" {t}"), at(i), at(i + 1)))
        .collect()
}

/// Run the scripted decodes in order and return what was typed. The last
/// entry is the final decode; finalize drops the in-flight interim before
/// it. `settled`: the settled correcting mode, else commit mode.
fn typed(script: &[&str], settled: bool) -> String {
    let mut s = session(
        script.iter().map(|t| words(t)).collect(),
        Options {
            infer_interval_s: 0.0,
            min_new_audio_s: 0.0,
            correcting: settled,
            settled,
            tail_confidence_min: 0.0,
            ..Options::default()
        },
    );
    s.start_utterance(false).unwrap();
    s.feed_frame(&vec![0.1; 8000]);
    s.tick().unwrap(); // submits the first decode
    for _ in 0..script.len() - 2 {
        s.feed_frame(&[0.1; 160]);
        drain(&mut s); // applies one decode, submits the next
    }
    s.finalize().unwrap(); // drops the in-flight interim, then the final decode
    assert!(s.host.errors.is_empty(), "{:?}", s.host.errors);
    s.host.typed.clone()
}

/// A later decode splits committed words differently ("well-established",
/// then "well established"). The commit point follows the letters, so no
/// word is typed twice.
#[test]
fn a_split_committed_word_is_typed_once() {
    let script = [
        "the first well-established",
        "the first well-established seat",
        "the first well established seat of",
        "the first well established seat of the",
        "the first well established seat of the",
        "the first well established seat of the church",
    ];
    assert_eq!(
        typed(&script, false),
        "the first well-established seat of the church"
    );
}

/// The reverse: committed "cock robin", later decodes join "cockrobin".
/// Indexing by word count skipped the word after them.
#[test]
fn a_joined_committed_word_skips_nothing() {
    let script = [
        "a cock robin is",
        "a cock robin is to",
        "a cockrobin is to be",
        "a cockrobin is to be red",
        "a cockrobin is to be red",
        "a cockrobin is to be red",
    ];
    assert_eq!(typed(&script, false), "a cock robin is to be red");
}

/// Only the final decode respells: its tail starts after the letters.
#[test]
fn the_final_tail_starts_after_the_committed_letters() {
    let script = [
        "to the latter-day saint a temple",
        "to the latter-day saint a temple is",
        "to the latter-day saint a temple is",
        "to the latter day saint a temple is",
    ];
    assert_eq!(typed(&script, false), "to the latter-day saint a temple is");
}

/// Settled mode keeps the first spelling on screen, without the echo.
#[test]
fn settled_mode_shows_a_split_word_once() {
    let script = [
        "the first well-established",
        "the first well-established seat",
        "the first well established seat of",
        "the first well established seat of the",
        "the first well established seat of the church",
    ];
    assert_eq!(
        typed(&script, true),
        "the first well-established seat of the church"
    );
}

/// A later decode splits a committed word and revises the next one: the
/// commit point follows the letters to the last word end both decodes
/// spell alike, then the closest spelling. Indexing by count typed the
/// revised word too ("were was").
#[test]
fn a_split_then_revised_committed_word_is_typed_once() {
    let script = [
        "the latter-day saints were",
        "the latter-day saints were here",
        "the latter day saints was here now",
        "the latter day saints was here now and",
        "the latter day saints was here now and",
        "the latter day saints was here now and then",
    ];
    assert_eq!(
        typed(&script, false),
        "the latter-day saints were here now and then"
    );
}

/// A committed symbol word ("&") revised to a word ("and") counts as one.
#[test]
fn a_revised_committed_symbol_keeps_its_place() {
    let script = [
        "rock & roll",
        "rock & roll is",
        "rock and roll is here",
        "rock and roll is here",
        "rock and roll is here",
        "rock and roll is here now",
    ];
    assert_eq!(typed(&script, false), "rock & roll is here now");
}

/// Interim decodes drop a trailing full stop, so a word agreed at a pause
/// lacks the stop that later decodes show once words follow it. The late
/// stop is typed (it was lost: "assembly soon thousands").
const LATE_STOP: [&str; 6] = [
    "the religious assembly",
    "the religious assembly",
    "the religious assembly. Soon",
    "the religious assembly. Soon thousands",
    "the religious assembly. Soon thousands",
    "the religious assembly. Soon thousands came",
];

#[test]
fn a_late_full_stop_is_typed() {
    let want = "the religious assembly. Soon thousands came";
    assert_eq!(typed(&LATE_STOP, false), want);
    assert_eq!(typed(&LATE_STOP, true), want);
}

/// The final decode's stop after a word committed at the pause.
#[test]
fn a_late_final_stop_is_typed() {
    let script = ["it is done", "it is done", "it is done", "it is done."];
    assert_eq!(typed(&script, false), "it is done. ");
    assert_eq!(typed(&script, true), "it is done. ");
}

/// A comma that a later decode adds is typed once, before the next words.
#[test]
fn a_late_comma_is_typed_once() {
    let script = [
        "with pearl grey",
        "with pearl grey",
        "with pearl grey, gloves",
        "with pearl grey, gloves and",
        "with pearl grey, gloves and",
        "with pearl grey, gloves and boots",
    ];
    assert_eq!(typed(&script, false), "with pearl grey, gloves and boots");
}

/// A revised committed word (other letters) keeps indexing by count.
#[test]
fn a_revised_committed_word_keeps_its_place() {
    let script = [
        "other two",
        "other two vehemently",
        "asked zarathustra vehemently what",
        "asked zarathustra vehemently what doest",
        "asked zarathustra vehemently what doest thou",
    ];
    assert_eq!(
        typed(&script, false),
        "other two vehemently what doest thou"
    );
}

/// A later decode revises committed words and joins them ("pearl grey",
/// then "pearl-gray"). Counting on from the last word end both spell
/// alike skipped the next word ("pearl grey and boots").
#[test]
fn a_revised_and_joined_committed_word_skips_nothing() {
    let script = [
        "with pearl grey",
        "with pearl grey gloves",
        "with pearl-gray gloves",
        "with pearl-gray gloves and boots",
        "with pearl-gray gloves and boots and",
        "with pearl-gray gloves and boots and",
        "with pearl-gray gloves and boots and parasol",
    ];
    let want = "with pearl grey gloves and boots and parasol";
    assert_eq!(typed(&script, false), want);
}

/// The reverse: committed "pear gray", later "pearl-gray" ("made of
/// butterflies" skipped "azure").
#[test]
fn a_revised_and_split_committed_word_skips_nothing() {
    let script = [
        "pear gray gloves made of",
        "pear gray gloves made of azure",
        "pearl-gray gloves made of azure butterfly",
        "pearl-gray gloves made of azure butterflies",
        "pearl-gray gloves made of azure butterflies",
        "pearl-gray gloves made of azure butterflies",
        "pearl-gray gloves made of azure butterflies",
    ];
    let want = "pear gray gloves made of azure butterflies";
    assert_eq!(typed(&script, false), want);
}

/// A revision with fewer words ("out of" / "at") skipped "and".
#[test]
fn a_revision_with_fewer_words_skips_nothing() {
    let script = [
        "two out of the nearest",
        "two out of the nearest",
        "two at the nearest and two",
        "two at the nearest and two at",
        "two at the nearest and two at",
        "two at the nearest and two at the end",
    ];
    let want = "two out of the nearest and two at the end";
    assert_eq!(typed(&script, false), want);
}

/// The same revision when the word after it was not committed yet: half
/// the revised letters change ("out of the" / "at the"), and taking that
/// as "the spelling says nothing" skipped "nearest".
#[test]
fn a_revision_with_half_its_letters_changed_skips_nothing() {
    let script = [
        "four sixes two out of the nearest",
        "four sixes two out of the near",
        "four sixes two at the nearest and two",
        "four sixes two at the nearest and two at",
        "four sixes two at the nearest and two at",
        "four sixes two at the nearest and two at the end",
    ];
    let want = "four sixes two out of the nearest and two at the end";
    assert_eq!(typed(&script, false), want);
}
