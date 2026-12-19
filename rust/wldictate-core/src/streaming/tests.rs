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
