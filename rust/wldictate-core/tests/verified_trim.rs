//! Ported from the removed `tests/test_verified_trim.py`: verified buffer
//! trims under Parakeet-like leading timestamps.
//!
//! The fake decoder hears a synthetic word timeline: it recognises a word
//! only if >= 60 % of its audio is in the window (a clipped word is lost or
//! garbled, like a real decoder), and it reports timestamps 0.12 s *before*
//! the acoustic word, the TDT behaviour that made timestamp-only cuts land
//! in the pause before the last trimmed word and duplicate it. [REH]

mod common;

use std::sync::Arc;

use common::harness::{Fake, Harness, Kind, w};
use common::synth::{Rng, noise, sr};
use wldictate_core::word::{SAMPLE_RATE, Word};

const LEAD_S: f64 = 0.12;
const HEARD: f64 = 0.6;
const STREAM_S: f64 = 30.0;
/// Zero run that marks a context join.
const JOIN_MIN: usize = (0.25 * SAMPLE_RATE as f64) as usize;

type Spans = Vec<(f64, f64)>;

/// Word spans: 0.15-0.4 s words; gaps of 0 (connected), 40 or 150 ms.
fn timeline(seed: u64) -> Spans {
    let mut rng = Rng::new(seed + 1000);
    let (mut spans, mut t) = (vec![], 0.3);
    while t < STREAM_S - 1.0 {
        let dur = rng.uniform(0.15, 0.4);
        spans.push((t, t + dur));
        let r = rng.unit();
        t += dur
            + if r < 0.4 {
                0.0
            } else if r < 0.7 {
                0.04
            } else {
                0.15
            };
    }
    spans
}

fn audio(spans: &Spans) -> Vec<f32> {
    let n = (STREAM_S * sr()) as usize;
    let mut a = noise(&mut Rng::new(99), n); // unique samples
    for (k, (s, e)) in spans.iter().enumerate() {
        let (i, j) = ((s * sr()) as usize, (e * sr()) as usize);
        for (idx, sample) in a.iter_mut().enumerate().take(j).skip(i) {
            let t = idx as f64 / sr();
            let f = 180.0 + 15.0 * (k % 7) as f64;
            *sample += (0.3 * (2.0 * std::f64::consts::PI * f * t).sin()) as f32;
        }
    }
    a
}

struct Ear {
    stream: Vec<f32>,
    spans: Spans,
}

impl Ear {
    fn offset(&self, audio: &[f32]) -> usize {
        let head = &audio[..32.min(audio.len())];
        (0..self.stream.len())
            .filter(|&i| self.stream[i] == audio[0])
            .find(|&i| self.stream[i..].starts_with(head))
            .expect("window not found in stream")
    }

    fn hear(&self, audio: &[f32], shift: f64) -> Vec<Word> {
        if audio.is_empty() {
            return vec![];
        }
        let lo = self.offset(audio) as f64 / sr();
        let hi = lo + audio.len() as f64 / sr();
        let mut words = vec![];
        for (k, (s, e)) in self.spans.iter().enumerate() {
            let inside = (e.min(hi) - s.max(lo)).max(0.0);
            if inside >= HEARD * (e - s) {
                let rs = (s - LEAD_S - lo).max(0.0);
                let re = (e - LEAD_S - lo).max(rs);
                words.push(Word::new(format!(" w{k}"), rs + shift, re + shift, 0.99));
            }
        }
        words
    }

    fn transcribe(&self, audio: &[f32]) -> Vec<Word> {
        // Context decodes arrive as prefix + digital-zero join + buffer.
        let zeros: Vec<usize> = (0..audio.len()).filter(|&i| audio[i] == 0.0).collect();
        if zeros.len() < JOIN_MIN {
            return self.hear(audio, 0.0);
        }
        let (a, b) = (zeros[0], zeros[zeros.len() - 1] + 1);
        let mut ctx = self.hear(&audio[..a], 0.0);
        if let Some(last) = ctx.last_mut() {
            // TDT can stamp the word that ends the context late, past the
            // middle of the join silence.
            let late = (a as f64 + 0.7 * (b - a) as f64) / sr();
            *last = Word::new(last.text.clone(), late, late + 0.08, 0.99);
        }
        ctx.extend(self.hear(&audio[b..], b as f64 / sr()));
        ctx
    }
}

fn run(seed: u64, verify: bool, context_s: f64) -> (Vec<String>, usize) {
    let spans = timeline(seed);
    let stream = audio(&spans);
    let ear = Arc::new(Ear {
        stream: stream.clone(),
        spans: spans.clone(),
    });
    let fake = Fake::new(
        Kind::Custom(Box::new(move |a, _| ear.transcribe(a))),
        vec![],
    );
    let mut h = Harness::build(fake, Arc::default(), false, |o| {
        o.max_buffer_s = 6.0;
        o.verify_trims = verify;
        o.audio_context_s = context_s;
    });
    h.s.start_utterance(false).unwrap();
    let step = (0.1 * sr()) as usize;
    for frame in stream.chunks_exact(step) {
        h.feed(frame);
        h.s.host.now += 0.1;
        h.s.tick().unwrap();
        h.settle();
        h.s.tick().unwrap();
    }
    h.s.finalize().unwrap();
    let words = h.text().split_whitespace().map(str::to_owned).collect();
    (words, spans.len())
}

fn expected(n: usize) -> Vec<String> {
    (0..n).map(|k| format!("w{k}")).collect()
}

fn errors(words: &[String], n: usize) -> usize {
    let want = expected(n);
    words.iter().zip(&want).filter(|(a, b)| a != b).count() + words.len().abs_diff(n)
}

#[test]
fn verified_trims_lose_and_duplicate_nothing() {
    for seed in 0..4 {
        let (words, n) = run(seed, true, 0.0);
        assert_eq!(words, expected(n), "seed {seed}");
    }
}

#[test]
fn verified_trims_with_trim_context() {
    for seed in 0..4 {
        let (words, n) = run(seed, true, 4.0);
        assert_eq!(
            words,
            expected(n),
            "seed {seed} (trimmed audio decoded as context)"
        );
    }
}

#[test]
fn unverified_trims_fail_on_this_timeline() {
    let bad: usize = (0..4)
        .map(|seed| {
            let (words, n) = run(seed, false, 0.0);
            errors(&words, n)
        })
        .sum();
    assert!(
        bad > 0,
        "without verification the scenario must break somewhere"
    );
}

#[test]
fn context_split_drops_late_echo_but_keeps_genuine_repeat() {
    let h = Harness::new(vec![]);
    let offset = (2.0 * sr()) as usize;
    let words = vec![
        w(" by", 1.0, 1.1),
        w(" that", 1.9, 1.98),
        w(" that", 2.1, 2.2),
        w(" is", 2.3, 2.4),
    ];
    let texts = |v: Vec<Word>| v.into_iter().map(|w| w.text).collect::<Vec<_>>();
    let out =
        h.s.shared()
            .split_context(words.clone(), 1, offset, false, Some("that"));
    assert_eq!(texts(out), [" that", " is"]);
    let out = h.s.shared().split_context(words, 1, offset, false, None);
    assert_eq!(texts(out), [" that", " that", " is"]);
}
