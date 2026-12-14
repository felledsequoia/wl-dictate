//! Ported from the removed `tests/test_trim_and_coverage.py`: the buffer-trim
//! cut point (`gap_cut`), the lost-speech coverage check and the Parakeet
//! collapse retry (`parakeet_words::transcribe`). The model-load guard
//! ("transcribe requires load") is a type-level fact in Rust. [REH]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::harness::{Fake, Harness, Kind, w};
use common::synth::{Rng, noise, sr};
use wldictate_core::coverage::{MAX_UNCOVERED_S, lost_speech, uncovered_speech_s};
use wldictate_core::parakeet_words::{
    PAD_BUCKET_S, Tokens, drop_trailing_stop, pad_to_bucket, tokens_to_words, transcribe,
};
use wldictate_core::trimcut::gap_cut;
use wldictate_core::word::{SAMPLE_RATE, Word};

const WORD_S: f64 = 0.4;
const GAP_S: f64 = 0.1;
const PERIOD: f64 = WORD_S + GAP_S;
/// Parakeet-like word ends overshoot one encoder frame into the gap.
const END_OVERSHOOT_S: f64 = 0.08;

/// One 0.4 s tone burst ("word") every 0.5 s over quiet noise.
fn stream(seconds: f64) -> Vec<f32> {
    let n = (seconds * sr()) as usize;
    let mut rng = Rng::new(0);
    let bg = noise(&mut rng, n);
    (0..n)
        .map(|i| {
            let t = i as f64 / sr();
            if t % PERIOD < WORD_S {
                (0.3 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()) as f32
            } else {
                bg[i]
            }
        })
        .collect()
}

#[test]
fn gap_cut_lands_in_the_gap_despite_overshooting_end() {
    let audio = stream(3.0);
    let word = w(" w2", 2.0 * PERIOD, 2.0 * PERIOD + WORD_S + END_OVERSHOOT_S);
    let nxt = w(" w3", 3.0 * PERIOD, 3.0 * PERIOD + WORD_S);
    let cut = gap_cut(&audio, &word, Some(&nxt)) as f64 / sr();
    assert!(
        (2.0 * PERIOD + WORD_S..=3.0 * PERIOD).contains(&cut),
        "{cut}"
    );
}

#[test]
fn gap_cut_without_next_word_or_room() {
    let audio = stream(2.0);
    let cut = gap_cut(&audio, &w(" w0", 0.0, WORD_S), None) as f64 / sr();
    assert!((WORD_S..=PERIOD).contains(&cut), "{cut}");
    let tiny = vec![0.0f32; 100];
    assert!(gap_cut(&tiny, &w(" x", 0.0, 1.0), None) <= tiny.len());
}

#[test]
fn trim_never_loses_the_word_after_the_cut() {
    let audio = stream(16.0);
    let fed = Arc::new(AtomicUsize::new(0));
    let counter = fed.clone();
    // Like a real decoder it cannot recognise a word whose onset was cut
    // off: a word appears only if its full span is in the window.
    let fake = Fake::new(
        Kind::Custom(Box::new(move |window, _| {
            let f = counter.load(Ordering::SeqCst) as f64;
            let start = (f - window.len() as f64) / sr();
            let end = f / sr();
            let mut words = vec![];
            let mut j = 0;
            while f64::from(j) * PERIOD + WORD_S <= end {
                if f64::from(j) * PERIOD >= start - 1e-6 {
                    let s = f64::from(j) * PERIOD - start;
                    words.push(w(&format!(" w{j}"), s, s + WORD_S + END_OVERSHOOT_S));
                }
                j += 1;
            }
            words
        })),
        vec![],
    );
    let mut h = Harness::build(fake, fed, false, |o| o.max_buffer_s = 6.0);
    h.s.start_utterance(false).unwrap();
    let step = (0.1 * sr()) as usize;
    for frame in audio.chunks_exact(step) {
        h.feed(frame);
        h.s.host.now += 0.1;
        h.s.tick().unwrap();
        h.settle();
        h.s.tick().unwrap();
    }
    assert!(!h.s.trimmed_raw().is_empty() || h.s.buffer().len() <= (7.5 * sr()) as usize);
    h.s.finalize().unwrap();
    let words: Vec<String> = h.text().split_whitespace().map(str::to_owned).collect();
    let want: Vec<String> = (0..words.len()).map(|i| format!("w{i}")).collect();
    assert_eq!(words, want);
    assert!(words.len() >= 30, "{} words", words.len());
}

#[test]
fn coverage_flags_untranscribed_speech() {
    let audio = stream(4.0);
    let all: Vec<Word> = (0..8)
        .map(|j| {
            w(
                &format!(" w{j}"),
                f64::from(j) * PERIOD,
                f64::from(j) * PERIOD + WORD_S,
            )
        })
        .collect();
    assert_eq!(uncovered_speech_s(&audio, &all), 0.0);
    assert!(lost_speech(&audio, &all[..3]) > MAX_UNCOVERED_S);
    assert!(lost_speech(&audio, &[]) > MAX_UNCOVERED_S);
    let silence = noise(&mut Rng::new(1), SAMPLE_RATE);
    assert_eq!(lost_speech(&silence, &[]), 0.0);
    assert_eq!(lost_speech(&vec![0.0; SAMPLE_RATE], &[]), 0.0);
}

fn good_words() -> Vec<Word> {
    (0..6)
        .map(|j| {
            w(
                &format!(" w{j}"),
                f64::from(j) * PERIOD,
                f64::from(j) * PERIOD + WORD_S,
            )
        })
        .collect()
}

fn texts(words: &[Word]) -> Vec<String> {
    words.iter().map(|w| w.text.clone()).collect()
}

#[test]
fn parakeet_retries_a_collapsed_decode() {
    let audio = stream(3.0);
    let mut calls = vec![];
    let out = transcribe(&audio, true, |padded| {
        calls.push(padded.len());
        Ok::<_, ()>(if calls.len() == 1 {
            vec![]
        } else {
            good_words()
        })
    })
    .unwrap();
    assert_eq!(texts(&out), texts(&good_words()));
    assert!(calls.len() == 2 && calls[1] > calls[0], "{calls:?}");
}

#[test]
fn parakeet_no_retry_when_covered() {
    let audio = stream(3.0);
    let mut calls = 0;
    transcribe(&audio, false, |_| {
        calls += 1;
        Ok::<_, ()>(good_words())
    })
    .unwrap();
    assert_eq!(calls, 1);
}

#[test]
fn parakeet_keeps_best_variant_when_all_lose_speech() {
    let audio = stream(3.0);
    let mut outputs = vec![vec![], vec![w(" w0", 0.0, WORD_S)], vec![], vec![]].into_iter();
    let out = transcribe(&audio, true, |_| Ok::<_, ()>(outputs.next().unwrap())).unwrap();
    assert_eq!(texts(&out), [" w0"]);
}

// ── tests/test_parakeet.py (the engine-independent part) ────────────────

const TOKENS: [&str; 11] = [
    " I", " sa", "w", " at", " the", " H", "am", "b", "ur", "g", ".",
];
const STARTS: [f64; 11] = [
    0.64, 0.96, 1.12, 1.36, 1.44, 1.6, 1.68, 1.84, 1.92, 2.0, 2.16,
];
const ENDS: [f64; 11] = [
    0.96, 1.12, 1.28, 1.44, 1.6, 1.68, 1.84, 1.92, 2.0, 2.16, 2.2,
];
const LOGPROBS: [f32; 11] = [
    -0.16, -0.01, 0.0, -0.12, -0.01, -0.34, 0.0, 0.0, 0.0, 0.0, -1.4,
];

fn tokens(t: &[&str], starts: &[f64], ends: &[f64], lp: &[f32]) -> Tokens {
    Tokens {
        tokens: t.iter().map(|s| (*s).to_owned()).collect(),
        starts: starts.to_vec(),
        ends: ends.to_vec(),
        logprobs: lp.to_vec(),
    }
}

#[test]
fn tokens_group_into_whisper_style_words() {
    let words = tokens_to_words(&tokens(&TOKENS, &STARTS, &ENDS, &LOGPROBS));
    assert_eq!(texts(&words), [" I", " saw", " at", " the", " Hamburg."]);
    let h = words.last().unwrap();
    assert_eq!(h.start, 1.6);
    assert!((h.end - 2.08).abs() < 1e-9);
    let want = (LOGPROBS[5..].iter().map(|&x| f64::from(x)).sum::<f64>() / 6.0).exp();
    assert!((h.prob - want).abs() < 1e-9);
}

#[test]
fn tokens_without_end_times_or_logprobs() {
    let words = tokens_to_words(&tokens(&[" hi", " there"], &[0.1, 0.5], &[], &[]));
    assert_eq!(texts(&words), [" hi", " there"]);
    assert_eq!((words[0].start, words[0].prob), (0.1, 1.0));
    assert!((words[0].end - 0.18).abs() < 1e-9 && (words[1].end - 0.58).abs() < 1e-9);
    assert!(tokens_to_words(&Tokens::default()).is_empty());
}

#[test]
fn pad_to_bucket_pads_to_multiples() {
    let bucket = (PAD_BUCKET_S * sr()) as usize;
    let padded = pad_to_bucket(&vec![1.0; bucket + 5], PAD_BUCKET_S);
    assert_eq!(padded.len(), 2 * bucket);
    assert!(padded[..bucket + 5].iter().all(|&x| x == 1.0));
    assert!(padded[bucket + 5..].iter().all(|&x| x == 0.0));
    assert_eq!(
        pad_to_bucket(&vec![1.0; bucket], PAD_BUCKET_S).len(),
        bucket
    );
    assert_eq!(pad_to_bucket(&[], PAD_BUCKET_S).len(), bucket);
}

#[test]
fn drop_trailing_stop_cases() {
    for (last, expected) in [
        (" works.", " works"),
        (" wait...", " wait..."),
        (" why?", " why?"),
        (" ok", " ok"),
    ] {
        let words = vec![w(" it", 0.0, 0.2), Word::new(last, 0.2, 0.5, 0.7)];
        let out = drop_trailing_stop(words.clone());
        assert_eq!(out[0], words[0]);
        assert_eq!((out[1].text.as_str(), out[1].prob), (expected, 0.7));
    }
    let bare = vec![w(" a", 0.0, 1.0), Word::new(".", 1.0, 1.0, 0.9)];
    assert_eq!(drop_trailing_stop(bare), vec![w(" a", 0.0, 1.0)]);
    assert!(drop_trailing_stop(vec![]).is_empty());
}

#[test]
fn transcribe_pads_and_keeps_stop_only_on_final() {
    let audio = vec![0.0f32; SAMPLE_RATE];
    let mut lengths = vec![];
    let mut run = |final_: bool| {
        transcribe(&audio, final_, |padded| {
            lengths.push(padded.len());
            Ok::<_, ()>(tokens_to_words(&tokens(
                &[" it", " works", "."],
                &[0.1, 0.3, 0.6],
                &[0.3, 0.6, 0.7],
                &[0.0, 0.0, 0.0],
            )))
        })
        .unwrap()
    };
    assert_eq!(texts(&run(false)), [" it", " works"]);
    assert_eq!(texts(&run(true)), [" it", " works."]);
    assert_eq!(lengths, [(PAD_BUCKET_S * sr()) as usize; 2]);
}
