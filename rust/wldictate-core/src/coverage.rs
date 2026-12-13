//! Speech coverage check (`wldictate/coverage.py`): did a decode transcribe
//! all the speech it was given?
//!
//! Parakeet TDT occasionally collapses: for some inputs greedy decoding
//! emits blanks for the whole window, or for a multi-second stretch of it
//! (measured: ~1.5 % of live-sized windows, independent of padding). The
//! collapse is input-specific, so the fix is detect-and-retry. Detection
//! compares word timestamps with where the audio has speech-level energy.

use crate::npcompat::{mean, percentile};
use crate::word::{SAMPLE_RATE, Word};

/// 20 ms energy frames.
const FRAME: usize = SAMPLE_RATE / 50;
/// A frame is speech if it is this far above the window's noise floor...
const SPEECH_OVER_FLOOR_DB: f64 = 18.0;
/// ...and above this absolute level (quiet room tone never counts).
const SPEECH_MIN_DBFS: f64 = -50.0;
/// Noise floor = this percentile of the non-silent frames' levels.
const FLOOR_PERCENTILE: f64 = 10.0;
/// Speech within this distance of a word counts as covered by it (word
/// timestamps are frame-quantized; onsets/releases spill past them).
const WORD_SLACK_S: f64 = 0.35;
/// Uncovered speech above this means the decode lost words. Biased toward
/// sensitivity: a false alarm only costs a retry decode (~30 ms on GPU).
pub const MAX_UNCOVERED_S: f64 = 0.3;

/// Mask over 20 ms frames: true where the audio is speech-loud.
pub fn speech_frames(audio: &[f32]) -> Vec<bool> {
    let n = audio.len() / FRAME;
    let mut power = Vec::with_capacity(n);
    let mut sq = [0.0f64; FRAME];
    for frame in audio[..n * FRAME].as_chunks::<FRAME>().0 {
        for (s, &x) in sq.iter_mut().zip(frame) {
            let x = f64::from(x);
            *s = x * x;
        }
        power.push(mean(&sq));
    }
    // Digital zeros (padding, context joins) are not audio.
    let db: Vec<Option<f64>> = power
        .iter()
        .map(|&p| (p > 0.0).then(|| 10.0 * p.log10()))
        .collect();
    let live: Vec<f64> = db.iter().flatten().copied().collect();
    if live.is_empty() {
        return vec![false; n];
    }
    let floor = percentile(&live, FLOOR_PERCENTILE);
    let threshold = (floor + SPEECH_OVER_FLOOR_DB).max(SPEECH_MIN_DBFS);
    db.iter()
        .map(|d| d.is_some_and(|d| d > threshold))
        .collect()
}

/// Seconds of speech-loud audio not within reach of any decoded word.
pub fn uncovered_speech_s(audio: &[f32], words: &[Word]) -> f64 {
    uncovered(&speech_frames(audio), words)
}

fn uncovered(mask: &[bool], words: &[Word]) -> f64 {
    if !mask.contains(&true) {
        return 0.0;
    }
    let mut covered = vec![false; mask.len()];
    let frame_s = FRAME as f64 / SAMPLE_RATE as f64;
    for w in words {
        let lo = py_int((w.start - WORD_SLACK_S) / frame_s).max(0) as usize;
        let hi = (py_int((w.end + WORD_SLACK_S) / frame_s) + 1).min(mask.len() as i64);
        if (lo as i64) < hi {
            covered[lo..hi as usize].fill(true);
        }
    }
    let count = mask
        .iter()
        .zip(&covered)
        .filter(|&(&m, &c)| m && !c)
        .count();
    count as f64 * frame_s
}

/// Seconds of speech the decode missed; an empty decode of audio with any
/// speech-loud frames counts all of it (in short, speech-dense windows the
/// noise floor estimate sits inside the speech and undercounts).
pub fn lost_speech(audio: &[f32], words: &[Word]) -> f64 {
    let mask = speech_frames(audio);
    if !words.is_empty() {
        return uncovered(&mask, words);
    }
    let live = mask.iter().filter(|&&m| m).count();
    if live > 0 {
        ((live * FRAME) as f64 / SAMPLE_RATE as f64).max(MAX_UNCOVERED_S + 0.01)
    } else {
        0.0
    }
}

/// Python `int(x)` of a finite float: truncation toward zero.
pub(crate) fn py_int(x: f64) -> i64 {
    x as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f64, amp: f32) -> Vec<f32> {
        let n = (seconds * SAMPLE_RATE as f64) as usize;
        (0..n).map(|i| amp * (i as f32 * 0.07).sin()).collect()
    }

    #[test]
    fn silence_and_zeros_are_not_speech() {
        assert!(speech_frames(&[]).is_empty());
        assert_eq!(lost_speech(&vec![0.0; SAMPLE_RATE], &[]), 0.0);
    }

    #[test]
    fn empty_decode_of_speech_counts_it_all() {
        let mut audio = vec![1e-4f32; SAMPLE_RATE];
        audio.extend(tone(1.0, 0.3));
        assert!(lost_speech(&audio, &[]) > MAX_UNCOVERED_S);
        let words = [Word::new(" a", 1.0, 2.0, 1.0)];
        assert_eq!(uncovered_speech_s(&audio, &words), 0.0);
    }
}
