//! Token times of a whisper.cpp segment, shaped like faster-whisper's word
//! timestamps (`add_word_timestamps`).
//!
//! whisper.cpp's heuristic token times (`t0`/`t1`) drift by up to a second
//! and stamp a full stop at the next segment's start. The streaming engine
//! cuts audio at word ends, so a word that "ends" late is heard again in
//! the next window and typed twice. With the model's alignment heads (DTW)
//! the times agree with CTranslate2's to a few centiseconds, so those are
//! used whenever every token of the segment has one.

use crate::whisper_cpp::Segment;

/// faster-whisper: a word's duration is capped at twice the median, the
/// median itself at this many seconds.
const MEDIAN_CAP_S: f64 = 0.7;
const MAX_DURATION_FACTOR: f64 = 2.0;
/// Marks after which a long word is a pause, not a word.
const SENTENCE_END: [&[u8]; 6] = [
    b".",
    "。".as_bytes(),
    b"!",
    "！".as_bytes(),
    b"?",
    "？".as_bytes(),
];

/// No letter or digit in the token (`,` `.` `?"` ...).
pub fn is_punctuation(bytes: &[u8]) -> bool {
    !String::from_utf8_lossy(bytes)
        .chars()
        .any(char::is_alphanumeric)
}

/// (start, end) of every token of `seg`, in seconds.
pub fn token_times(seg: &Segment) -> Vec<(f64, f64)> {
    let dtw: Option<Vec<f64>> = seg.tokens.iter().map(|t| t.dtw).collect();
    match dtw {
        Some(ends) if !ends.is_empty() => dtw_times(seg, &ends),
        _ => seg.tokens.iter().map(|t| (t.start, t.end)).collect(),
    }
}

/// whisper.cpp's `t_dtw` is the moment a token has been spoken, i.e. the
/// token's end; it starts where the previous one ended. Units (words, and
/// punctuation marks on their own) then get faster-whisper's pause rule.
fn dtw_times(seg: &Segment, ends: &[f64]) -> Vec<(f64, f64)> {
    let mut times: Vec<(f64, f64)> = Vec::with_capacity(ends.len());
    let mut prev = seg.start;
    for &e in ends {
        let end = e.max(prev);
        times.push((prev, end));
        prev = end;
    }
    let units = units(seg);
    let max = max_duration(&units, &times);
    for (n, u) in units.iter().enumerate().skip(1) {
        let (first, last) = (u.start, u.end - 1);
        if times[last].1 - times[first].0 <= max {
            continue;
        }
        let prev_text = &seg.tokens[units[n - 1].start..units[n - 1].end]
            .iter()
            .flat_map(|t| t.bytes.clone())
            .collect::<Vec<u8>>();
        if u.end - u.start == 1 && SENTENCE_END.contains(&seg.tokens[first].bytes.as_slice()) {
            times[last].1 = times[first].0 + max;
        } else if SENTENCE_END.contains(&prev_text.as_slice()) {
            times[first].0 = times[last].1 - max;
        }
    }
    times
}

/// Token ranges of the words and the lone punctuation marks (faster-whisper
/// splits tokens on spaces and keeps punctuation as its own entries).
fn units(seg: &Segment) -> Vec<std::ops::Range<usize>> {
    let mut units: Vec<std::ops::Range<usize>> = vec![];
    for (i, t) in seg.tokens.iter().enumerate() {
        let opens = i == 0 || t.bytes.first() == Some(&b' ') || is_punctuation(&t.bytes);
        match units.last_mut() {
            Some(u) if !opens => u.end = i + 1,
            _ => units.push(i..i + 1),
        }
    }
    units
}

fn max_duration(units: &[std::ops::Range<usize>], times: &[(f64, f64)]) -> f64 {
    let mut d: Vec<f64> = units
        .iter()
        .map(|u| times[u.end - 1].1 - times[u.start].0)
        .filter(|d| *d > 0.0)
        .collect();
    d.sort_by(f64::total_cmp);
    let median = match d.len() {
        0 => 0.0,
        n if n % 2 == 1 => d[n / 2],
        n => (d[n / 2 - 1] + d[n / 2]) / 2.0,
    };
    median.min(MEDIAN_CAP_S) * MAX_DURATION_FACTOR
}
