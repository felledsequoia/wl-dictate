//! The Parakeet transcriber's logic (`ParakeetTranscriber.transcribe` and
//! `recognize` in `wldictate/parakeet.py`): input buckets, the retry
//! variants scored by lost speech, token-to-word grouping, the trailing
//! full stop of interim decodes and long-recording splits. The decode
//! itself is a closure (`wldictate-engines::parakeet`).

use crate::coverage::{MAX_UNCOVERED_S, lost_speech};
use crate::npcompat::mean;
use crate::pycompat::{is_space, is_word, strip};
use crate::word::{SAMPLE_RATE, Word};

/// Live decodes are zero-padded up to a multiple of this (repeating input
/// shapes keep onnxruntime's CUDA encoder fast).
pub const PAD_BUCKET_S: f64 = 2.0;
/// Bucket shapes warmed at load (parakeet.cpp, ONNX on the CPU).
pub const WARM_MAX_S: f64 = 24.0;
/// Bucket shapes warmed at load for ONNX Runtime on CUDA. Its Conv kernel
/// keeps an LRU of 8 cuDNN plans per node (`cached_conv_plans{8}` in
/// onnxruntime 1.32 core/providers/cuda/nn/conv.h; no option sets it), and
/// a shape without a plan costs ~85 ms more on an RTX 3090. More warmed
/// shapes only evict the first ones: 12 (2-24 s) left every 2-16 s live
/// bucket cold.
pub const CUDA_WARM_MAX_S: f64 = PAD_BUCKET_S * 8.0;
/// Full attention: long recordings are decoded in chunks.
pub const MAX_CHUNK_S: f64 = 120.0;
pub const SPLIT_SEARCH_S: f64 = 20.0;
/// 0.1 s energy windows for the split search.
const QUIET_WINDOW: usize = SAMPLE_RATE / 10;
/// Encoder frame: 10 ms feature step x 8 subsampling.
const FRAME_S: f64 = 0.08;
/// Silent leads of the shifted retry variants (two and four frames).
const RETRY_LEADS_S: [f64; 2] = [0.16, 0.32];

/// One decode's tokens (`TimestampedResult`); empty `ends`/`logprobs`
/// mean "not given".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tokens {
    pub tokens: Vec<String>,
    pub starts: Vec<f64>,
    pub ends: Vec<f64>,
    pub logprobs: Vec<f32>,
}

fn samples(s: f64) -> usize {
    (s * SAMPLE_RATE as f64) as usize // Python int(): truncation
}

/// Zero-pad `audio` to the next multiple of `bucket_s` seconds (a full
/// bucket when empty).
pub fn pad_to_bucket(audio: &[f32], bucket_s: f64) -> Vec<f32> {
    let bucket = samples(bucket_s);
    let short = (bucket - audio.len() % bucket) % bucket;
    let extra = if short == 0 && !audio.is_empty() {
        0
    } else if short == 0 {
        bucket
    } else {
        short
    };
    let mut out = Vec::with_capacity(audio.len() + extra);
    out.extend_from_slice(audio);
    out.resize(audio.len() + extra, 0.0);
    out
}

/// The `i`th input to try and its lead seconds: the bucketed input, one
/// more bucket of tail silence, then the shifted leads.
fn variant(audio: &[f32], i: usize) -> Option<(Vec<f32>, f64)> {
    match i {
        0 => Some((pad_to_bucket(audio, PAD_BUCKET_S), 0.0)),
        1 => {
            let mut v = pad_to_bucket(audio, PAD_BUCKET_S);
            v.resize(v.len() + samples(PAD_BUCKET_S), 0.0);
            Some((v, 0.0))
        }
        _ => {
            let lead = *RETRY_LEADS_S.get(i - 2)?;
            let mut v = vec![0.0; samples(lead)];
            v.extend_from_slice(audio);
            Some((pad_to_bucket(&v, PAD_BUCKET_S), lead))
        }
    }
}

/// Remove a single trailing '.' (not an ellipsis) from the last word.
pub fn drop_trailing_stop(mut words: Vec<Word>) -> Vec<Word> {
    let Some(last) = words.last() else {
        return words;
    };
    let text = last.text.trim_end_matches(is_space);
    if !text.ends_with('.') || text.ends_with("..") {
        return words;
    }
    let stripped = text[..text.len() - 1].to_owned();
    if strip(&stripped).is_empty() {
        words.pop();
    } else if let Some(w) = words.last_mut() {
        w.text = stripped;
    }
    words
}

/// `str.isalnum()` of one character.
fn is_alnum(c: char) -> bool {
    c != '_' && is_word(c)
}

/// CPython 3.12+ `sum()` of floats (Neumaier compensation).
fn py_sum(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for x in xs {
        let t = s + x;
        c += if s.abs() >= x.abs() {
            (s - t) + x
        } else {
            (x - t) + s
        };
        s = t;
    }
    if c != 0.0 && c.is_finite() { s + c } else { s }
}

fn word_of(t: &Tokens, group: &[usize]) -> Word {
    let text: String = group.iter().map(|&i| t.tokens[i].as_str()).collect();
    // End at the last spoken token (TDT emits punctuation late), capped at
    // one frame past its start.
    let spoken: Vec<usize> = group
        .iter()
        .copied()
        .filter(|&i| t.tokens[i].chars().any(is_alnum))
        .collect();
    let last = *spoken.last().unwrap_or(&group[group.len() - 1]);
    let mut end = t.starts[last] + FRAME_S;
    if !t.ends.is_empty() && t.ends[last] < end {
        end = t.ends[last];
    }
    let prob = if t.logprobs.is_empty() {
        1.0
    } else {
        let s = py_sum(group.iter().map(|&i| f64::from(t.logprobs[i])));
        (s / group.len() as f64).exp()
    };
    Word::new(text, t.starts[group[0]], end, prob)
}

/// Group sub-word tokens into Whisper-style words: a leading space starts
/// a word, punctuation attaches to the word before it.
pub fn tokens_to_words(t: &Tokens) -> Vec<Word> {
    let mut words = vec![];
    let mut group: Vec<usize> = vec![];
    for (i, tok) in t.tokens.iter().enumerate() {
        if tok.chars().next().is_some_and(is_space) && !group.is_empty() {
            words.push(word_of(t, &group));
            group.clear();
        }
        group.push(i);
    }
    if !group.is_empty() {
        words.push(word_of(t, &group));
    }
    words.retain(|w| !strip(&w.text).is_empty());
    words
}

fn rebased(mut w: Word, lead: f64) -> Word {
    w.start -= lead;
    w.end -= lead;
    w
}

/// Timestamped words: retry variants until one leaves at most
/// `MAX_UNCOVERED_S` of speech untranscribed (else the best one); interim
/// decodes drop a trailing full stop. `decode` returns one input's words
/// (`tokens_to_words` of the ONNX decode, or the parakeet.cpp words).
pub fn transcribe<E>(
    audio: &[f32],
    final_: bool,
    mut decode: impl FnMut(&[f32]) -> Result<Vec<Word>, E>,
) -> Result<Vec<Word>, E> {
    let mut best: Option<(f64, i64, Vec<Word>)> = None;
    let mut i = 0;
    while let Some((padded, lead)) = variant(audio, i) {
        i += 1;
        let words: Vec<Word> = decode(&padded)?
            .into_iter()
            .map(|w| rebased(w, lead))
            .collect();
        let lost = lost_speech(audio, &words);
        let key = (lost, -(words.len() as i64));
        if lost <= MAX_UNCOVERED_S {
            best = Some((key.0, key.1, words));
            break;
        }
        if best.as_ref().is_none_or(|b| key < (b.0, b.1)) {
            best = Some((key.0, key.1, words));
        }
    }
    let words = best.map(|b| b.2).unwrap_or_default();
    Ok(if final_ {
        words
    } else {
        drop_trailing_stop(words)
    })
}

/// Sample index at the centre of the lowest-energy window in `[lo, hi)`.
fn quietest(audio: &[f32], lo: usize, hi: usize) -> usize {
    let n = (hi - lo) / QUIET_WINDOW;
    if n < 1 {
        return hi;
    }
    let mut best = (0, f32::INFINITY);
    for k in 0..n {
        let w = &audio[lo + k * QUIET_WINDOW..lo + (k + 1) * QUIET_WINDOW];
        let sq: Vec<f32> = w.iter().map(|x| x * x).collect();
        let e = mean(&sq);
        if e < best.1 || (k == 0) {
            best = (k, e);
        }
    }
    lo + best.0 * QUIET_WINDOW + QUIET_WINDOW / 2
}

/// Cut audio longer than `max_s` at the quietest point of the last
/// `search_s` before each limit.
pub fn split_long(audio: &[f32], max_s: f64, search_s: f64) -> Vec<&[f32]> {
    let max_n = samples(max_s);
    let search_n = samples(search_s).min(max_n / 2);
    let mut chunks = vec![];
    let mut start = 0;
    while audio.len() - start > max_n {
        let cut = quietest(audio, start + max_n - search_n, start + max_n);
        chunks.push(&audio[start..cut]);
        start = cut;
    }
    chunks.push(&audio[start..]);
    chunks
}

/// Plain text of audio of any length (`recognize`).
pub fn recognize<E>(
    audio: &[f32],
    mut decode: impl FnMut(&[f32]) -> Result<Vec<String>, E>,
) -> Result<String, E> {
    let mut parts = vec![];
    for chunk in split_long(audio, MAX_CHUNK_S, SPLIT_SEARCH_S) {
        let text: String = decode(chunk)?.concat();
        let part = strip(text.trim_start_matches(' ')).to_owned();
        if !part.is_empty() {
            parts.push(part);
        }
    }
    Ok(parts.join(" "))
}

/// Input lengths (samples) warmed at load: every bucket up to `max_s`,
/// smallest first.
pub fn warmup_lengths(max_s: f64) -> Vec<usize> {
    let mut out = vec![];
    let mut s = PAD_BUCKET_S;
    while s <= max_s {
        out.push(samples(s));
        s += PAD_BUCKET_S;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(t: &[&str], s: &[f64]) -> Tokens {
        Tokens {
            tokens: t.iter().map(|x| x.to_string()).collect(),
            starts: s.to_vec(),
            ..Default::default()
        }
    }

    #[test]
    fn groups_words_and_punctuation() {
        let w = tokens_to_words(&toks(
            &[" sa", "w", ",", " it", "."],
            &[0.0, 0.08, 0.4, 0.5, 0.9],
        ));
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].text, " saw,");
        assert!((w[0].end - 0.16).abs() < 1e-12);
        assert_eq!(w[1].text, " it.");
    }

    #[test]
    fn pads_and_drops_stop() {
        assert_eq!(pad_to_bucket(&[], 2.0).len(), 32000);
        assert_eq!(pad_to_bucket(&[1.0; 32000], 2.0).len(), 32000);
        let w = drop_trailing_stop(vec![Word::new(" end.", 0.0, 1.0, 1.0)]);
        assert_eq!(w[0].text, " end");
        let w = drop_trailing_stop(vec![Word::new(" so...", 0.0, 1.0, 1.0)]);
        assert_eq!(w[0].text, " so...");
        assert!(drop_trailing_stop(vec![Word::new(" .", 0.0, 1.0, 1.0)]).is_empty());
        assert_eq!(warmup_lengths(WARM_MAX_S).len(), 12);
    }

    #[test]
    fn cuda_warms_only_the_buckets_its_plan_cache_keeps() {
        let bucket = samples(PAD_BUCKET_S);
        let want: Vec<usize> = (1..=8).map(|k| k * bucket).collect();
        assert_eq!(warmup_lengths(CUDA_WARM_MAX_S), want);
    }
}
