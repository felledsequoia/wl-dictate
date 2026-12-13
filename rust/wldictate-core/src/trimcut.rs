//! Buffer-trim cut points for the streaming engine (`wldictate/trimcut.py`).
//!
//! Long utterances are trimmed: committed audio is cut off the front of the
//! buffer so decode cost stays bounded. A cut in the wrong place loses or
//! duplicates a word for good.
//!
//! Decoder timestamps cannot place the cut alone: Parakeet TDT emits a
//! token up to ~0.15 s before the word's acoustic onset, so the gap between
//! two words' timestamps can point at the pause *before* the earlier one.
//! So each candidate cut is verified by the decoder itself: the audio left
//! of the cut must end with the last trimmed word, and the audio right of
//! it must start with the next hypothesis word. Unverifiable candidates are
//! skipped; the buffer grows until a verified cut exists or a hard cap
//! forces the best unverified one.

use crate::coverage::py_int;
use crate::npcompat::mean;
use crate::pycompat;
use crate::word::{SAMPLE_RATE, Word};

/// Energy window and slack for the quietest-point search (see `gap_cut`).
const CUT_WINDOW: usize = SAMPLE_RATE / 50;
const CUT_SLACK_S: f64 = 0.08;
const CUT_TAIL_S: f64 = 0.3;
/// Audio decoded on each side of a candidate cut to verify it.
pub const VERIFY_WINDOW_S: f64 = 4.0;
/// Candidates verified per attempt (each costs two short decodes).
pub const MAX_CANDIDATES: usize = 3;
/// Buffer length (x max_buffer) at which an unverified cut is forced.
pub const FORCE_TRIM_FACTOR: f64 = 2.0;

/// Sample index of the quietest 20 ms between `word`'s last frame and just
/// past `nxt`'s start (or a short tail when there is no next word).
pub fn gap_cut(audio: &[f32], word: &Word, nxt: Option<&Word>) -> usize {
    let rate = SAMPLE_RATE as f64;
    let len = audio.len() as i64;
    let lo = py_int((word.end - CUT_SLACK_S) * rate).max(0);
    let hi = match nxt {
        Some(n) => py_int((n.start + CUT_SLACK_S) * rate),
        None => py_int((word.end + CUT_TAIL_S) * rate),
    }
    .min(len);
    let n = (hi - lo).div_euclid(CUT_WINDOW as i64);
    if n < 1 {
        return py_int(word.end * rate).max(0).min(len) as usize;
    }
    let lo = lo as usize;
    let mut sq = [0.0f32; CUT_WINDOW];
    let mut best = (0, f32::INFINITY);
    let windows = audio[lo..lo + n as usize * CUT_WINDOW]
        .as_chunks::<CUT_WINDOW>()
        .0;
    for (i, frame) in windows.iter().enumerate() {
        for (s, &x) in sq.iter_mut().zip(frame) {
            *s = x * x;
        }
        let energy = mean(&sq);
        // np.argmin: first minimum; a NaN wins at once.
        if energy.is_nan() {
            best = (i, energy);
            break;
        }
        if energy < best.1 {
            best = (i, energy);
        }
    }
    lo + best.0 * CUT_WINDOW + CUT_WINDOW / 2
}

/// Committed-word indices to cut after, best first: the last sentence end,
/// then the latest words (a later cut frees more buffer).
pub fn candidate_indices<S: AsRef<str>>(texts: &[S], sentence_end: &[&str]) -> Vec<usize> {
    let mut order = Vec::new();
    if let Some(i) = texts.iter().rposition(|t| {
        let t = pycompat::rstrip(t.as_ref());
        sentence_end.iter().any(|end| t.ends_with(end))
    }) {
        order.push(i);
    }
    for i in (0..texts.len()).rev() {
        if !order.contains(&i) {
            order.push(i);
        }
        if order.len() >= MAX_CANDIDATES {
            break;
        }
    }
    order
}

/// True if the decoder hears `left_word` last before `cut` and
/// `right_word` (if any) first after it. `decode(lo, hi)` decodes the
/// audio slice `[lo, hi)` (Python slice semantics: `hi` may pass the end).
pub fn verify_cut<E>(
    decode: &mut dyn FnMut(usize, usize) -> Result<Vec<Word>, E>,
    cut: usize,
    left_word: &str,
    right_word: Option<&str>,
    normalize: &mut dyn FnMut(&str) -> Result<String, E>,
) -> Result<bool, E> {
    let span = (VERIFY_WINDOW_S * SAMPLE_RATE as f64) as usize;
    let left = decode(cut.saturating_sub(span), cut)?;
    match left.last() {
        Some(w) if normalize(&w.text)? == left_word => {}
        _ => return Ok(false),
    }
    let right = decode(cut, cut + span)?;
    let first = match right.first() {
        Some(w) => Some(normalize(&w.text)?),
        None => None,
    };
    Ok(match right_word {
        // Nothing expected yet: the kept audio must not re-say the last word.
        None => first.as_deref() != Some(left_word),
        Some(want) => first.as_deref() == Some(want),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_lands_in_the_quiet_gap() {
        let mut audio = vec![0.5f32; SAMPLE_RATE];
        audio[8160..8480].fill(0.0); // window 7 from lo = 5920
        let w = Word::new(" a", 0.0, 0.45, 1.0);
        let n = Word::new(" b", 0.55, 0.9, 1.0);
        assert_eq!(gap_cut(&audio, &w, Some(&n)), 8320);
        // No room: falls back to the word end, clamped to the audio.
        let tiny = [0.0f32; 100];
        assert_eq!(gap_cut(&tiny, &Word::new(" x", 0.0, 1.0, 1.0), None), 100);
    }

    #[test]
    fn candidates_prefer_the_last_sentence_end() {
        let texts = [" a.", " b", " c", " d"];
        assert_eq!(candidate_indices(&texts, &[".", "!", "?"]), vec![0, 3, 2]);
        assert_eq!(candidate_indices(&[" a"], &["."]), vec![0]);
        assert!(candidate_indices::<&str>(&[], &["."]).is_empty());
    }

    #[test]
    fn verify_checks_both_sides() {
        let mut norm = |s: &str| Ok::<_, ()>(s.trim().to_string());
        let mut dec = |lo: usize, _hi: usize| {
            Ok(vec![Word::new(
                if lo == 0 { " left" } else { " right" },
                0.0,
                0.1,
                1.0,
            )])
        };
        assert_eq!(
            verify_cut(&mut dec, 100, "left", Some("right"), &mut norm),
            Ok(true)
        );
        assert_eq!(
            verify_cut(&mut dec, 100, "left", Some("other"), &mut norm),
            Ok(false)
        );
        assert_eq!(verify_cut(&mut dec, 100, "left", None, &mut norm), Ok(true));
        assert_eq!(
            verify_cut(&mut dec, 100, "nope", None, &mut norm),
            Ok(false)
        );
    }
}
