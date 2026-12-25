//! Bounding decode cost: cutting committed audio out of the buffer.
//! See `trimcut` for why cuts are decoder-verified.

use std::sync::Arc;

use super::host::{Executor, Handle, Host};
use super::hypothesis::{end_in, texts};
use super::text::{aligned_end, normalize};
use super::{
    FINAL_DECODE_TIMEOUT_S, SENTENCE_END, Session, TRIM_CONTEXT_SAMPLES, TRIM_RETRY_SAMPLES, join,
};
use crate::trimcut;
use crate::word::{SAMPLE_RATE, Word};

impl<H: Host, E: Executor<Err = H::Err>> Session<H, E> {
    /// `words` is the hypothesis just applied; `committed` is its agreed
    /// prefix (same letters; the word count may differ, see
    /// `committed_end`).
    pub(super) fn maybe_trim(&mut self, words: &[Word]) -> Result<(), H::Err> {
        if self.buffer_len() <= self.max_buffer || self.u.committed.is_empty() {
            return Ok(());
        }
        if self.buffer_len() < self.u.trim_retry_len {
            return Ok(());
        }
        self.materialize();
        match self.pick_cut(words)? {
            None => self.u.trim_retry_len = self.buffer_len() + TRIM_RETRY_SAMPLES,
            Some((idx, cut)) => self.apply_trim(idx, cut),
        }
        Ok(())
    }

    /// The hypothesis word after committed word `i`.
    fn next_word<'w>(&self, i: usize, words: &'w [Word]) -> Option<&'w Word> {
        words.get(end_in(&self.u.committed[..=i], words))
    }

    /// (committed index, cut sample) of the best usable cut, or None.
    fn pick_cut(&mut self, words: &[Word]) -> Result<Option<(usize, usize)>, H::Err> {
        let texts: Vec<&str> = self.u.committed.iter().map(|w| w.text.as_str()).collect();
        let mut cuts = Vec::new();
        for i in trimcut::candidate_indices(&texts, &SENTENCE_END) {
            let next = self.next_word(i, words);
            let cut = trimcut::gap_cut(&self.u.buffer, &self.u.committed[i], next);
            if cut > 0 {
                cuts.push((i, cut));
            }
        }
        if cuts.is_empty() || !self.verify_trims {
            return Ok(cuts.first().copied());
        }
        for &(i, cut) in &cuts {
            if self.cut_verified(cut, i, words)? {
                return Ok(Some((i, cut)));
            }
        }
        let forced =
            self.buffer_len() as f64 >= self.max_buffer as f64 * trimcut::FORCE_TRIM_FACTOR;
        Ok(forced.then(|| cuts[0]))
    }

    fn cut_verified(&mut self, cut: usize, i: usize, words: &[Word]) -> Result<bool, H::Err> {
        let left = normalize(&self.u.committed[i].text);
        let right = self.next_word(i, words).map(|w| normalize(&w.text));
        // Looked up at submit time, as Python's pool.submit(transcriber...).
        let decoder = self.shared.decoder();
        let buffer = std::mem::take(&mut self.u.buffer);
        let pool = &mut self.pool;
        // On the decode thread: models must not run concurrently.
        let mut decode = |a: usize, b: usize| -> Result<Vec<Word>, String> {
            let chunk = buffer[a.min(buffer.len())..b.min(buffer.len())].to_vec();
            let d = Arc::clone(&decoder);
            let job = Box::new(move || d.transcribe_plain(&chunk, true));
            match pool.submit(job) {
                Ok(mut h) => h.result(FINAL_DECODE_TIMEOUT_S),
                Err(e) => Err(E::describe(&e)),
            }
        };
        let mut norm = |s: &str| -> Result<String, String> { Ok(normalize(s)) };
        let verdict = trimcut::verify_cut(&mut decode, cut, &left, right.as_deref(), &mut norm);
        self.u.buffer = buffer;
        match verdict {
            Ok(ok) => Ok(ok),
            Err(e) => {
                // A failed check only postpones the trim.
                self.error(&format!("trim check decode failed: {e}"))?;
                Ok(false)
            }
        }
    }

    fn apply_trim(&mut self, idx: usize, cut: usize) {
        let mut kept = self.u.buffer.split_off(cut);
        std::mem::swap(&mut kept, &mut self.u.buffer); // `kept`: audio before the cut
        self.u.materialized = self.u.buffer.len();
        // The trimmed audio before the cut becomes decode context: the word
        // after the cut is heard with its left context (decoded alone at a
        // buffer start the model can miss it). The cut is verified to lie
        // between words, so the join silence only lengthens a real pause.
        let keep = self.audio_context.min(TRIM_CONTEXT_SAMPLES);
        self.u.prefix = (keep > 0).then(|| kept[cut.saturating_sub(keep as usize)..].to_vec());
        self.u.prefix_is_trim = self.u.prefix.is_some();
        self.u.decoded_len = (self.u.decoded_len - cut as i64).max(0);
        self.u.trim_retry_len = 0;
        let offset = cut as f64 / SAMPLE_RATE as f64;
        // Correcting mode renders trimmed words from their raw text, so the
        // full utterance stays reconstructible after the audio is cut.
        let rest = self.u.committed.split_off(idx + 1);
        let trimmed = std::mem::replace(
            &mut self.u.committed,
            rest.into_iter()
                .map(|w| Word::new(w.text, w.start - offset, w.end - offset, w.prob))
                .collect(),
        );
        self.u.trimmed_raw.push_str(&join(&trimmed));
        // prev_norm must stay index-aligned with what the *next* decode of
        // the trimmed buffer will produce: the trimmed words vanish from it
        // (as many hypothesis words as spell them, see `committed_end`).
        let norm = self.u.prev_norm.iter().map(String::as_str);
        let n = aligned_end(texts(&trimmed), norm).min(self.u.prev_norm.len());
        self.u.prev_norm.drain(..n);
        let last = normalize(&trimmed[trimmed.len() - 1].text);
        let expected = self.u.prev_norm.first();
        self.u.trim_dup = (Some(&last) != expected).then_some(last);
    }
}
