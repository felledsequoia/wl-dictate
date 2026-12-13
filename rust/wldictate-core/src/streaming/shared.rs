//! State shared between the session thread and decode jobs.

use std::sync::{Arc, Mutex, MutexGuard};

use super::host::{DecodeResult, Decoder, Timer};
use super::text::{ends_sentence, normalize};
use super::{CONTEXT_JOIN_SAMPLES, TRIM_DUP_S};
use crate::word::{SAMPLE_RATE, Word};

/// (utterance id, context ends a sentence?) from the latest decode.
pub type Verdict = Option<(u64, Option<bool>)>;

/// What one decode job needs, captured at submit time.
pub(super) struct DecodeJob {
    pub audio: Vec<f32>,
    pub final_: bool,
    pub prompt: Option<String>,
    pub prefix: Option<Vec<f32>>,
    pub utt_id: u64,
    pub set_verdict: bool,
    pub dup: Option<String>,
}

pub struct Shared {
    /// Read when a job *runs* (Python looked up `self._transcriber` then).
    decoder: Mutex<Arc<dyn Decoder>>,
    timer: Arc<dyn Timer>,
    verdict: Mutex<Verdict>,
    last_decode_duration: Mutex<f64>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    pub fn new(decoder: Arc<dyn Decoder>, timer: Arc<dyn Timer>) -> Self {
        Self {
            decoder: Mutex::new(decoder),
            timer,
            verdict: Mutex::new(None),
            last_decode_duration: Mutex::new(0.0),
        }
    }

    pub fn decoder(&self) -> Arc<dyn Decoder> {
        lock(&self.decoder).clone()
    }
    pub fn set_decoder(&self, d: Arc<dyn Decoder>) {
        *lock(&self.decoder) = d;
    }
    pub fn verdict(&self) -> Verdict {
        *lock(&self.verdict)
    }
    pub fn set_verdict(&self, v: Verdict) {
        *lock(&self.verdict) = v;
    }
    pub fn last_decode_duration(&self) -> f64 {
        *lock(&self.last_decode_duration)
    }

    /// The job body (`_submit_timed.run`): decode, recording its
    /// wall-clock duration even when it fails.
    pub(super) fn run(&self, job: DecodeJob) -> DecodeResult {
        let t0 = self.timer.monotonic()?;
        let out = self.decode(job);
        let t1 = self.timer.monotonic()?; // an error here replaces `out`, as in Python
        *lock(&self.last_decode_duration) = t1 - t0;
        out
    }

    fn decode(&self, job: DecodeJob) -> DecodeResult {
        let decoder = self.decoder();
        let prompt = job.prompt.as_deref();
        let Some(mut joined) = job.prefix else {
            return decoder.transcribe(&job.audio, job.final_, prompt);
        };
        joined.resize(joined.len() + CONTEXT_JOIN_SAMPLES, 0.0);
        joined.extend_from_slice(&job.audio);
        let words = decoder.transcribe(&joined, job.final_, prompt)?;
        let offset = joined.len() - job.audio.len();
        Ok(self.split_context(
            words,
            job.utt_id,
            offset,
            job.set_verdict,
            job.dup.as_deref(),
        ))
    }

    /// Drop the prepended context words; record whether they end a
    /// sentence (decides a held full stop). Runs on the decode thread; the
    /// job's completion publishes the verdict to the session.
    pub fn split_context(
        &self,
        words: Vec<Word>,
        utt_id: u64,
        offset_samples: usize,
        set_verdict: bool,
        dup: Option<&str>,
    ) -> Vec<Word> {
        let offset = offset_samples as f64 / SAMPLE_RATE as f64;
        // Split on word END: Whisper stretches a word's start back into the
        // preceding silence, so a midpoint/start test drops the first new
        // word. A context word cannot end past the join silence.
        let boundary = offset - CONTEXT_JOIN_SAMPLES as f64 / SAMPLE_RATE as f64 / 2.0;
        let verdict = words
            .iter()
            .rfind(|w| w.end <= boundary)
            .map(|w| ends_sentence(&w.text));
        if set_verdict {
            self.set_verdict(Some((utt_id, verdict)));
        }
        let mut out: Vec<Word> = words
            .into_iter()
            .filter(|w| w.end > boundary)
            .map(|w| Word::new(w.text, w.start - offset, w.end - offset, w.prob))
            .collect();
        // Trim context ends right at a word (no trailing silence), and TDT
        // may stamp that word late, inside the join: it then survives the
        // split. `dup` is that last trimmed word (None when the next word
        // is the same word, a genuine repeat).
        if let (Some(d), Some(first)) = (dup.filter(|d| !d.is_empty()), out.first())
            && normalize(&first.text) == d
            && first.start < TRIM_DUP_S
        {
            out.remove(0);
        }
        out
    }
}
