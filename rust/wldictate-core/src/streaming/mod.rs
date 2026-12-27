//! Realtime streaming transcription engine (LocalAgreement-2), ported
//! from `wldictate/streaming.py`. See that module's docstring (kept on the
//! Python shim) for the design; comments here explain the non-obvious.
//!
//! The session is generic over its [`Host`] (formatter, emitter, clock,
//! callbacks) and [`Executor`] (the single decode thread), so the same
//! logic runs under PyO3 now and in the Rust binary later.

mod casefold_table;
mod executor;
mod finalize;
mod host;
mod hypothesis;
mod lifecycle;
mod shared;
mod text;
mod trim;

use std::sync::Arc;

pub use executor::{ThreadExecutor, ThreadHandle};
pub use host::{DecodeResult, Decoder, Executor, Handle, Host, Job, Timer};
pub use shared::Shared;
pub use text::{casefold, normalize};

use crate::word::{SAMPLE_RATE, Word};

pub const SENTENCE_END: [&str; 3] = [".", "!", "?"];
const SENTENCE_END_CHARS: [char; 3] = ['.', '!', '?'];
const PROMPT_TAIL_CHARS: usize = 200;
/// Previous-utterance audio is decoding context only if the pause before
/// the new utterance is at most this long; a longer pause is a fresh thought.
const CONTEXT_GAP_S: f64 = 8.0;
/// Silence placed between the context audio and the new utterance.
const CONTEXT_JOIN_SAMPLES: usize = (0.3 * SAMPLE_RATE as f64) as usize;
/// Budget for one final decode. The decode window is bounded by
/// streaming.max_buffer_s (≤ 30 s of audio); a machine that can't decode
/// that in 10 s can't run this pipeline in real time anyway; waiting longer
/// would only wedge finalize(). The worker derives its session-thread join
/// timeout from it: finalize() can wait for at most TWO of these
/// back-to-back (a timed-out speculative decode followed by a fresh one).
pub const FINAL_DECODE_TIMEOUT_S: f64 = 10.0;
/// After a failed verified-trim attempt, wait for this much new audio.
const TRIM_RETRY_SAMPLES: i64 = SAMPLE_RATE as i64;
/// Trimmed audio kept as decode context (capped by audio_context_s).
const TRIM_CONTEXT_SAMPLES: i64 = 4 * SAMPLE_RATE as i64;
/// A last-trimmed-word echo must start before this (buffer seconds).
const TRIM_DUP_S: f64 = 0.3;

/// `StreamingSession` keyword arguments.
#[derive(Debug, Clone)]
pub struct Options {
    pub infer_interval_s: f64,
    pub min_infer_interval_s: Option<f64>,
    pub min_new_audio_s: f64,
    pub max_buffer_s: f64,
    pub min_speech_s: f64,
    pub streaming_enabled: bool,
    pub correcting: bool,
    /// Correcting mode only: words two decodes agreed on are never
    /// rewritten; only the unconfirmed tail fixes itself
    /// (`typing.mode = "settled"`).
    pub settled: bool,
    pub tail_confidence_min: f64,
    pub verify_trims: bool,
    pub audio_context_s: f64,
    pub hold_period_s: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            infer_interval_s: 0.5,
            min_infer_interval_s: None,
            min_new_audio_s: 0.3,
            max_buffer_s: 12.0,
            min_speech_s: 0.3,
            streaming_enabled: true,
            correcting: false,
            settled: false,
            tail_confidence_min: 0.3,
            verify_trims: false,
            audio_context_s: 0.0,
            hold_period_s: 0.0,
        }
    }
}

/// Python `int(seconds * SAMPLE_RATE)`.
fn samples(seconds: f64) -> i64 {
    (seconds * SAMPLE_RATE as f64) as i64
}

/// Per-utterance state (`_reset_utterance_state`).
#[derive(Default)]
struct Utterance {
    buffer: Vec<f32>,
    /// Prefix of `buffer` Python had concatenated (`_buffer`; the rest
    /// sat in `_chunks`). Only `_buffer` introspection reads it.
    materialized: usize,
    committed: Vec<Word>,
    prev_norm: Vec<String>,
    committed_text: String, // raw committed text (prompt context)
    decoded_len: i64,
    first_decode_done: bool,
    last_decode_t: f64,
    // Correcting-mode state:
    trimmed_raw: String, // raw text of committed words trimmed from buffer
    trim_retry_len: i64, // buffer length before the next trim attempt
    last_raw: String,    // raw of the last rendered hypothesis
    render_ok: bool,     // false after a sync failure: screen unknown
    /// Previous-utterance audio prepended to this utterance's decodes.
    prefix: Option<Vec<f32>>,
    /// True when the prefix is this utterance's own trimmed audio (not the
    /// previous utterance): it must not decide a held full stop.
    prefix_is_trim: bool,
    trim_dup: Option<String>, // see Shared::split_context
    /// Commit mode: the last committed word's full stop is held back (and
    /// taken off that word) until a decode with words after it confirms it.
    stop_held: bool,
}

/// One engine instance per audio session; handles many utterances.
pub struct Session<H: Host, E: Executor<Err = H::Err>> {
    pub host: H,
    pool: E,
    shared: Arc<Shared>,
    // Pause continuity: `audio_context` samples of the previous utterance
    // are prepended to each decode; `hold_period_s` holds a trailing full
    // stop until an in-context decode confirms it.
    audio_context: i64,
    hold_period_s: f64,
    ctx_audio: Option<Vec<f32>>,
    ctx_end_t: f64,
    prev_context: String, // session context before the last utterance
    pending_period: bool,
    pending_since: f64,
    interval: f64,
    // Adaptive cadence: with a floor set, the effective interval tracks
    // 1.5x the measured decode time. None = fixed interval.
    min_interval: Option<f64>,
    min_new: i64,
    max_buffer: i64,
    min_speech: i64,
    streaming_enabled: bool,
    correcting: bool,
    settled: bool,
    // Live-render confidence gate: trailing words below this probability
    // are held back until they survive a second decode. 0 disables.
    tail_confidence_min: f64,
    verify_trims: bool,
    inflight: Option<(E::Handle, u64)>,
    // Speculative final decode started at the gate's "maybe ended" signal.
    // Valid only while the silence that triggered it continues.
    speculative: Option<(E::Handle, u64)>,
    utterance_id: u64,
    in_utterance: bool,
    // Raw text of this session's finalized utterances, fed to the decoder
    // prompt so a fragment after a pause continues the running sentence.
    session_context: String,
    u: Utterance,
}

impl<H: Host, E: Executor<Err = H::Err>> Session<H, E> {
    pub fn new(
        host: H,
        pool: E,
        decoder: Arc<dyn Decoder>,
        timer: Arc<dyn Timer>,
        o: &Options,
    ) -> Result<Self, H::Err> {
        let mut s = Self {
            host,
            pool,
            shared: Arc::new(Shared::new(decoder, timer)),
            audio_context: samples(o.audio_context_s),
            hold_period_s: o.hold_period_s,
            ctx_audio: None,
            ctx_end_t: 0.0,
            prev_context: String::new(),
            pending_period: false,
            pending_since: 0.0,
            interval: o.infer_interval_s,
            min_interval: o.min_infer_interval_s,
            min_new: samples(o.min_new_audio_s),
            max_buffer: samples(o.max_buffer_s),
            min_speech: samples(o.min_speech_s),
            streaming_enabled: o.streaming_enabled,
            correcting: o.correcting,
            settled: o.correcting && o.settled,
            tail_confidence_min: o.tail_confidence_min,
            verify_trims: o.verify_trims,
            inflight: None,
            speculative: None,
            utterance_id: 0,
            in_utterance: false,
            session_context: String::new(),
            u: Utterance::default(),
        };
        s.reset_utterance_state()?;
        Ok(s)
    }

    fn reset_utterance_state(&mut self) -> Result<(), H::Err> {
        self.u = Utterance {
            render_ok: true,
            ..Utterance::default()
        };
        self.u.last_decode_t = self.host.clock()?;
        self.speculative = None;
        self.shared.set_verdict(None);
        Ok(())
    }

    /// Python `_audio()`: pending frames join the buffer.
    fn materialize(&mut self) {
        self.u.materialized = self.u.buffer.len();
    }

    fn buffer_len(&self) -> i64 {
        self.u.buffer.len() as i64
    }

    fn error(&mut self, msg: &str) -> Result<(), H::Err> {
        self.host.on_error(msg)
    }

    // ── Introspection (tests and the PyO3 shim) ─────────────────────────

    pub fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }
    pub fn inflight(&self) -> Option<&(E::Handle, u64)> {
        self.inflight.as_ref()
    }
    pub fn speculative(&self) -> Option<&(E::Handle, u64)> {
        self.speculative.as_ref()
    }
    /// Python `_buffer`: the audio concatenated so far.
    pub fn buffer(&self) -> &[f32] {
        &self.u.buffer[..self.u.materialized]
    }
    pub fn trimmed_raw(&self) -> &str {
        &self.u.trimmed_raw
    }
    pub fn pool(&mut self) -> &mut E {
        &mut self.pool
    }
}

/// `"".join(w.text for w in words)`.
fn join(words: &[Word]) -> String {
    words.iter().map(|w| w.text.as_str()).collect()
}

#[cfg(test)]
mod tests;
