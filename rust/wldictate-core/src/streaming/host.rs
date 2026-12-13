//! What a streaming session needs from the outside world.
//!
//! [`Host`] is everything called on the session's own thread (clock,
//! formatter, emitter, callbacks); [`Executor`] runs decode jobs on one
//! background thread; [`Decoder`] and [`Timer`] are used *inside* those
//! jobs. Every call can fail with the host's error type, which the session
//! propagates exactly where the Python version let an exception escape.

use crate::word::Word;

/// A decode job's outcome: the words, or the error text (Python `str(e)`;
/// "" for a timeout or a cancelled job).
pub type DecodeResult = Result<Vec<Word>, String>;

/// One decode job, run on the decode thread.
pub type Job = Box<dyn FnOnce() -> DecodeResult + Send>;

/// The speech model, called on the decode thread.
pub trait Decoder: Send + Sync {
    /// `transcribe(audio, final=final_, prompt=prompt)`.
    fn transcribe(&self, audio: &[f32], final_: bool, prompt: Option<&str>) -> DecodeResult;
    /// `transcribe(audio, final=final_)`: the trim check passes no prompt.
    fn transcribe_plain(&self, audio: &[f32], final_: bool) -> DecodeResult {
        self.transcribe(audio, final_, None)
    }
}

/// Wall clock for decode durations (Python `time.monotonic`), read on the
/// decode thread. An error fails the decode job.
pub trait Timer: Send + Sync {
    fn monotonic(&self) -> Result<f64, String>;
}

/// A submitted job (Python `concurrent.futures.Future`). Dropping a handle
/// never cancels its job.
pub trait Handle {
    type Err;
    /// Non-blocking: has the job finished?
    fn done(&mut self) -> Result<bool, Self::Err>;
    /// Wait up to `timeout` seconds. Every failure (job error, timeout,
    /// cancellation, a broken pool) comes back as text: the session
    /// catches all of them, as the Python did.
    fn result(&mut self, timeout: f64) -> DecodeResult;
}

/// Single-worker job pool (Python `ThreadPoolExecutor(max_workers=1)`).
pub trait Executor {
    type Err;
    type Handle: Handle<Err = Self::Err>;
    fn submit(&mut self, job: Job) -> Result<Self::Handle, Self::Err>;
    /// Cancel queued jobs, wait for the running one.
    fn shutdown(&mut self) -> Result<(), Self::Err>;
    /// Python `str(e)` of a submit error (for "final decode failed: ...").
    fn describe(err: &Self::Err) -> String;
}

/// Calls on the session thread: clock, `TextFormatter`, emitter, callbacks.
pub trait Host {
    type Err;
    fn clock(&mut self) -> Result<f64, Self::Err>;

    fn fmt_on_utterance_start(&mut self) -> Result<(), Self::Err>;
    fn fmt_set_lead(&mut self, lead: &str) -> Result<(), Self::Err>;
    fn fmt_terminal(&mut self, punct: &str) -> Result<String, Self::Err>;
    fn fmt_format_delta(&mut self, raw: &str) -> Result<String, Self::Err>;
    fn fmt_peek(&mut self, raw: &str) -> Result<String, Self::Err>;
    fn fmt_end_utterance(&mut self) -> Result<String, Self::Err>;

    fn emit(&mut self, text: &str) -> Result<bool, Self::Err>;
    fn sync(&mut self, text: &str) -> Result<bool, Self::Err>;
    /// The emitter's `begin_utterance(carry)`, when it has one.
    fn begin_utterance(&mut self, carry: bool) -> Result<(), Self::Err>;
    /// The emitter's `publish(text)`; `Ok(false)` when it has none.
    fn publish(&mut self, text: &str) -> Result<bool, Self::Err>;

    /// `on_commit(text)`, when set.
    fn on_commit(&mut self, text: &str) -> Result<(), Self::Err>;
    /// `on_error(msg)`, when set.
    fn on_error(&mut self, msg: &str) -> Result<(), Self::Err>;
}
