//! Utterance lifecycle and periodic work: start, feed, tick, speculate.

use super::host::{Executor, Host};
use super::shared::DecodeJob;
use super::{CONTEXT_GAP_S, Session};

impl<H: Host, E: Executor<Err = H::Err>> Session<H, E> {
    /// Begin an utterance; `carry` marks a seamless long-speech rollover
    /// (the emitter keeps accumulating the previous region).
    pub fn start_utterance(&mut self, carry: bool) -> Result<(), H::Err> {
        self.utterance_id += 1;
        self.in_utterance = true;
        self.reset_utterance_state()?;
        if let Some(ctx) = &self.ctx_audio
            && self.host.clock()? - self.ctx_end_t <= CONTEXT_GAP_S
        {
            self.u.prefix = Some(ctx.clone());
        }
        self.host.fmt_on_utterance_start()?;
        if self.correcting {
            self.host.begin_utterance(carry)?;
        }
        Ok(())
    }

    /// True while frames are accepted (`feed` ignores them otherwise).
    pub fn accepts_audio(&self) -> bool {
        self.in_utterance
    }

    /// Append one frame (call only while `accepts_audio`).
    pub fn feed_frame(&mut self, frame: &[f32]) {
        self.u.buffer.extend_from_slice(frame);
    }

    fn effective_interval(&self) -> f64 {
        let Some(floor) = self.min_interval else {
            return self.interval;
        };
        // Track the model's real speed: 1.5x decode time, floored and capped
        // (Python min/max argument order kept for ties).
        let paced = self.shared.last_decode_duration() * 1.5;
        let m = if paced > floor { paced } else { floor };
        if m < self.interval { m } else { self.interval }
    }

    pub fn tick(&mut self) -> Result<(), H::Err> {
        self.drain_inflight(false)?;
        if self.pending_period
            && !self.in_utterance
            && self.host.clock()? - self.pending_since >= self.hold_period_s
        {
            self.flush_pending_period()?; // the pause held: a real sentence end
        }
        if !(self.in_utterance && self.streaming_enabled)
            || self.inflight.is_some() // decode in flight: skip (backpressure)
            || self.speculative.is_some() // final decode already speculating
            || self.buffer_len() < self.min_speech
        {
            return Ok(());
        }
        let now = self.host.clock()?;
        // First-paint fast path: the first decode of an utterance fires the
        // moment min_speech is buffered, skipping the cadence interval and
        // the min_new_audio gate. Subsequent decodes keep the normal pacing.
        if self.u.first_decode_done
            && (now - self.u.last_decode_t < self.effective_interval()
                || self.buffer_len() - self.u.decoded_len < self.min_new)
        {
            return Ok(());
        }
        self.materialize();
        let audio = self.u.buffer.clone();
        self.u.decoded_len = audio.len() as i64;
        self.u.last_decode_t = now;
        self.u.first_decode_done = true;
        let handle = self.submit_timed(audio, false)?;
        self.inflight = Some((handle, self.utterance_id));
        Ok(())
    }

    /// Submit a decode, recording its wall-clock duration for adaptivity.
    pub(super) fn submit_timed(
        &mut self,
        audio: Vec<f32>,
        final_: bool,
    ) -> Result<E::Handle, H::Err> {
        let job = DecodeJob {
            audio,
            final_,
            prompt: self.prompt_tail(),
            prefix: self.u.prefix.clone(),
            set_verdict: !self.u.prefix_is_trim, // captured: a trim may follow
            dup: if self.u.prefix_is_trim {
                self.u.trim_dup.clone()
            } else {
                None
            },
            utt_id: self.utterance_id,
        };
        let shared = self.shared.clone();
        self.pool.submit(Box::new(move || shared.run(job)))
    }

    /// Start the final decode early (gate says the utterance probably
    /// ended). If the silence holds, `finalize` uses this result and the
    /// pause-to-final-text latency collapses to ~zero; if speech resumes
    /// the gate cancels it and only some GPU time was wasted.
    pub fn speculate_final(&mut self) -> Result<(), H::Err> {
        if !self.in_utterance || self.speculative.is_some() {
            return Ok(());
        }
        if self.buffer_len() < self.min_speech && self.u.committed.is_empty() {
            return Ok(());
        }
        self.drain_inflight(false)?;
        self.u.first_decode_done = true; // a decode is running: no fast path
        self.materialize();
        let handle = self.submit_timed(self.u.buffer.clone(), true)?;
        self.speculative = Some((handle, self.utterance_id));
        Ok(())
    }

    /// Speech resumed: the speculative final no longer covers the audio.
    pub fn cancel_speculation(&mut self) {
        self.speculative = None;
    }

    /// Re-render a held full stop in front of this utterance unless the
    /// in-context decode says the previous text continues.
    pub(super) fn update_lead(&mut self) -> Result<(), H::Err> {
        if !self.pending_period {
            return self.host.fmt_set_lead("");
        }
        let verdict = match self.shared.verdict() {
            Some((id, v)) if id == self.utterance_id => v,
            _ => None,
        };
        self.host
            .fmt_set_lead(if verdict == Some(false) { "" } else { "." })
    }

    pub(super) fn flush_pending_period(&mut self) -> Result<(), H::Err> {
        self.pending_period = false;
        self.host.fmt_set_lead("")?;
        let text = self.host.fmt_terminal(".")?;
        if !text.is_empty() && !self.host.emit(&text)? {
            self.error("emitter failed to type held full stop")?;
        }
        Ok(())
    }

    /// Drop a held full stop: its utterance was rewritten (a spoken stop
    /// phrase erased from the screen), so it must never be typed.
    pub fn discard_pending_period(&mut self) {
        self.pending_period = false;
    }
}
