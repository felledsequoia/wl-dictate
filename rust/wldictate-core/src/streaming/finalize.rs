//! Finalization, teardown and decoder prompt context.

use super::host::{Executor, Handle, Host};
use super::text::{held_stop_start, tail_chars};
use super::{FINAL_DECODE_TIMEOUT_S, PROMPT_TAIL_CHARS, Session};
use crate::pycompat::strip;
use crate::word::Word;

impl<H: Host, E: Executor<Err = H::Err>> Session<H, E> {
    /// End the current utterance: final decode, commit everything.
    ///
    /// In correcting mode, returns the utterance's final emitted text
    /// (including trailer) when it was synced to the screen. None in commit
    /// mode and whenever the screen state is unknown or nothing was typed.
    pub fn finalize(&mut self) -> Result<Option<String>, H::Err> {
        if !self.in_utterance {
            return Ok(None);
        }
        self.in_utterance = false;
        self.drain_inflight(true)?;
        if self.buffer_len() < self.min_speech && self.u.committed.is_empty() {
            self.speculative = None;
            self.reset_utterance_state()?;
            return Ok(None);
        }
        let words = match self.final_words() {
            Ok(words) => words,
            Err(e) => return self.final_failed(&e),
        };
        self.update_lead()?;
        if self.audio_context > 0 {
            self.materialize();
            let n = self.u.buffer.len();
            let keep = (self.audio_context as usize).min(n);
            self.ctx_audio = Some(self.u.buffer[n - keep..].to_vec());
            self.ctx_end_t = self.host.clock()?;
        }
        let final_text = if self.correcting {
            self.finalize_correcting(&words)?
        } else {
            self.finalize_commit(&words)?;
            None
        };
        self.reset_utterance_state()?;
        Ok(final_text)
    }

    /// Prefer the speculative final decode: it was started at the "maybe
    /// ended" silence point and covers all speech (the tail added since is
    /// silence by construction; speech would have cancelled it). Else a
    /// fresh final decode. Err: the failure text.
    fn final_words(&mut self) -> Result<Vec<Word>, String> {
        if let Some((mut handle, id)) = self.speculative.take()
            && id == self.utterance_id
            && let Ok(words) = handle.result(FINAL_DECODE_TIMEOUT_S)
        {
            return Ok(words);
        } // fall through to a fresh final decode
        self.materialize();
        let audio = self.u.buffer.clone();
        match self.submit_timed(audio, true) {
            Ok(mut handle) => handle.result(FINAL_DECODE_TIMEOUT_S),
            Err(e) => Err(E::describe(&e)),
        }
    }

    fn final_failed(&mut self, e: &str) -> Result<Option<String>, H::Err> {
        self.error(&format!("final decode failed: {e}"))?;
        if self.correcting && !self.u.last_raw.is_empty() {
            // Tentative text is on screen; never delete the user's words.
            // Advance formatter state to match what's stranded there so the
            // next utterance's spacing is computed correctly.
            let raw = self.u.last_raw.clone();
            self.host.fmt_format_delta(&raw)?;
            self.host.fmt_end_utterance()?;
        }
        self.reset_utterance_state()?;
        Ok(None)
    }

    fn finalize_commit(&mut self, words: &[Word]) -> Result<(), H::Err> {
        let late = self.take_late_punct(words);
        let tail = words.get(self.committed_end(words)..).unwrap_or_default();
        if !late.is_empty() || !tail.is_empty() {
            self.commit_words(&late, tail)?;
        } else {
            self.u.stop_held = false; // the final decode has no stop there
        }
        if self.u.stop_held {
            self.pending_period = true;
            self.pending_since = self.host.clock()?;
            self.host.fmt_set_lead("")?;
        }
        let committed = self.u.committed_text.clone();
        self.remember(&committed);
        let trailer = self.host.fmt_end_utterance()?;
        if !trailer.is_empty() && !self.host.emit(&trailer)? {
            self.error("emitter failed to type utterance trailer")?;
        }
        Ok(())
    }

    /// Replace the tentative tail with the final decode + trailer. Returns
    /// the synced final text, or None when the screen wasn't (or couldn't
    /// be) updated; callers must not build on unknown screen state.
    fn finalize_correcting(&mut self, words: &[Word]) -> Result<Option<String>, H::Err> {
        // Settled mode shows the committed words: give the last its stop.
        self.take_late_punct(words);
        let mut raw = self.screen_raw(words);
        let mut held = false;
        if self.hold_period_s > 0.0
            && let Some(i) = held_stop_start(&raw).filter(|&i| !strip(&raw[..i]).is_empty())
        {
            raw.truncate(i);
            held = true;
        }
        self.remember(&raw);
        // The one state-mutating format of this utterance (peek never mutates).
        let text = if strip(&raw).is_empty() {
            String::new()
        } else {
            self.host.fmt_format_delta(&raw)?
        };
        if !text.is_empty() {
            // format_delta consumed any held full stop (as a lead or not);
            // this utterance's own trailing stop is now the held one.
            self.pending_period = held;
            self.pending_since = self.host.clock()?;
            self.host.fmt_set_lead("")?;
        }
        let mut synced = false;
        let full = text.clone() + &self.host.fmt_end_utterance()?;
        if self.u.render_ok {
            synced = self.host.sync(&full)?;
            if !synced {
                self.error("emitter failed to sync final text")?;
            }
        }
        if !text.is_empty() {
            self.host.on_commit(&full)?;
        }
        Ok((!text.is_empty() && synced).then_some(full))
    }

    /// Session teardown; finalizes any in-flight utterance first.
    pub fn stop(&mut self) -> Result<(), H::Err> {
        self.finalize()?;
        if self.pending_period {
            self.flush_pending_period()?; // dictation ended: the stop is real
        }
        self.pool.shutdown()
    }

    /// Append a finalized utterance's raw text to the session context.
    fn remember(&mut self, raw: &str) {
        if !strip(raw).is_empty() {
            self.prev_context = self.session_context.clone();
            let joined = self.session_context.clone() + raw;
            self.session_context = tail_chars(&joined, PROMPT_TAIL_CHARS).to_string();
        }
    }

    pub(super) fn prompt_tail(&self) -> Option<String> {
        if self.u.prefix_is_trim {
            // The prefix holds the latest committed words: keep them out of
            // the prompt too (prompt text overlapping the audio misleads).
            let tail = tail_chars(strip(&self.session_context), PROMPT_TAIL_CHARS);
            return (!tail.is_empty()).then(|| tail.to_string());
        }
        // With context audio prepended, the last utterance's text is in the
        // audio itself: prompt only with what came before it.
        let context = if self.u.prefix.is_none() {
            &self.session_context
        } else {
            &self.prev_context
        };
        let joined = format!("{context}{}", self.u.committed_text);
        let tail = strip(&joined);
        (!tail.is_empty()).then(|| tail_chars(tail, PROMPT_TAIL_CHARS).to_string())
    }
}
