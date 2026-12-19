//! Applying decode results: agreement, commit, live render.

use super::host::{Executor, Handle, Host};
use super::text::normalize;
use super::{FINAL_DECODE_TIMEOUT_S, Session, join};
use crate::pycompat::strip;
use crate::word::Word;

impl<H: Host, E: Executor<Err = H::Err>> Session<H, E> {
    pub(super) fn drain_inflight(&mut self, block: bool) -> Result<(), H::Err> {
        let Some((handle, _)) = self.inflight.as_mut() else {
            return Ok(());
        };
        if !block && !handle.done()? {
            return Ok(());
        }
        let Some((mut handle, utt_id)) = self.inflight.take() else {
            return Ok(());
        };
        let words = match handle.result(FINAL_DECODE_TIMEOUT_S) {
            Ok(words) => words,
            Err(e) => return self.error(&format!("decode failed: {e}")),
        };
        if utt_id != self.utterance_id || !self.in_utterance {
            return Ok(()); // stale result from a previous utterance
        }
        self.update_lead()?;
        self.apply_hypothesis(words)
    }

    fn apply_hypothesis(&mut self, words: Vec<Word>) -> Result<(), H::Err> {
        let norm_new: Vec<String> = words.iter().map(|w| normalize(&w.text)).collect();
        // Longest common prefix with the previous hypothesis (LocalAgreement-2).
        let agree = self
            .u
            .prev_norm
            .iter()
            .zip(&norm_new)
            .take_while(|(a, b)| a == b && !a.is_empty())
            .count();
        let done = self.u.committed.len();
        if agree > done {
            let fresh = &words[done..agree];
            if self.correcting {
                // Bookkeeping only (prompt context); rendering happens below.
                self.u.committed_text.push_str(&join(fresh));
            } else {
                self.commit_words(fresh)?;
            }
            if self.settled {
                // Agreed words stay as first agreed; only new ones join.
                self.u.committed.extend_from_slice(fresh);
            } else {
                self.u.committed = words[..agree].to_vec();
            }
        }
        self.u.prev_norm = norm_new;
        if self.correcting {
            let shown = self.gate_tail(&words, agree);
            self.render(&words[..shown])?;
        }
        self.maybe_trim(&words)
    }

    /// Length of `words` without trailing low-confidence words that no
    /// second decode has confirmed yet (index >= the agreed prefix). Only
    /// a contiguous tail is trimmed; the final decode renders everything.
    fn gate_tail(&self, words: &[Word], agree: usize) -> usize {
        if self.tail_confidence_min <= 0.0 {
            return words.len();
        }
        let stable = agree.max(self.u.committed.len());
        let mut end = words.len();
        while end > stable && words[end - 1].prob < self.tail_confidence_min {
            end -= 1;
        }
        end
    }

    /// Correcting mode: sync the screen to the full current hypothesis.
    fn render(&mut self, words: &[Word]) -> Result<(), H::Err> {
        if !self.u.render_ok {
            return Ok(());
        }
        let raw = self.screen_raw(words);
        self.u.last_raw = raw.clone();
        let desired = if strip(&raw).is_empty() {
            String::new()
        } else {
            self.host.fmt_peek(&raw)?
        };
        // Latest-wins async render when the emitter has `publish`: never
        // blocks the session loop; failures freeze the emitter and the
        // finalize-time sync (a barrier) still observes them.
        if self.host.publish(&desired)? {
            return Ok(());
        }
        if !self.host.sync(&desired)? {
            self.u.render_ok = false;
            self.error("emitter failed to sync tentative text")?;
        }
        Ok(())
    }

    /// The utterance's raw text for the screen. Settled mode keeps the
    /// agreed words as they were first agreed, even when a later decode
    /// revises them; only words past the agreed prefix come from `words`.
    pub(super) fn screen_raw(&self, words: &[Word]) -> String {
        if !self.settled {
            return format!("{}{}", self.u.trimmed_raw, join(words));
        }
        let done = self.u.committed.len();
        let tail = words.get(done..).unwrap_or_default();
        format!(
            "{}{}{}",
            self.u.trimmed_raw,
            join(&self.u.committed),
            join(tail)
        )
    }

    pub(super) fn commit_words(&mut self, words: &[Word]) -> Result<(), H::Err> {
        let raw = join(words);
        self.u.committed_text.push_str(&raw);
        let text = self.host.fmt_format_delta(&raw)?;
        if text.is_empty() {
            return Ok(());
        }
        if !self.host.emit(&text)? {
            self.error("emitter failed to type committed text")?;
        }
        self.host.on_commit(&text)
    }
}
