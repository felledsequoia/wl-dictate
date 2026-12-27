//! Applying decode results: agreement, commit, live render.

use super::host::{Executor, Handle, Host};
use super::text::{aligned_end, late_punct, normalize, single_stop};
use super::{FINAL_DECODE_TIMEOUT_S, Session, join};
use crate::pycompat::strip;
use crate::word::Word;

/// The words' texts, for [`aligned_end`].
pub(super) fn texts(words: &[Word]) -> impl Iterator<Item = &str> {
    words.iter().map(|w| w.text.as_str())
}

/// Index in `words` just past the words of `done` (see [`aligned_end`]).
pub(super) fn end_in(done: &[Word], words: &[Word]) -> usize {
    aligned_end(texts(done), texts(words))
}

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
        let late = self.take_late_punct(&words);
        let done = self.committed_end(&words);
        let fresh = words.get(done..agree).unwrap_or_default();
        if !late.is_empty() || !fresh.is_empty() {
            if self.correcting {
                // Bookkeeping only (prompt context); rendering happens below.
                self.u.committed_text.push_str(&late);
                self.u.committed_text.push_str(&join(fresh));
            } else {
                self.commit_words(&late, fresh)?;
            }
        }
        if !fresh.is_empty() {
            if self.settled {
                // Agreed words stay as first agreed; only new ones join.
                self.u.committed.extend_from_slice(fresh);
            } else {
                self.u.committed = words[..agree].to_vec();
            }
        }
        self.unstop_last_word();
        self.u.prev_norm = norm_new;
        if self.correcting {
            let shown = self.gate_tail(&words, agree);
            self.render(&words[..shown])?;
        }
        self.maybe_trim(&words)
    }

    /// Punctuation a newer decode puts after the last committed word,
    /// which was committed without any (see [`late_punct`]). It joins that
    /// word, so it shows (settled mode) and is returned once, for the
    /// caller to type (commit mode).
    pub(super) fn take_late_punct(&mut self, words: &[Word]) -> String {
        if self.u.stop_held && self.u.committed.is_empty() {
            return ".".into(); // its word was trimmed: no decode shows it again
        }
        let done = self.committed_end(words).min(words.len());
        let committed: Vec<&str> = texts(&self.u.committed).collect();
        let now: Vec<&str> = texts(&words[..done]).collect();
        let late = late_punct(&committed, &now).to_owned();
        if let Some(w) = self.u.committed.last_mut() {
            w.text.push_str(&late);
        }
        late
    }

    /// Take a held full stop off the last committed word, so that
    /// [`Self::take_late_punct`] finds it again only if a newer decode still
    /// puts it there.
    fn unstop_last_word(&mut self) {
        if let Some(w) = self.u.committed.last_mut().filter(|_| self.u.stop_held)
            && let Some(i) = single_stop(&w.text)
        {
            w.text.truncate(i);
        }
    }

    /// Index in `words` just past the committed words. Usually their
    /// count, but a newer decode may split or join committed words
    /// differently ("well-established" / "well established", "cock robin" /
    /// "cockrobin"): indexing by count then types a word twice or skips
    /// one. Their letters say where they end.
    pub(super) fn committed_end(&self, words: &[Word]) -> usize {
        end_in(&self.u.committed, words)
    }

    /// Length of `words` without trailing low-confidence words that no
    /// second decode has confirmed yet (index >= the agreed prefix). Only
    /// a contiguous tail is trimmed; the final decode renders everything.
    fn gate_tail(&self, words: &[Word], agree: usize) -> usize {
        if self.tail_confidence_min <= 0.0 {
            return words.len();
        }
        let stable = agree.max(self.committed_end(words));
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
        let done = self.committed_end(words);
        let tail = words.get(done..).unwrap_or_default();
        format!(
            "{}{}{}",
            self.u.trimmed_raw,
            join(&self.u.committed),
            join(tail)
        )
    }

    /// Commit mode: type `lead` (late punctuation, see
    /// [`Self::take_late_punct`]) and `words`. A full stop at the end is
    /// held: typed text cannot be taken back, and a decoder also puts one
    /// at a pause in the middle of a sentence.
    pub(super) fn commit_words(&mut self, lead: &str, words: &[Word]) -> Result<(), H::Err> {
        let mut raw = format!("{lead}{}", join(words));
        let stop = single_stop(&raw).filter(|_| self.hold_period_s > 0.0);
        self.u.stop_held = stop.is_some();
        if let Some(i) = stop {
            raw.truncate(i);
        }
        self.u.committed_text.push_str(&raw);
        if strip(&raw).is_empty() {
            return Ok(());
        }
        let text = self.host.fmt_format_delta(&raw)?;
        if text.is_empty() {
            return Ok(());
        }
        self.pending_period = false; // typed (or dropped) in front of `text`
        if !self.host.emit(&text)? {
            self.error("emitter failed to type committed text")?;
        }
        self.host.on_commit(&text)
    }
}
