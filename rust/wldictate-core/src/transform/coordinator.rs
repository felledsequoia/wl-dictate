//! `TransformCoordinator` decisions (`wldictate/transform.py`, part 6):
//! the streamed-rewrite state machine, the finished-rewrite apply rules
//! (revise marker, rollover merge, no-op), restore-on-failure and the
//! one-time failure notice.
//!
//! Threads, futures and the event queue stay with the host; the emitter,
//! formatter, history and notifications are reached through [`Host`].

use super::prompt::{REVISE_MARKER, clean_output, clean_partial};
use crate::pycompat::{is_space, rstrip, strip};

/// Backspace cap for a rewrite (whole messages may be replaced).
pub const MAX_BACKSPACES: i64 = 4000;
pub const TRANSFORMING: &str = "Transforming…";
pub const TRANSFORMING_TIMEOUT_MS: i64 = 1500;
pub const FAILED_NOTICE: &str = "Contextual rewrite failed. Your dictated text is kept.";
pub const TIMED_OUT: &str = "transform timed out";
const EMPTY: &str = "empty transform output";

pub trait Host {
    type Err;
    fn merge_previous(&mut self) -> Result<bool, Self::Err>;
    /// `emitter.logical`.
    fn logical(&mut self) -> Result<String, Self::Err>;
    /// The emitter has `publish` (async latest-wins apply).
    fn has_publish(&mut self) -> Result<bool, Self::Err>;
    fn publish(&mut self, text: &str) -> Result<(), Self::Err>;
    /// `emitter.sync(text, max_backspaces=..[, bulk=True])`, truthiness.
    fn sync(&mut self, text: &str, bulk: bool) -> Result<bool, Self::Err>;
    fn reseed(&mut self, text: &str) -> Result<(), Self::Err>;
    fn end_utterance(&mut self) -> Result<String, Self::Err>;
    /// `bool(history)`.
    fn has_history(&mut self) -> Result<bool, Self::Err>;
    fn history_append(&mut self, transcript: &str, reply: &str) -> Result<(), Self::Err>;
    fn notify(&mut self, msg: &str, timeout_ms: Option<i64>) -> Result<(), Self::Err>;
    fn on_error(&mut self, msg: &str) -> Result<(), Self::Err>;
}

/// A streamed rewrite in progress.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stream {
    pub generation: i64,
    pub original: String,
    /// Accumulated raw model output.
    pub raw: String,
    /// Separator prefix, decided on first visible text.
    pub prefix: Option<String>,
    /// Previous region folded in (revise/merge_all).
    pub merged: bool,
    /// Rollover chain: rewrite it all.
    pub merge_all: bool,
    /// Anything synced yet.
    pub typed: bool,
    /// Full pre-replacement text of the region(s) being rewritten; the
    /// restore target if the stream dies after it started replacing.
    pub restore: Option<String>,
}

fn lstrip(s: &str) -> &str {
    s.trim_start_matches(is_space)
}

/// `s[: len(s) - len(s.lstrip())]`: the leading whitespace.
fn lead(s: &str) -> &str {
    &s[..s.len() - lstrip(s).len()]
}

#[derive(Debug, Default)]
pub struct Coordinator {
    pub notify_enabled: bool,
    pub notified_failure: bool,
    pub generation: i64,
    pub stream: Option<Stream>,
}

impl Coordinator {
    pub fn new(notify_enabled: bool) -> Self {
        Self {
            notify_enabled,
            ..Self::default()
        }
    }

    /// Notify that a transform was queued.
    pub fn submitted<H: Host>(&mut self, h: &mut H) -> Result<(), H::Err> {
        if self.notify_enabled {
            h.notify(TRANSFORMING, Some(TRANSFORMING_TIMEOUT_MS))?;
        }
        Ok(())
    }

    pub fn begin_stream(&mut self, original: &str, merge_all: bool) {
        self.stream = Some(Stream {
            generation: self.generation,
            original: original.to_owned(),
            raw: String::new(),
            prefix: None,
            merged: false,
            merge_all,
            typed: false,
            restore: None,
        });
    }

    /// Discard in-flight work (a new utterance is starting); restore the
    /// dictated text if a streamed rewrite had started replacing it.
    pub fn cancel_pending<H: Host>(&mut self, h: &mut H) -> Result<(), H::Err> {
        self.generation += 1;
        if let Some(st) = self.stream.take()
            && st.typed
        {
            restore_original(h, &st, false)?;
        }
        Ok(())
    }

    /// Drop a stream from an older generation; false when none is live.
    pub fn stream_current(&mut self) -> bool {
        match &self.stream {
            Some(st) if st.generation != self.generation => {
                self.stream = None;
                false
            }
            Some(_) => true,
            None => false,
        }
    }

    pub fn stream_delta(&mut self, delta: &str) {
        if let Some(st) = self.stream.as_mut() {
            st.raw.push_str(delta);
        }
    }

    /// The LLM side died: restore a partial replacement, report. `block`:
    /// the session is tearing down (drain), see `restore_original`.
    pub fn stream_error<H: Host>(
        &mut self,
        h: &mut H,
        msg: &str,
        block: bool,
    ) -> Result<(), H::Err> {
        let Some(st) = self.stream.take() else {
            return Ok(());
        };
        if st.typed {
            restore_original(h, &st, block)?;
        }
        self.fail(h, msg)
    }

    /// Drain gave up waiting.
    pub fn stream_timeout<H: Host>(&mut self, h: &mut H) -> Result<(), H::Err> {
        self.stream_error(h, TIMED_OUT, true)
    }

    /// Merge the previous region when this rewrite needs it.
    fn merge_if<H: Host>(h: &mut H, st: &mut Stream, revise: bool) -> Result<(), H::Err> {
        if st.merge_all && !st.merged {
            st.merged = h.merge_previous()?;
            st.prefix = None;
        } else if revise && !st.merged && h.has_history()? {
            st.merged = h.merge_previous()?;
            st.prefix = None; // re-derive against the merged region
        }
        Ok(())
    }

    /// Apply the partial output so far (latest-wins).
    pub fn stream_progress<H: Host>(&mut self, h: &mut H) -> Result<(), H::Err> {
        let Some(st) = self.stream.as_mut() else {
            return Ok(());
        };
        let (partial, revise) = clean_partial(&st.raw);
        if partial.is_empty() {
            return Ok(());
        }
        Self::merge_if(h, st, revise)?;
        if st.prefix.is_none() {
            let base = if st.merged {
                h.logical()?
            } else {
                st.original.clone()
            };
            st.prefix = Some(lead(&base).to_owned());
            st.restore = Some(base);
        }
        let desired = format!("{}{partial}", st.prefix.as_deref().unwrap_or(""));
        if h.has_publish()? {
            // Latest-wins async apply: a barrier sync here blocked the loop
            // for seconds on long rewrites; failures freeze the emitter and
            // surface at the finalize-time barrier sync.
            h.publish(&desired)?;
            st.typed = true;
            return Ok(());
        }
        if !h.sync(&desired, false)? {
            self.stream = None;
            return error(h, "emitter failed during streamed transform");
        }
        st.typed = true;
        Ok(())
    }

    /// The stream ended: apply the cleaned final output. `block`: as in
    /// `stream_error`.
    pub fn stream_done<H: Host>(&mut self, h: &mut H, block: bool) -> Result<(), H::Err> {
        let Some(mut st) = self.stream.take() else {
            return Ok(());
        };
        let mut cleaned = clean_output(&st.raw);
        if cleaned.is_empty() {
            if st.typed {
                restore_original(h, &st, block)?;
            }
            return self.fail(h, EMPTY);
        }
        let reply = cleaned.clone();
        let revise = cleaned.starts_with(REVISE_MARKER);
        if st.merge_all && !st.merged {
            st.merged = h.merge_previous()?;
            st.prefix = None;
        }
        if revise {
            cleaned = strip(&cleaned[REVISE_MARKER.len()..]).to_owned();
            if cleaned.is_empty() {
                return Ok(());
            }
            if !st.merged && h.has_history()? {
                st.merged = h.merge_previous()?;
            }
        }
        let prefix = match st.prefix.take() {
            Some(p) => p,
            None => {
                let base = if st.merged {
                    h.logical()?
                } else {
                    st.original.clone()
                };
                lead(&base).to_owned()
            }
        };
        let body = prefix + &cleaned;
        if !st.typed && (body == st.original || body == rstrip(&st.original)) {
            let o = strip(&st.original);
            return h.history_append(o, o); // no-op
        }
        finish_apply(h, &st.original, &reply, &body)
    }

    /// A finished (non-streamed) rewrite.
    pub fn apply<H: Host>(
        &mut self,
        h: &mut H,
        original: &str,
        transformed: &str,
        merge_all: bool,
    ) -> Result<(), H::Err> {
        let reply = transformed; // recorded in history verbatim
        let mut transformed = transformed;
        if merge_all && h.merge_previous()? {
            // Rollover chain: previous region + this one are one message.
            if let Some(rest) = transformed.strip_prefix(REVISE_MARKER) {
                let rest = strip(rest);
                if !rest.is_empty() {
                    transformed = rest;
                }
            }
            let logical = h.logical()?;
            let body = format!("{}{}", lead(&logical), strip(transformed));
            return finish_apply(h, original, reply, &body);
        }
        if let Some(rest) = transformed.strip_prefix(REVISE_MARKER) {
            let replacement = strip(rest);
            // Honor the marker only when a previous exchange exists (small
            // models sometimes emit it spuriously).
            if !replacement.is_empty() && h.has_history()? && h.merge_previous()? {
                let logical = h.logical()?;
                let body = format!("{}{replacement}", lead(&logical));
                return finish_apply(h, original, reply, &body);
            }
            if replacement.is_empty() {
                return Ok(());
            }
            transformed = replacement; // no previous region: plain replacement
        }
        // Keep the separator the formatter emitted before this utterance.
        let body = format!("{}{}", lead(original), strip(transformed));
        if body == rstrip(original) || body == original {
            let o = strip(original);
            return h.history_append(o, o); // no-op: zero keystrokes
        }
        finish_apply(h, original, reply, &body)
    }

    /// Report a failure; notify once per session.
    pub fn fail<H: Host>(&mut self, h: &mut H, msg: &str) -> Result<(), H::Err> {
        error(
            h,
            &format!("transform failed (keeping dictated text): {msg}"),
        )?;
        if self.notify_enabled && !self.notified_failure {
            self.notified_failure = true;
            h.notify(FAILED_NOTICE, None)?;
        }
        Ok(())
    }
}

fn error<H: Host>(h: &mut H, msg: &str) -> Result<(), H::Err> {
    h.on_error(msg)
}

fn finish_apply<H: Host>(h: &mut H, original: &str, reply: &str, body: &str) -> Result<(), H::Err> {
    h.reseed(body)?;
    let trailer = h.end_utterance()?;
    if !h.sync(&format!("{body}{trailer}"), true)? {
        return error(h, "emitter failed to apply transform");
    }
    h.history_append(strip(original), reply)
}

/// Put the user's full dictated text back after a partial replacement.
/// `block`: a barrier sync instead of a publish. Needed at teardown: the
/// render thread closes next, and close() discards a pending publish
/// before it is typed (the partial rewrite would stay on screen).
fn restore_original<H: Host>(h: &mut H, st: &Stream, block: bool) -> Result<(), H::Err> {
    let restore = match st.restore.as_deref() {
        Some(r) if !r.is_empty() => r,
        _ => st.original.as_str(),
    };
    if h.has_publish()? && !block {
        h.publish(restore)?;
    } else {
        h.sync(restore, false)?;
    }
    h.reseed(restore)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        log: Vec<String>,
        history: Vec<(String, String)>,
        merged: bool,
        /// Has a latest-wins publish (the render proxy).
        publishes: bool,
    }

    impl Host for Fake {
        type Err = ();
        fn merge_previous(&mut self) -> Result<bool, ()> {
            self.merged = true;
            Ok(true)
        }
        fn logical(&mut self) -> Result<String, ()> {
            Ok(" prev. cmd.".into())
        }
        fn has_publish(&mut self) -> Result<bool, ()> {
            Ok(self.publishes)
        }
        fn publish(&mut self, t: &str) -> Result<(), ()> {
            self.log.push(format!("publish {t}"));
            Ok(())
        }
        fn sync(&mut self, t: &str, bulk: bool) -> Result<bool, ()> {
            self.log.push(format!("sync {t} {bulk}"));
            Ok(true)
        }
        fn reseed(&mut self, _t: &str) -> Result<(), ()> {
            Ok(())
        }
        fn end_utterance(&mut self) -> Result<String, ()> {
            Ok(" ".into())
        }
        fn has_history(&mut self) -> Result<bool, ()> {
            Ok(!self.history.is_empty())
        }
        fn history_append(&mut self, t: &str, r: &str) -> Result<(), ()> {
            self.history.push((t.into(), r.into()));
            Ok(())
        }
        fn notify(&mut self, m: &str, _t: Option<i64>) -> Result<(), ()> {
            self.log.push(format!("notify {m}"));
            Ok(())
        }
        fn on_error(&mut self, m: &str) -> Result<(), ()> {
            self.log.push(format!("error {m}"));
            Ok(())
        }
    }

    #[test]
    fn apply_revise_and_noop() {
        let mut c = Coordinator::new(true);
        let mut h = Fake::default();
        c.apply(&mut h, " hello.", "Hello.", false).unwrap();
        assert_eq!(
            h.log,
            [" sync  Hello.  true"].map(|s| s.trim_start().to_owned())
        );
        c.apply(&mut h, " Same.", "Same.", false).unwrap();
        assert_eq!(h.history[1], ("Same.".into(), "Same.".into()));
        c.apply(&mut h, " cmd.", "@@REVISE@@ Better.", false)
            .unwrap();
        assert!(h.merged && h.log.last().unwrap() == "sync  Better.  true");
        c.fail(&mut h, "x").unwrap();
        c.fail(&mut h, "y").unwrap();
        assert_eq!(h.log.iter().filter(|l| l.starts_with("notify")).count(), 1);
    }

    #[test]
    fn stream_progress_then_done() {
        let mut c = Coordinator::new(false);
        let mut h = Fake::default();
        c.begin_stream(" hi there", false);
        c.stream_delta("Hi");
        c.stream_progress(&mut h).unwrap();
        c.stream_delta(" there!");
        c.stream_done(&mut h, false).unwrap();
        assert_eq!(h.log, ["sync  Hi false", "sync  Hi there!  true"]);
        assert!(c.stream.is_none());
    }

    /// A stream that fails mid-rewrite puts the dictated text back: a
    /// publish during the session, a barrier sync at teardown (a pending
    /// publish would be discarded by close(), leaving the partial rewrite).
    #[test]
    fn failed_stream_restores_with_a_barrier_at_teardown() {
        for (block, restore) in [(false, "publish  hi there"), (true, "sync  hi there false")] {
            let mut c = Coordinator::new(false);
            let mut h = Fake {
                publishes: true,
                ..Fake::default()
            };
            c.begin_stream(" hi there", false);
            c.stream_delta("Hi");
            c.stream_progress(&mut h).unwrap();
            c.stream_error(&mut h, "boom", block).unwrap();
            let want = [
                "publish  Hi",
                restore,
                "error transform failed (keeping dictated text): boom",
            ];
            assert_eq!(h.log, want, "block={block}");
        }
        let mut c = Coordinator::new(false);
        let mut h = Fake {
            publishes: true,
            ..Fake::default()
        };
        c.begin_stream(" hi there", false);
        c.stream_delta("Hi");
        c.stream_progress(&mut h).unwrap();
        c.stream_timeout(&mut h).unwrap();
        assert_eq!(h.log[1], "sync  hi there false");
    }
}
