//! The live dictation session loop (`_run_session` in
//! `wldictate/worker.py`): frames through the stop-phrase spotter, the VAD
//! gate and the streaming session; finalized utterances through
//! [`route`](super::route); the stop flush; the teardown order.
//!
//! The objects (capture, gate, streaming session, emitter, formatter,
//! transform coordinator, spotter) stay behind [`Live`].

use std::fmt::Display;

use super::route::{self, Screen};

/// `capture.get_frames(timeout=...)` per loop turn: even with a silent
/// queue the loop still drains completed decodes / transforms promptly.
pub const FRAME_WAIT_S: f64 = 0.05;
/// Seconds between "audio overrun" reports.
const DROP_WARN_INTERVAL_S: f64 = 5.0;
const SAMPLE_RATE: u32 = 16_000;

/// Protocol events to the tray.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Listening,
    Log(String),
    Error(String),
    VoiceStop,
    Stopped,
}

/// What the VAD gate reported for one frame (`VadGate.process`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Gate {
    pub started: bool,
    /// The result carries speech frames for the session.
    pub speech: bool,
    pub speculation_cancelled: bool,
    pub maybe_ended: bool,
    pub ended: bool,
    pub restarted: bool,
}

/// How the stop phrase was heard.
#[derive(Debug, Clone, Copy, PartialEq)]
enum VoiceStop {
    /// The keyword spotter.
    Kws,
    /// The ASR text of a whole utterance.
    Command,
}

impl VoiceStop {
    fn name(self) -> &'static str {
        match self {
            Self::Kws => "kws",
            Self::Command => "command",
        }
    }
}

/// Receives the current frame (the host keeps it); true breaks the batch.
pub type Sink<'a, H, E> = dyn FnMut(&mut H) -> Result<bool, E> + 'a;

pub trait Live: Screen<Err: Display> {
    fn emit(&mut self, ev: Event) -> Result<(), Self::Err>;
    /// Python's `except Exception` catches this error (not a
    /// `BaseException` such as `KeyboardInterrupt`).
    fn catches(&self, _e: &Self::Err) -> bool {
        true
    }
    /// `captures.acquire(device, name, flush=flush)`; the input rate.
    fn acquire(&mut self, flush: bool) -> Result<u32, Self::Err>;
    fn release(&mut self) -> Result<(), Self::Err>;
    fn invalidate(&mut self) -> Result<(), Self::Err>;
    /// Reload an idle-unloaded managed model (no-op otherwise).
    fn ensure_model(&mut self) -> Result<(), Self::Err>;
    fn stopped(&mut self) -> Result<bool, Self::Err>;
    /// Each frame of `capture.get_frames(timeout)` to `sink`, until it
    /// returns true.
    fn frames(
        &mut self,
        timeout: f64,
        sink: &mut Sink<'_, Self, Self::Err>,
    ) -> Result<(), Self::Err>;
    /// The stop-phrase spotter fired on the current frame (false without
    /// a spotter stream).
    fn spot(&mut self) -> Result<bool, Self::Err>;
    /// `gate.process(frame)` on the current frame.
    fn gate(&mut self) -> Result<Gate, Self::Err>;
    /// `gate.flush()`: whether an utterance ended.
    fn gate_flush(&mut self) -> Result<bool, Self::Err>;
    /// `session.feed(result.speech_frames)` of the last gate result.
    fn feed(&mut self) -> Result<(), Self::Err>;
    fn start_utterance(&mut self, carry: bool) -> Result<(), Self::Err>;
    fn cancel_speculation(&mut self) -> Result<(), Self::Err>;
    fn speculate_final(&mut self) -> Result<(), Self::Err>;
    fn finalize(&mut self) -> Result<Option<String>, Self::Err>;
    fn discard_pending_period(&mut self) -> Result<(), Self::Err>;
    fn tick(&mut self) -> Result<(), Self::Err>;
    fn session_stop(&mut self) -> Result<(), Self::Err>;
    fn emitter_close(&mut self) -> Result<(), Self::Err>;
    /// Coordinator calls (only made when [`Screen::has_coordinator`]).
    fn cancel_pending(&mut self) -> Result<(), Self::Err>;
    fn prefetch(&mut self) -> Result<(), Self::Err>;
    fn poll(&mut self) -> Result<(), Self::Err>;
    fn drain(&mut self) -> Result<(), Self::Err>;
    fn coordinator_shutdown(&mut self) -> Result<(), Self::Err>;
    fn take_dropped(&mut self) -> Result<u64, Self::Err>;
    /// `time.monotonic()`.
    fn clock(&mut self) -> Result<f64, Self::Err>;
}

/// Per-session state of the loop.
struct Run<'a> {
    stop_phrase: &'a str,
    voice_stop: Option<VoiceStop>,
    /// Transcripts of forced-rollover chunks (long speech split across
    /// engine utterances but ONE logical message for the transform).
    chunk_parts: Vec<String>,
}

impl Run<'_> {
    /// Join a chain's parts to its tail; `None` when the tail is unknown
    /// (keep the raw text). Returns `(final, merge_all)`.
    fn merge(&mut self, final_: Option<String>) -> (Option<String>, bool) {
        if self.chunk_parts.is_empty() {
            return (final_, false);
        }
        let parts = std::mem::take(&mut self.chunk_parts).concat();
        let merged = final_.filter(|f| !f.is_empty()).map(|f| parts + &f);
        (merged, true)
    }

    fn utterance_ended<H: Live>(&mut self, h: &mut H, restarted: bool) -> Result<(), H::Err> {
        let final_ = h.finalize()?;
        if restarted {
            // Long-speech rollover: keep speaking seamlessly; hold the
            // transform until the real pause.
            self.chunk_parts.extend(final_.filter(|f| !f.is_empty()));
            return h.start_utterance(true);
        }
        let (final_, merge_all) = self.merge(final_);
        if route::handle_final(h, final_.as_deref(), merge_all, self.stop_phrase)? {
            self.voice_stop = Some(VoiceStop::Command);
        }
        Ok(())
    }

    fn frame<H: Live>(&mut self, h: &mut H) -> Result<bool, H::Err> {
        if h.spot()? {
            self.voice_stop = Some(VoiceStop::Kws);
        }
        let r = h.gate()?;
        let coordinator = h.has_coordinator();
        if r.started {
            if coordinator {
                // A late transform must never rewrite into the new
                // utterance's region: cancel BEFORE the baseline reset.
                h.cancel_pending()?;
            }
            h.start_utterance(false)?;
            if coordinator {
                h.prefetch()?; // screen context + LLM prewarm while speaking
            }
        }
        if r.speech {
            h.feed()?;
        }
        if r.speculation_cancelled {
            h.cancel_speculation()?;
        }
        if r.maybe_ended {
            h.speculate_final()?;
        }
        if r.ended {
            self.utterance_ended(h, r.restarted)?;
        }
        // Stop now; the flush finalizes the tail.
        Ok(self.voice_stop.is_some())
    }

    fn listen<H: Live>(&mut self, h: &mut H) -> Result<(), H::Err> {
        let mut last_drop_warn = 0.0;
        while !h.stopped()? && self.voice_stop.is_none() {
            h.frames(FRAME_WAIT_S, &mut |h| self.frame(h))?;
            h.tick()?;
            if h.has_coordinator() {
                h.poll()?;
            }
            let dropped = h.take_dropped()?;
            if dropped > 0 {
                let now = h.clock()?;
                if now - last_drop_warn > DROP_WARN_INTERVAL_S {
                    let msg = format!("audio overrun: dropped {dropped} chunks");
                    h.emit(Event::Error(msg))?;
                    last_drop_warn = now;
                }
            }
        }
        Ok(())
    }

    /// Session stop: flush any in-flight utterance so trailing words are
    /// not lost.
    fn flush<H: Live>(&mut self, h: &mut H) -> Result<(), H::Err> {
        if !h.gate_flush()? {
            return Ok(());
        }
        let final_ = h.finalize()?;
        let (final_, merge_all) = self.merge(final_);
        if self.voice_stop == Some(VoiceStop::Kws) {
            let f = final_.as_deref();
            if route::finish_voice_stop(h, f, self.stop_phrase, merge_all)? {
                h.discard_pending_period()?; // the phrase's full stop
            }
        } else if route::handle_final(h, final_.as_deref(), merge_all, self.stop_phrase)? {
            self.voice_stop = Some(VoiceStop::Command);
        }
        Ok(())
    }

    fn finish<H: Live>(&mut self, h: &mut H) -> Result<(), H::Err> {
        self.flush(h)?;
        if self.voice_stop == Some(VoiceStop::Command) {
            h.discard_pending_period()?; // the erased command's full stop
        }
        if let Some(v) = self.voice_stop {
            let msg = format!("stop phrase heard ({}): ending dictation", v.name());
            h.emit(Event::Log(msg))?;
            h.emit(Event::VoiceStop)?;
        }
        if h.has_coordinator() {
            // Toggle-off right after speaking is the common case: give the
            // in-flight transform its full budget, then apply or give up.
            h.drain()?;
        }
        h.release()
    }

    fn captured<H: Live>(&mut self, h: &mut H, rate: u32) -> Result<(), H::Err> {
        if rate != SAMPLE_RATE {
            let msg = format!("capturing at {rate} Hz (resampling to 16 kHz)");
            h.emit(Event::Log(msg))?;
        }
        h.emit(Event::Listening)?;
        // Idle-unloaded: reload now. The mic is already capturing into its
        // 30 s queue, so speech during the reload is not lost.
        h.ensure_model()?;
        self.listen(h)?;
        self.finish(h)
    }
}

/// Session settings.
#[derive(Debug, Clone, Copy)]
pub struct Settings<'a> {
    pub stop_phrase: &'a str,
    /// Started by the wake phrase: the queued audio is the user's first
    /// words, not stale idle audio (no flush on acquire).
    pub keep_buffer: bool,
}

fn body<H: Live>(h: &mut H, s: &Settings<'_>) -> Result<(), H::Err> {
    let mut run = Run {
        stop_phrase: s.stop_phrase,
        voice_stop: None,
        chunk_parts: vec![],
    };
    let rate = h.acquire(!s.keep_buffer)?;
    match run.captured(h, rate) {
        Err(e) if h.catches(&e) => {
            h.invalidate()?; // force a clean reopen next time
            Err(e)
        }
        r => r,
    }
}

/// `except Exception: pass`.
fn swallow<H: Live>(h: &H, r: Result<(), H::Err>) -> Result<(), H::Err> {
    match r {
        Err(e) if h.catches(&e) => Ok(()),
        r => r,
    }
}

fn teardown<H: Live>(h: &mut H) -> Result<(), H::Err> {
    if h.has_coordinator() {
        h.coordinator_shutdown()?;
    }
    let r = h.session_stop();
    swallow(h, r)?;
    let r = h.emitter_close(); // drain + stop the render thread
    swallow(h, r)?;
    h.emit(Event::Stopped)
}

/// Run one live session until the stop flag or a voice stop. A caught
/// failure is reported as `error: session failed: ...`; the teardown always
/// runs and `stopped` is emitted last. As in Python's `finally`, a teardown
/// error replaces the session's.
pub fn run<H: Live>(h: &mut H, s: &Settings<'_>) -> Result<(), H::Err> {
    let outcome = match body(h, s) {
        Err(e) if h.catches(&e) => h.emit(Event::Error(format!("session failed: {e}"))),
        r => r,
    };
    teardown(h).and(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames 0..n; utterance starts at 1 and ends at `end` with `text`.
    struct Fake {
        n: usize,
        i: usize,
        cur: usize,
        end: usize,
        text: &'static str,
        spot_at: Option<usize>,
        fail_finalize: bool,
        out: Vec<String>,
    }

    impl Fake {
        fn new(text: &'static str) -> Self {
            Self {
                n: 20,
                i: 0,
                cur: 0,
                end: 10,
                text,
                spot_at: None,
                fail_finalize: false,
                out: vec![],
            }
        }
        fn rec(&mut self, s: impl Into<String>) -> Result<(), String> {
            self.out.push(s.into());
            Ok(())
        }
    }

    impl Screen for Fake {
        type Err = String;
        fn correcting(&self) -> bool {
            true
        }
        fn sync(&mut self, t: &str) -> Result<(), String> {
            self.rec(format!("sync {t:?}"))
        }
        fn merge_previous(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn press_key(&mut self, _k: &str) -> Result<(), String> {
            Ok(())
        }
        fn reset_regions(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn set_clipboard(&mut self, _t: &str) -> Result<(), String> {
            Ok(())
        }
        fn previous_logical(&mut self) -> Result<String, String> {
            Ok(String::new())
        }
        fn reseed(&mut self, _t: &str) -> Result<(), String> {
            Ok(())
        }
        fn has_coordinator(&self) -> bool {
            false
        }
        fn submit(&mut self, _t: &str, _m: bool) -> Result<(), String> {
            Ok(())
        }
    }

    impl Live for Fake {
        fn emit(&mut self, ev: Event) -> Result<(), String> {
            self.rec(format!("{ev:?}"))
        }
        fn acquire(&mut self, _flush: bool) -> Result<u32, String> {
            Ok(16_000)
        }
        fn release(&mut self) -> Result<(), String> {
            self.rec("release")
        }
        fn invalidate(&mut self) -> Result<(), String> {
            self.rec("invalidate")
        }
        fn ensure_model(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn stopped(&mut self) -> Result<bool, String> {
            Ok(self.i >= self.n)
        }
        fn frames(&mut self, _t: f64, sink: &mut Sink<'_, Self, String>) -> Result<(), String> {
            while self.i < self.n {
                self.cur = self.i;
                self.i += 1;
                if sink(self)? {
                    break;
                }
            }
            Ok(())
        }
        fn spot(&mut self) -> Result<bool, String> {
            Ok(self.spot_at == Some(self.cur))
        }
        fn gate(&mut self) -> Result<Gate, String> {
            Ok(Gate {
                started: self.cur == 1,
                speech: true,
                ended: self.cur == self.end,
                ..Gate::default()
            })
        }
        fn gate_flush(&mut self) -> Result<bool, String> {
            Ok(self.cur < self.end)
        }
        fn feed(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn start_utterance(&mut self, _c: bool) -> Result<(), String> {
            Ok(())
        }
        fn cancel_speculation(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn speculate_final(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn finalize(&mut self) -> Result<Option<String>, String> {
            if self.fail_finalize {
                return Err("decoder exploded".into());
            }
            Ok(Some(self.text.into()))
        }
        fn discard_pending_period(&mut self) -> Result<(), String> {
            self.rec("discard")
        }
        fn tick(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn session_stop(&mut self) -> Result<(), String> {
            Err("ignored".into())
        }
        fn emitter_close(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn cancel_pending(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn prefetch(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn poll(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn drain(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn coordinator_shutdown(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn take_dropped(&mut self) -> Result<u64, String> {
            Ok(0)
        }
        fn clock(&mut self) -> Result<f64, String> {
            Ok(0.0)
        }
    }

    const S: Settings = Settings {
        stop_phrase: "stop dictation",
        keep_buffer: false,
    };

    #[test]
    fn spoken_stop_phrase_ends_session_early() {
        let mut h = Fake::new("Stop dictation. ");
        run(&mut h, &S).unwrap();
        assert_eq!(h.i, 11); // stopped right after the utterance
        assert_eq!(
            h.out,
            [
                "Listening",
                "sync \"\"",
                "discard",
                "Log(\"stop phrase heard (command): ending dictation\")",
                "VoiceStop",
                "release",
                "Stopped"
            ]
        );
    }

    #[test]
    fn spotter_stop_erases_phrase_in_flush() {
        let mut h = Fake::new("Send it. Stop dictation.");
        h.spot_at = Some(5);
        run(&mut h, &S).unwrap();
        assert_eq!(h.out[1..3], ["sync \"Send it.\"", "discard"]);
        assert_eq!(h.out.last().map(String::as_str), Some("Stopped"));
    }

    #[test]
    fn failure_invalidates_and_reports() {
        let mut h = Fake::new("x");
        h.fail_finalize = true;
        run(&mut h, &S).unwrap();
        assert_eq!(
            h.out,
            [
                "Listening",
                "invalidate",
                "Error(\"session failed: decoder exploded\")",
                "Stopped"
            ]
        );
    }
}
