//! Whole-recording dictation (`wldictate/batch.py`): record until stop,
//! decode once, type once.
//!
//! Opt-in engine (`engine: "parakeet-batch"`). The full recording is
//! decoded in one pass by Parakeet TDT, so pauses cannot split sentences; a
//! 30 s dictation decodes in ~0.15 s on GPU after the stop key.
//!
//! Trade-off: no text appears until you stop. `engine: "parakeet"` runs the
//! same model through the live streaming engine.
//!
//! The session flow only; the capture, VAD, model, formatter and typing
//! are behind [`Host`]. Host errors carry Python's `str(e)`.

use std::fmt::Display;

pub const SAMPLE_RATE: usize = 16_000;
/// Seconds between "audio overrun" reports.
const DROP_WARN_INTERVAL_S: f64 = 5.0;
/// `capture.get_frames(timeout=...)` while recording.
pub const FRAME_WAIT_S: f64 = 0.05;

/// Protocol events to the tray (`emit(ev, msg=...)` / `emit(ev, text=...)`).
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Listening,
    Error(String),
    Log(String),
    Commit(String),
    Stopped,
}

/// Receives each frame's sample count as it arrives (see [`Host::frames`]).
pub type Sink<'a, H, E> = dyn FnMut(&mut H, usize) -> Result<(), E> + 'a;

pub trait Host {
    type Err: Display;
    fn emit(&mut self, ev: Event) -> Result<(), Self::Err>;
    /// Build the VAD (`make_vad(cfg.vad.backend)`).
    fn make_vad(&mut self) -> Result<(), Self::Err>;
    /// `captures.acquire(device, device_name)`.
    fn acquire(&mut self) -> Result<(), Self::Err>;
    fn release(&mut self) -> Result<(), Self::Err>;
    fn invalidate(&mut self) -> Result<(), Self::Err>;
    /// `stop_event.is_set()`.
    fn stopped(&mut self) -> Result<bool, Self::Err>;
    /// Every frame `capture.get_frames(timeout)` yields, in order: the host
    /// keeps the frame (the recording) and hands its length to `sink`.
    /// [`Host::vad_prob`] and [`Host::recognize`] read the kept frames, so
    /// audio is never copied through the session.
    fn frames(
        &mut self,
        timeout: f64,
        sink: &mut Sink<'_, Self, Self::Err>,
    ) -> Result<(), Self::Err>;
    fn take_dropped(&mut self) -> Result<u64, Self::Err>;
    /// VAD probability of the frame being handed to the sink.
    fn vad_prob(&mut self) -> Result<f64, Self::Err>;
    /// `recognize` on every kept frame, joined.
    fn recognize(&mut self) -> Result<String, Self::Err>;
    /// `format_transcript(raw, cfg)`.
    fn format(&mut self, raw: &str) -> Result<String, Self::Err>;
    /// Type `text`. The host reports a typing failure itself
    /// (`emit("error", msg="typing failed")` before the emitter closes).
    fn type_text(&mut self, text: &str) -> Result<(), Self::Err>;
    /// `time.monotonic()`.
    fn clock(&mut self) -> Result<f64, Self::Err>;
}

/// Session settings from the config.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// `cfg.vad.onset`: a frame with `prob >= onset` is speech.
    pub onset: f64,
    /// `cfg.vad.min_speech_s`: less speech than this types nothing.
    pub min_speech_s: f64,
}

/// What was recorded: frame and speech-frame counts, sample totals.
#[derive(Debug, Default)]
pub struct Recording {
    pub first_len: Option<usize>,
    pub samples: usize,
    pub speech_frames: usize,
}

impl Recording {
    pub fn add(&mut self, len: usize, prob: f64, onset: f64) {
        if prob >= onset {
            self.speech_frames += 1;
        }
        self.first_len.get_or_insert(len);
        self.samples += len;
    }

    /// Speech seconds, assuming every frame is as long as the first.
    pub fn speech_s(&self) -> f64 {
        match self.first_len {
            Some(n) => (self.speech_frames * n) as f64 / SAMPLE_RATE as f64,
            None => 0.0,
        }
    }
}

fn add_frames<H: Host>(h: &mut H, rec: &mut Recording, onset: f64) -> Result<(), H::Err> {
    h.frames(FRAME_WAIT_S, &mut |h, len| {
        let p = h.vad_prob()?;
        rec.add(len, p, onset);
        Ok(())
    })
}

fn record<H: Host>(h: &mut H, rec: &mut Recording, onset: f64) -> Result<(), H::Err> {
    h.emit(Event::Listening)?;
    let mut last_drop_warn = 0.0;
    while !h.stopped()? {
        add_frames(h, rec, onset)?;
        let dropped = h.take_dropped()?;
        if dropped > 0 && h.clock()? - last_drop_warn > DROP_WARN_INTERVAL_S {
            let msg = format!("audio overrun: dropped {dropped} chunks");
            h.emit(Event::Error(msg))?;
            last_drop_warn = h.clock()?;
        }
    }
    // The stop key lands right after the last word: keep what is queued.
    add_frames(h, rec, onset)
}

fn transcribe<H: Host>(h: &mut H, s: &Settings, rec: &Recording) -> Result<(), H::Err> {
    let speech = rec.speech_s();
    if speech < s.min_speech_s {
        let msg = format!("no speech detected ({speech:.2}s); nothing typed");
        return h.emit(Event::Log(msg));
    }
    let t0 = h.clock()?;
    let raw = h.recognize()?;
    let decode_s = h.clock()? - t0;
    let secs = rec.samples as f64 / SAMPLE_RATE as f64;
    h.emit(Event::Log(format!(
        "decoded {secs:.1}s audio in {decode_s:.2}s"
    )))?;
    let text = h.format(&raw)?;
    if !text.is_empty() {
        h.type_text(&text)?;
        h.emit(Event::Commit(text))?;
    }
    Ok(())
}

fn body<H: Host>(h: &mut H, s: &Settings) -> Result<(), H::Err> {
    h.make_vad()?;
    let mut rec = Recording::default();
    h.acquire()?;
    let recorded = record(h, &mut rec, s.onset).and_then(|()| h.release());
    if let Err(e) = recorded {
        h.invalidate()?;
        return Err(e);
    }
    transcribe(h, s, &rec)
}

/// Record until the stop flag, then decode once and type the result. Any
/// failure is reported as `error: session failed: ...`; `stopped` is
/// always emitted last. An error from those two emits is returned (the
/// Python `except`/`finally` let it escape).
pub fn run<H: Host>(h: &mut H, s: &Settings) -> Result<(), H::Err> {
    let outcome = match body(h, s) {
        Ok(()) => Ok(()),
        Err(e) => h.emit(Event::Error(format!("session failed: {e}"))),
    };
    let stopped = h.emit(Event::Stopped);
    stopped.and(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scripted host: `batches` of frames returned per `frames` call.
    struct Fake {
        batches: Vec<Vec<usize>>,
        kept: usize,
        speech: bool,
        text: Result<String, String>,
        events: Vec<Event>,
        calls: Vec<usize>,
        released: bool,
        invalidated: bool,
        dropped: Vec<u64>,
        now: f64,
    }

    impl Fake {
        fn new(frames: usize, speech: bool) -> Self {
            let all = vec![512usize; frames];
            Self {
                kept: 0,
                batches: all.chunks(50).map(<[_]>::to_vec).collect(),
                speech,
                text: Ok("hello there.".into()),
                events: vec![],
                calls: vec![],
                released: false,
                invalidated: false,
                dropped: vec![],
                now: 100.0,
            }
        }
    }

    impl Host for Fake {
        type Err = String;
        fn emit(&mut self, ev: Event) -> Result<(), String> {
            self.events.push(ev);
            Ok(())
        }
        fn make_vad(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn acquire(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn release(&mut self) -> Result<(), String> {
            self.released = true;
            Ok(())
        }
        fn invalidate(&mut self) -> Result<(), String> {
            self.invalidated = true;
            Ok(())
        }
        fn stopped(&mut self) -> Result<bool, String> {
            Ok(self.batches.is_empty())
        }
        fn frames(&mut self, _t: f64, sink: &mut Sink<'_, Self, String>) -> Result<(), String> {
            let batch = if self.batches.is_empty() {
                vec![]
            } else {
                self.batches.remove(0)
            };
            for n in batch {
                self.kept += n;
                sink(self, n)?;
            }
            Ok(())
        }
        fn take_dropped(&mut self) -> Result<u64, String> {
            Ok(self.dropped.pop().unwrap_or(0))
        }
        fn vad_prob(&mut self) -> Result<f64, String> {
            Ok(if self.speech { 0.9 } else { 0.0 })
        }
        fn recognize(&mut self) -> Result<String, String> {
            self.calls.push(self.kept);
            self.text.clone()
        }
        fn format(&mut self, raw: &str) -> Result<String, String> {
            Ok(if raw.is_empty() {
                String::new()
            } else {
                format!("{raw} ")
            })
        }
        fn type_text(&mut self, _t: &str) -> Result<(), String> {
            Ok(())
        }
        fn clock(&mut self) -> Result<f64, String> {
            self.now += 0.25;
            Ok(self.now)
        }
    }

    const S: Settings = Settings {
        onset: 0.5,
        min_speech_s: 0.25,
    };

    #[test]
    fn decodes_whole_recording_once() {
        let mut h = Fake::new(62, true);
        run(&mut h, &S).unwrap();
        assert_eq!(h.events[0], Event::Listening);
        assert_eq!(h.events.last(), Some(&Event::Stopped));
        assert!(h.events.contains(&Event::Commit("hello there. ".into())));
        assert!(
            h.events
                .contains(&Event::Log("decoded 2.0s audio in 0.25s".into()))
        );
        assert_eq!(h.calls, [62 * 512]);
        assert!(h.released && !h.invalidated);
    }

    #[test]
    fn no_speech_types_nothing() {
        let mut h = Fake::new(62, false);
        run(&mut h, &S).unwrap();
        assert!(h.calls.is_empty());
        assert!(h.events.contains(&Event::Log(
            "no speech detected (0.00s); nothing typed".into()
        )));
        assert_eq!(h.events.last(), Some(&Event::Stopped));
    }

    #[test]
    fn decode_failure_and_overrun_are_reported() {
        let mut h = Fake::new(200, true);
        h.text = Err("decoder exploded".into());
        h.dropped = vec![3, 3];
        run(&mut h, &S).unwrap();
        let errors: Vec<_> = h
            .events
            .iter()
            .filter(|e| matches!(e, Event::Error(_)))
            .collect();
        assert_eq!(
            errors,
            [
                &Event::Error("audio overrun: dropped 3 chunks".into()),
                &Event::Error("session failed: decoder exploded".into()),
            ]
        );
        assert_eq!(h.events.last(), Some(&Event::Stopped));
    }

    #[test]
    fn empty_recording() {
        let r = Recording::default();
        assert_eq!((r.speech_s(), r.samples), (0.0, 0));
    }
}
