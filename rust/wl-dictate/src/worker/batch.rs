//! One parakeet-batch session (`wldictate/batch.py`): record until stop,
//! decode the whole recording once, type it once. The flow is
//! `wldictate-core::batch`; this module supplies the objects.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use wldictate_core::batch::{self as core, Event, Host, Settings, Sink};
use wldictate_core::config::raw::Map;
use wldictate_core::textproc::TextFormatter;
use wldictate_core::worker::capture::CaptureManager;
use wldictate_io::audio::Capture;

use super::emit::make_emitter;
use super::live::{Vad, fixes, monotonic, typing};
use super::managed::Managed;
use super::{Mic, Out, lock, open_capture};
use crate::cfg::{bool_at, f64_at, str_at};

/// What a batch session thread is given.
pub struct Spec {
    pub cfg: Map,
    pub model: Arc<Managed>,
    pub captures: Arc<Mutex<CaptureManager<Mic>>>,
    pub device: Option<i64>,
    pub device_name: Option<String>,
    pub stop: Arc<AtomicBool>,
    pub out: Out,
}

struct Batch {
    spec: Spec,
    vad: Option<Vad>,
    capture: Option<Arc<Capture>>,
    /// The recording so far (frames appended as they arrive).
    audio: Vec<f32>,
    /// Length of the frame being handed to the sink.
    last: usize,
}

impl Batch {
    fn capture(&self) -> Result<&Arc<Capture>, String> {
        self.capture.as_ref().ok_or_else(|| "no capture".into())
    }
}

/// `format_transcript`: session-fresh spacing and cleanup.
pub fn format_transcript(raw: &str, cfg: &Map) -> String {
    let mut f = TextFormatter::new(
        bool_at(cfg, &["typing", "sentence_trailing_space"], true),
        bool_at(cfg, &["typing", "capitalize_sentences"], true),
    )
    .with_full_stops(bool_at(cfg, &["typing", "full_stops"], true))
    .with_final_stop(bool_at(cfg, &["typing", "final_full_stop"], true));
    f.on_utterance_start();
    let text = match f.format_delta(raw, |t| Ok::<_, std::convert::Infallible>(fixes(&t))) {
        Ok(t) => t,
        Err(e) => match e {},
    };
    if text.is_empty() {
        String::new()
    } else {
        text + &f.end_utterance()
    }
}

impl Host for Batch {
    type Err = String;
    fn emit(&mut self, ev: Event) -> Result<(), String> {
        let out = &self.spec.out;
        match ev {
            Event::Listening => out.emit("listening", None, None),
            Event::Stopped => out.emit("stopped", None, None),
            Event::Error(m) => out.emit("error", None, Some(&m)),
            Event::Log(m) => out.log(&m),
            Event::Commit(t) => out.emit("commit", Some(&t), None),
        }
        Ok(())
    }
    fn make_vad(&mut self) -> Result<(), String> {
        self.vad = Some(Vad::new(str_at(&self.spec.cfg, &["vad", "backend"]))?);
        Ok(())
    }
    fn acquire(&mut self) -> Result<(), String> {
        let s = &self.spec;
        let mut caps = lock(&s.captures);
        let c = caps.acquire(&s.device, s.device_name.as_deref(), true, open_capture)?;
        self.capture = Some(c.0.clone());
        Ok(())
    }
    fn release(&mut self) -> Result<(), String> {
        lock(&self.spec.captures).release()
    }
    fn invalidate(&mut self) -> Result<(), String> {
        lock(&self.spec.captures).invalidate()
    }
    fn stopped(&mut self) -> Result<bool, String> {
        Ok(self.spec.stop.load(Ordering::SeqCst))
    }
    fn frames(&mut self, timeout: f64, sink: &mut Sink<'_, Self, String>) -> Result<(), String> {
        let frames = self.capture()?.get_frames(Duration::from_secs_f64(timeout));
        for f in frames {
            self.last = f.len();
            self.audio.extend_from_slice(&f);
            sink(self, f.len())?;
        }
        Ok(())
    }
    fn take_dropped(&mut self) -> Result<u64, String> {
        Ok(self.capture()?.take_dropped())
    }
    fn vad_prob(&mut self) -> Result<f64, String> {
        let frame = &self.audio[self.audio.len() - self.last..];
        self.vad.as_mut().ok_or("no VAD")?.prob(frame)
    }
    fn recognize(&mut self) -> Result<String, String> {
        self.spec.model.recognize(&self.audio)
    }
    fn format(&mut self, raw: &str) -> Result<String, String> {
        Ok(format_transcript(raw, &self.spec.cfg))
    }
    fn type_text(&mut self, text: &str) -> Result<(), String> {
        let mut t = typing(&self.spec.cfg);
        t.mode = "commit".into();
        let mut emitter = make_emitter(&t);
        if !emitter.emit(text) {
            self.spec.out.emit("error", None, Some("typing failed"));
        }
        emitter.close();
        Ok(())
    }
    fn clock(&mut self) -> Result<f64, String> {
        Ok(monotonic())
    }
}

/// Run one batch session to completion (the session thread's body).
pub fn run(spec: Spec) {
    let s = Settings {
        onset: f64_at(&spec.cfg, &["vad", "onset"], 0.5),
        min_speech_s: f64_at(&spec.cfg, &["vad", "min_speech_s"], 0.3),
    };
    let out = spec.out.clone();
    let mut b = Batch {
        spec,
        vad: None,
        capture: None,
        audio: vec![],
        last: 0,
    };
    if let Err(e) = core::run(&mut b, &s) {
        out.emit("error", None, Some(&format!("session failed: {e}")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_a_fresh_transcript() {
        let cfg = wldictate_core::config::defaults::config();
        assert_eq!(format_transcript("", &cfg), "");
        let t = format_transcript("hello world.", &cfg);
        assert!(t.starts_with("Hello world."), "{t:?}");
    }
}
