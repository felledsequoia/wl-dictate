//! One live dictation session (`_run_session` in `wldictate/worker.py`):
//! mic frames through the VAD gate into the streaming engine, text out
//! through the render thread. The loop, routing and teardown order are
//! `wldictate-core::worker::session`; this module supplies the objects.

use std::collections::HashSet;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use wldictate_core::config::raw::Map;
use wldictate_core::lexicon_live::{self as lex, Built};
use wldictate_core::streaming::{
    self, DecodeResult, Decoder, Options, Session, ThreadExecutor, Timer,
};
use wldictate_core::textproc::TextFormatter;
use wldictate_core::vad::{EnergyVad, Gate as VadGate, GateConfig, GateResult};
use wldictate_core::wordfix::WordFixer;
use wldictate_core::worker::capture::CaptureManager;
use wldictate_core::worker::route::Screen;
use wldictate_core::worker::session::{self, Event, Gate, Live, Sink};
use wldictate_io::audio::Capture;
use wldictate_io::lexicon_live::{self as lexio, common_sets};
use wldictate_io::vad::{Silero, init_runtime};

use super::coord::{Coord, Settings as CoordSettings};
use super::emit::{Typing, make_emitter};
use super::handsfree::{PhraseSpotter, STOP_KEY};
use super::managed::Managed;
use super::render::Render;
use super::transformer::Transformer;
use super::{Mic, Out, open_capture};
use crate::assets;
use crate::cfg::{bool_at, ctx_key, f64_at, i64_at, str_at, strs_at};
use wldictate_io::kws::Stream;

/// Process-wide monotonic clock (`time.monotonic`).
pub fn monotonic() -> f64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ── Word fixes / lexicon (`lexicon_live.fixes`) ─────────────────────────────

fn apply(b: &Built, text: &str) -> String {
    match b {
        Built::Fixer(f) => f.apply(text),
        Built::Corrector(f, m) => m.apply(&f.apply(text)),
    }
}

/// The fixes for the current config file, rebuilt when it changes.
pub(super) fn fixes(text: &str) -> String {
    static LIVE: OnceLock<lexio::Live<Built>> = OnceLock::new();
    let live = LIVE.get_or_init(|| {
        lexio::Live::new(Built::Fixer(WordFixer::new(Vec::<(String, String)>::new())))
    });
    let path = wldictate_io::config_file::config_path();
    let built = live.get(&path.to_string_lossy(), |cfg| {
        lex::build(
            cfg,
            || lexio::read_mined(&lexio::mined_file(cfg)).map_err(|e| e.0),
            || match assets::common_words() {
                Ok(p) => common_sets(&p),
                Err(_) => (HashSet::new(), HashSet::new()),
            },
        )
    });
    match built {
        Ok(b) => apply(&b, text),
        Err(e) => {
            eprintln!("lexicon: {e}");
            text.to_owned()
        }
    }
}

// ── VAD ─────────────────────────────────────────────────────────────────────

pub(super) enum Vad {
    Silero(Box<Silero>),
    Energy(EnergyVad),
}

impl Vad {
    /// `make_vad`: Silero, falling back to energy unless "silero" was asked.
    pub(super) fn new(backend: &str) -> Result<Self, String> {
        if backend == "energy" {
            return Ok(Vad::Energy(EnergyVad::default()));
        }
        let env = assets::ort_library().and_then(|lib| init_runtime(&lib));
        let env = match env {
            Ok(env) => env,
            Err(e) if backend == "silero" => return Err(e),
            Err(e) => {
                eprintln!("WARNING: {e}; falling back to energy VAD");
                return Ok(Vad::Energy(EnergyVad::default()));
            }
        };
        Silero::new(&env, &assets::silero_model()?).map(|s| Vad::Silero(Box::new(s)))
    }

    pub(super) fn prob(&mut self, frame: &[f32]) -> Result<f64, String> {
        match self {
            Vad::Silero(s) => s.prob(frame).map(f64::from),
            Vad::Energy(e) => Ok(e.prob(frame)),
        }
    }
}

// ── Streaming engine host ───────────────────────────────────────────────────

struct ModelDecoder(Arc<Managed>);

impl Decoder for ModelDecoder {
    fn transcribe(&self, audio: &[f32], final_: bool, prompt: Option<&str>) -> DecodeResult {
        self.0.transcribe(audio, final_, prompt)
    }
}

struct Clock;

impl Timer for Clock {
    fn monotonic(&self) -> Result<f64, String> {
        Ok(monotonic())
    }
}

struct Host {
    fmt: TextFormatter,
    render: Arc<Render>,
    out: Out,
}

fn fix(t: String) -> Result<String, Infallible> {
    Ok(fixes(&t))
}

impl streaming::Host for Host {
    type Err = Infallible;
    fn clock(&mut self) -> Result<f64, Infallible> {
        Ok(monotonic())
    }
    fn fmt_on_utterance_start(&mut self) -> Result<(), Infallible> {
        self.fmt.on_utterance_start();
        Ok(())
    }
    fn fmt_set_lead(&mut self, lead: &str) -> Result<(), Infallible> {
        self.fmt.set_lead(lead);
        Ok(())
    }
    fn fmt_terminal(&mut self, punct: &str) -> Result<String, Infallible> {
        Ok(self.fmt.terminal(punct))
    }
    fn fmt_format_delta(&mut self, raw: &str) -> Result<String, Infallible> {
        self.fmt.format_delta(raw, fix)
    }
    fn fmt_peek(&mut self, raw: &str) -> Result<String, Infallible> {
        self.fmt.peek(raw, fix)
    }
    fn fmt_end_utterance(&mut self) -> Result<String, Infallible> {
        Ok(self.fmt.end_utterance())
    }
    fn emit(&mut self, text: &str) -> Result<bool, Infallible> {
        self.render.emit(text);
        Ok(true)
    }
    fn sync(&mut self, text: &str) -> Result<bool, Infallible> {
        Ok(self.render.sync(text))
    }
    fn begin_utterance(&mut self, carry: bool) -> Result<(), Infallible> {
        self.render.begin_utterance(carry);
        Ok(())
    }
    fn publish(&mut self, text: &str) -> Result<bool, Infallible> {
        self.render.publish(text);
        Ok(true)
    }
    fn on_commit(&mut self, text: &str) -> Result<(), Infallible> {
        self.out.emit("commit", Some(text), None);
        Ok(())
    }
    fn on_error(&mut self, msg: &str) -> Result<(), Infallible> {
        self.out.emit("error", None, Some(msg));
        Ok(())
    }
}

fn never<T>(r: Result<T, Infallible>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => match e {},
    }
}

// ── The session ─────────────────────────────────────────────────────────────

/// What a session thread is given.
pub struct Spec {
    pub cfg: Map,
    pub model: Arc<Managed>,
    pub captures: Arc<Mutex<CaptureManager<Mic>>>,
    pub device: Option<i64>,
    pub device_name: Option<String>,
    pub stop: Arc<AtomicBool>,
    pub keep_buffer: bool,
    pub out: Out,
    /// The hands-free spotter (stop phrase), when hands-free is on.
    pub spotter: Option<Arc<PhraseSpotter>>,
    /// Contextual mode: the LLM transformer (None: standard dictation).
    pub transformer: Option<Arc<Transformer>>,
}

struct LiveRun {
    out: Out,
    captures: Arc<Mutex<CaptureManager<Mic>>>,
    device: Option<i64>,
    device_name: Option<String>,
    capture: Option<Arc<Capture>>,
    stop: Arc<AtomicBool>,
    vad: Vad,
    gate: VadGate<Vec<f32>>,
    session: Session<Host, ThreadExecutor>,
    render: Arc<Render>,
    frame: Option<Vec<f32>>,
    stop_stream: Option<Stream>,
    result: Option<GateResult<Vec<f32>>>,
    model: Arc<Managed>,
    coord: Option<Coord>,
}

/// `min_silence_ms`: contextual mode uses a longer pause threshold so
/// thinking pauses don't fragment one message into separate transforms.
fn min_silence_ms(cfg: &Map, contextual: bool, default: f64) -> f64 {
    let v = f64_at(cfg, &["vad", "min_silence_ms"], default);
    let c = f64_at(cfg, &["contextual", "min_silence_ms"], 800.0);
    if contextual && c > 0.0 { v.max(c) } else { v }
}

fn gate_config(cfg: &Map, contextual: bool) -> GateConfig {
    let d = GateConfig::default();
    let v = |k: &str, def: f64| f64_at(cfg, &["vad", k], def);
    GateConfig {
        onset: v("onset", d.onset),
        offset: v("offset", d.offset),
        onset_frames: v("onset_frames", d.onset_frames),
        min_silence_ms: min_silence_ms(cfg, contextual, d.min_silence_ms),
        pre_roll_ms: v("pre_roll_ms", d.pre_roll_ms),
        max_utterance_s: v("max_utterance_s", d.max_utterance_s),
        speculative_silence_ms: v("speculative_silence_ms", d.speculative_silence_ms),
    }
}

fn options(cfg: &Map, live: bool, correcting: bool, contextual: bool) -> Options {
    let s = |k: &str, def: f64| f64_at(cfg, &["streaming", k], def);
    let b = |k: &str| bool_at(cfg, &["streaming", k], true);
    Options {
        infer_interval_s: s("infer_interval_s", 0.5),
        min_infer_interval_s: Some(s("min_infer_interval_s", 0.25)),
        min_new_audio_s: s("min_new_audio_s", 0.3),
        max_buffer_s: s("max_buffer_s", 8.0),
        min_speech_s: f64_at(cfg, &["vad", "min_speech_s"], 0.3),
        streaming_enabled: b("enabled") && live,
        correcting,
        settled: false, // set by the caller from typing.mode
        tail_confidence_min: s("tail_confidence_min", 0.3),
        verify_trims: b("verify_trims") && live,
        audio_context_s: if live { s("audio_context_s", 6.0) } else { 0.0 },
        // Contextual mode rewrites each utterance with an LLM; a held full
        // stop typed later would land outside the rewritten region.
        hold_period_s: if contextual {
            0.0
        } else if s("hold_period_s", 3.0) > 0.0
            && !bool_at(cfg, &["typing", "final_full_stop"], true)
        {
            // Never typed at the end, so it can wait for the next words
            // however long the pause is; they decide if it was real.
            f64::INFINITY
        } else {
            s("hold_period_s", 3.0)
        },
    }
}

pub(super) fn typing(cfg: &Map) -> Typing {
    let t = |k: &str| str_at(cfg, &["typing", k]).to_owned();
    Typing {
        mode: t("mode"),
        backend: t("backend"),
        timeout_s: f64_at(cfg, &["typing", "wtype_timeout_s"], 10.0),
        delay_ms: i64_at(cfg, &["typing", "wtype_delay_ms"], 6),
        press_delay_ms: i64_at(cfg, &["typing", "wtype_press_delay_ms"], 0),
        electron_workaround: bool_at(cfg, &["typing", "electron_workaround"], true),
        electron_classes: strs_at(cfg, &["typing", "electron_app_classes"]),
    }
}

impl LiveRun {
    fn new(s: &Spec) -> Result<Self, String> {
        let cfg = &s.cfg;
        // Contextual mode replaces utterances in place, which REQUIRES the
        // correcting emitter; force it regardless of typing.mode.
        let contextual = s.transformer.is_some();
        let mut typing = typing(cfg);
        if contextual {
            typing.mode = "correcting".into();
        }
        let correcting = matches!(typing.mode.as_str(), "correcting" | "settled");
        let settled = typing.mode == "settled";
        let render = Arc::new(Render::new(make_emitter(&typing), s.out.clone()));
        // Fresh formatter per session: spacing context never leaks across
        // toggles (the cursor may have moved anywhere in between).
        let fmt = TextFormatter::new(
            bool_at(cfg, &["typing", "sentence_trailing_space"], true),
            bool_at(cfg, &["typing", "capitalize_sentences"], true),
        )
        .with_full_stops(bool_at(cfg, &["typing", "full_stops"], true))
        .with_final_stop(bool_at(cfg, &["typing", "final_full_stop"], true));
        let vad = Vad::new(str_at(cfg, &["vad", "backend"]))?;
        let live = s.model.live_decodes();
        let host = Host {
            fmt,
            render: render.clone(),
            out: s.out.clone(),
        };
        let session = never(Session::new(
            host,
            ThreadExecutor::new(),
            Arc::new(ModelDecoder(s.model.clone())),
            Arc::new(Clock),
            &Options {
                settled,
                ..options(cfg, live, correcting, contextual)
            },
        ));
        let coord = s.transformer.as_ref().map(|tf| {
            let settings = CoordSettings {
                timeout_s: f64_at(cfg, &ctx_key("timeout_s"), 10.0),
                notify: bool_at(cfg, &ctx_key("notify"), true),
                stream: bool_at(cfg, &ctx_key("stream"), true),
            };
            Coord::new(tf.clone(), render.clone(), s.out.clone(), &settings)
        });
        Ok(Self {
            out: s.out.clone(),
            captures: s.captures.clone(),
            device: s.device,
            device_name: s.device_name.clone(),
            capture: None,
            stop: s.stop.clone(),
            vad,
            gate: VadGate::new(&gate_config(cfg, contextual)),
            session,
            render,
            frame: None,
            stop_stream: match &s.spotter {
                Some(sp) if sp.has(STOP_KEY) => Some(sp.new_stream()?),
                _ => None,
            },
            result: None,
            model: s.model.clone(),
            coord,
        })
    }

    fn capture(&self) -> Result<&Arc<Capture>, String> {
        self.capture.as_ref().ok_or_else(|| "no capture".into())
    }
}

impl Screen for LiveRun {
    type Err = String;
    fn correcting(&self) -> bool {
        self.render.correcting()
    }
    fn sync(&mut self, text: &str) -> Result<(), String> {
        self.render.sync(text);
        Ok(())
    }
    fn merge_previous(&mut self) -> Result<(), String> {
        self.render.merge_previous();
        Ok(())
    }
    fn press_key(&mut self, key: &str) -> Result<(), String> {
        self.render.press_key(key);
        Ok(())
    }
    fn reset_regions(&mut self) -> Result<(), String> {
        self.render.reset_regions();
        Ok(())
    }
    fn set_clipboard(&mut self, text: &str) -> Result<(), String> {
        self.render.set_clipboard(text);
        Ok(())
    }
    fn previous_logical(&mut self) -> Result<String, String> {
        Ok(self.render.previous_logical())
    }
    fn reseed(&mut self, text: &str) -> Result<(), String> {
        self.session.host.fmt.reseed(text);
        Ok(())
    }
    fn has_coordinator(&self) -> bool {
        self.coord.is_some()
    }
    fn submit(&mut self, text: &str, merge_all: bool) -> Result<(), String> {
        let c = self.coord.as_mut().ok_or("no transform coordinator")?;
        c.submit(text, merge_all, &mut self.session.host.fmt);
        Ok(())
    }
}

impl Live for LiveRun {
    fn emit(&mut self, ev: Event) -> Result<(), String> {
        match ev {
            Event::Log(m) => self.out.log(&m),
            Event::Error(m) => self.out.emit("error", None, Some(&m)),
            Event::Listening => self.out.emit("listening", None, None),
            Event::VoiceStop => self.out.emit("voice_stop", None, None),
            Event::Stopped => self.out.emit("stopped", None, None),
        }
        Ok(())
    }
    fn acquire(&mut self, flush: bool) -> Result<u32, String> {
        let mut caps = lock(&self.captures);
        let c = caps.acquire(
            &self.device,
            self.device_name.as_deref(),
            flush,
            open_capture,
        )?;
        let c = c.0.clone();
        let rate = c.sample_rate_in();
        self.capture = Some(c);
        Ok(rate)
    }
    fn release(&mut self) -> Result<(), String> {
        lock(&self.captures).release()
    }
    fn invalidate(&mut self) -> Result<(), String> {
        lock(&self.captures).invalidate()
    }
    fn ensure_model(&mut self) -> Result<(), String> {
        // Idle-unloaded: reload now; a stop meanwhile ends the session at
        // once (the reload goes on in the background).
        self.model.ensure_unless(&self.stop)
    }
    fn stopped(&mut self) -> Result<bool, String> {
        Ok(self.stop.load(Ordering::SeqCst))
    }
    fn frames(&mut self, timeout: f64, sink: &mut Sink<'_, Self, String>) -> Result<(), String> {
        let frames = self.capture()?.get_frames(Duration::from_secs_f64(timeout));
        for f in frames {
            self.frame = Some(f);
            if sink(self)? {
                break;
            }
        }
        self.frame = None;
        Ok(())
    }
    fn spot(&mut self) -> Result<bool, String> {
        let (Some(stream), Some(frame)) = (&self.stop_stream, &self.frame) else {
            return Ok(false);
        };
        Ok(stream.feed(frame).is_some_and(|h| h.key == STOP_KEY))
    }
    fn gate(&mut self) -> Result<Gate, String> {
        let frame = self.frame.clone().expect("called from the sink");
        let p = self.vad.prob(&frame)?;
        let r = self.gate.process(frame, p);
        let g = Gate {
            started: r.utterance_started,
            speech: !r.speech_frames.is_empty(),
            speculation_cancelled: r.speculation_cancelled,
            maybe_ended: r.utterance_maybe_ended,
            ended: r.utterance_ended,
            restarted: r.utterance_ended && r.utterance_restarted,
        };
        self.result = Some(r);
        Ok(g)
    }
    fn gate_flush(&mut self) -> Result<bool, String> {
        Ok(self.gate.flush().utterance_ended)
    }
    fn feed(&mut self) -> Result<(), String> {
        let r = self.result.as_ref().expect("gate ran first");
        if self.session.accepts_audio() {
            for f in &r.speech_frames {
                self.session.feed_frame(f);
            }
        }
        Ok(())
    }
    fn start_utterance(&mut self, carry: bool) -> Result<(), String> {
        never(self.session.start_utterance(carry));
        Ok(())
    }
    fn cancel_speculation(&mut self) -> Result<(), String> {
        self.session.cancel_speculation();
        Ok(())
    }
    fn speculate_final(&mut self) -> Result<(), String> {
        never(self.session.speculate_final());
        Ok(())
    }
    fn finalize(&mut self) -> Result<Option<String>, String> {
        Ok(never(self.session.finalize()))
    }
    fn discard_pending_period(&mut self) -> Result<(), String> {
        self.session.discard_pending_period();
        Ok(())
    }
    fn tick(&mut self) -> Result<(), String> {
        never(self.session.tick());
        Ok(())
    }
    fn session_stop(&mut self) -> Result<(), String> {
        never(self.session.stop());
        Ok(())
    }
    fn emitter_close(&mut self) -> Result<(), String> {
        self.render.close();
        Ok(())
    }
    fn cancel_pending(&mut self) -> Result<(), String> {
        if let Some(c) = self.coord.as_mut() {
            c.cancel_pending(&mut self.session.host.fmt);
        }
        Ok(())
    }
    fn prefetch(&mut self) -> Result<(), String> {
        if let Some(c) = self.coord.as_mut() {
            c.prefetch();
        }
        Ok(())
    }
    fn poll(&mut self) -> Result<(), String> {
        if let Some(c) = self.coord.as_mut() {
            c.poll(&mut self.session.host.fmt);
        }
        Ok(())
    }
    fn drain(&mut self) -> Result<(), String> {
        if let Some(c) = self.coord.as_mut() {
            c.drain(&mut self.session.host.fmt);
        }
        Ok(())
    }
    fn coordinator_shutdown(&mut self) -> Result<(), String> {
        if let Some(c) = self.coord.as_mut() {
            c.shutdown();
        }
        Ok(())
    }
    fn take_dropped(&mut self) -> Result<u64, String> {
        Ok(self.capture()?.take_dropped())
    }
    fn clock(&mut self) -> Result<f64, String> {
        Ok(monotonic())
    }
}

/// Run one live session to completion (the session thread's body).
pub fn run(spec: Spec) {
    let stop_phrase = str_at(&spec.cfg, &["hands_free", "stop_phrase"]).to_owned();
    let result = LiveRun::new(&spec).and_then(|mut live| {
        let s = session::Settings {
            stop_phrase: &stop_phrase,
            keep_buffer: spec.keep_buffer,
        };
        session::run(&mut live, &s)
    });
    if let Err(e) = result {
        spec.out
            .emit("error", None, Some(&format!("session failed: {e}")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_vad_and_settings() {
        let mut v = Vad::new("energy").unwrap();
        assert_eq!(v.prob(&[0.0; 512]).unwrap(), 0.0);
        let cfg = wldictate_core::config::defaults::config();
        let o = options(&cfg, false, true, false);
        assert!(!o.streaming_enabled && o.audio_context_s == 0.0);
        assert_eq!(gate_config(&cfg, false).min_silence_ms, 800.0);
        assert_eq!(typing(&cfg).electron_classes.len(), 10);
    }
}
