//! Hands-free mode (`wldictate/handsfree.py`): the keyword spotter (built
//! in the background; the first use downloads the sherpa-onnx add-on and
//! the model), the wake listener between sessions and the in-session
//! stop-phrase stream.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use wldictate_core::config::raw::Map;
use wldictate_core::handsfree::{keywords_text, usable_phrases};
use wldictate_core::spm;
use wldictate_core::worker::capture::CaptureManager;
use wldictate_engines::addons;
use wldictate_engines::kws_model::{self, BPE, TOKENS, model_files};
use wldictate_io::kws::{ModelFiles, Spotter, Stream};

use super::live::monotonic;
use super::load::install;
use super::{Mic, Out, lock, open_capture};
use crate::cfg::{bool_at, f64_at, str_at};

pub const WAKE_KEY: &str = "WAKE";
pub const STOP_KEY: &str = "STOP";
const C_API: &str = "site/sherpa_onnx/lib/libsherpa-onnx-c-api.so";
/// After a failed mic open, wait this long before the listener retries.
const LISTENER_RETRY_S: f64 = 5.0;
const LISTENER_JOIN: Duration = Duration::from_secs(2);
const JOIN_POLL: Duration = Duration::from_millis(10);
const FRAME_WAIT: Duration = Duration::from_millis(100);
/// A failed spotter build (offline, bad phrase) is retried this much later.
const PREPARE_RETRY_S: f64 = 60.0;
/// A session start this soon after a wake keeps the audio queued since the
/// wake phrase (the user's first words).
const WAKE_KEEP_AUDIO_S: f64 = 3.0;
const NEVER: f64 = -1e9;

/// Spots a fixed set of phrases (`PhraseSpotter`).
pub struct PhraseSpotter {
    spotter: Arc<Spotter>,
    keys: Vec<String>,
}

impl PhraseSpotter {
    fn build(cfg: &Map, out: &Out) -> Result<Self, String> {
        let mut host = super::load::Host::new(cfg, out);
        let dir = install(&mut host, &addons::handsfree(), "wake word engine")
            .map_err(|e| format!("wake word engine download failed: {e}"))?;
        let model = kws_model::ensure_model(&mut |m| out.log(m))?;
        let phrases = vec![
            (
                WAKE_KEY.to_owned(),
                str_at(cfg, &["hands_free", "wake_phrase"]).to_owned(),
            ),
            (
                STOP_KEY.to_owned(),
                str_at(cfg, &["hands_free", "stop_phrase"]).to_owned(),
            ),
        ];
        let usable = usable_phrases(&phrases);
        if usable.is_empty() {
            return Err("no usable wake/stop phrase configured".into());
        }
        let bpe = std::fs::read(model.join(BPE)).map_err(|e| e.to_string())?;
        let bpe = spm::Model::parse(&bpe)?;
        let keywords = keywords_text(&bpe, &usable);
        let f = model_files();
        let files = ModelFiles {
            tokens: &model.join(TOKENS),
            encoder: &model.join(&f[2]),
            decoder: &model.join(&f[3]),
            joiner: &model.join(&f[4]),
        };
        let spotter = Spotter::new(
            &dir.join(C_API),
            &files,
            &keywords,
            f64_at(cfg, &["hands_free", "wake_threshold"], 0.15) as f32,
            f64_at(cfg, &["hands_free", "wake_score"], 2.0) as f32,
        )
        .map_err(|e| format!("keyword spotter failed to load: {e}"))?;
        Ok(Self {
            spotter,
            keys: usable.into_iter().map(|(k, _)| k).collect(),
        })
    }

    pub fn has(&self, key: &str) -> bool {
        self.keys.iter().any(|k| k == key)
    }

    pub fn new_stream(&self) -> Result<Stream, String> {
        self.spotter.new_stream()
    }
}

type Captures = Arc<Mutex<CaptureManager<Mic>>>;
type MicSel = Arc<Mutex<(Option<i64>, Option<String>)>>;

/// The listener thread between sessions (`WakeListener`). It stops
/// consuming audio the moment the phrase is spotted, so speech right after
/// "hey dictate" stays queued in the capture for the session.
struct Listener {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    failed_at: Arc<Mutex<f64>>,
    woke_at: Arc<Mutex<f64>>,
}

impl Listener {
    fn running(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| !t.is_finished())
    }

    fn start(&mut self, spotter: Arc<PhraseSpotter>, captures: Captures, mic: MicSel, out: Out) {
        if self.running() || monotonic() - *lock(&self.failed_at) < LISTENER_RETRY_S {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
        let (stop, failed_at, woke_at) = (
            self.stop.clone(),
            self.failed_at.clone(),
            self.woke_at.clone(),
        );
        let report = out.clone();
        let t = std::thread::Builder::new()
            .name("wake-listener".into())
            .spawn(move || {
                let capture = {
                    let (device, name) = lock(&mic).clone();
                    let mut caps = lock(&captures);
                    caps.acquire(&device, name.as_deref(), true, open_capture)
                        .map(|c| c.0.clone())
                };
                let capture = match capture {
                    Ok(c) => c,
                    Err(e) => {
                        *lock(&failed_at) = monotonic();
                        let msg = format!("wake listener could not open the microphone: {e}");
                        out.emit("error", None, Some(&msg));
                        return;
                    }
                };
                let stream = match spotter.new_stream() {
                    Ok(s) => s,
                    Err(e) => return out.emit("error", None, Some(&e)),
                };
                while !stop.load(Ordering::SeqCst) {
                    for frame in capture.get_frames(FRAME_WAIT) {
                        if stream.feed(&frame).as_deref() == Some(WAKE_KEY) {
                            *lock(&woke_at) = monotonic();
                            out.emit("wake", None, None);
                            return;
                        }
                        if stop.load(Ordering::SeqCst) {
                            return;
                        }
                    }
                }
            });
        match t {
            Ok(t) => self.thread = Some(t),
            Err(e) => report.emit("error", None, Some(&e.to_string())),
        }
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let deadline = std::time::Instant::now() + LISTENER_JOIN;
            while !t.is_finished() && std::time::Instant::now() < deadline {
                std::thread::sleep(JOIN_POLL);
            }
            if t.is_finished() {
                let _ = t.join();
            }
        }
    }
}

/// Worker-side owner of the spotter and the listener (`HandsFreeController`).
pub struct HandsFree {
    cfg: Map,
    out: Out,
    captures: Captures,
    mic: MicSel,
    pub enabled: bool,
    spotter: Arc<Mutex<Option<Arc<PhraseSpotter>>>>,
    preparing: Arc<AtomicBool>,
    failed_at: Arc<Mutex<f64>>,
    listener: Option<Listener>,
}

impl HandsFree {
    pub fn new(cfg: &Map, out: Out, captures: Captures, mic: MicSel) -> Self {
        Self {
            enabled: bool_at(cfg, &["hands_free", "wake_word"], false),
            cfg: cfg.clone(),
            out,
            captures,
            mic,
            spotter: Arc::default(),
            preparing: Arc::default(),
            failed_at: Arc::new(Mutex::new(-PREPARE_RETRY_S)),
            listener: None,
        }
    }

    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.pause();
        }
        self.out
            .log(&format!("wake word {}", if on { "on" } else { "off" }));
    }

    /// Spotter for the in-session stop phrase (hands-free mode only).
    pub fn session_spotter(&self) -> Option<Arc<PhraseSpotter>> {
        if self.enabled {
            lock(&self.spotter).clone()
        } else {
            None
        }
    }

    /// No session running: keep the wake listener alive.
    pub fn idle_tick(&mut self) {
        if !self.enabled {
            return;
        }
        let Some(spotter) = lock(&self.spotter).clone() else {
            self.prepare_async();
            return;
        };
        let l = self.listener.get_or_insert_with(|| Listener {
            stop: Arc::default(),
            thread: None,
            failed_at: Arc::new(Mutex::new(-LISTENER_RETRY_S)),
            woke_at: Arc::new(Mutex::new(NEVER)),
        });
        l.start(
            spotter,
            self.captures.clone(),
            self.mic.clone(),
            self.out.clone(),
        );
    }

    /// Stop listening (a session is starting). True when the start was
    /// caused by a wake within WAKE_KEEP_AUDIO_S (keep the queued audio).
    pub fn pause(&mut self) -> bool {
        let Some(l) = self.listener.as_mut() else {
            return false;
        };
        l.stop();
        let mut at = lock(&l.woke_at);
        let woke = monotonic() - *at < WAKE_KEEP_AUDIO_S;
        *at = NEVER; // one start per wake
        woke
    }

    fn prepare_async(&self) {
        if monotonic() - *lock(&self.failed_at) < PREPARE_RETRY_S
            || self.preparing.swap(true, Ordering::SeqCst)
        {
            return;
        }
        let (cfg, out) = (self.cfg.clone(), self.out.clone());
        let (slot, preparing, failed_at) = (
            self.spotter.clone(),
            self.preparing.clone(),
            self.failed_at.clone(),
        );
        let spawned = std::thread::Builder::new()
            .name("kws-prepare".into())
            .spawn(move || {
                match PhraseSpotter::build(&cfg, &out) {
                    Ok(s) => {
                        *lock(&slot) = Some(Arc::new(s));
                        let phrase = str_at(&cfg, &["hands_free", "wake_phrase"]);
                        out.log(&format!("wake word ready: say \"{phrase}\""));
                    }
                    Err(e) => {
                        *lock(&failed_at) = monotonic();
                        out.emit("error", None, Some(&format!("wake word unavailable: {e}")));
                    }
                }
                preparing.store(false, Ordering::SeqCst);
            });
        if spawned.is_err() {
            self.preparing.store(false, Ordering::SeqCst);
        }
    }
}
