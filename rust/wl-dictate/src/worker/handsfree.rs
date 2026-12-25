//! Hands-free mode (`wldictate/handsfree.py`): the keyword spotter (built
//! in the background; the first use downloads the sherpa-onnx add-on and
//! the model), the wake listener between sessions and the in-session
//! stop-phrase stream.

use std::collections::VecDeque;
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
use wldictate_io::audio::Capture;
use wldictate_io::kws::{self, ModelFiles, Spotter, Stream};

use super::live::monotonic;
use super::load::install;
use super::{Mic, Out, fresh_flag, lock, open_capture};
use crate::cfg::{bool_at, f64_at, str_at};

pub const WAKE_KEY: &str = "WAKE";
pub const STOP_KEY: &str = "STOP";
const C_API: &str = "site/sherpa_onnx/lib/libsherpa-onnx-c-api.so";
/// After a failed mic open, wait this long before the listener retries.
const LISTENER_RETRY_S: f64 = 5.0;
const LISTENER_JOIN: Duration = Duration::from_secs(2);
const JOIN_POLL: Duration = Duration::from_millis(10);
const FRAME_WAIT: Duration = Duration::from_millis(100);
/// The capture's frame size (samples at 16 kHz).
const FRAME_LEN: usize = 512;
/// A failed spotter build (offline, bad phrase) is retried this much later.
const PREPARE_RETRY_S: f64 = 60.0;
/// A session start this soon after a wake keeps the audio queued since the
/// wake phrase (the user's first words).
const WAKE_KEEP_AUDIO_S: f64 = 3.0;
const NEVER: f64 = -1e9;
/// The spotter fires 0.3-0.6 s after the wake phrase ends (measured), so
/// the listener keeps the frames it read this far back and hands those
/// past the phrase to the session: words said with no pause after it.
const READ_KEEP_S: f64 = 2.0;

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
/// consuming audio the moment the phrase is spotted and hands back what it
/// read past the phrase, so speech right after "hey dictate" reaches the
/// session.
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
        let stop = fresh_flag(&mut self.stop);
        let (failed_at, woke_at) = (self.failed_at.clone(), self.woke_at.clone());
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
                if listen(&spotter, &capture, &stop, &out) {
                    *lock(&woke_at) = monotonic();
                    out.emit("wake", None, None);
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

/// Feed the mic to the spotter until the wake phrase (true) or `stop`.
/// On the wake, the audio read past the phrase goes back to `capture`.
fn listen(spotter: &PhraseSpotter, capture: &Capture, stop: &AtomicBool, out: &Out) -> bool {
    let stream = match spotter.new_stream() {
        Ok(s) => s,
        Err(e) => {
            out.emit("error", None, Some(&e));
            return false;
        }
    };
    let keep = (READ_KEEP_S * f64::from(kws::SAMPLE_RATE) / FRAME_LEN as f64).ceil() as usize;
    let mut read = VecDeque::with_capacity(keep);
    let mut fed = 0;
    while !stop.load(Ordering::SeqCst) {
        let mut frames = capture.get_frames(FRAME_WAIT).into_iter();
        while let Some(frame) = frames.next() {
            let hit = stream.feed(&frame);
            fed += frame.len();
            if read.len() == keep {
                read.pop_front();
            }
            read.push_back(frame);
            if let Some(h) = hit.filter(|h| h.key == WAKE_KEY) {
                let mut back = h.end_s.map_or_else(Vec::new, |end| past(&read, fed, end));
                back.extend(frames); // read, not fed yet
                capture.unread(back);
                return true;
            }
            if stop.load(Ordering::SeqCst) {
                return false;
            }
        }
    }
    false
}

/// The frames of `read` (the last frames fed, `fed` samples in all) past
/// the phrase's end `end_s`, cut at the nearest frame boundary. The end
/// runs up to 0.05 s late (measured), which keeps the phrase's last sound
/// out; an end 0.08 s later cut short first words like "he" (e2e). None
/// when the phrase would end outside `read`: no time to trust.
fn past(read: &VecDeque<Vec<f32>>, fed: usize, end_s: f64) -> Vec<Vec<f32>> {
    let rate = f64::from(kws::SAMPLE_RATE);
    let kept = read.iter().map(Vec::len).sum::<usize>();
    let oldest = fed.saturating_sub(kept);
    let from = end_s * rate;
    if !(oldest as f64..=fed as f64).contains(&from) {
        return Vec::new();
    }
    let mut start = oldest;
    let mut out = Vec::new();
    for f in read {
        if (start + f.len() / 2) as f64 >= from {
            out.push(f.clone());
        }
        start += f.len();
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames 0.., `FRAME_LEN` samples each, valued by their index.
    fn read(n: usize) -> VecDeque<Vec<f32>> {
        (0..n).map(|i| vec![i as f32; FRAME_LEN]).collect()
    }

    fn ids(frames: &[Vec<f32>]) -> Vec<usize> {
        frames.iter().map(|f| f[0] as usize).collect()
    }

    /// 20 frames fed (0.64 s), all kept: the phrase ends at 0.32 s, the
    /// start of frame 10.
    #[test]
    fn hands_back_what_follows_the_phrase() {
        let r = read(20);
        assert_eq!(
            ids(&past(&r, 20 * FRAME_LEN, 0.32)),
            (10..20).collect::<Vec<_>>()
        );
    }

    /// Only the last 5 frames kept (15..20 of 20 fed): the phrase ends at
    /// 0.5 s = frame 15.6, the nearest boundary 16.
    #[test]
    fn counts_from_the_frames_kept() {
        let mut r = read(20);
        r.drain(..15);
        assert_eq!(ids(&past(&r, 20 * FRAME_LEN, 0.5)), [16, 17, 18, 19]);
    }

    /// A phrase ending before the oldest frame kept (or a broken time)
    /// hands back nothing rather than audio that may hold the phrase.
    #[test]
    fn an_end_before_the_frames_kept_hands_back_nothing() {
        let mut r = read(20);
        r.drain(..15);
        assert!(past(&r, 20 * FRAME_LEN, 0.4).is_empty());
    }

    #[test]
    fn a_phrase_ending_after_the_audio_hands_back_nothing() {
        assert!(past(&read(20), 20 * FRAME_LEN, 0.7).is_empty());
    }
}
