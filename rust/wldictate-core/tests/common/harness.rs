//! Streaming-session test harness shared by the ported streaming,
//! trim and contextual-session suites: scripted decoders, a host with a fake
//! clock, and the pytest `Harness` / `CorrectingHarness`. [CA]
#![allow(dead_code)]

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::sleep;
use std::time::{Duration, Instant};

use super::Correcting;
use wldictate_core::streaming::{
    DecodeResult, Decoder, Host, Options, Session, ThreadExecutor, Timer,
};
use wldictate_core::textproc::TextFormatter;
use wldictate_core::word::{SAMPLE_RATE, Word};

pub fn w(text: &str, start: f64, end: f64) -> Word {
    Word::new(text, start, end, 0.9)
}

pub fn wp(text: &str, start: f64, end: f64, prob: f64) -> Word {
    Word::new(text, start, end, prob)
}

// ── decoders ─────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct Call {
    pub samples: usize,
    pub final_: bool,
    pub prompt: Option<String>,
}

/// A decoder defined by a closure over `(audio, final)`.
pub type CustomFn = Box<dyn Fn(&[f32], bool) -> Vec<Word> + Send + Sync>;

pub enum Kind {
    /// `FakeTranscriber`: pops the script, repeats the last entry.
    Script,
    /// Like a real decoder: transcribes whatever window it is given; one
    /// word `w<j>` is spoken every 0.5 s of stream time.
    Timeline(Arc<AtomicUsize>),
    /// Script, after a 50 ms sleep.
    Slow,
    /// Always raises.
    Boom,
    /// Script for interim decodes, raises on the final one.
    FinalBoom,
    /// `first` for a lone utterance, `joined` once the previous utterance's
    /// audio is prepended (input >= 1.3 s).
    Context(Vec<Word>, Vec<Word>),
    /// Any decoder: `f(audio, final)`.
    Custom(CustomFn),
}

pub struct Fake {
    kind: Kind,
    script: Mutex<(VecDeque<Vec<Word>>, Vec<Word>)>,
    calls: Mutex<Vec<Call>>,
}

impl Fake {
    pub fn new(kind: Kind, script: Vec<Vec<Word>>) -> Arc<Self> {
        Arc::new(Self {
            kind,
            script: Mutex::new((script.into(), vec![])),
            calls: Mutex::default(),
        })
    }

    pub fn script(script: Vec<Vec<Word>>) -> Arc<Self> {
        Self::new(Kind::Script, script)
    }

    pub fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    pub fn record(&self, audio: &[f32], final_: bool, prompt: Option<&str>) {
        self.calls.lock().unwrap().push(Call {
            samples: audio.len(),
            final_,
            prompt: prompt.map(str::to_owned),
        });
    }

    pub fn next_scripted(&self) -> Vec<Word> {
        let mut g = self.script.lock().unwrap();
        if let Some(next) = g.0.pop_front() {
            g.1 = next;
        }
        g.1.clone()
    }
}

impl Decoder for Fake {
    fn transcribe(&self, audio: &[f32], final_: bool, prompt: Option<&str>) -> DecodeResult {
        match &self.kind {
            Kind::Boom => Err("boom".into()),
            Kind::FinalBoom if final_ => Err("boom".into()),
            Kind::Script | Kind::FinalBoom => {
                self.record(audio, final_, prompt);
                Ok(self.next_scripted())
            }
            Kind::Slow => {
                sleep(Duration::from_millis(50));
                self.record(audio, final_, prompt);
                Ok(self.next_scripted())
            }
            Kind::Timeline(fed) => {
                self.record(audio, final_, prompt);
                let rate = SAMPLE_RATE as f64;
                let fed = fed.load(Ordering::SeqCst) as f64;
                let start = (fed - audio.len() as f64) / rate;
                let end = fed / rate;
                let mut words = vec![];
                let mut j = 0;
                while f64::from(j) * 0.5 + 0.4 <= end {
                    let t = f64::from(j) * 0.5;
                    if t >= start {
                        words.push(w(&format!(" w{j}"), t - start, t + 0.4 - start));
                    }
                    j += 1;
                }
                Ok(words)
            }
            Kind::Custom(f) => {
                self.record(audio, final_, prompt);
                Ok(f(audio, final_))
            }
            Kind::Context(first, joined) => {
                self.record(audio, final_, prompt);
                let joined_len = (1.3 * (SAMPLE_RATE as f64)) as usize;
                Ok(if audio.len() >= joined_len {
                    joined.clone()
                } else {
                    first.clone()
                })
            }
        }
    }
}

pub struct Wall(Instant);

impl Timer for Wall {
    fn monotonic(&self) -> Result<f64, String> {
        Ok(self.0.elapsed().as_secs_f64())
    }
}

// ── host ─────────────────────────────────────────────────────────────────

pub struct H {
    pub now: f64,
    pub fmt: TextFormatter,
    /// `CaptureEmitter` output (append-only mode).
    pub out: Vec<String>,
    /// Correcting mode: `CorrectingEmitter` over a screen device.
    pub corr: Option<Correcting>,
    pub commits: Vec<String>,
    pub errors: Vec<String>,
}

impl Host for H {
    type Err = Infallible;
    fn clock(&mut self) -> Result<f64, Infallible> {
        Ok(self.now)
    }
    fn fmt_on_utterance_start(&mut self) -> Result<(), Infallible> {
        self.fmt.on_utterance_start();
        Ok(())
    }
    fn fmt_set_lead(&mut self, lead: &str) -> Result<(), Infallible> {
        self.fmt.set_lead(lead);
        Ok(())
    }
    fn fmt_terminal(&mut self, p: &str) -> Result<String, Infallible> {
        Ok(self.fmt.terminal(p))
    }
    fn fmt_format_delta(&mut self, raw: &str) -> Result<String, Infallible> {
        self.fmt.format_delta(raw, Ok)
    }
    fn fmt_peek(&mut self, raw: &str) -> Result<String, Infallible> {
        self.fmt.peek(raw, Ok)
    }
    fn fmt_end_utterance(&mut self) -> Result<String, Infallible> {
        Ok(self.fmt.end_utterance())
    }
    fn emit(&mut self, text: &str) -> Result<bool, Infallible> {
        Ok(match &mut self.corr {
            Some(c) => c.emit(text),
            None => {
                self.out.push(text.to_owned());
                true
            }
        })
    }
    fn sync(&mut self, text: &str) -> Result<bool, Infallible> {
        Ok(self.corr.as_mut().is_some_and(|c| c.sync(text)))
    }
    fn begin_utterance(&mut self, carry: bool) -> Result<(), Infallible> {
        if let Some(c) = &mut self.corr {
            c.begin_utterance(carry);
        }
        Ok(())
    }
    fn publish(&mut self, _: &str) -> Result<bool, Infallible> {
        Ok(false)
    }
    fn on_commit(&mut self, text: &str) -> Result<(), Infallible> {
        self.commits.push(text.to_owned());
        Ok(())
    }
    fn on_error(&mut self, msg: &str) -> Result<(), Infallible> {
        self.errors.push(msg.to_owned());
        Ok(())
    }
}

// ── harness ──────────────────────────────────────────────────────────────

pub struct Harness {
    pub s: Session<H, ThreadExecutor>,
    pub fake: Arc<Fake>,
    pub fed: Arc<AtomicUsize>,
}

impl Harness {
    pub fn build(
        fake: Arc<Fake>,
        fed: Arc<AtomicUsize>,
        correcting: bool,
        tune: impl Fn(&mut Options),
    ) -> Self {
        let mut o = Options {
            infer_interval_s: 0.5,
            min_new_audio_s: 0.1,
            min_speech_s: 0.1,
            correcting,
            ..Options::default()
        };
        tune(&mut o);
        let host = H {
            now: 0.0,
            // Capitalisation off: the tests assert on lowercase fixture
            // words to exercise agreement/commit/trim logic, not casing.
            fmt: TextFormatter::new(true, false),
            out: vec![],
            corr: correcting.then(Correcting::default),
            commits: vec![],
            errors: vec![],
        };
        let s = Session::new(
            host,
            ThreadExecutor::new(),
            fake.clone(),
            Arc::new(Wall(Instant::now())),
            &o,
        )
        .unwrap();
        Self { s, fake, fed }
    }

    pub fn new(script: Vec<Vec<Word>>) -> Self {
        Self::with(script, |_| {})
    }

    pub fn with(script: Vec<Vec<Word>>, tune: impl Fn(&mut Options)) -> Self {
        Self::build(Fake::script(script), Arc::default(), false, tune)
    }

    pub fn correcting(script: Vec<Vec<Word>>) -> Self {
        Self::correcting_with(script, |_| {})
    }

    pub fn correcting_with(script: Vec<Vec<Word>>, tune: impl Fn(&mut Options)) -> Self {
        Self::build(Fake::script(script), Arc::default(), true, tune)
    }

    pub fn timeline(correcting: bool, tune: impl Fn(&mut Options)) -> Self {
        let fed = Arc::new(AtomicUsize::new(0));
        Self::build(
            Fake::new(Kind::Timeline(fed.clone()), vec![]),
            fed,
            correcting,
            tune,
        )
    }

    /// `session._transcriber = fake`.
    pub fn swap(&mut self, fake: Arc<Fake>) {
        self.s.shared().set_decoder(fake.clone());
        self.fake = fake;
    }

    pub fn feed(&mut self, frame: &[f32]) {
        self.fed.fetch_add(frame.len(), Ordering::SeqCst);
        if self.s.accepts_audio() {
            self.s.feed_frame(frame);
        }
    }

    pub fn silence(&mut self, seconds: f64) {
        self.feed(&vec![0.0; (seconds * (SAMPLE_RATE as f64)) as usize]);
    }

    /// Feed audio in 0.1 s chunks, ticking (and settling) each step.
    pub fn speak(&mut self, seconds: f64) {
        let step = 0.1;
        let chunk = vec![0.0f32; (step * (SAMPLE_RATE as f64)) as usize];
        for _ in 0..(seconds / step) as usize {
            self.feed(&chunk);
            self.s.host.now += step;
            self.s.tick().unwrap();
            self.settle();
            self.s.tick().unwrap();
        }
    }

    pub fn settle(&self) {
        if let Some((h, _)) = self.s.inflight() {
            let _ = h.wait(2.0);
        }
    }

    pub fn start(&mut self) {
        self.s.start_utterance(false).unwrap();
    }

    pub fn finalize(&mut self) -> Option<String> {
        self.s.finalize().unwrap()
    }

    pub fn text(&self) -> String {
        match &self.s.host.corr {
            Some(c) => c.device.screen.clone(),
            None => self.s.host.out.concat(),
        }
    }

    pub fn ops(&self) -> &[(i64, String)] {
        &self.s.host.corr.as_ref().unwrap().device.ops
    }

    pub fn device(&mut self) -> &mut super::Device {
        &mut self.s.host.corr.as_mut().unwrap().device
    }
}

pub fn words_of(h: &Harness) -> Vec<String> {
    h.text().split_whitespace().map(str::to_owned).collect()
}
