//! Ported from the removed `tests/test_streaming.py`: the LocalAgreement
//! streaming session against scripted decoders, in append-only and
//! correcting mode, with speculative finalize, adaptive cadence, the
//! confidence gate, the first-paint fast path and pause continuity. [REH][PA]

mod common;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::sleep;
use std::time::{Duration, Instant};

use common::Correcting;
use wldictate_core::streaming::{
    DecodeResult, Decoder, Host, Options, Session, ThreadExecutor, Timer,
};
use wldictate_core::textproc::TextFormatter;
use wldictate_core::word::{SAMPLE_RATE, Word};

fn w(text: &str, start: f64, end: f64) -> Word {
    Word::new(text, start, end, 0.9)
}

fn wp(text: &str, start: f64, end: f64, prob: f64) -> Word {
    Word::new(text, start, end, prob)
}

// ── decoders ─────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct Call {
    pub samples: usize,
    pub final_: bool,
    pub prompt: Option<String>,
}

enum Kind {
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
}

struct Fake {
    kind: Kind,
    script: Mutex<(VecDeque<Vec<Word>>, Vec<Word>)>,
    calls: Mutex<Vec<Call>>,
}

impl Fake {
    fn new(kind: Kind, script: Vec<Vec<Word>>) -> Arc<Self> {
        Arc::new(Self {
            kind,
            script: Mutex::new((script.into(), vec![])),
            calls: Mutex::default(),
        })
    }

    fn script(script: Vec<Vec<Word>>) -> Arc<Self> {
        Self::new(Kind::Script, script)
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    fn record(&self, audio: &[f32], final_: bool, prompt: Option<&str>) {
        self.calls.lock().unwrap().push(Call {
            samples: audio.len(),
            final_,
            prompt: prompt.map(str::to_owned),
        });
    }

    fn next_scripted(&self) -> Vec<Word> {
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

struct Wall(Instant);

impl Timer for Wall {
    fn monotonic(&self) -> Result<f64, String> {
        Ok(self.0.elapsed().as_secs_f64())
    }
}

// ── host ─────────────────────────────────────────────────────────────────

struct H {
    now: f64,
    fmt: TextFormatter,
    /// `CaptureEmitter` output (append-only mode).
    out: Vec<String>,
    /// Correcting mode: `CorrectingEmitter` over a screen device.
    corr: Option<Correcting>,
    commits: Vec<String>,
    errors: Vec<String>,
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

struct Harness {
    s: Session<H, ThreadExecutor>,
    fake: Arc<Fake>,
    fed: Arc<AtomicUsize>,
}

impl Harness {
    fn build(fake: Arc<Fake>, fed: Arc<AtomicUsize>, correcting: bool, tune: impl Fn(&mut Options)) -> Self {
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

    fn new(script: Vec<Vec<Word>>) -> Self {
        Self::with(script, |_| {})
    }

    fn with(script: Vec<Vec<Word>>, tune: impl Fn(&mut Options)) -> Self {
        Self::build(Fake::script(script), Arc::default(), false, tune)
    }

    fn correcting(script: Vec<Vec<Word>>) -> Self {
        Self::correcting_with(script, |_| {})
    }

    fn correcting_with(script: Vec<Vec<Word>>, tune: impl Fn(&mut Options)) -> Self {
        Self::build(Fake::script(script), Arc::default(), true, tune)
    }

    fn timeline(correcting: bool, tune: impl Fn(&mut Options)) -> Self {
        let fed = Arc::new(AtomicUsize::new(0));
        Self::build(Fake::new(Kind::Timeline(fed.clone()), vec![]), fed, correcting, tune)
    }

    /// `session._transcriber = fake`.
    fn swap(&mut self, fake: Arc<Fake>) {
        self.s.shared().set_decoder(fake.clone());
        self.fake = fake;
    }

    fn feed(&mut self, frame: &[f32]) {
        self.fed.fetch_add(frame.len(), Ordering::SeqCst);
        if self.s.accepts_audio() {
            self.s.feed_frame(frame);
        }
    }

    fn silence(&mut self, seconds: f64) {
        self.feed(&vec![0.0; (seconds * (SAMPLE_RATE as f64)) as usize]);
    }

    /// Feed audio in 0.1 s chunks, ticking (and settling) each step.
    fn speak(&mut self, seconds: f64) {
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

    fn settle(&self) {
        if let Some((h, _)) = self.s.inflight() {
            let _ = h.wait(2.0);
        }
    }

    fn start(&mut self) {
        self.s.start_utterance(false).unwrap();
    }

    fn finalize(&mut self) -> Option<String> {
        self.s.finalize().unwrap()
    }

    fn text(&self) -> String {
        match &self.s.host.corr {
            Some(c) => c.device.screen.clone(),
            None => self.s.host.out.concat(),
        }
    }

    fn ops(&self) -> &[(i64, String)] {
        &self.s.host.corr.as_ref().unwrap().device.ops
    }

    fn device(&mut self) -> &mut common::Device {
        &mut self.s.host.corr.as_mut().unwrap().device
    }
}

fn words_of(h: &Harness) -> Vec<String> {
    h.text().split_whitespace().map(str::to_owned).collect()
}

// ── tests ────────────────────────────────────────────────────────────────

#[test]
fn local_agreement_commits_stable_prefix() {
    let mut h = Harness::new(vec![
        vec![w(" a", 0.0, 0.2), w(" b", 0.2, 0.4)],
        vec![w(" a", 0.0, 0.2), w(" b", 0.2, 0.4), w(" c", 0.4, 0.6)],
        vec![
            w(" a", 0.0, 0.2),
            w(" b", 0.2, 0.4),
            w(" c", 0.4, 0.6),
            w(" d", 0.6, 0.8),
        ],
    ]);
    h.start();
    h.speak(2.0);
    h.finalize();
    assert_eq!(h.text(), "a b c d");
    assert_eq!(h.s.host.commits, ["a b", " c", " d"]);
}

#[test]
fn unstable_words_not_committed_until_agreement() {
    let mut h = Harness::new(vec![
        vec![w(" the", 0.0, 0.2), w(" quit", 0.2, 0.5)],
        vec![w(" the", 0.0, 0.2), w(" quick", 0.2, 0.5)],
        vec![w(" the", 0.0, 0.2), w(" quick", 0.2, 0.5)],
    ]);
    h.start();
    h.speak(2.0);
    assert!(!h.text().contains("quit "));
    assert!(h.text().starts_with("the"));
    h.finalize();
    assert_eq!(h.text(), "the quick");
}

#[test]
fn finalize_commits_tail_without_agreement() {
    let mut h = Harness::new(vec![
        vec![w(" one", 0.0, 0.3)],
        vec![w(" one", 0.0, 0.3), w(" two", 0.3, 0.6)],
    ]);
    h.start();
    h.speak(1.0);
    h.finalize();
    assert_eq!(h.text(), "one two");
}

#[test]
fn short_utterance_skipped() {
    let mut h = Harness::with(vec![vec![w(" noise", 0.0, 0.1)]], |o| o.min_speech_s = 0.5);
    h.start();
    h.silence(0.2);
    h.finalize();
    assert_eq!(h.text(), "");
    assert!(h.fake.calls().is_empty(), "no decode should have run");
}

#[test]
fn backpressure_skips_ticks_while_decode_inflight() {
    let mut h = Harness::new(vec![]);
    let slow = Fake::new(Kind::Slow, vec![vec![w(" x", 0.0, 0.2)]]);
    h.swap(slow.clone());
    h.start();
    for _ in 0..20 {
        h.silence(0.1);
        h.s.host.now += 0.1;
        h.s.tick().unwrap();
    }
    assert!(slow.calls().len() <= 2, "{} decodes", slow.calls().len());
    h.settle();
    h.finalize();
}

fn assert_trim_keeps_text(mut h: Harness) {
    h.start();
    h.speak(15.0);
    let cap = ((6.0 + 1.5) * (SAMPLE_RATE as f64)) as usize;
    assert!(h.s.buffer().len() <= cap, "buffer {}", h.s.buffer().len());
    h.finalize();
    let words = words_of(&h);
    assert!(words.len() >= 25, "{} words", words.len());
    let want: Vec<String> = (0..words.len()).map(|i| format!("w{i}")).collect();
    assert_eq!(words, want);
}

#[test]
fn buffer_trim_bounds_decode_cost_and_keeps_text() {
    assert_trim_keeps_text(Harness::timeline(false, |o| o.max_buffer_s = 6.0));
}

#[test]
fn stale_decode_from_previous_utterance_dropped() {
    let mut h = Harness::new(vec![
        vec![w(" old", 0.0, 0.3)],
        vec![w(" old", 0.0, 0.3)],
        vec![w(" new", 0.0, 0.3)],
        vec![w(" new", 0.0, 0.3)],
    ]);
    h.start();
    h.speak(0.6);
    h.finalize();
    let first = h.text();
    h.start();
    h.speak(0.6);
    h.finalize();
    assert_eq!(first.trim(), "old");
    assert_eq!(h.text(), "old new");
}

#[test]
fn decode_error_reported_not_fatal() {
    let mut h = Harness::new(vec![]);
    h.swap(Fake::new(Kind::Boom, vec![]));
    h.start();
    h.speak(1.0);
    h.finalize();
    assert!(!h.s.host.errors.is_empty());
    assert_eq!(h.text(), "");
}

#[test]
fn prompt_carries_committed_context() {
    let ab = || vec![w(" alpha", 0.0, 0.3), w(" beta", 0.3, 0.6)];
    let abg = || {
        vec![
            w(" alpha", 0.0, 0.3),
            w(" beta", 0.3, 0.6),
            w(" gamma", 0.6, 0.9),
        ]
    };
    let mut h = Harness::new(vec![ab(), abg(), abg()]);
    h.start();
    h.speak(2.0);
    h.finalize();
    let prompts: Vec<_> = h.fake.calls().into_iter().map(|c| c.prompt).collect();
    assert_eq!(prompts[0], None);
    assert!(
        prompts[1..]
            .iter()
            .any(|p| p.as_deref().is_some_and(|p| p.contains("alpha")))
    );
}

#[test]
fn prompt_carries_context_across_utterances() {
    let thing = || vec![w(" the thing is", 0.0, 0.5)];
    let mut h = Harness::new(vec![thing(), thing(), thing(), vec![w(" it works", 0.0, 0.5)]]);
    h.start();
    h.speak(1.0);
    h.finalize();
    let first_calls = h.fake.calls().len();
    h.start();
    h.speak(1.0);
    h.finalize();
    let later: Vec<_> = h.fake.calls()[first_calls..]
        .iter()
        .map(|c| c.prompt.clone())
        .collect();
    assert!(!later.is_empty());
    assert!(
        later
            .iter()
            .all(|p| p.as_deref().is_some_and(|p| p.contains("the thing is")))
    );
}

// ── correcting mode (live rewrite) ───────────────────────────────────────

#[test]
fn correcting_tentative_tail_visible_before_agreement() {
    let mut h = Harness::correcting(vec![
        vec![w(" the", 0.0, 0.2), w(" quit", 0.2, 0.5)],
        vec![w(" the", 0.0, 0.2), w(" quick", 0.2, 0.5)],
    ]);
    h.start();
    h.speak(2.0);
    assert_eq!(h.ops()[0], (0, "the quit".to_owned()));
    assert!(h.ops().contains(&(1, "ck".to_owned())));
    h.finalize();
    assert_eq!(h.text(), "the quick");
    assert_eq!(h.s.host.commits, ["the quick"]);
}

#[test]
fn correcting_empty_redecode_clears_screen() {
    let mut h = Harness::correcting(vec![vec![w(" oops", 0.0, 0.3)], vec![]]);
    h.start();
    h.speak(1.5);
    h.finalize();
    assert_eq!(h.text(), "");
    assert!(h.ops().contains(&(4, String::new())));
    assert!(h.s.host.commits.is_empty());
}

#[test]
fn correcting_finalize_appends_trailer_and_locks_utterance() {
    let mut h = Harness::correcting(vec![vec![w(" done", 0.0, 0.4)], vec![w(" done.", 0.0, 0.4)]]);
    h.start();
    h.speak(1.0);
    h.finalize();
    assert_eq!(h.text(), "done. ");
    let before = h.ops().len();
    h.swap(Fake::script(vec![vec![w(" more", 0.0, 0.4)]]));
    h.start();
    h.speak(1.0);
    h.finalize();
    assert_eq!(h.text(), "done. more");
    for (n, _) in &h.ops()[before..] {
        assert!(*n <= "more".len() as i64, "backspaced into the finalized utterance");
    }
}

#[test]
fn correcting_trim_keeps_full_text_on_screen() {
    assert_trim_keeps_text(Harness::timeline(true, |o| o.max_buffer_s = 6.0));
}

#[test]
fn correcting_sync_failure_freezes_utterance_then_recovers() {
    let mut h = Harness::correcting(vec![
        vec![w(" hello", 0.0, 0.3)],
        vec![w(" hello", 0.0, 0.3), w(" world", 0.3, 0.6)],
        vec![w(" again", 0.0, 0.3)],
    ]);
    h.start();
    h.speak(1.0);
    h.device().fail = true;
    h.speak(1.0);
    assert!(!h.s.host.errors.is_empty());
    h.device().fail = false;
    let after_fail = h.ops().len();
    h.speak(1.0);
    h.finalize();
    assert_eq!(h.ops().len(), after_fail, "final sync is skipped: screen unknown");
    h.start();
    h.speak(1.0);
    h.finalize();
    assert!(h.text().ends_with("again"), "{:?}", h.text());
}

#[test]
fn correcting_final_decode_failure_keeps_tentative_text() {
    let mut h = Harness::correcting(vec![]);
    h.swap(Fake::new(Kind::FinalBoom, vec![vec![w(" one", 0.0, 0.3)]]));
    h.start();
    h.speak(1.0);
    h.finalize();
    assert!(!h.s.host.errors.is_empty());
    assert_eq!(h.text(), "one");
    h.swap(Fake::script(vec![vec![w(" two", 0.0, 0.3)]]));
    h.start();
    h.speak(1.0);
    h.finalize();
    assert_eq!(h.text(), "one two");
}

#[test]
fn correcting_finalize_returns_final_text() {
    let mut h = Harness::correcting(vec![vec![w(" hello", 0.0, 0.3)], vec![w(" hello.", 0.0, 0.3)]]);
    h.start();
    h.speak(1.0);
    assert_eq!(h.finalize().as_deref(), Some("hello. "));
    assert_eq!(h.text(), "hello. ");
}

#[test]
fn commit_mode_finalize_returns_none() {
    let mut h = Harness::new(vec![vec![w(" hello", 0.0, 0.3)]]);
    h.start();
    h.speak(1.0);
    assert_eq!(h.finalize(), None);
}

#[test]
fn correcting_finalize_returns_none_after_sync_failure() {
    let mut h = Harness::correcting(vec![
        vec![w(" one", 0.0, 0.3)],
        vec![w(" one two", 0.0, 0.6)],
        vec![w(" one two three", 0.0, 0.9)],
    ]);
    h.start();
    h.speak(1.0);
    h.device().fail = true;
    h.speak(1.0);
    assert_eq!(h.finalize(), None);
}

// ── speculative finalize + adaptive cadence ──────────────────────────────

#[test]
fn speculative_finalize_reuses_decode() {
    let mut h = Harness::correcting(vec![
        vec![w(" hello", 0.0, 0.3)],
        vec![w(" hello there.", 0.0, 0.6)],
    ]);
    h.start();
    h.speak(1.0);
    h.s.speculate_final().unwrap();
    let handle = h.s.speculative().expect("speculating").0.clone();
    handle.wait(5.0).unwrap();
    let before = h.fake.calls().len();
    let fin = h.finalize();
    assert_eq!(h.fake.calls().len(), before, "no new transcribe call");
    assert!(h.fake.calls().last().unwrap().final_);
    assert_eq!(fin.as_deref(), Some("hello there. "));
}

#[test]
fn cancelled_speculation_falls_back_to_fresh_decode() {
    let mut h = Harness::correcting(vec![vec![w(" one", 0.0, 0.3)]]);
    h.start();
    h.speak(1.0);
    h.s.speculate_final().unwrap();
    let handle = h.s.speculative().expect("speculating").0.clone();
    h.s.cancel_speculation();
    let _ = handle.wait(5.0);
    let before = h.fake.calls().len();
    h.finalize();
    assert_eq!(h.fake.calls().len(), before + 1, "fresh final decode ran");
}

#[test]
fn tick_suppressed_while_speculating() {
    let mut h = Harness::new(vec![]);
    let slow = Fake::new(Kind::Slow, vec![vec![w(" x", 0.0, 0.2)]]);
    h.swap(slow.clone());
    h.start();
    h.speak(1.0);
    h.settle();
    h.s.speculate_final().unwrap();
    let calls = slow.calls().len();
    h.speak(1.0);
    assert_eq!(slow.calls().len(), calls, "interim ticks suppressed");
    h.finalize();
}

#[test]
fn adaptive_interval_floors_at_min() {
    let script = || (0..20).map(|i| vec![w(&format!(" w{i}"), 0.0, 0.2)]).collect::<Vec<_>>();
    let mut fast = Harness::with(script(), |o| o.min_infer_interval_s = Some(0.2));
    fast.start();
    fast.speak(2.0);
    let fast_calls = fast.fake.calls().len();
    let mut fixed = Harness::new(script());
    fixed.start();
    fixed.speak(2.0);
    assert!(fast_calls > fixed.fake.calls().len(), "{fast_calls} vs {}", fixed.fake.calls().len());
    fast.finalize();
    fixed.finalize();
}

// ── tentative-tail confidence gating ─────────────────────────────────────

#[test]
fn low_confidence_tail_held_until_confirmed() {
    let both = || vec![w(" the", 0.0, 0.2), wp(" quix", 0.2, 0.5, 0.1)];
    let mut h = Harness::correcting(vec![both(), both()]);
    h.start();
    h.speak(2.0);
    assert_eq!(h.ops()[0], (0, "the".to_owned()));
    assert!(h.text().ends_with("quix"));
    h.finalize();
    assert_eq!(h.text(), "the quix");
}

#[test]
fn final_decode_renders_low_confidence_words() {
    let mut h = Harness::correcting(vec![vec![wp(" um", 0.0, 0.3, 0.05)]]);
    h.start();
    h.speak(0.4);
    assert_eq!(h.text(), "");
    h.finalize();
    assert_eq!(h.text(), "um");
}

#[test]
fn confidence_gate_disabled_renders_everything() {
    let mut h = Harness::correcting_with(vec![vec![wp(" um", 0.0, 0.3, 0.05)]], |o| {
        o.tail_confidence_min = 0.0;
    });
    h.start();
    h.speak(1.0);
    assert_eq!(h.text(), "um");
}

#[test]
fn confidence_gate_only_trims_the_tail() {
    let mut h = Harness::correcting(vec![vec![
        wp(" foo", 0.0, 0.2, 0.1),
        wp(" bar", 0.2, 0.4, 0.9),
    ]]);
    h.start();
    h.speak(1.0);
    assert_eq!(h.text(), "foo bar");
    h.finalize();
}

// ── first-paint fast path ────────────────────────────────────────────────

#[test]
fn first_decode_fires_at_min_speech_without_interval_wait() {
    let mut h = Harness::with(vec![vec![w(" hi", 0.0, 0.2)]], |o| {
        o.min_speech_s = 0.1;
        o.min_new_audio_s = 0.3;
    });
    h.start();
    h.silence(0.12);
    h.s.tick().unwrap();
    assert!(h.s.inflight().is_some(), "first decode submitted instantly");
    h.settle();
    h.finalize();
    assert_eq!(h.text(), "hi");
}

#[test]
fn first_decode_still_waits_for_min_speech() {
    let mut h = Harness::with(vec![vec![w(" hi", 0.0, 0.2)]], |o| o.min_speech_s = 0.5);
    h.start();
    h.silence(0.2);
    h.s.tick().unwrap();
    assert!(h.s.inflight().is_none());
}

#[test]
fn subsequent_decodes_keep_normal_pacing() {
    let mut h = Harness::with(
        vec![vec![w(" a", 0.0, 0.2)], vec![w(" a", 0.0, 0.2), w(" b", 0.2, 0.4)]],
        |o| {
            o.min_speech_s = 0.1;
            o.min_new_audio_s = 0.3;
        },
    );
    h.start();
    h.silence(0.12);
    h.s.tick().unwrap();
    h.settle();
    h.s.tick().unwrap();
    let calls = h.fake.calls().len();
    h.silence(0.05);
    h.s.tick().unwrap();
    assert_eq!(h.fake.calls().len(), calls);
    h.finalize();
}

#[test]
fn fast_path_resets_per_utterance() {
    let mut h = Harness::with(
        vec![
            vec![w(" one", 0.0, 0.2)],
            vec![w(" one", 0.0, 0.2)],
            vec![w(" two", 0.0, 0.2)],
        ],
        |o| {
            o.min_speech_s = 0.1;
            o.min_new_audio_s = 0.3;
        },
    );
    h.start();
    h.silence(0.12);
    h.s.tick().unwrap();
    h.settle();
    h.finalize();
    h.start();
    h.silence(0.12);
    h.s.tick().unwrap();
    assert!(h.s.inflight().is_some(), "fast path again for utterance 2");
    h.settle();
    h.finalize();
}

// ── pause continuity (context audio + held full stop) ────────────────────

fn context_harness(joined: Vec<Word>) -> Harness {
    let mut h = Harness::correcting_with(vec![], |o| {
        o.audio_context_s = 6.0;
        o.hold_period_s = 3.0;
    });
    h.swap(Fake::new(
        Kind::Context(vec![w(" alpha", 0.0, 0.4), w(" beta.", 0.4, 0.8)], joined),
        vec![],
    ));
    h.start();
    h.speak(1.0);
    h.finalize();
    h
}

#[test]
fn held_stop_not_typed_at_pause() {
    assert_eq!(context_harness(vec![]).text(), "alpha beta");
}

#[test]
fn held_stop_dropped_when_speech_continues_the_sentence() {
    let mut h = context_harness(vec![
        w(" alpha", 0.0, 0.4),
        w(" beta", 0.4, 0.8),
        w(" gamma", 1.4, 1.7),
    ]);
    h.start();
    h.speak(0.5);
    h.finalize();
    h.s.stop().unwrap();
    assert_eq!(h.text(), "alpha beta gamma");
}

#[test]
fn held_stop_typed_when_context_confirms_sentence_end() {
    let mut h = context_harness(vec![
        w(" alpha", 0.0, 0.4),
        w(" beta.", 0.4, 0.8),
        w(" gamma", 1.4, 1.7),
    ]);
    h.start();
    h.speak(0.5);
    h.finalize();
    assert_eq!(h.text(), "alpha beta. gamma");
}

#[test]
fn held_stop_typed_after_long_pause() {
    let mut h = context_harness(vec![]);
    h.s.host.now += 3.5;
    h.s.tick().unwrap();
    assert_eq!(h.text(), "alpha beta. ");
}

#[test]
fn held_stop_typed_when_dictation_stops() {
    let mut h = context_harness(vec![]);
    h.s.stop().unwrap();
    assert_eq!(h.text(), "alpha beta. ");
}

#[test]
fn context_prefix_drops_context_words_and_keeps_first_new_word() {
    let mut h = context_harness(vec![
        w(" alpha", 0.0, 0.4),
        w(" beta", 0.4, 0.8),
        w(" gamma", 1.0, 1.7),
    ]);
    h.start();
    h.speak(0.5);
    h.finalize();
    assert_eq!(h.text(), "alpha beta gamma");
}
