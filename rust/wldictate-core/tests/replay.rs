//! Replay of two real recorded dictation sessions through the Rust
//! `streaming::Session`. Each fixture (`tests/fixtures/replay/*.json`) holds
//! the session's inputs (calls, clock/timer readings, decoder answers, the
//! decode pool's `done()` answers) and the exact edit stream it produced
//! under the Python implementation; the replay must reproduce it byte for
//! byte. Where the Rust engine deliberately differs, the fixture holds its
//! output: punctuation a later decode adds after a committed word is typed
//! (and kept in the decode prompts). Ported from the removed
//! `tests/test_replay.py` and
//! `tests/replay_harness.py`; PCM was converted from `.npz` to raw
//! little-endian i16. `*.windows.json` holds the Python `coverage` /
//! `trimcut` results for every decode window of the recording. [REH][PA]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use ring::digest::{SHA1_FOR_LEGACY_USE_ONLY, digest};
use serde_json::{Value, json};
use wldictate_core::coverage::{lost_speech, speech_frames, uncovered_speech_s};
use wldictate_core::streaming::{DecodeResult, Decoder, Executor, Handle, Host, Job, Timer};
use wldictate_core::streaming::{Options, Session};
use wldictate_core::textproc::TextFormatter;
use wldictate_core::trimcut::gap_cut;
use wldictate_core::word::Word;

const FRAME: usize = 512;

/// A recorded stream read in order; reading past the end is a mismatch.
struct Stream {
    name: &'static str,
    values: Vec<Value>,
    at: usize,
}

impl Stream {
    fn new(name: &'static str, v: &Value) -> Self {
        Self {
            name,
            values: v.as_array().unwrap().clone(),
            at: 0,
        }
    }

    fn next(&mut self) -> Value {
        let v = self
            .values
            .get(self.at)
            .unwrap_or_else(|| panic!("{}: more reads than recorded ({})", self.name, self.at))
            .clone();
        self.at += 1;
        v
    }

    fn left(&self) -> usize {
        self.values.len() - self.at
    }
}

/// `sha1(float32 bytes)[:16 hex]`, the recorder's `audio_sha`.
fn audio_sha(audio: &[f32]) -> String {
    let bytes: Vec<u8> = audio.iter().flat_map(|x| x.to_le_bytes()).collect();
    let d = digest(&SHA1_FOR_LEGACY_USE_ONLY, &bytes);
    d.as_ref()
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect()
}

type Windows = Vec<Value>;

struct Replayed {
    decodes: Mutex<Stream>,
    windows: Mutex<Windows>,
}

impl Decoder for Replayed {
    fn transcribe(&self, audio: &[f32], final_: bool, prompt: Option<&str>) -> DecodeResult {
        let rec = self.decodes.lock().unwrap().next();
        let got = json!({
            "len": audio.len(), "sha": audio_sha(audio), "final": final_, "prompt": prompt,
        });
        let want = json!({
            "len": rec["len"], "sha": rec["sha"], "final": rec["final"], "prompt": rec["prompt"],
        });
        assert_eq!(got, want, "decode input differs");
        if let Some(e) = rec.get("error") {
            return Err(e.as_str().unwrap().to_owned());
        }
        let words: Vec<Word> = rec["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| {
                Word::new(
                    w[0].as_str().unwrap(),
                    w[1].as_f64().unwrap(),
                    w[2].as_f64().unwrap(),
                    w[3].as_f64().unwrap(),
                )
            })
            .collect();
        self.windows
            .lock()
            .unwrap()
            .push(window_stats(audio, &words));
        Ok(words)
    }
}

/// Everything the Python reference computed per decode window.
fn window_stats(audio: &[f32], words: &[Word]) -> Value {
    let frames: String = speech_frames(audio)
        .iter()
        .map(|&b| if b { '1' } else { '0' })
        .collect();
    let cuts: Vec<usize> = words
        .iter()
        .enumerate()
        .map(|(i, w)| gap_cut(audio, w, words.get(i + 1)))
        .collect();
    json!({
        "lost": lost_speech(audio, words),
        "uncovered": uncovered_speech_s(audio, words),
        "frames": frames,
        "cuts": cuts,
    })
}

struct ReplayTimer(Mutex<Stream>);

impl Timer for ReplayTimer {
    fn monotonic(&self) -> Result<f64, String> {
        Ok(self.0.lock().unwrap().next().as_f64().unwrap())
    }
}

// ── pool: jobs run on the replay thread when the recording says they had
// finished ───────────────────────────────────────────────────────────────

struct PoolState {
    done: Stream,
    results: Stream,
    ran: Vec<bool>,
    jobs: Vec<Option<Job>>,
    outcomes: Vec<Option<DecodeResult>>,
    next: usize,
}

impl PoolState {
    fn run_until(&mut self, job: usize) {
        while self.next <= job {
            let i = self.next;
            self.next += 1;
            let run = self.jobs[i].take().expect("job runs once");
            self.outcomes[i] = Some(run());
        }
    }
}

struct ReplayPool(Rc<RefCell<PoolState>>);

struct ReplayHandle(Rc<RefCell<PoolState>>, usize);

impl Handle for ReplayHandle {
    type Err = Infallible;

    fn done(&mut self) -> Result<bool, Infallible> {
        let mut p = self.0.borrow_mut();
        let ans = p.done.next().as_bool().unwrap();
        if ans {
            p.run_until(self.1);
        }
        Ok(ans)
    }

    fn result(&mut self, _timeout: f64) -> DecodeResult {
        let mut p = self.0.borrow_mut();
        if p.results.next() == "timeout" {
            return Err(String::new());
        }
        p.run_until(self.1);
        p.outcomes[self.1].clone().expect("job ran")
    }
}

impl Executor for ReplayPool {
    type Err = Infallible;
    type Handle = ReplayHandle;

    fn submit(&mut self, job: Job) -> Result<ReplayHandle, Infallible> {
        let mut p = self.0.borrow_mut();
        p.jobs.push(Some(job));
        p.outcomes.push(None);
        Ok(ReplayHandle(Rc::clone(&self.0), p.jobs.len() - 1))
    }

    fn shutdown(&mut self) -> Result<(), Infallible> {
        let mut p = self.0.borrow_mut();
        let last = p.ran.iter().rposition(|&r| r);
        if let Some(last) = last {
            let upto = last.min(p.jobs.len().saturating_sub(1));
            p.run_until(upto);
        }
        Ok(())
    }

    fn describe(err: &Infallible) -> String {
        match *err {}
    }
}

// ── host: formatter + emitter replay ─────────────────────────────────────

struct ReplayHost {
    clock: Stream,
    fmt: TextFormatter,
    returns: VecDeque<bool>,
    correcting: bool,
    publish: bool,
    out: Vec<Value>,
}

impl ReplayHost {
    fn ret(&mut self) -> bool {
        self.returns.pop_front().expect("emitter returns exhausted")
    }
}

impl Host for ReplayHost {
    type Err = Infallible;

    fn clock(&mut self) -> Result<f64, Infallible> {
        Ok(self.clock.next().as_f64().unwrap())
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
        self.fmt.format_delta(raw, Ok)
    }
    fn fmt_peek(&mut self, raw: &str) -> Result<String, Infallible> {
        self.fmt.peek(raw, Ok)
    }
    fn fmt_end_utterance(&mut self) -> Result<String, Infallible> {
        Ok(self.fmt.end_utterance())
    }
    fn emit(&mut self, text: &str) -> Result<bool, Infallible> {
        let ok = self.ret();
        self.out.push(json!(["emit", text, ok]));
        Ok(ok)
    }
    fn sync(&mut self, text: &str) -> Result<bool, Infallible> {
        let ok = self.ret();
        self.out.push(json!(["sync", text, ok]));
        Ok(ok)
    }
    fn begin_utterance(&mut self, carry: bool) -> Result<(), Infallible> {
        if self.correcting {
            self.out.push(json!(["begin", carry]));
        }
        Ok(())
    }
    fn publish(&mut self, text: &str) -> Result<bool, Infallible> {
        if !(self.correcting && self.publish) {
            return Ok(false);
        }
        self.out.push(json!(["publish", text]));
        Ok(true)
    }
    fn on_commit(&mut self, text: &str) -> Result<(), Infallible> {
        self.out.push(json!(["commit", text]));
        Ok(())
    }
    fn on_error(&mut self, msg: &str) -> Result<(), Infallible> {
        self.out.push(json!(["error", msg]));
        Ok(())
    }
}

fn options(s: &Value) -> Options {
    let f = |k: &str| s[k].as_f64().unwrap();
    let b = |k: &str| s[k].as_bool().unwrap();
    Options {
        infer_interval_s: f("infer_interval_s"),
        min_infer_interval_s: s["min_infer_interval_s"].as_f64(),
        min_new_audio_s: f("min_new_audio_s"),
        max_buffer_s: f("max_buffer_s"),
        min_speech_s: f("min_speech_s"),
        streaming_enabled: b("streaming_enabled"),
        correcting: b("correcting"),
        settled: false,
        tail_confidence_min: f("tail_confidence_min"),
        verify_trims: b("verify_trims"),
        audio_context_s: f("audio_context_s"),
        // The recorded version held full stops in correcting mode only.
        hold_period_s: if b("correcting") {
            f("hold_period_s")
        } else {
            0.0
        },
    }
}

fn load(name: &str) -> (Value, Vec<i16>) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/replay");
    let json = std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap();
    let pcm = std::fs::read(format!("{dir}/{name}.pcm")).unwrap();
    let (pairs, _) = pcm.as_chunks::<2>();
    let pcm = pairs.iter().map(|b| i16::from_le_bytes(*b)).collect();
    (serde_json::from_str(&json).unwrap(), pcm)
}

fn frame(pcm: &[i16], idx: usize) -> Vec<f32> {
    let end = ((idx + 1) * FRAME).min(pcm.len());
    pcm[(idx * FRAME).min(end)..end]
        .iter()
        .map(|&s| f32::from(s) / 32768.0)
        .collect()
}

/// Replays `name`; returns the output stream and the per-window stats.
fn replay(name: &str) -> (Value, Vec<Value>, Value) {
    let (data, pcm) = load(name);
    let meta = &data["meta"];
    let opts = options(&meta["session"]);
    let fm = &meta["formatter"];
    let returns = data["out"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o[0] == "emit" || o[0] == "sync")
        .map(|o| o[2].as_bool().unwrap())
        .collect();
    let host = ReplayHost {
        clock: Stream::new("clock", &data["clock"]),
        fmt: TextFormatter::new(
            fm["sentence_trailing_space"].as_bool().unwrap(),
            fm["capitalize_sentences"].as_bool().unwrap(),
        ),
        returns,
        correcting: opts.correcting,
        publish: meta["publish"].as_bool().unwrap_or(true),
        out: Vec::new(),
    };
    let pool = Rc::new(RefCell::new(PoolState {
        done: Stream::new("done", &data["done"]),
        results: Stream::new("results", &data["results"]),
        ran: data["jobs_ran"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_bool().unwrap())
            .collect(),
        jobs: vec![],
        outcomes: vec![],
        next: 0,
    }));
    let decoder = Arc::new(Replayed {
        decodes: Mutex::new(Stream::new("decodes", &data["decodes"])),
        windows: Mutex::new(vec![]),
    });
    let timer = Arc::new(ReplayTimer(Mutex::new(Stream::new(
        "timer",
        &data["timer"],
    ))));
    let mut s = Session::new(
        host,
        ReplayPool(Rc::clone(&pool)),
        decoder.clone(),
        timer,
        &opts,
    )
    .unwrap();
    for ev in data["events"].as_array().unwrap() {
        match ev["op"].as_str().unwrap() {
            "feed" => {
                if s.accepts_audio() {
                    for i in ev["frames"].as_array().unwrap() {
                        s.feed_frame(&frame(&pcm, i.as_u64().unwrap() as usize));
                    }
                }
            }
            "start_utterance" => s.start_utterance(ev["carry"].as_bool().unwrap()).unwrap(),
            "finalize" => {
                let text = s.finalize().unwrap();
                s.host.out.push(json!(["finalize", text]));
            }
            "tick" => s.tick().unwrap(),
            "speculate_final" => s.speculate_final().unwrap(),
            "cancel_speculation" => s.cancel_speculation(),
            "discard_pending_period" => s.discard_pending_period(),
            "stop" => s.stop().unwrap(),
            other => panic!("unknown op {other}"),
        }
    }
    let p = pool.borrow();
    assert_eq!(s.host.clock.left(), 0, "clock reads never made");
    assert_eq!(p.done.left(), 0, "done reads never made");
    assert_eq!(p.results.left(), 0, "result reads never made");
    let windows = decoder.windows.lock().unwrap().clone();
    (Value::Array(s.host.out), windows, data["out"].clone())
}

fn check(name: &str) {
    let (got, windows, want) = replay(name);
    assert_eq!(got, want, "{name}: edit stream differs from the recording");
    let golden: Value = serde_json::from_str(
        &std::fs::read_to_string(format!(
            "{}/tests/fixtures/replay/{name}.windows.json",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
    .unwrap();
    let golden = golden.as_array().unwrap();
    assert!(windows.len() > 100, "{} windows", windows.len());
    assert_eq!(windows.len(), golden.len());
    for (i, (got, want)) in windows.iter().zip(golden).enumerate() {
        assert_eq!(got, want, "{name}: coverage/trimcut of decode window {i}");
    }
}

#[test]
fn commit_rollover_reproduces_the_recording() {
    check("commit_rollover");
}

#[test]
fn correcting_trim_reproduces_the_recording() {
    check("correcting_trim");
}
