//! Ported from the removed `tests/test_vad.py`: the VAD gate state machine
//! (driven by scripted probabilities) and the energy VAD. [REH]

use wldictate_core::vad::{EnergyVad, FRAME_SAMPLES, FRAME_SECONDS, Gate, GateConfig, GateResult};

type R = GateResult<u32>;

fn cfg(f: impl Fn(&mut GateConfig)) -> GateConfig {
    let mut c = GateConfig {
        onset: 0.5,
        offset: 0.35,
        onset_frames: 2.0,
        min_silence_ms: 128.0,
        pre_roll_ms: 96.0,
        ..GateConfig::default()
    };
    f(&mut c);
    c
}

/// Feed one frame (its index) per scripted probability; missing = 0.0.
fn run(c: &GateConfig, probs: &[f64], n: usize) -> (Gate<u32>, Vec<R>) {
    let mut gate = Gate::new(c);
    let results = (0..n)
        .map(|i| gate.process(i as u32, probs.get(i).copied().unwrap_or(0.0)))
        .collect();
    (gate, results)
}

#[test]
fn onset_needs_consecutive_frames() {
    let (_, r) = run(&cfg(|_| {}), &[0.9, 0.1, 0.9, 0.1, 0.0, 0.0], 6);
    assert!(!r.iter().any(|r| r.utterance_started));
}

#[test]
fn onset_includes_preroll() {
    let (_, r) = run(&cfg(|_| {}), &[0.0, 0.0, 0.0, 0.9, 0.9], 5);
    let started: Vec<_> = r.iter().filter(|r| r.utterance_started).collect();
    assert_eq!(started.len(), 1);
    // pre-roll (3 frames, includes the first onset frame) + current frame
    assert_eq!(started[0].speech_frames.len(), 4);
}

#[test]
fn offset_ends_after_sustained_silence() {
    let probs = [0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1];
    let (_, r) = run(&cfg(|_| {}), &probs, 8);
    assert_eq!(r.iter().filter(|r| r.utterance_started).count(), 1);
    let ended: Vec<_> = r.iter().filter(|r| r.utterance_ended).collect();
    assert_eq!(ended.len(), 1);
    assert!(!ended[0].forced);
}

#[test]
fn brief_dip_does_not_end_utterance() {
    let mut probs = vec![0.9, 0.9];
    probs.extend([0.1, 0.9].repeat(6));
    let (_, r) = run(&cfg(|_| {}), &probs, probs.len());
    assert_eq!(r.iter().filter(|r| r.utterance_started).count(), 1);
    assert!(!r.iter().any(|r| r.utterance_ended));
}

#[test]
fn forced_finalize_on_max_utterance() {
    let c = cfg(|c| c.max_utterance_s = FRAME_SECONDS * 20.0);
    let (_, r) = run(&c, &[0.9; 40], 40);
    let ended: Vec<_> = r.iter().filter(|r| r.utterance_ended).collect();
    assert!(!ended.is_empty());
    assert!(ended[0].forced);
}

#[test]
fn flush_ends_in_flight_utterance() {
    let (mut gate, _) = run(&cfg(|_| {}), &[0.9, 0.9, 0.9], 3);
    assert!(gate.in_speech());
    let r = gate.flush();
    assert!(r.utterance_ended && r.forced);
    assert!(!gate.in_speech());
    assert!(
        !gate.flush().utterance_ended,
        "flushing when idle is a no-op"
    );
}

fn frame(v: f32) -> Vec<f32> {
    vec![v; FRAME_SAMPLES]
}

#[test]
fn energy_vad_no_retrigger_on_decay() {
    let mut vad = EnergyVad::default();
    let loud = frame(0.1);
    let silence = frame(0.0);
    let probs: Vec<f64> = [&loud; 10]
        .into_iter()
        .chain([&silence; 20])
        .map(|f| vad.prob(f))
        .collect();
    let tail = &probs[10..];
    let first_zero = tail
        .iter()
        .position(|&p| p == 0.0)
        .expect("reports silence");
    assert!(
        tail[first_zero..].iter().all(|&p| p == 0.0),
        "0 -> 1 flapping"
    );
}

#[test]
fn energy_vad_detects_speech() {
    let mut vad = EnergyVad::default();
    assert_eq!(vad.prob(&frame(0.0)), 0.0);
    assert_eq!(vad.prob(&frame(0.1)), 1.0);
}

fn spec_cfg(spec_ms: f64) -> GateConfig {
    GateConfig {
        onset_frames: 2.0,
        min_silence_ms: 128.0,
        speculative_silence_ms: spec_ms,
        pre_roll_ms: 0.0,
        ..GateConfig::default()
    }
}

#[test]
fn speculative_maybe_ended_then_ended() {
    // speculation at ~2 frames (64 ms), the end at ~4 frames (128 ms)
    let (_, r) = run(&spec_cfg(64.0), &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 7);
    let maybe: Vec<_> = (0..7).filter(|&i| r[i].utterance_maybe_ended).collect();
    let ended: Vec<_> = (0..7).filter(|&i| r[i].utterance_ended).collect();
    assert_eq!((maybe.len(), ended.len()), (1, 1));
    assert!(maybe[0] < ended[0], "speculation strictly precedes the end");
}

#[test]
fn speculation_cancelled_when_speech_resumes() {
    let probs = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let (_, r) = run(&spec_cfg(64.0), &probs, 10);
    let count = |f: fn(&R) -> bool| r.iter().filter(|x| f(x)).count();
    assert_eq!(
        count(|r| r.utterance_maybe_ended),
        2,
        "once per silence stretch"
    );
    assert_eq!(count(|r| r.speculation_cancelled), 1);
    assert_eq!(count(|r| r.utterance_ended), 1);
}

#[test]
fn speculation_disabled_when_zero_or_too_large() {
    for spec_ms in [0.0, 128.0, 500.0] {
        let (_, r) = run(&spec_cfg(spec_ms), &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 6);
        assert!(
            !r.iter().any(|r| r.utterance_maybe_ended),
            "spec_ms={spec_ms} should disable speculation"
        );
    }
}

#[test]
fn long_speech_rolls_over_seamlessly() {
    // Cap at 4 frames of continuous speech: forced end + immediate restart.
    let c = GateConfig {
        max_utterance_s: 4.0 * FRAME_SECONDS,
        speculative_silence_ms: 0.0,
        ..spec_cfg(0.0)
    };
    let (gate, r) = run(&c, &[1.0; 12], 12);
    let n = |f: fn(&R) -> bool| r.iter().filter(|x| f(x)).count();
    for x in &r {
        if x.utterance_ended {
            assert!(x.forced && x.utterance_restarted);
        }
        assert!(!(x.utterance_started && x.utterance_ended));
    }
    assert_eq!(n(|r| r.utterance_started), 1, "only the initial onset");
    let (ended, restarted) = (n(|r| r.utterance_ended), n(|r| r.utterance_restarted));
    assert!(ended == restarted && ended >= 2, "{ended} {restarted}");
    assert!(gate.in_speech(), "still listening at the end");
}
