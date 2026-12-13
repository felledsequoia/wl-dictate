//! Utterance segmentation on top of per-frame speech probabilities.
//!
//! - IDLE: keeps a pre-roll ring of recent frames. `onset_frames`
//!   consecutive frames above `onset` start an utterance; the pre-roll is
//!   prepended so word onsets are not clipped.
//! - SPEECH: every frame belongs to the utterance. Sustained probability
//!   below `offset` for `min_silence_ms` ends it. Utterances longer than
//!   `max_utterance_s` are force-ended (streaming commits keep latency low,
//!   this is just a safety bound).

use std::collections::VecDeque;

use super::FRAME_SECONDS;

#[derive(Debug, Clone)]
pub struct GateConfig {
    pub onset: f64,
    pub offset: f64,
    pub onset_frames: f64,
    pub min_silence_ms: f64,
    pub pre_roll_ms: f64,
    pub max_utterance_s: f64,
    pub speculative_silence_ms: f64,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            onset: 0.5,
            offset: 0.35,
            onset_frames: 2.0,
            min_silence_ms: 500.0,
            pre_roll_ms: 320.0,
            max_utterance_s: 28.0,
            speculative_silence_ms: 200.0,
        }
    }
}

/// Outcome of feeding one frame to the gate.
#[derive(Debug, Clone, PartialEq)]
pub struct GateResult<F> {
    pub speech_frames: Vec<F>,
    pub utterance_started: bool,
    pub utterance_ended: bool,
    pub forced: bool,
    /// Speculative finalize: silence has lasted `speculative_silence_ms`;
    /// the utterance will *probably* end. The engine can start the final
    /// decode now so the result is ready when (if) the gate closes.
    pub utterance_maybe_ended: bool,
    /// Speech resumed after `utterance_maybe_ended`: discard the speculation.
    pub speculation_cancelled: bool,
    /// Seamless rollover: the utterance hit max_utterance_s while speech was
    /// STILL ACTIVE. It was force-ended (utterance_ended + forced) and a new
    /// one begins immediately; no onset re-detection, no dropped audio, and
    /// the caller should treat the two as one logical message (carry).
    pub utterance_restarted: bool,
}

impl<F> Default for GateResult<F> {
    fn default() -> Self {
        Self {
            speech_frames: Vec::new(),
            utterance_started: false,
            utterance_ended: false,
            forced: false,
            utterance_maybe_ended: false,
            speculation_cancelled: false,
            utterance_restarted: false,
        }
    }
}

/// Python `round()` of a frame count (half to even).
fn frames(seconds: f64) -> i64 {
    (seconds / FRAME_SECONDS).round_ties_even() as i64
}

#[derive(Debug)]
pub struct Gate<F> {
    onset: f64,
    offset: f64,
    onset_frames: f64,
    silence_frames_needed: i64,
    spec_frames_needed: i64,
    pre_roll_frames: i64,
    max_utterance_frames: i64,
    pre_roll: VecDeque<F>,
    pre_roll_cap: usize,
    in_speech: bool,
    onset_run: i64,
    silence_run: i64,
    utterance_frames: i64,
    spec_fired: bool,
}

impl<F> Gate<F> {
    pub fn new(c: &GateConfig) -> Self {
        // Speculative finalize point (0 disables). Clamped below the real
        // silence threshold so "maybe ended" always precedes "ended".
        let (spec_ms, min_ms) = (c.speculative_silence_ms, c.min_silence_ms);
        let spec = if spec_ms != 0.0 && spec_ms < min_ms {
            frames(spec_ms / 1000.0).max(1)
        } else {
            0
        };
        let pre_roll_frames = frames(c.pre_roll_ms / 1000.0).max(0);
        Self {
            onset: c.onset,
            offset: c.offset,
            onset_frames: c.onset_frames.max(1.0),
            silence_frames_needed: frames(min_ms / 1000.0).max(1),
            spec_frames_needed: spec,
            pre_roll_frames,
            max_utterance_frames: frames(c.max_utterance_s).max(1),
            pre_roll: VecDeque::new(),
            pre_roll_cap: pre_roll_frames.max(1) as usize,
            in_speech: false,
            onset_run: 0,
            silence_run: 0,
            utterance_frames: 0,
            spec_fired: false,
        }
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// Clear the state machine (the caller resets the VAD model).
    pub fn reset(&mut self) {
        self.in_speech = false;
        self.onset_run = 0;
        self.silence_run = 0;
        self.utterance_frames = 0;
        self.spec_fired = false;
        self.pre_roll.clear();
    }

    /// Feed one frame with its speech probability `p`.
    pub fn process(&mut self, frame: F, p: f64) -> GateResult<F> {
        if self.in_speech {
            self.process_speech(frame, p)
        } else {
            self.process_idle(frame, p)
        }
    }

    fn process_idle(&mut self, frame: F, p: f64) -> GateResult<F> {
        let mut r = GateResult::default();
        self.onset_run = if p >= self.onset {
            self.onset_run + 1
        } else {
            0
        };
        if self.onset_run as f64 >= self.onset_frames {
            // Utterance begins: pre-roll (which already contains the onset
            // run frames) + current frame.
            self.in_speech = true;
            self.silence_run = 0;
            r.utterance_started = true;
            r.speech_frames = self.pre_roll.drain(..).collect();
            r.speech_frames.push(frame);
            self.utterance_frames = r.speech_frames.len() as i64;
            self.onset_run = 0;
        } else if self.pre_roll_frames > 0 {
            if self.pre_roll.len() == self.pre_roll_cap {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(frame);
        }
        r
    }

    fn process_speech(&mut self, frame: F, p: f64) -> GateResult<F> {
        // In speech: the frame always belongs to the utterance.
        let mut r = GateResult {
            speech_frames: vec![frame],
            ..GateResult::default()
        };
        self.utterance_frames += 1;
        if p < self.offset {
            self.silence_run += 1;
        } else {
            self.silence_run = 0;
            if self.spec_fired {
                // Speech resumed after the speculative point.
                self.spec_fired = false;
                r.speculation_cancelled = true;
            }
        }
        if self.spec_frames_needed != 0
            && !self.spec_fired
            && self.silence_run >= self.spec_frames_needed
        {
            self.spec_fired = true;
            r.utterance_maybe_ended = true;
        }
        if self.silence_run >= self.silence_frames_needed {
            self.end_utterance(&mut r, false);
        } else if self.utterance_frames >= self.max_utterance_frames {
            // Length cap hit while the user is STILL TALKING: end this
            // utterance (bounds decode/typing state) but roll straight into
            // a new one; no onset re-detection gap, no chopped message.
            self.end_utterance(&mut r, true);
            self.in_speech = true;
            r.utterance_restarted = true;
        }
        r
    }

    /// Force-end any in-flight utterance (session stop).
    pub fn flush(&mut self) -> GateResult<F> {
        let mut r = GateResult::default();
        if self.in_speech {
            self.end_utterance(&mut r, true);
        }
        r
    }

    fn end_utterance(&mut self, r: &mut GateResult<F>, forced: bool) {
        self.in_speech = false;
        self.onset_run = 0;
        self.silence_run = 0;
        self.utterance_frames = 0;
        self.spec_fired = false;
        r.utterance_ended = true;
        r.forced = forced;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(c: GateConfig) -> Gate<u32> {
        Gate::new(&c)
    }

    #[test]
    fn onset_preroll_offset() {
        let mut g = gate(GateConfig::default());
        assert!(!g.process(0, 0.9).utterance_started);
        let r = g.process(1, 0.9);
        assert!(r.utterance_started);
        assert_eq!(r.speech_frames, [0, 1]);
        let ends: Vec<_> = (0..20).map(|i| g.process(i, 0.0)).collect();
        let maybe = ends.iter().position(|r| r.utterance_maybe_ended).unwrap();
        let end = ends.iter().position(|r| r.utterance_ended).unwrap();
        assert_eq!((maybe, end), (5, 15)); // round(6.25), round(15.625) - 1
        assert!(!ends[end].forced);
    }

    #[test]
    fn rollover_and_flush() {
        let mut g = gate(GateConfig {
            max_utterance_s: 0.32,
            onset_frames: 1.0,
            pre_roll_ms: 0.0,
            ..GateConfig::default()
        });
        assert!(g.process(0, 1.0).utterance_started);
        let rs: Vec<_> = (1..10).map(|i| g.process(i, 1.0)).collect();
        assert!(rs[8].utterance_restarted && rs[8].forced && g.in_speech());
        assert!(g.flush().forced);
        assert!(!g.in_speech());
    }

    #[test]
    fn half_to_even_rounding() {
        // 16 ms = 0.5 frame: Python round(0.5) == 0, then max(1, 0).
        let g = gate(GateConfig {
            pre_roll_ms: 16.0,
            ..GateConfig::default()
        });
        assert_eq!(g.pre_roll_frames, 0);
        let g = gate(GateConfig {
            pre_roll_ms: 48.0,
            ..GateConfig::default()
        });
        assert_eq!(g.pre_roll_frames, 2); // round(1.5) == 2
    }
}
