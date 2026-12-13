//! EMA-RMS energy gate returning pseudo-probabilities (0.0 / 1.0).

use crate::npcompat::mean;

const ALPHA: f64 = 0.3;
/// The old int16-scale thresholds converted to float32 scale.
const SPEECH_THRESHOLD: f64 = 200.0 / 32767.0;
const SILENCE_RATIO: f64 = 0.25;
const SILENCE_FLOOR: f64 = 100.0 / 32767.0;

#[derive(Debug, Clone, Default)]
pub struct EnergyVad {
    ema: f64,
    peak: f64,
    in_speech: bool,
}

impl EnergyVad {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// RMS as numpy computes it: squares in float64, pairwise-summed mean.
    pub fn rms(frame: &[f32]) -> f64 {
        let squares: Vec<f64> = frame.iter().map(|&x| f64::from(x) * f64::from(x)).collect();
        mean(&squares).sqrt()
    }

    pub fn prob(&mut self, frame: &[f32]) -> f64 {
        let rms = Self::rms(frame);
        self.ema = ALPHA * rms + (1.0 - ALPHA) * self.ema;
        if !self.in_speech {
            // Onset from *instantaneous* RMS: a decaying EMA after speech
            // must not re-trigger (the gate's onset debounce handles noise
            // spikes).
            if rms >= SPEECH_THRESHOLD {
                self.in_speech = true;
                self.peak = self.ema;
                return 1.0;
            }
            return 0.0;
        }
        self.peak = self.peak.max(self.ema);
        let effective_floor = SILENCE_FLOOR.max(self.peak * SILENCE_RATIO);
        if self.ema < effective_floor && rms < SPEECH_THRESHOLD {
            self.in_speech = false;
            self.peak = 0.0;
            return 0.0;
        }
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_and_does_not_retrigger_on_decay() {
        let mut v = EnergyVad::default();
        let loud = vec![0.3f32; 512];
        let quiet = vec![0.0f32; 512];
        assert_eq!(v.prob(&quiet), 0.0);
        assert_eq!(v.prob(&loud), 1.0);
        let mut probs = Vec::new();
        for _ in 0..30 {
            probs.push(v.prob(&quiet));
        }
        let first_zero = probs.iter().position(|&p| p == 0.0).unwrap();
        assert!(probs[first_zero..].iter().all(|&p| p == 0.0));
    }
}
