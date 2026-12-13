//! Audio DSP without I/O, port of the resampling half of
//! `wldictate/audio.py`: the Hamming windowed-sinc low-pass, the stateful
//! integer-factor FIR decimator, the phase-continuous linear resampler and
//! the re-framer to 512-sample VAD frames.
//!
//! Arithmetic follows numpy step by step (float64 intermediates, cast to
//! float32 at the same points). One known difference: numpy's
//! `np.convolve` sums each output with OpenBLAS `ddot`, whose summation
//! order is CPU-kernel specific; here it is a plain left-to-right sum. The
//! float64 results can differ in the last bit; after the float32 cast the
//! outputs were identical on every sample measured (see
//! tests/test_audio_parity.py).

use std::f64::consts::PI;

use crate::npcompat::pairwise_sum;

pub const SAMPLE_RATE: u32 = 16000;
pub const FRAME_SAMPLES: usize = 512;
/// Seconds of audio the capture queue can absorb while the consumer stalls
/// (final decodes, transform applies). Sized by DURATION at the actual
/// device rate: a fixed chunk count silently shrank with the rate; 256 ×
/// 512-sample chunks was 8.2 s at 16 kHz but only 2.7 s at 48 kHz, so a
/// multi-second stall dropped live speech and the transcript lost words
/// mid-utterance. 30 s @ 48 kHz ≈ 2 812 chunks × 2 KB ≈ 5.6 MB; still
/// bounded.
pub const QUEUE_MAX_SECONDS: f64 = 30.0;
/// Rates to try, best first. The device default is appended at open time.
pub const PREFERRED_RATES: [u32; 3] = [SAMPLE_RATE, 48000, 32000];

/// Queue capacity in 512-sample chunks for [`QUEUE_MAX_SECONDS`].
pub fn queue_chunks(rate: f64) -> usize {
    ((rate * QUEUE_MAX_SECONDS / 512.0) as i64).max(256) as usize
}

/// `np.sinc`: sin(pi x) / (pi x), with x == 0 replaced by float64 eps.
fn sinc(x: f64) -> f64 {
    let y = PI * x;
    let y = if y == 0.0 { f64::EPSILON } else { y };
    y.sin() / y
}

/// `np.hamming(m)`.
fn hamming(m: usize) -> Vec<f64> {
    let mf = m as f64;
    if m == 1 {
        return vec![1.0];
    }
    (0..m)
        .map(|i| {
            let n = (1.0 - mf) + 2.0 * i as f64;
            0.54 + 0.46 * (PI * n / (mf - 1.0)).cos()
        })
        .collect()
}

/// Windowed-sinc low-pass FIR (Hamming), unit gain at DC.
///
/// Same taps as `scipy.signal.firwin(numtaps, cutoff)`: `cutoff` is a
/// fraction of the Nyquist rate.
pub fn lowpass_taps(numtaps: usize, cutoff: f64) -> Vec<f64> {
    let half = (numtaps as f64 - 1.0) / 2.0;
    let win = hamming(numtaps);
    let taps: Vec<f64> = (0..numtaps)
        .map(|i| cutoff * sinc(cutoff * (i as f64 - half)) * win[i])
        .collect();
    let sum = pairwise_sum(&taps);
    taps.iter().map(|t| t / sum).collect()
}

/// Integer-factor decimation: stateful FIR low-pass + strided pick.
#[derive(Debug, Clone)]
pub struct FirDecimator {
    factor: usize,
    /// Reversed taps (numpy's `convolve` correlates with `v[::-1]`).
    rev: Vec<f64>,
    /// Input history: the filter state carried across chunks.
    hist: Vec<f64>,
    phase: i64,
}

impl FirDecimator {
    pub const NUMTAPS: usize = 127;

    pub fn new(factor: usize) -> Self {
        // Cut off at 90% of the output Nyquist, normalized to input Nyquist.
        let mut rev = lowpass_taps(Self::NUMTAPS, 0.9 / factor as f64);
        rev.reverse();
        Self {
            factor,
            rev,
            hist: vec![0.0; Self::NUMTAPS - 1],
            phase: 0,
        }
    }

    pub fn taps(&self) -> Vec<f64> {
        self.rev.iter().rev().copied().collect()
    }

    pub fn process(&mut self, chunk: &[f32]) -> Vec<f32> {
        if chunk.is_empty() {
            return Vec::new();
        }
        let mut x = std::mem::take(&mut self.hist);
        x.extend(chunk.iter().map(|&s| f64::from(s)));
        let ylen = chunk.len(); // "valid" mode: len(y) == len(chunk)
        let f = self.factor as i64;
        let mut out = Vec::new();
        let mut last = None;
        let mut k = self.phase;
        while k < ylen as i64 {
            let i = k as usize;
            let w = &x[i..i + Self::NUMTAPS];
            let y: f64 = w.iter().zip(&self.rev).fold(0.0, |acc, (a, b)| acc + a * b);
            out.push(y as f32);
            last = Some(k);
            k += f;
        }
        self.phase = match last {
            Some(i) => i + f - ylen as i64,
            None => self.phase - ylen as i64,
        };
        self.hist = x[x.len() - (Self::NUMTAPS - 1)..].to_vec();
        out
    }
}

/// Phase-continuous linear interpolation for arbitrary ratios (fallback).
#[derive(Debug, Clone)]
pub struct LinearResampler {
    ratio: f64,
    buf: Vec<f32>,
    pos: f64,
}

/// `np.interp` at `pos` over samples at integer positions 0..len.
fn interp(x: &[f32], pos: f64) -> f64 {
    let last = x.len() - 1;
    if pos >= last as f64 {
        return f64::from(x[last]); // also pos == last: numpy returns fp[-1]
    }
    if pos < 0.0 {
        return f64::from(x[0]);
    }
    let j = pos as usize; // floor for pos >= 0
    let (lo, hi) = (f64::from(x[j]), f64::from(x[j + 1]));
    let slope = (hi - lo) / ((j + 1) as f64 - j as f64);
    let r = slope * (pos - j as f64) + lo;
    if r.is_nan() {
        let r2 = slope * (pos - (j + 1) as f64) + hi;
        if r2.is_nan() && lo == hi {
            return lo;
        }
        return r2;
    }
    r
}

impl LinearResampler {
    pub fn new(in_rate: f64) -> Self {
        Self {
            ratio: in_rate / f64::from(SAMPLE_RATE),
            buf: Vec::new(),
            pos: 0.0,
        }
    }

    pub fn process(&mut self, chunk: &[f32]) -> Vec<f32> {
        let mut x = std::mem::take(&mut self.buf);
        x.extend_from_slice(chunk);
        if x.len() < 2 {
            self.buf = x;
            return Vec::new();
        }
        let max_pos = (x.len() - 1) as f64;
        let n_out = if self.pos <= max_pos {
            ((max_pos - self.pos) / self.ratio) as i64 + 1
        } else {
            0
        };
        if n_out <= 0 {
            self.buf = x;
            return Vec::new();
        }
        let out = (0..n_out)
            .map(|k| interp(&x, self.pos + self.ratio * k as f64) as f32)
            .collect();
        let next_pos = self.pos + self.ratio * n_out as f64;
        let keep_from = (next_pos as usize).min(x.len() - 1);
        self.buf = x.split_off(keep_from);
        self.pos = next_pos - keep_from as f64;
        out
    }
}

/// Device-rate to 16 kHz conversion picked by rate.
#[derive(Debug, Clone)]
pub enum Resampler {
    Passthrough,
    Fir(FirDecimator),
    Linear(LinearResampler),
}

impl Resampler {
    pub fn for_rate(in_rate: u32) -> Self {
        if in_rate == SAMPLE_RATE {
            Self::Passthrough
        } else if in_rate.is_multiple_of(SAMPLE_RATE) {
            Self::Fir(FirDecimator::new((in_rate / SAMPLE_RATE) as usize))
        } else {
            Self::Linear(LinearResampler::new(f64::from(in_rate)))
        }
    }

    pub fn process(&mut self, chunk: &[f32]) -> Vec<f32> {
        match self {
            Self::Passthrough => chunk.to_vec(),
            Self::Fir(f) => f.process(chunk),
            Self::Linear(l) => l.process(chunk),
        }
    }
}

/// Resample chunks and cut them into complete 512-sample frames; the
/// remainder waits for the next chunk.
#[derive(Debug, Clone)]
pub struct Framer {
    resampler: Resampler,
    pending: Vec<f32>,
}

impl Framer {
    pub fn new(in_rate: u32) -> Self {
        Self {
            resampler: Resampler::for_rate(in_rate),
            pending: Vec::new(),
        }
    }

    /// Discard the partial frame (stale audio).
    pub fn clear(&mut self) {
        self.pending.clear();
    }

    pub fn push(&mut self, chunk: &[f32], frames: &mut Vec<Vec<f32>>) {
        let resampled = self.resampler.process(chunk);
        if resampled.is_empty() {
            return;
        }
        self.pending.extend_from_slice(&resampled);
        let n = self.pending.len() / FRAME_SAMPLES;
        frames.extend(
            self.pending
                .as_chunks::<FRAME_SAMPLES>()
                .0
                .iter()
                .map(|f| f.to_vec()),
        );
        self.pending.drain(..n * FRAME_SAMPLES);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn taps_unit_dc_and_symmetric() {
        let t = lowpass_taps(127, 0.3);
        assert!((t.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(t.iter().zip(t.iter().rev()).all(|(a, b)| a == b));
    }

    #[test]
    fn chunked_decimation_equals_one_shot() {
        let x = noise(48000, 1);
        let mut one = FirDecimator::new(3);
        let whole = one.process(&x);
        let mut dec = FirDecimator::new(3);
        let mut parts = Vec::new();
        for c in x.chunks(1171) {
            parts.extend(dec.process(c));
        }
        assert_eq!(parts, whole);
        assert_eq!(whole.len(), 16000);
    }

    #[test]
    fn empty_chunk_keeps_state() {
        let mut dec = FirDecimator::new(2);
        assert!(dec.process(&[]).is_empty());
        assert_eq!(dec.process(&[1.0; 10]).len(), 5);
    }

    #[test]
    fn linear_rate_and_continuity() {
        let x = noise(44100, 2);
        let mut a = LinearResampler::new(44100.0);
        let whole = a.process(&x);
        let mut b = LinearResampler::new(44100.0);
        let mut parts = Vec::new();
        for c in x.chunks(333) {
            parts.extend(b.process(c));
        }
        // Chunk positions accumulate differently: equal to ~1e-6, not bits.
        assert!((parts.len() as i64 - whole.len() as i64).abs() <= 1);
        assert!(parts.iter().zip(&whole).all(|(a, b)| (a - b).abs() < 1e-4));
        assert!((whole.len() as i64 - 16000).abs() <= 1);
    }

    #[test]
    fn framer_cuts_512() {
        let mut f = Framer::new(16000);
        let mut out = Vec::new();
        f.push(&[0.5; 700], &mut out);
        assert_eq!(out.len(), 1);
        f.push(&[0.5; 400], &mut out);
        assert_eq!(out.len(), 2);
        f.clear();
        f.push(&[0.5; 500], &mut out);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn queue_sized_by_duration() {
        assert_eq!(queue_chunks(16000.0), 937);
        assert_eq!(queue_chunks(48000.0), 2812);
        assert_eq!(queue_chunks(1000.0), 256);
    }
}
