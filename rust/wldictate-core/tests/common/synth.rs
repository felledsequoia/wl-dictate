//! Deterministic synthetic audio for the trim / coverage tests (the pytest
//! suite used numpy's `default_rng`; the scenarios, not the bits, matter).
#![allow(dead_code)]

use wldictate_core::word::SAMPLE_RATE;

/// xorshift64*: small, deterministic, no dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Approximately standard normal (Irwin-Hall, 12 terms).
    pub fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }
}

/// `n` samples of quiet noise (1e-4 sigma), all distinct from exact zero.
pub fn noise(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let v = (rng.normal() * 1e-4) as f32;
            if v == 0.0 { 1e-9 } else { v }
        })
        .collect()
}

pub fn sr() -> f64 {
    SAMPLE_RATE as f64
}
