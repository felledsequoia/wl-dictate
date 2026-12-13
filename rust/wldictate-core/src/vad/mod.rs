//! Voice-activity logic without I/O, port of `wldictate/vad.py`:
//! [`EnergyVad`] (the dependency-free fallback) and [`Gate`], the utterance
//! state machine (onset debounce, pre-roll, offset hold, forced
//! finalization). Silero inference lives in `wldictate-io::vad`.

mod energy;
mod gate;

pub use energy::EnergyVad;
pub use gate::{Gate, GateConfig, GateResult};

pub const SAMPLE_RATE: usize = 16000;
/// Silero v5/v6 frame size at 16 kHz.
pub const FRAME_SAMPLES: usize = 512;
/// 0.032 s.
pub const FRAME_SECONDS: f64 = FRAME_SAMPLES as f64 / SAMPLE_RATE as f64;
/// Audio context Silero carries across frames.
pub const CONTEXT_SAMPLES: usize = 64;
