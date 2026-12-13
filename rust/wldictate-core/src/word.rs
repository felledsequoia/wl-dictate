//! Decoded words, as `wldictate.transcriber.Word`.

/// One decoded word; `start`/`end` in seconds from the decode input's start.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub prob: f64,
}

impl Word {
    pub fn new(text: impl Into<String>, start: f64, end: f64, prob: f64) -> Self {
        Self {
            text: text.into(),
            start,
            end,
            prob,
        }
    }
}

/// Input sample rate (`transcriber.SAMPLE_RATE`).
pub const SAMPLE_RATE: usize = 16_000;
