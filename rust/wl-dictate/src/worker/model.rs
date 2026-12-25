//! A loaded speech model (`Transcriber` in `wldictate/transcriber.py`):
//! Parakeet on ONNX Runtime (CUDA or CPU), Parakeet on parakeet.cpp +
//! Vulkan, or the cloud API.

use std::time::Instant;

use wldictate_core::parakeet_words as pw;
use wldictate_core::word::{SAMPLE_RATE, Word};
use wldictate_engines::cloud;
use wldictate_engines::parakeet::Parakeet;
use wldictate_engines::parakeet_cpp::{Context, doc_to_words};
use wldictate_engines::whisper_cpp::Whisper;

/// The cloud transcription API (`CloudTranscriber`).
pub struct Cloud {
    pub url: String,
    pub model: String,
    pub key: String,
    pub timeout_s: f64,
    pub language: String,
}

impl Cloud {
    /// One request's stripped text.
    fn request(&self, audio: &[f32], prompt: Option<&str>) -> Result<String, String> {
        let fields = cloud::request_fields(&self.model, &self.language, prompt);
        let reply = cloud::post(
            &self.url,
            &self.key,
            &fields,
            &cloud::encode_wav(audio),
            self.timeout_s,
        )
        .map_err(|e| e.to_string())?;
        Ok(cloud::reply_text(&reply))
    }
}

pub enum Model {
    Onnx(Parakeet),
    Cpp {
        ctx: Context,
        device: String,
    },
    Cloud(Cloud),
    /// Whisper on whisper.cpp (`FasterWhisperTranscriber`).
    Whisper(Whisper),
}

/// Deterministic low-level noise for warmup decodes (content does not
/// matter, only the input shapes).
fn noise(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.02
        })
        .collect()
}

impl Model {
    pub fn device(&self) -> String {
        match self {
            Model::Onnx(p) => p.device().into(),
            Model::Cpp { device, .. } => device.clone(),
            Model::Cloud(_) => "cloud".into(),
            Model::Whisper(w) => w.device.clone(),
        }
    }

    /// The live engine may stream interim decodes through this model
    /// (the cloud API decodes finals only: each request costs money).
    pub fn live_decodes(&self) -> bool {
        !matches!(self, Model::Cloud(_))
    }

    /// Words of one decode of `audio` (a retry variant).
    fn words(&mut self, audio: &[f32]) -> Result<Vec<Word>, String> {
        match self {
            Model::Onnx(p) => {
                let d = p.recognize(audio)?;
                Ok(pw::tokens_to_words(&pw::Tokens {
                    tokens: d.tokens,
                    starts: d.starts,
                    ends: d.ends,
                    logprobs: d.logprobs,
                }))
            }
            Model::Cpp { ctx, .. } => {
                let doc = ctx.decode(audio)?;
                Ok(doc_to_words(&doc)?
                    .into_iter()
                    .map(|(t, s, e, p)| Word::new(t, s, e, p))
                    .collect())
            }
            Model::Cloud(_) | Model::Whisper(_) => Err("no token-level local decode".into()),
        }
    }

    /// Plain text of a whole recording (`recognize`; parakeet-batch).
    pub fn recognize(&mut self, audio: &[f32]) -> Result<String, String> {
        match self {
            Model::Onnx(p) => pw::recognize(audio, |a| p.recognize(a).map(|d| d.tokens)),
            Model::Cpp { ctx, .. } => pw::recognize(audio, |a| {
                let doc = ctx.decode(a)?;
                let text = doc.get("text").and_then(|t| t.as_str()).unwrap_or_default();
                Ok(vec![text.to_owned()])
            }),
            Model::Whisper(w) => {
                let words = w.transcribe(audio, true, None)?;
                let text: String = words.into_iter().map(|w| w.0).collect();
                Ok(text.trim().to_owned())
            }
            Model::Cloud(c) => {
                let step = (cloud::CLOUD_CHUNK_S * SAMPLE_RATE as f64) as usize;
                let mut parts = vec![];
                for chunk in audio.chunks(step) {
                    let t = c.request(chunk, None)?;
                    if !t.is_empty() {
                        parts.push(t);
                    }
                }
                Ok(parts.join(" "))
            }
        }
    }

    /// Timestamped words for the live engine (`transcribe`). Only the
    /// cloud API takes a text `prompt`.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        final_: bool,
        prompt: Option<&str>,
    ) -> Result<Vec<Word>, String> {
        if let Model::Cloud(c) = self {
            if audio.is_empty() {
                return Ok(vec![]);
            }
            let secs = audio.len() as f64 / SAMPLE_RATE as f64;
            let words = cloud::text_to_words(&c.request(audio, prompt)?, secs);
            return Ok(words
                .into_iter()
                .map(|(t, s, e)| Word::new(t, s, e, 1.0))
                .collect());
        }
        if let Model::Whisper(w) = self {
            let words = w.transcribe(audio, final_, prompt)?;
            return Ok(words
                .into_iter()
                .map(|(t, s, e, p)| Word::new(t, s, e, p))
                .collect());
        }
        pw::transcribe(audio, final_, |a| self.words(a))
    }

    /// Throwaway decodes at the live bucket sizes; seconds taken. On CUDA
    /// only as many as ONNX Runtime keeps conv plans for
    /// (`pw::CUDA_WARM_MAX_S`).
    pub fn warmup(&mut self) -> Result<f64, String> {
        if let Model::Cloud(_) = self {
            return Ok(0.0); // a probe request would cost money
        }
        if let Model::Whisper(w) = self {
            let t0 = Instant::now();
            w.warmup()?;
            return Ok(t0.elapsed().as_secs_f64());
        }
        let t0 = Instant::now();
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let max_s = match self {
            Model::Onnx(p) if p.device() == "cuda" => pw::CUDA_WARM_MAX_S,
            _ => pw::WARM_MAX_S,
        };
        for n in pw::warmup_lengths(max_s) {
            self.transcribe(&noise(n, &mut seed), false, None)?;
        }
        Ok(t0.elapsed().as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_small_and_deterministic() {
        let (mut a, mut b) = (1, 1);
        let x = noise(1000, &mut a);
        assert_eq!(x, noise(1000, &mut b));
        assert!(x.iter().all(|v| v.abs() <= 0.01));
    }
}
