//! Cloud transcription: any OpenAI-compatible `/audio/transcriptions` API
//! (`wldictate/cloud.py`).
//!
//! Cloud decoding is one request per finished utterance; no live re-decodes
//! (they would cost one request every half second). Audio leaves the
//! machine, so this only activates when an API key is configured.

use serde_json::{Map, Value};

use crate::http::{self, FilePart, HttpError};
use wldictate_core::pycompat;

pub const SAMPLE_RATE: u32 = 16000;
/// Upload chunk length for long batch recordings (25 MB request limits:
/// 300 s of 16 kHz 16-bit mono is ~9.6 MB).
pub const CLOUD_CHUNK_S: f64 = 300.0;
/// One retry, with jittered backoff (`http::with_retries`).
pub const MAX_RETRIES: u32 = 1;

/// 16 kHz float32 mono -> 16-bit PCM WAV bytes (what Python's `wave`
/// writes: a 44-byte RIFF header).
pub fn encode_wav(audio: &[f32]) -> Vec<u8> {
    // np.clip then float32 * 32767.0, truncated toward zero by astype.
    let pcm: Vec<i16> = audio
        .iter()
        .map(|&x| (x.clamp(-1.0, 1.0) * 32767.0) as i16)
        .collect();
    wav_from_pcm(&pcm)
}

/// 16 kHz 16-bit mono PCM -> WAV bytes.
pub fn wav_from_pcm(pcm: &[i16]) -> Vec<u8> {
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend(b"RIFF");
    out.extend((36 + data_len).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // PCM
    out.extend(1u16.to_le_bytes()); // mono
    out.extend(SAMPLE_RATE.to_le_bytes());
    out.extend((SAMPLE_RATE * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data_len.to_le_bytes());
    for s in pcm {
        out.extend(s.to_le_bytes());
    }
    out
}

/// Plain text -> `(text, start, end)` words with evenly spread timestamps.
///
/// Cloud APIs return punctuated text (their word-timestamp lists drop the
/// punctuation), and the live engine only needs timings for buffer trims,
/// which cloud mode does not use.
pub fn text_to_words(text: &str, duration_s: f64) -> Vec<(String, f64, f64)> {
    let tokens: Vec<&str> = pycompat::split(text).collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let step = duration_s / tokens.len() as f64;
    tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (format!(" {t}"), i as f64 * step, (i + 1) as f64 * step))
        .collect()
}

/// Form fields of one transcription request.
pub fn request_fields(model: &str, language: &str, prompt: Option<&str>) -> Vec<(String, String)> {
    let mut fields = vec![
        ("model".to_string(), model.to_string()),
        ("response_format".to_string(), "json".to_string()),
    ];
    if !language.is_empty() {
        fields.push(("language".into(), language.into()));
    }
    if let Some(p) = prompt.filter(|p| !p.is_empty()) {
        fields.push(("prompt".into(), p.into()));
    }
    fields
}

/// The reply's `text`, stripped ("" when missing or not a string).
pub fn reply_text(reply: &Map<String, Value>) -> String {
    match reply.get("text") {
        Some(Value::String(s)) => pycompat::strip(s).to_string(),
        _ => String::new(),
    }
}

/// `{base_url}/audio/transcriptions` (trailing slashes dropped).
pub fn endpoint(base_url: &str) -> String {
    format!("{}/audio/transcriptions", base_url.trim_end_matches('/'))
}

/// One upload with one retry on transient errors.
pub fn post(
    url: &str,
    api_key: &str,
    fields: &[(String, String)],
    wav: &[u8],
    timeout_s: f64,
) -> Result<Map<String, Value>, HttpError> {
    let file = FilePart {
        field: "file",
        filename: "audio.wav",
        content: wav,
        content_type: "audio/wav",
    };
    let headers = [("Authorization".to_string(), format!("Bearer {api_key}"))];
    http::with_retries(
        || {
            http::post_multipart(
                url,
                fields,
                std::slice::from_ref(&file),
                &headers,
                timeout_s,
            )
        },
        MAX_RETRIES,
        |s| std::thread::sleep(std::time::Duration::from_secs_f64(s)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_and_samples() {
        let w = encode_wav(&[0.0, 1.0, -1.0, 2.0, 0.5]);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(w.len(), 44 + 10);
        assert_eq!(u32::from_le_bytes(w[4..8].try_into().unwrap()), 36 + 10);
        let s: Vec<i16> = w[44..]
            .chunks(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(s, [0, 32767, -32767, 32767, 16383]);
    }

    #[test]
    fn words_spread_over_audio() {
        let w = text_to_words("Hello, world.", 2.0);
        assert_eq!(
            w,
            [(" Hello,".into(), 0.0, 1.0), (" world.".into(), 1.0, 2.0)]
        );
        assert!(text_to_words("   ", 1.0).is_empty());
    }

    #[test]
    fn fields_and_endpoint() {
        let f = request_fields("m", "en", Some("ctx"));
        assert_eq!(f.len(), 4);
        assert_eq!(request_fields("m", "", Some("")).len(), 2);
        assert_eq!(
            endpoint("https://x/v1//"),
            "https://x/v1/audio/transcriptions"
        );
    }
}
