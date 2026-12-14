//! `wldictate.parakeet`'s transcribe logic (`wldictate-core::parakeet_words`).

use pyo3::prelude::*;
use wldictate_core::parakeet_words as pw;
use wldictate_core::word::Word;

use crate::convert::{with_audio, words};

type WordT = (String, f64, f64, f64);
type DecodedT = (Vec<String>, Vec<f64>, Option<Vec<f64>>, Option<Vec<f32>>);

fn tuples(words: Vec<Word>) -> Vec<WordT> {
    words
        .into_iter()
        .map(|w| (w.text, w.start, w.end, w.prob))
        .collect()
}

fn tokens(d: DecodedT) -> pw::Tokens {
    pw::Tokens {
        tokens: d.0,
        starts: d.1,
        ends: d.2.unwrap_or_default(),
        logprobs: d.3.unwrap_or_default(),
    }
}

/// `tokens_to_words(tokens, starts, ends, logprobs)` as (text, start, end, prob).
#[pyfunction]
fn parakeet_tokens_to_words(
    tokens: Vec<String>,
    starts: Vec<f64>,
    ends: Option<Vec<f64>>,
    logprobs: Option<Vec<f32>>,
) -> Vec<WordT> {
    tuples(pw::tokens_to_words(&self::tokens((
        tokens, starts, ends, logprobs,
    ))))
}

/// `ParakeetTranscriber.transcribe`: `decode(audio)` returns the words
/// (`transcriber.Word`-like) of each tried input.
#[pyfunction]
#[pyo3(signature = (audio, final_, decode))]
fn parakeet_transcribe(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    final_: bool,
    decode: &Bound<'_, PyAny>,
) -> PyResult<Vec<WordT>> {
    let samples = with_audio(audio, <[f32]>::to_vec)?;
    let words = pw::transcribe(&samples, final_, |a| {
        let arr = numpy_f32(py, a)?;
        words(&decode.call1((arr,))?)
    })?;
    Ok(tuples(words))
}

/// `split_long` cut points (sample index where each chunk after the first starts).
#[pyfunction]
fn parakeet_split_points(
    audio: &Bound<'_, PyAny>,
    max_s: f64,
    search_s: f64,
) -> PyResult<Vec<usize>> {
    with_audio(audio, |a| {
        let chunks = pw::split_long(a, max_s, search_s);
        let mut at = 0;
        chunks[..chunks.len() - 1]
            .iter()
            .map(|c| {
                at += c.len();
                at
            })
            .collect()
    })
}

/// `drop_trailing_stop` over (text, start, end, prob) tuples.
#[pyfunction]
fn parakeet_drop_trailing_stop(words: Vec<WordT>) -> Vec<WordT> {
    let w = words
        .into_iter()
        .map(|(t, s, e, p)| Word::new(t, s, e, p))
        .collect();
    tuples(pw::drop_trailing_stop(w))
}

fn numpy_f32<'py>(py: Python<'py>, a: &[f32]) -> PyResult<Bound<'py, PyAny>> {
    let bytes = pyo3::types::PyBytes::new(py, bytemuck_f32(a));
    py.import("numpy")?
        .call_method1("frombuffer", (bytes, "float32"))
}

fn bytemuck_f32(a: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and any byte pattern is a valid u8.
    unsafe { std::slice::from_raw_parts(a.as_ptr().cast(), std::mem::size_of_val(a)) }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PARAKEET_PAD_BUCKET_S", pw::PAD_BUCKET_S)?;
    m.add("PARAKEET_WARM_MAX_S", pw::WARM_MAX_S)?;
    m.add("PARAKEET_MAX_CHUNK_S", pw::MAX_CHUNK_S)?;
    m.add("PARAKEET_SPLIT_SEARCH_S", pw::SPLIT_SEARCH_S)?;
    m.add_function(wrap_pyfunction!(parakeet_tokens_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(parakeet_transcribe, m)?)?;
    m.add_function(wrap_pyfunction!(parakeet_split_points, m)?)?;
    m.add_function(wrap_pyfunction!(parakeet_drop_trailing_stop, m)?)?;
    Ok(())
}
