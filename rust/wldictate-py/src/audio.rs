//! `wldictate/coverage.py` and `wldictate/trimcut.py` bindings.

use pyo3::prelude::*;
use pyo3::types::PySlice;
use wldictate_core::{coverage, trimcut};

use crate::convert;

/// Mask over 20 ms frames: True where the float32 audio is speech-loud.
#[pyfunction]
fn speech_frames(audio: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    convert::with_audio(audio, coverage::speech_frames)
}

/// Seconds of speech-loud audio not within reach of any decoded word.
#[pyfunction]
fn uncovered_speech_s(audio: &Bound<'_, PyAny>, words: &Bound<'_, PyAny>) -> PyResult<f64> {
    let words = convert::words(words)?;
    convert::with_audio(audio, |a| coverage::uncovered_speech_s(a, &words))
}

/// Seconds of speech the decode missed (all of it for an empty decode).
#[pyfunction]
fn lost_speech(audio: &Bound<'_, PyAny>, words: &Bound<'_, PyAny>) -> PyResult<f64> {
    let words = convert::words(words)?;
    convert::with_audio(audio, |a| coverage::lost_speech(a, &words))
}

/// Sample index of the quietest 20 ms between `word` and `nxt`.
#[pyfunction]
fn gap_cut(
    audio: &Bound<'_, PyAny>,
    word: &Bound<'_, PyAny>,
    nxt: Option<&Bound<'_, PyAny>>,
) -> PyResult<usize> {
    let nxt = nxt.map(convert::word).transpose()?;
    let word = convert::word(word)?;
    convert::with_audio(audio, |a| trimcut::gap_cut(a, &word, nxt.as_ref()))
}

/// Committed-word indices to cut after, best first.
#[pyfunction]
fn candidate_indices(texts: Vec<String>, sentence_end: Vec<String>) -> Vec<usize> {
    let ends: Vec<&str> = sentence_end.iter().map(String::as_str).collect();
    trimcut::candidate_indices(&texts, &ends)
}

/// True if `decode` hears `left_word` last before `cut` and `right_word`
/// (if any) first after it. `decode` gets slices of `audio` itself.
#[pyfunction]
fn verify_cut(
    decode: &Bound<'_, PyAny>,
    audio: &Bound<'_, PyAny>,
    cut: usize,
    left_word: &str,
    right_word: Option<&str>,
    normalize: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let py = audio.py();
    let mut dec = |lo: usize, hi: usize| -> PyResult<_> {
        let slice = PySlice::new(py, lo as isize, hi as isize, 1);
        convert::words(&decode.call1((audio.get_item(slice)?,))?)
    };
    let mut norm = |text: &str| -> PyResult<String> { normalize.call1((text,))?.extract() };
    trimcut::verify_cut(&mut dec, cut, left_word, right_word, &mut norm)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(speech_frames, m)?)?;
    m.add_function(wrap_pyfunction!(uncovered_speech_s, m)?)?;
    m.add_function(wrap_pyfunction!(lost_speech, m)?)?;
    m.add_function(wrap_pyfunction!(gap_cut, m)?)?;
    m.add_function(wrap_pyfunction!(candidate_indices, m)?)?;
    m.add_function(wrap_pyfunction!(verify_cut, m)?)?;
    m.add("MAX_UNCOVERED_S", coverage::MAX_UNCOVERED_S)?;
    m.add("VERIFY_WINDOW_S", trimcut::VERIFY_WINDOW_S)?;
    m.add("MAX_CANDIDATES", trimcut::MAX_CANDIDATES)?;
    m.add("FORCE_TRIM_FACTOR", trimcut::FORCE_TRIM_FACTOR)?;
    Ok(())
}
