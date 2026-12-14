//! `wldictate/handsfree.py` bindings: phrase text helpers, the BPE
//! keyword lines, and the sherpa-onnx keyword spotter.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use wldictate_core::{handsfree as core, spm};
use wldictate_io::kws;

use crate::convert::with_audio;

#[pyfunction]
fn hf_normalize_phrase(phrase: &str) -> String {
    core::normalize_phrase(phrase)
}

#[pyfunction]
fn hf_strip_trailing_phrase(text: &str, phrase: &str) -> Option<String> {
    core::strip_trailing_phrase(text, phrase)
}

/// Usable `(key, phrase)` pairs (normalized, `[a-z]+( [a-z]+)*`).
#[pyfunction]
fn hf_usable_phrases(phrases: Vec<(String, String)>) -> Vec<(String, String)> {
    core::usable_phrases(&phrases)
}

/// Keywords-file text for `phrases`, tokenized with `bpe_model`.
#[pyfunction]
fn hf_keywords_text(bpe_model: PathBuf, phrases: Vec<(String, String)>) -> PyResult<String> {
    let data = std::fs::read(&bpe_model)?;
    let model = spm::Model::parse(&data).map_err(PyValueError::new_err)?;
    Ok(core::keywords_text(&model, &phrases))
}

/// SentencePiece pieces of `text` (`encode(text, out_type=str)`).
#[pyfunction]
fn spm_encode(bpe_model: PathBuf, text: &str) -> PyResult<Vec<String>> {
    let data = std::fs::read(&bpe_model)?;
    let model = spm::Model::parse(&data).map_err(PyValueError::new_err)?;
    Ok(model.encode(text))
}

/// A loaded sherpa-onnx keyword spotter.
#[pyclass(module = "wldictate_native", frozen)]
struct KeywordSpotterCore(Arc<kws::Spotter>);

#[pymethods]
impl KeywordSpotterCore {
    /// RuntimeError: library or model cannot be loaded.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (lib, tokens, encoder, decoder, joiner, keywords, threshold, score))]
    fn new(
        py: Python<'_>,
        lib: PathBuf,
        tokens: PathBuf,
        encoder: PathBuf,
        decoder: PathBuf,
        joiner: PathBuf,
        keywords: &str,
        threshold: f32,
        score: f32,
    ) -> PyResult<Self> {
        let files = kws::ModelFiles {
            tokens: &tokens,
            encoder: &encoder,
            decoder: &decoder,
            joiner: &joiner,
        };
        py.detach(|| kws::Spotter::new(&lib, &files, keywords, threshold, score))
            .map(Self)
            .map_err(PyRuntimeError::new_err)
    }

    fn create_stream(&self) -> PyResult<KeywordStreamCore> {
        self.0
            .new_stream()
            .map(KeywordStreamCore)
            .map_err(PyRuntimeError::new_err)
    }
}

/// Per-audio-stream spotting state.
#[pyclass(module = "wldictate_native", frozen)]
struct KeywordStreamCore(kws::Stream);

#[pymethods]
impl KeywordStreamCore {
    /// Feed one 16 kHz float32 frame; return a keyword key on a hit.
    fn feed(&self, frame: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let samples = with_audio(frame, <[f32]>::to_vec)?;
        Ok(frame.py().detach(|| self.0.feed(&samples)))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hf_normalize_phrase, m)?)?;
    m.add_function(wrap_pyfunction!(hf_strip_trailing_phrase, m)?)?;
    m.add_function(wrap_pyfunction!(hf_usable_phrases, m)?)?;
    m.add_function(wrap_pyfunction!(hf_keywords_text, m)?)?;
    m.add_function(wrap_pyfunction!(spm_encode, m)?)?;
    m.add_class::<KeywordSpotterCore>()?;
    m.add_class::<KeywordStreamCore>()?;
    Ok(())
}
