//! `wldictate/parakeet.py` bindings: the ONNX Runtime Parakeet TDT engine.

use std::path::PathBuf;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use wldictate_engines::parakeet::{self as pk, ModelFiles};
use wldictate_io::vad as io;

use crate::convert::with_audio;

/// `(tokens, starts, ends, logprobs)`.
type DecodedT = (Vec<String>, Vec<f64>, Vec<f64>, Vec<f32>);

#[pyclass(module = "wldictate_native")]
struct NativeParakeet(pk::Parakeet);

#[pymethods]
impl NativeParakeet {
    /// `lib`: libonnxruntime (loaded once per process). `cuda`: try the
    /// CUDA provider first (falls back to the CPU).
    #[new]
    #[pyo3(signature = (lib, encoder, decoder_joint, vocab, config, preprocessor, cuda))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        lib: PathBuf,
        encoder: PathBuf,
        decoder_joint: PathBuf,
        vocab: PathBuf,
        config: Option<PathBuf>,
        preprocessor: PathBuf,
        cuda: bool,
    ) -> PyResult<Self> {
        let env = io::init_runtime(&lib).map_err(PyRuntimeError::new_err)?;
        let files = ModelFiles {
            encoder,
            decoder_joint,
            vocab,
            config,
            preprocessor,
        };
        py.detach(|| pk::Parakeet::new(&env, &files, cuda))
            .map(Self)
            .map_err(PyRuntimeError::new_err)
    }

    #[getter]
    fn device(&self) -> &'static str {
        self.0.device()
    }

    /// Timestamped tokens for 16 kHz float32 mono audio (GIL released).
    fn recognize(&mut self, py: Python<'_>, audio: &Bound<'_, PyAny>) -> PyResult<DecodedT> {
        let samples = with_audio(audio, <[f32]>::to_vec)?;
        let d = py
            .detach(|| self.0.recognize(&samples))
            .map_err(PyRuntimeError::new_err)?;
        Ok((d.tokens, d.starts, d.ends, d.logprobs))
    }
}

/// onnx-asr's `resolve_model()` for Parakeet TDT models: role -> path
/// (`config` only when present). Downloads missing files; raises
/// FileNotFoundError on failure.
#[pyfunction]
fn parakeet_model_files(py: Python<'_>, model: String) -> PyResult<Vec<(&'static str, PathBuf)>> {
    let f = py
        .detach(|| wldictate_engines::parakeet_models::resolve(&model))
        .map_err(pyo3::exceptions::PyFileNotFoundError::new_err)?;
    let mut out = vec![
        ("encoder", f.encoder),
        ("decoder_joint", f.decoder_joint),
        ("vocab", f.vocab),
    ];
    if let Some(c) = f.config {
        out.push(("config", c));
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeParakeet>()?;
    m.add_function(wrap_pyfunction!(parakeet_model_files, m)?)?;
    Ok(())
}
