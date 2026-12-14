//! `wldictate/parakeet_cpp.py` bindings: the libparakeet.so C API.

use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use wldictate_engines::parakeet_cpp::{self as pc, DocWord};

use crate::convert::with_audio;

create_exception!(wldictate_native, NativeParakeetCppError, PyRuntimeError);

/// The loaded `libparakeet.so` (dlopen; OSError when it cannot load).
#[pyclass(module = "wldictate_native")]
struct ParakeetCppLib(pc::Lib);

#[pymethods]
impl ParakeetCppLib {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        pc::Lib::open(&path).map(Self).map_err(PyOSError::new_err)
    }

    /// The description of ggml's device `name`, or None when absent.
    fn device(&self, name: &str) -> Option<String> {
        self.0.device(name)
    }

    /// ggml's device name for a (lower-case) PCI address, or None.
    fn device_for_pci(&self, pci: &str) -> Option<String> {
        self.0.device_for_pci(pci)
    }

    /// Load a GGUF; NativeParakeetCppError(load error) on failure.
    fn load(&self, py: Python<'_>, gguf: PathBuf) -> PyResult<ParakeetCppContext> {
        py.detach(|| self.0.load(&gguf))
            .map(|c| ParakeetCppContext(Some(c)))
            .map_err(NativeParakeetCppError::new_err)
    }
}

/// One loaded model; `close()` (or dropping it) frees it.
#[pyclass(module = "wldictate_native")]
struct ParakeetCppContext(Option<pc::Context>);

#[pymethods]
impl ParakeetCppContext {
    /// `(text, words)` for 16 kHz float32 audio (GIL released).
    /// NativeParakeetCppError(last error) when the decode fails.
    fn decode(
        &mut self,
        py: Python<'_>,
        audio: &Bound<'_, PyAny>,
    ) -> PyResult<(String, Vec<DocWord>)> {
        let ctx = self
            .0
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("model not loaded"))?;
        let pcm = with_audio(audio, <[f32]>::to_vec)?;
        let doc = py
            .detach(|| ctx.decode(&pcm))
            .map_err(NativeParakeetCppError::new_err)?;
        let text = doc
            .get("text")
            .and_then(|t| t.as_str())
            .unwrap_or_default()
            .to_string();
        let words = pc::doc_to_words(&doc).map_err(PyValueError::new_err)?;
        Ok((text, words))
    }

    fn close(&mut self) {
        self.0 = None;
    }
}

/// `doc_to_words` on a JSON document string (tests, parity).
#[pyfunction]
fn parakeet_cpp_doc_to_words(doc: &str) -> PyResult<Vec<DocWord>> {
    let v = serde_json::from_str(doc).map_err(|e| PyValueError::new_err(e.to_string()))?;
    pc::doc_to_words(&v).map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add(
        "NativeParakeetCppError",
        py.get_type::<NativeParakeetCppError>(),
    )?;
    m.add_class::<ParakeetCppLib>()?;
    m.add_class::<ParakeetCppContext>()?;
    m.add_function(wrap_pyfunction!(parakeet_cpp_doc_to_words, m)?)?;
    Ok(())
}
