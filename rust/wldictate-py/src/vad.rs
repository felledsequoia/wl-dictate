//! `wldictate/vad.py` bindings: the energy VAD, the Silero session and the
//! utterance gate. Frames stay Python objects inside the gate (the pre-roll
//! hands back the exact arrays that went in).

use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use wldictate_core::vad as core;
use wldictate_io::vad as io;

use crate::convert::with_audio;

create_exception!(
    wldictate_native,
    VadUnavailableError,
    PyRuntimeError,
    "The configured VAD backend cannot run here."
);

/// EMA-RMS energy gate returning pseudo-probabilities (0.0 / 1.0).
#[pyclass(module = "wldictate_native")]
#[derive(Default)]
struct EnergyVad(core::EnergyVad);

#[pymethods]
impl EnergyVad {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        self.0.reset();
    }

    fn prob(&mut self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        with_audio(frame, |f| self.0.prob(f))
    }
}

/// Frame-by-frame Silero VAD with persistent recurrent state.
#[pyclass(module = "wldictate_native")]
struct SileroVad(io::Silero);

#[pymethods]
impl SileroVad {
    /// `lib`: libonnxruntime to load (once per process); `model`: the ONNX
    /// file. A runtime that cannot load raises VadUnavailableError.
    #[new]
    fn new(py: Python<'_>, lib: PathBuf, model: PathBuf) -> PyResult<Self> {
        let env = io::init_runtime(&lib).map_err(VadUnavailableError::new_err)?;
        py.detach(|| io::Silero::new(&env, &model))
            .map(Self)
            .map_err(PyRuntimeError::new_err)
    }

    fn reset(&mut self) {
        self.0.reset();
    }

    /// Speech probability for one 512-sample float32 frame.
    fn prob(&mut self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let p = with_audio(frame, |f| self.0.prob(f))?;
        p.map(f64::from).map_err(PyRuntimeError::new_err)
    }
}

type Frames = Vec<Py<PyAny>>;
/// (speech_frames, started, ended, forced, maybe_ended, cancelled, restarted)
type Outcome = (Frames, bool, bool, bool, bool, bool, bool);

fn outcome(r: core::GateResult<Py<PyAny>>) -> Outcome {
    (
        r.speech_frames,
        r.utterance_started,
        r.utterance_ended,
        r.forced,
        r.utterance_maybe_ended,
        r.speculation_cancelled,
        r.utterance_restarted,
    )
}

/// Utterance state machine over per-frame probabilities.
#[pyclass(module = "wldictate_native")]
struct VadGateCore(core::Gate<Py<PyAny>>);

#[pymethods]
impl VadGateCore {
    #[new]
    fn new(
        onset: f64,
        offset: f64,
        onset_frames: f64,
        min_silence_ms: f64,
        pre_roll_ms: f64,
        max_utterance_s: f64,
        speculative_silence_ms: f64,
    ) -> Self {
        Self(core::Gate::new(&core::GateConfig {
            onset,
            offset,
            onset_frames,
            min_silence_ms,
            pre_roll_ms,
            max_utterance_s,
            speculative_silence_ms,
        }))
    }

    #[getter]
    fn in_speech(&self) -> bool {
        self.0.in_speech()
    }

    fn reset(&mut self) {
        self.0.reset();
    }

    fn process(&mut self, frame: Py<PyAny>, p: f64) -> Outcome {
        outcome(self.0.process(frame, p))
    }

    fn flush(&mut self) -> Outcome {
        outcome(self.0.flush())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("VadUnavailableError", py.get_type::<VadUnavailableError>())?;
    m.add_class::<EnergyVad>()?;
    m.add_class::<SileroVad>()?;
    m.add_class::<VadGateCore>()?;
    m.add("VAD_FRAME_SAMPLES", core::FRAME_SAMPLES)?;
    Ok(())
}
