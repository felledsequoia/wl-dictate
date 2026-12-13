//! Streaming Silero VAD (`StreamingSileroVAD` in `wldictate/vad.py`): the
//! bundled Silero v6 ONNX model, one 512-sample frame at a time, holding
//! the LSTM state and 64-sample audio context across calls.
//!
//! ONNX Runtime is loaded at run time (`ort`'s `load-dynamic`) from the
//! same `libonnxruntime.so` the rest of the app uses, so the process holds
//! one runtime and the numbers match it exactly.

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::ep;
use ort::logging::LogLevel;
use ort::session::Session;
use ort::value::Tensor;
use wldictate_core::vad::{CONTEXT_SAMPLES, FRAME_SAMPLES};

const STATE: usize = 128;

/// Load ONNX Runtime from `lib` and build its environment (once per
/// process; later calls return the first outcome).
pub fn init_runtime(lib: &Path) -> Result<Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init_from(lib)
            .map_err(|e| format!("cannot load {}: {e}", lib.display()))?
            .build()
            .map_err(err)
    })
    .clone()
}

pub struct Silero {
    session: Session,
    h: Vec<f32>,
    c: Vec<f32>,
    context: Vec<f32>,
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl Silero {
    /// One CPU session, single-threaded, no memory arena, logging off
    /// (fatal only): the Python `SessionOptions`.
    pub fn new(env: &Environment, model: &Path) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(err)?
            .with_inter_threads(1)
            .map_err(err)?
            .with_intra_threads(1)
            .map_err(err)?
            .with_log_level(LogLevel::Fatal)
            .map_err(err)?
            .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
            .map_err(err)?
            .commit_from_file(model)
            .map_err(err)?;
        let mut s = Self {
            session,
            h: Vec::new(),
            c: Vec::new(),
            context: Vec::new(),
        };
        s.reset();
        Ok(s)
    }

    pub fn reset(&mut self) {
        self.h = vec![0.0; STATE];
        self.c = vec![0.0; STATE];
        self.context = vec![0.0; CONTEXT_SAMPLES];
    }

    /// Speech probability for one 512-sample frame.
    pub fn prob(&mut self, frame: &[f32]) -> Result<f32, String> {
        if frame.len() != FRAME_SAMPLES {
            return Err(format!("expected ({FRAME_SAMPLES},) frame"));
        }
        let mut input = Vec::with_capacity(CONTEXT_SAMPLES + FRAME_SAMPLES);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(frame);
        let state = |v: &[f32]| Tensor::from_array(([1usize, 1, STATE], v.to_vec()));
        let outputs = self
            .session
            .run(ort::inputs![
                "input" => Tensor::from_array(([1usize, input.len()], input)).map_err(err)?,
                "h" => state(&self.h).map_err(err)?,
                "c" => state(&self.c).map_err(err)?,
            ])
            .map_err(err)?;
        let p = outputs[0].try_extract_tensor::<f32>().map_err(err)?.1[0];
        let h = outputs[1]
            .try_extract_tensor::<f32>()
            .map_err(err)?
            .1
            .to_vec();
        let c = outputs[2]
            .try_extract_tensor::<f32>()
            .map_err(err)?
            .1
            .to_vec();
        drop(outputs);
        (self.h, self.c) = (h, c);
        self.context = frame[FRAME_SAMPLES - CONTEXT_SAMPLES..].to_vec();
        Ok(p)
    }
}
