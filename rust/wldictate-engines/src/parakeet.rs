//! Parakeet TDT on ONNX Runtime (the onnx-asr pieces `wldictate/parakeet.py`
//! used): the NeMo log-mel preprocessor (an ONNX graph shipped with
//! onnx-asr), the Conformer encoder, and the TDT greedy decode over the
//! decoder+joint network. Same graphs, same inputs and the same loop as
//! onnx-asr 0.13 (`NemoConformerTdt`, `_AsrWithTransducerDecoding`).
//!
//! The runtime is the process-wide `libonnxruntime` (`load-dynamic`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::value::Tensor;

/// One NeMo feature step (10 ms) times the encoder subsampling: seconds per
/// encoder frame is `WINDOW_STEP * subsampling_factor`.
const WINDOW_STEP: f64 = 0.01;
const BLANK: &str = "<blk>";

/// Decoder LSTM state: `(input_states_1, input_states_2)`.
type State = (Vec<f32>, Vec<f32>);

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Model files: onnx-asr's resolver output plus the preprocessor graph.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub encoder: PathBuf,
    pub decoder_joint: PathBuf,
    pub vocab: PathBuf,
    pub config: Option<PathBuf>,
    /// `nemo{features}.onnx` (STFT) or `nemo{features}_conv.onnx`.
    pub preprocessor: PathBuf,
}

/// Timestamped tokens of one decode (onnx-asr's `TimestampedResult`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Decoded {
    pub tokens: Vec<String>,
    /// Token start, seconds.
    pub starts: Vec<f64>,
    /// Token end (start of the next decoding step), seconds.
    pub ends: Vec<f64>,
    /// log softmax of the chosen token over the token logits.
    pub logprobs: Vec<f32>,
}

impl Decoded {
    /// onnx-asr's text: tokens joined, leading spaces dropped.
    pub fn text(&self) -> String {
        self.tokens.concat().trim_start_matches(' ').to_string()
    }
}

pub struct Parakeet {
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
    vocab: Vec<String>,
    blank: i32,
    max_tokens_per_step: usize,
    frame_s: f64,
    /// Decoder LSTM state shape `(layers, 1, hidden)`.
    state_shape: [usize; 3],
    cuda: bool,
    /// CUDA was asked for and a graph fell back to the CPU: which, and why.
    cuda_error: Option<String>,
}

/// Longest onnxruntime error kept in a log line.
const MAX_ERROR_CHARS: usize = 300;

/// `s` cut to `max` characters, with `…` when cut.
fn truncate(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_owned(),
    }
}

/// onnxruntime's CUDA errors are a C++ signature dump around the status
/// (`CUBLAS failure 3: the resource allocation failed ; GPU=0 ; ...`):
/// keep the status text.
fn short_cuda_error(e: &str) -> String {
    let Some(at) = e.rfind(" failure ") else {
        return truncate(e.trim(), MAX_ERROR_CHARS);
    };
    let start = e[..at].rfind([' ', '\n', '\t']).map_or(0, |i| i + 1);
    let end = e[at..].find(" ;").map_or(e.len(), |i| at + i);
    truncate(e[start..end].trim(), MAX_ERROR_CHARS)
}

/// `vocab.txt`: `token id` per line; U+2581 marks a word start (a space).
pub fn parse_vocab(text: &str) -> Result<Vec<String>, String> {
    let mut map: HashMap<usize, String> = HashMap::new();
    for line in text.split_inclusive('\n') {
        let line = line.strip_suffix('\n').unwrap_or(line);
        let mut parts = line.split(' ');
        let (Some(token), Some(id), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(format!("bad vocab line: {line:?}"));
        };
        let id: usize = id.parse().map_err(|_| format!("bad vocab id: {line:?}"))?;
        map.insert(id, token.replace('\u{2581}', " "));
    }
    (0..map.len())
        .map(|i| {
            map.remove(&i)
                .ok_or_else(|| format!("vocab is missing id {i}"))
        })
        .collect()
}

fn config_int(config: &serde_json::Value, key: &str, default: i64) -> i64 {
    config
        .get(key)
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(default)
}

fn builder(env: &Environment) -> Result<SessionBuilder, String> {
    Session::builder(env).map_err(err)
}

/// A session on CUDA (falling back to the CPU when the provider cannot be
/// registered or set up, like onnxruntime's provider list: a full GPU
/// fails cuBLAS init), or on the CPU. The second value: CUDA was asked for
/// and not used, and why (it used to be dropped, so a reload on a busy
/// GPU went to the CPU without a word).
fn session(
    env: &Environment,
    model: &Path,
    cuda: bool,
) -> Result<(Session, Option<String>), String> {
    let mut why = None;
    if cuda {
        let attempt = builder(env)?
            .with_execution_providers([ep::CUDA::default().build().error_on_failure()])
            .map_err(err)
            .and_then(|mut b| b.commit_from_file(model).map_err(err));
        match attempt {
            Ok(s) => return Ok((s, None)),
            Err(e) => {
                let name = model.file_name().unwrap_or_default().to_string_lossy();
                why = Some(format!("{name} ({})", short_cuda_error(&e)));
            }
        }
    }
    let s = builder(env)?
        .commit_from_file(model)
        .map_err(|e| format!("cannot load {}: {e}", model.display()))?;
    Ok((s, why))
}

/// Index of the first maximum (numpy `argmax`).
fn argmax(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best
}

/// `log_softmax(logits)[i]` in float32 (onnx-asr's `utils.log_softmax`).
fn log_softmax_at(logits: &[f32], i: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    (logits[i] - max) - sum.ln()
}

impl Parakeet {
    /// Load the three graphs. `cuda`: try the CUDA provider first; the
    /// encoder's outcome decides [`Parakeet::device`].
    pub fn new(env: &Environment, files: &ModelFiles, cuda: bool) -> Result<Self, String> {
        let config: serde_json::Value = match &files.config {
            Some(p) => serde_json::from_str(&std::fs::read_to_string(p).map_err(err)?)
                .map_err(|e| format!("{}: {e}", p.display()))?,
            None => serde_json::Value::Null,
        };
        let subsampling = config_int(&config, "subsampling_factor", 8);
        let max_tokens = config_int(&config, "max_tokens_per_step", 10);
        let vocab = parse_vocab(&std::fs::read_to_string(&files.vocab).map_err(err)?)?;
        let blank = vocab
            .iter()
            .position(|t| t == BLANK)
            .ok_or("vocab has no <blk> token")?;
        let (encoder, encoder_why) = session(env, &files.encoder, cuda)?;
        let on_cuda = cuda && encoder_why.is_none();
        let (preprocessor, pre_why) = session(env, &files.preprocessor, on_cuda)?;
        let (decoder_joint, dec_why) = session(env, &files.decoder_joint, on_cuda)?;
        let state_shape = Self::state_shape(&decoder_joint)?;
        Ok(Self {
            preprocessor,
            encoder,
            decoder_joint,
            vocab,
            blank: i32::try_from(blank).map_err(err)?,
            max_tokens_per_step: usize::try_from(max_tokens).map_err(err)?,
            frame_s: WINDOW_STEP * subsampling as f64,
            state_shape,
            cuda: on_cuda,
            cuda_error: encoder_why.or(pre_why).or(dec_why),
        })
    }

    /// `(input_states_1[0], 1, input_states_1[2])` (onnx-asr's
    /// `_create_state`; both states share it in every NeMo export).
    fn state_shape(s: &Session) -> Result<[usize; 3], String> {
        let input = s
            .inputs()
            .iter()
            .find(|i| i.name() == "input_states_1")
            .ok_or("decoder has no input_states_1")?;
        let shape = input
            .dtype()
            .tensor_shape()
            .ok_or("state is not a tensor")?;
        let dim = |i: usize| usize::try_from(*shape.get(i)?).ok();
        match (dim(0), dim(2)) {
            (Some(l), Some(h)) => Ok([l, 1, h]),
            _ => Err("decoder state has dynamic layer/hidden dims".into()),
        }
    }

    pub fn device(&self) -> &'static str {
        if self.cuda { "cuda" } else { "cpu" }
    }

    /// CUDA was asked for but a graph runs on the CPU: `file (reason)`.
    pub fn cuda_error(&self) -> Option<&str> {
        self.cuda_error.as_deref()
    }

    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    /// Log-mel features `(features [1, F, T], T)` for 16 kHz mono audio.
    fn features(&mut self, audio: &[f32]) -> Result<(Vec<f32>, [usize; 3], i64), String> {
        let n = audio.len();
        let outputs = self
            .preprocessor
            .run(ort::inputs![
                "waveforms" => Tensor::from_array(([1usize, n], audio.to_vec())).map_err(err)?,
                "waveforms_lens" => Tensor::from_array(([1usize], vec![n as i64])).map_err(err)?,
            ])
            .map_err(err)?;
        let (shape, feats) = outputs["features"]
            .try_extract_tensor::<f32>()
            .map_err(err)?;
        let dims = [shape[0], shape[1], shape[2]].map(|d| usize::try_from(d).unwrap_or(0));
        let lens = outputs["features_lens"]
            .try_extract_tensor::<i64>()
            .map_err(err)?
            .1[0];
        Ok((feats.to_vec(), dims, lens))
    }

    /// Encoder frames `[T][D]` (time-major) and the valid frame count.
    fn encode(&mut self, audio: &[f32]) -> Result<(Vec<f32>, usize, usize), String> {
        let (feats, dims, lens) = self.features(audio)?;
        let outputs = self
            .encoder
            .run(ort::inputs![
                "audio_signal" => Tensor::from_array((dims, feats)).map_err(err)?,
                "length" => Tensor::from_array(([1usize], vec![lens])).map_err(err)?,
            ])
            .map_err(err)?;
        let (shape, out) = outputs["outputs"]
            .try_extract_tensor::<f32>()
            .map_err(err)?;
        let (d, t) = (
            usize::try_from(shape[1]).map_err(err)?,
            usize::try_from(shape[2]).map_err(err)?,
        );
        let mut frames = vec![0.0f32; t * d];
        for (di, row) in out[..d * t].chunks_exact(t).enumerate() {
            for (ti, &x) in row.iter().enumerate() {
                frames[ti * d + di] = x;
            }
        }
        let valid = outputs["encoded_lengths"]
            .try_extract_tensor::<i64>()
            .map_err(err)?
            .1[0];
        let valid = usize::try_from(valid).map_err(err)?;
        if valid > t {
            return Err(format!("encoder length {valid} exceeds {t} frames"));
        }
        Ok((frames, d, valid))
    }

    /// One decoder+joint step: (token logits + duration logits, new state).
    fn step(
        &mut self,
        frame: &[f32],
        prev: i32,
        state: &State,
    ) -> Result<(Vec<f32>, State), String> {
        let st = |v: &[f32]| Tensor::from_array((self.state_shape, v.to_vec()));
        let outputs = self
            .decoder_joint
            .run(ort::inputs![
                "encoder_outputs" => Tensor::from_array(([1usize, frame.len(), 1], frame.to_vec())).map_err(err)?,
                "targets" => Tensor::from_array(([1usize, 1], vec![prev])).map_err(err)?,
                "target_length" => Tensor::from_array(([1usize], vec![1i32])).map_err(err)?,
                "input_states_1" => st(&state.0).map_err(err)?,
                "input_states_2" => st(&state.1).map_err(err)?,
            ])
            .map_err(err)?;
        let get = |name: &str| -> Result<Vec<f32>, String> {
            Ok(outputs[name]
                .try_extract_tensor::<f32>()
                .map_err(err)?
                .1
                .to_vec())
        };
        Ok((
            get("outputs")?,
            (get("output_states_1")?, get("output_states_2")?),
        ))
    }

    /// Decode 16 kHz float32 mono audio: TDT greedy search, as onnx-asr.
    pub fn recognize(&mut self, audio: &[f32]) -> Result<Decoded, String> {
        let (frames, d, valid) = self.encode(audio)?;
        let vocab_size = self.vocab.len();
        let zeros = vec![0.0f32; self.state_shape.iter().product()];
        let mut state = (zeros.clone(), zeros);
        let mut ids: Vec<usize> = Vec::new();
        let (mut starts, mut ends, mut logprobs) = (Vec::new(), Vec::new(), Vec::new());
        let (mut t, mut emitted) = (0usize, 0usize);
        while t < valid {
            let prev = ids.last().map_or(self.blank, |&i| i as i32);
            let (out, next) = self.step(&frames[t * d..(t + 1) * d], prev, &state)?;
            if out.len() <= vocab_size {
                return Err(format!("joint output has {} logits", out.len()));
            }
            let (logits, durations) = out.split_at(vocab_size);
            let token = argmax(logits);
            let step = argmax(durations);
            if token as i32 != self.blank {
                state = next;
                ids.push(token);
                starts.push(t);
                ends.push(t + step);
                emitted += 1;
                logprobs.push(log_softmax_at(logits, token));
            }
            if step > 0 {
                t += step;
                emitted = 0;
            } else if token as i32 == self.blank || emitted == self.max_tokens_per_step {
                t += 1;
                emitted = 0;
            }
        }
        let secs = |v: Vec<usize>| v.into_iter().map(|i| self.frame_s * i as f64).collect();
        Ok(Decoded {
            tokens: ids.iter().map(|&i| self.vocab[i].clone()).collect(),
            starts: secs(starts),
            ends: secs(ends),
            logprobs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_and_math() {
        let v = parse_vocab("<unk> 0\n\u{2581}the 1\ns 2\n<blk> 3\n").unwrap();
        assert_eq!(v, ["<unk>", " the", "s", "<blk>"]);
        assert!(parse_vocab("a 0\nb 2\n").is_err());
        assert!(parse_vocab("a b 0\n").is_err());
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        let lp = log_softmax_at(&[0.0, 0.0], 0);
        assert!((lp - (0.5f32).ln()).abs() < 1e-7);
        let d = Decoded {
            tokens: vec![" hi".into(), ",".into()],
            ..Default::default()
        };
        assert_eq!(d.text(), "hi,");
    }

    #[test]
    fn cuda_errors_keep_the_status() {
        let sig = "std::conditional_t<THRW, void, onnxruntime::common::Status> \
                   onnxruntime::CudaCall(ERRTYPE, const char*, const char*, SUCCTYPE, \
                   const char*, const char*, int) [with ERRTYPE = cublasStatus_t; \
                   bool THRW = true; SUCCTYPE = cublasStatus_t]";
        let e = format!(
            "Exception during initialization: /onnxruntime_src/cuda_call.cc:154 {sig} \
             /onnxruntime_src/cuda_call.cc:146 {sig} CUBLAS failure 3: the resource \
             allocation failed ; GPU=0 ; hostname=box ; file=cuda_execution_provider.cc \
             ; line=266 ; expr=cublasCreate(&cublas_handle_); "
        );
        let want = "CUBLAS failure 3: the resource allocation failed";
        assert_eq!(short_cuda_error(&e), want);
        let lib = "Failed to load library libonnxruntime_providers_cuda.so";
        assert_eq!(short_cuda_error(&format!(" {lib}\n")), lib);
        let long = "é".repeat(MAX_ERROR_CHARS + 5);
        let cut = short_cuda_error(&long);
        assert_eq!(cut.chars().count(), MAX_ERROR_CHARS + 1);
        assert!(cut.ends_with('…'));
    }
}
