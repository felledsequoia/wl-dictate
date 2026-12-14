//! Files the worker needs on disk, embedded in the binary and written once
//! to `$XDG_DATA_HOME/wl-dictate/runtime/<hash>/`: ONNX Runtime (loaded
//! with dlopen; it loads its providers from its own folder), the Silero
//! VAD model, the lexicon word list and onnx-asr's NeMo log-mel graphs.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use wldictate_engines::addons;

pub const CUDA_PROVIDER: &str = "libonnxruntime_providers_cuda.so";
const ORT_NAME: &str = "libonnxruntime.so.1.32.0";
const SHARED_NAME: &str = "libonnxruntime_providers_shared.so";
const HASH: &str = env!("WLD_ASSET_HASH");

static ORT: &[u8] = include_bytes!(env!("WLD_ORT_LIB"));
static ORT_SHARED: &[u8] = include_bytes!(env!("WLD_ORT_SHARED"));
static SILERO: &[u8] = include_bytes!("../../../wldictate/assets/silero_vad_v6.onnx");
static COMMON_WORDS: &[u8] = include_bytes!("../../../wldictate/data/common_words.txt");
static NEMO80: &[u8] = include_bytes!("../assets/onnx-asr/nemo80.onnx");
static NEMO80_CONV: &[u8] = include_bytes!("../assets/onnx-asr/nemo80_conv.onnx");
static NEMO128: &[u8] = include_bytes!("../assets/onnx-asr/nemo128.onnx");
static NEMO128_CONV: &[u8] = include_bytes!("../assets/onnx-asr/nemo128_conv.onnx");

fn runtime_root() -> PathBuf {
    addons::root()
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        .join("runtime")
}

/// This build's folder.
pub fn runtime_dir() -> PathBuf {
    runtime_root().join(HASH)
}

/// Write `bytes` to `<runtime>/<name>` unless a same-size copy is there
/// (temp file + rename: a crash never leaves a half-written library).
fn materialize(name: &str, bytes: &[u8], mode: u32) -> io::Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let dir = runtime_dir();
    let path = dir.join(name);
    if fs::metadata(&path).is_ok_and(|m| m.len() == bytes.len() as u64) {
        return Ok(path);
    }
    fs::create_dir_all(&dir)?;
    let tmp = dir.join(format!(".{name}.{}", std::process::id()));
    fs::write(&tmp, bytes)?;
    fs::set_permissions(&tmp, fs::Permissions::from_mode(mode))?;
    fs::rename(&tmp, &path)?;
    prune_old();
    Ok(path)
}

/// Remove other builds' folders (best effort).
fn prune_old() {
    let Ok(entries) = fs::read_dir(runtime_root()) else {
        return;
    };
    for e in entries.flatten() {
        if e.file_name() != HASH {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

fn io_err(what: &str) -> impl Fn(io::Error) -> String + '_ {
    move |e| format!("cannot write {what}: {e}")
}

/// The ONNX Runtime library path (with its provider bridge next to it).
pub fn ort_library() -> Result<PathBuf, String> {
    materialize(SHARED_NAME, ORT_SHARED, 0o755).map_err(io_err(SHARED_NAME))?;
    materialize(ORT_NAME, ORT, 0o755).map_err(io_err(ORT_NAME))
}

/// The Silero VAD model (`wldictate/assets/silero_vad_v6.onnx`).
pub fn silero_model() -> Result<PathBuf, String> {
    materialize("silero_vad_v6.onnx", SILERO, 0o644).map_err(io_err("silero_vad_v6.onnx"))
}

/// The lexicon's word-frequency list (`wldictate/data/common_words.txt`).
pub fn common_words() -> Result<PathBuf, String> {
    materialize("common_words.txt", COMMON_WORDS, 0o644).map_err(io_err("common_words.txt"))
}

/// onnx-asr's NeMo log-mel graph: the convolution variant on the GPU
/// (what onnx-asr picks there), the STFT one on the CPU.
pub fn preprocessor(features: i64, cuda: bool) -> Result<PathBuf, String> {
    let bytes = match (features, cuda) {
        (80, false) => NEMO80,
        (80, true) => NEMO80_CONV,
        (128, false) => NEMO128,
        (128, true) => NEMO128_CONV,
        _ => return Err(format!("no NeMo preprocessor for {features} features")),
    };
    let name = format!("nemo{features}{}.onnx", if cuda { "_conv" } else { "" });
    materialize(&name, bytes, 0o644).map_err(io_err(&name))
}

/// Where ONNX Runtime looks for the CUDA provider.
pub fn cuda_provider_target() -> PathBuf {
    runtime_dir().join(CUDA_PROVIDER)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_sizes() {
        assert!(ORT.len() > 10_000_000);
        assert!(preprocessor(64, true).is_err());
    }
}
