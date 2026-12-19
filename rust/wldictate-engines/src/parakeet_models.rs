//! Parakeet model files (onnx-asr's `create_asr_resolver(name)
//! .resolve_model()` for the NeMo TDT exports the Rust decoder runs):
//! cached Hub snapshot first, download when missing, or a `./` directory.

use std::path::{Path, PathBuf};

use crate::hf;

/// onnx-asr names of the TDT exports and their Hub repos.
pub const NAMED: [(&str, &str); 2] = [
    (
        "nemo-parakeet-tdt-0.6b-v2",
        "istupakov/parakeet-tdt-0.6b-v2-onnx",
    ),
    (
        "nemo-parakeet-tdt-0.6b-v3",
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
    ),
];
/// `config.json` `model_type` of a TDT export.
const TDT_TYPE: &str = "nemo-conformer-tdt";
const ENCODER: &str = "encoder-model";
const DECODER_JOINT: &str = "decoder_joint-model";
const VOCAB: &str = "vocab.txt";
/// `parakeet_precision` values and the file-name tag of each export
/// (`encoder-model.fp16.onnx`); fp32 is the untagged file. The repos'
/// int8 export is left out: it decodes to empty text on CUDA and CPU
/// (LibriSpeech 320 clips, 100 % WER, measured 2026-12-19).
pub const PRECISIONS: [(&str, &str); 2] = [("fp32", ""), ("fp16", ".fp16")];
const CONFIG: &str = "config.json";

/// The resolved files (onnx-asr's dict without the preprocessor).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Files {
    pub encoder: PathBuf,
    pub decoder_joint: PathBuf,
    pub vocab: PathBuf,
    pub config: Option<PathBuf>,
}

/// Where the model comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Source {
    Hub(String),
    Local(PathBuf),
}

fn source(model: &str) -> Result<Source, String> {
    if let Some((_, repo)) = NAMED.iter().find(|(n, _)| *n == model) {
        return Ok(Source::Hub((*repo).into()));
    }
    if model.starts_with("./") {
        return Ok(Source::Local(model.into()));
    }
    if model.contains('/') {
        return Ok(Source::Hub(model.into()));
    }
    Err(format!(
        "model '{model}' is not supported (Parakeet TDT models only)"
    ))
}

/// `_find_file`: `name`, else its `.ort` twin for an `.onnx`.
fn find(dir: &Path, name: &str) -> Result<PathBuf, String> {
    let p = dir.join(name);
    if p.is_file() {
        return Ok(p);
    }
    if let Some(stem) = name.strip_suffix(".onnx") {
        let ort = dir.join(format!("{stem}.ort"));
        if ort.is_file() {
            return Ok(ort);
        }
    }
    Err(format!(
        "model file '{name}' not found in '{}'",
        dir.display()
    ))
}

/// The file-name tag of `precision` (unknown values read as fp32).
fn tag(precision: &str) -> &'static str {
    PRECISIONS
        .iter()
        .find(|(p, _)| *p == precision)
        .map_or("", |(_, t)| t)
}

/// `[encoder, decoder_joint, vocab]` file names at `precision`.
fn names(precision: &str) -> [String; 3] {
    let t = tag(precision);
    [
        format!("{ENCODER}{t}.onnx"),
        format!("{DECODER_JOINT}{t}.onnx"),
        VOCAB.to_owned(),
    ]
}

fn files_in(dir: &Path, precision: &str) -> Result<Files, String> {
    let [encoder, decoder_joint, vocab] = names(precision).map(|n| find(dir, &n));
    let config = dir.join(CONFIG);
    Ok(Files {
        encoder: encoder?,
        decoder_joint: decoder_joint?,
        vocab: vocab?,
        config: config.is_file().then_some(config),
    })
}

/// For a Hub ID that is not a named model: its config must say TDT.
fn check_type(dir: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(dir.join(CONFIG)).map_err(|e| format!("{CONFIG}: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{CONFIG}: {e}"))?;
    match v.get("model_type").and_then(|t| t.as_str()) {
        Some(TDT_TYPE) => Ok(()),
        other => Err(format!(
            "model type {other:?} is not supported (Parakeet TDT only)"
        )),
    }
}

/// The files the downloader asks for (onnx-asr's `_download_model`).
fn patterns(precision: &str) -> Vec<String> {
    let mut p = vec![CONFIG.to_owned(), "config.yaml".to_owned()];
    for name in names(precision) {
        p.push(name.clone());
        if let Some(stem) = name.strip_suffix(".onnx") {
            p.push(format!("{stem}.ort"));
            p.push(format!("{stem}.onnx?data"));
        }
    }
    p
}

/// Resolve `model` at `precision` (`fp32`, `fp16`, `int8`: the exports
/// onnx-asr publishes), downloading missing files unless offline.
pub fn resolve(model: &str, precision: &str) -> Result<Files, String> {
    let repo = match source(model)? {
        Source::Local(dir) => return files_in(&dir, precision),
        Source::Hub(repo) => repo,
    };
    let named = NAMED.iter().any(|(n, _)| *n == model);
    let cache = hf::cache_dir();
    let cached = hf::cached_snapshot(&cache, &repo, hf::DEFAULT_REVISION);
    if let Some(Ok(files)) = cached.as_deref().map(|d| files_in(d, precision)) {
        if !named {
            check_type(files.encoder.parent().unwrap_or(Path::new(".")))?;
        }
        return Ok(files);
    }
    let snap = hf::download(&cache, &repo, hf::DEFAULT_REVISION, &patterns(precision))?;
    if !named {
        check_type(&snap)?;
    }
    files_in(&snap, precision)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources() {
        assert_eq!(
            source("nemo-parakeet-tdt-0.6b-v2"),
            Ok(Source::Hub("istupakov/parakeet-tdt-0.6b-v2-onnx".into()))
        );
        assert_eq!(source("./m"), Ok(Source::Local("./m".into())));
        assert_eq!(source("a/b"), Ok(Source::Hub("a/b".into())));
        assert!(source("whisper-base").is_err());
    }

    #[test]
    fn precision_file_names() {
        assert_eq!(names("fp32")[0], "encoder-model.onnx");
        assert_eq!(names("fp16")[1], "decoder_joint-model.fp16.onnx");
        assert_eq!(names("bogus")[0], "encoder-model.onnx");
        let p = patterns("fp16");
        assert!(p.contains(&"encoder-model.fp16.onnx?data".to_owned()));
        assert!(!p.contains(&"encoder-model.onnx".to_owned()));
    }

    #[test]
    fn ort_twin_and_missing() {
        let d = std::env::temp_dir().join(format!("wld-pm-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in ["encoder-model.ort", "decoder_joint-model.onnx", "vocab.txt"] {
            std::fs::write(d.join(f), "").unwrap();
        }
        let got = files_in(&d, "fp32").unwrap();
        assert_eq!(got.encoder, d.join("encoder-model.ort"));
        assert_eq!(got.config, None);
        assert!(files_in(&d, "fp16").is_err()); // no fp16 export here
        std::fs::remove_file(d.join("vocab.txt")).unwrap();
        assert!(files_in(&d, "fp32").is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
