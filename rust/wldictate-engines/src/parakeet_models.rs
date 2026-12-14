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
const ROLES: [(&str, &str); 3] = [
    ("encoder", "encoder-model.onnx"),
    ("decoder_joint", "decoder_joint-model.onnx"),
    ("vocab", "vocab.txt"),
];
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

fn files_in(dir: &Path) -> Result<Files, String> {
    let [encoder, decoder_joint, vocab] = ROLES.map(|(_, n)| find(dir, n));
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
fn patterns() -> Vec<String> {
    let mut p = vec![CONFIG.to_owned(), "config.yaml".to_owned()];
    for (_, name) in ROLES {
        p.push(name.to_owned());
        if let Some(stem) = name.strip_suffix(".onnx") {
            p.push(format!("{stem}.ort"));
            p.push(format!("{stem}.onnx?data"));
        }
    }
    p
}

/// Resolve `model`, downloading missing files unless offline.
pub fn resolve(model: &str) -> Result<Files, String> {
    let repo = match source(model)? {
        Source::Local(dir) => return files_in(&dir),
        Source::Hub(repo) => repo,
    };
    let named = NAMED.iter().any(|(n, _)| *n == model);
    let cache = hf::cache_dir();
    let cached = hf::cached_snapshot(&cache, &repo, hf::DEFAULT_REVISION);
    if let Some(Ok(files)) = cached.as_deref().map(files_in) {
        if !named {
            check_type(files.encoder.parent().unwrap_or(Path::new(".")))?;
        }
        return Ok(files);
    }
    let snap = hf::download(&cache, &repo, hf::DEFAULT_REVISION, &patterns())?;
    if !named {
        check_type(&snap)?;
    }
    files_in(&snap)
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
    fn ort_twin_and_missing() {
        let d = std::env::temp_dir().join(format!("wld-pm-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in ["encoder-model.ort", "decoder_joint-model.onnx", "vocab.txt"] {
            std::fs::write(d.join(f), "").unwrap();
        }
        let got = files_in(&d).unwrap();
        assert_eq!(got.encoder, d.join("encoder-model.ort"));
        assert_eq!(got.config, None);
        std::fs::remove_file(d.join("vocab.txt")).unwrap();
        assert!(files_in(&d).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
