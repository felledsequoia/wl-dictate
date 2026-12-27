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
/// int8 export is left out: its MatMulInteger nodes have no CUDA kernel, so
/// a 2 s decode takes 175 ms against 16 ms for q8 (docs/q8.md).
pub const PRECISIONS: [(&str, &str); 3] = [("fp32", ""), ("fp16", ".fp16"), (Q8, ".q8")];
const Q8: &str = "q8";
/// What a named model without a q8 export loads instead.
const Q8_FALLBACK: &str = "fp16";
/// q8 exports: (original repo, q8 repo, commit). Made by
/// `utils/parakeet_nbits.py`; pinned, so only measured files are loaded.
const Q8_REPOS: [(&str, &str, &str); 1] = [(
    "istupakov/parakeet-tdt-0.6b-v2-onnx",
    "felledsequoia/parakeet-tdt-0.6b-v2-onnx-q8",
    "e9a690d6b2f0d8bcbe7754d985c1898a35338a68",
)];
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

/// The Hub repo and revision that hold `repo`'s export at `precision`.
fn hosted<'a>(repo: &'a str, precision: &str) -> (&'a str, &'static str) {
    if precision == Q8
        && let Some((_, q8, commit)) = Q8_REPOS.iter().find(|(r, _, _)| *r == repo)
    {
        return (q8, commit);
    }
    (repo, hf::DEFAULT_REVISION)
}

/// `precision`, or [`Q8_FALLBACK`] for a named model that has no q8 export.
pub fn available<'a>(model: &str, precision: &'a str) -> &'a str {
    let no_q8 = |repo: &str| !Q8_REPOS.iter().any(|(r, _, _)| *r == repo);
    match NAMED.iter().find(|(n, r)| *n == model || *r == model) {
        Some((_, repo)) if precision == Q8 && no_q8(repo) => Q8_FALLBACK,
        _ => precision,
    }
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

/// Resolve `model` at `precision` (one of [`PRECISIONS`]), downloading missing files unless offline.
pub fn resolve(model: &str, precision: &str) -> Result<Files, String> {
    let repo = match source(model)? {
        Source::Local(dir) => return files_in(&dir, precision),
        Source::Hub(repo) => repo,
    };
    let named = NAMED.iter().any(|(n, _)| *n == model);
    let cache = hf::cache_dir();
    let (repo, revision) = hosted(&repo, precision);
    let cached = hf::cached_snapshot(&cache, repo, revision);
    if let Some(Ok(files)) = cached.as_deref().map(|d| files_in(d, precision)) {
        if !named {
            check_type(files.encoder.parent().unwrap_or(Path::new(".")))?;
        }
        return Ok(files);
    }
    let snap = hf::download(&cache, repo, revision, &patterns(precision))?;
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
    fn q8_comes_from_its_own_pinned_repo() {
        let (v2, v3) = (NAMED[0], NAMED[1]);
        assert_eq!(names("q8")[0], "encoder-model.q8.onnx");
        let (repo, rev) = hosted(v2.1, "q8");
        assert_eq!(repo, "felledsequoia/parakeet-tdt-0.6b-v2-onnx-q8");
        assert_eq!(rev.len(), 40, "a commit, not a branch");
        assert_eq!(hosted(v2.1, "fp16"), (v2.1, hf::DEFAULT_REVISION));
        assert_eq!(hosted("a/b", "q8"), ("a/b", hf::DEFAULT_REVISION));
        assert_eq!(available(v2.0, "q8"), "q8");
        assert_eq!(available(v3.0, "q8"), "fp16");
        assert_eq!(available(v3.1, "q8"), "fp16");
        assert_eq!(available(v3.0, "fp32"), "fp32");
        assert_eq!(available("./m", "q8"), "q8");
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
