//! The wake-word model (`ensure_model` in `wldictate/handsfree.py`):
//! sherpa-onnx's 3.3M-parameter GigaSpeech zipformer keyword spotter,
//! downloaded once to `$XDG_CACHE_HOME/wl-dictate/kws/<name>/`.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use crate::addons::fetch::download;
use crate::addons::{Error, Pin};

pub const KWS_MODEL_NAME: &str = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01";
const KWS_MODEL_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/\
     sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2";
const KWS_MODEL_SHA256: &str = "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a";
const KWS_MODEL_SIZE: u64 = 17_600_000; // progress display only
const MODEL_STEM: &str = "epoch-12-avg-2-chunk-16-left-64.int8.onnx";
pub const TOKENS: &str = "tokens.txt";
pub const BPE: &str = "bpe.model";

/// Files kept from the archive, by exact name (no path traversal).
pub fn model_files() -> [String; 5] {
    [
        TOKENS.into(),
        BPE.into(),
        format!("encoder-{MODEL_STEM}"),
        format!("decoder-{MODEL_STEM}"),
        format!("joiner-{MODEL_STEM}"),
    ]
}

pub fn cache_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache")
        });
    base.join("wl-dictate").join("kws")
}

pub fn model_dir() -> PathBuf {
    cache_dir().join(KWS_MODEL_NAME)
}

fn present(dir: &Path) -> bool {
    model_files().iter().all(|n| dir.join(n).is_file())
}

/// Copy the needed entries of `archive` into a staging dir, then swap it
/// into place as `target`.
fn extract(archive: &Path, target: &Path) -> Result<(), String> {
    let parent = target.parent().ok_or("model dir has no parent")?;
    let staging = parent.join(format!(".staging-{}", std::process::id()));
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging).map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), String> {
        let f = File::open(archive).map_err(|e| e.to_string())?;
        let mut tar = tar::Archive::new(bzip2::read::BzDecoder::new(f));
        let wanted = model_files();
        let mut found = 0;
        for entry in tar.entries().map_err(|e| e.to_string())? {
            let mut entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path().map_err(|e| e.to_string())?.into_owned();
            let Some(name) = wanted
                .iter()
                .find(|n| path == Path::new(KWS_MODEL_NAME).join(n))
            else {
                continue;
            };
            if !entry.header().entry_type().is_file() {
                return Err(format!("archive entry {name} is not a file"));
            }
            let mut out = File::create(staging.join(name)).map_err(|e| e.to_string())?;
            io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
            found += 1;
        }
        if found != wanted.len() {
            return Err("wake-word model archive is missing files".into());
        }
        if target.exists() {
            fs::remove_dir_all(target).map_err(|e| e.to_string())?;
        }
        fs::rename(&staging, target).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

/// The model directory, downloading it once if needed.
pub fn ensure_model(log: &mut dyn FnMut(&str)) -> Result<PathBuf, String> {
    let target = model_dir();
    if present(&target) {
        return Ok(target);
    }
    let parent = cache_dir();
    fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
    log(&format!(
        "downloading wake-word model ({KWS_MODEL_NAME}, 17.6 MB)..."
    ));
    let pin = Pin {
        url: KWS_MODEL_URL.into(),
        sha256: KWS_MODEL_SHA256.into(),
        size: KWS_MODEL_SIZE,
    };
    let archive = parent.join(format!(".{}.{}", pin.filename(), std::process::id()));
    let mut progress = |_: &str, _: u64, _: u64| Ok(());
    let mut sleep = |s: f64| {
        std::thread::sleep(std::time::Duration::from_secs_f64(s));
        Ok(())
    };
    let fetched = download(&pin, &archive, &mut progress, &mut sleep).map_err(|e| match e {
        Error::AddOn(m) => m,
        Error::Io(e) => e.to_string(),
        Error::Aborted => "aborted".into(),
    });
    let result = fetched.and_then(|()| extract(&archive, &target));
    let _ = fs::remove_file(&archive);
    result
        .map(|()| target)
        .map_err(|e| format!("wake-word model download failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_only_the_named_files() {
        let dir = std::env::temp_dir().join(format!("wld-kws-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("m.tar.bz2");
        {
            let enc = bzip2::write::BzEncoder::new(
                File::create(&archive).unwrap(),
                bzip2::Compression::fast(),
            );
            let mut b = tar::Builder::new(enc);
            for n in model_files().iter().chain([&"README.md".to_owned()]) {
                let mut h = tar::Header::new_gnu();
                h.set_size(3);
                h.set_mode(0o644);
                h.set_cksum();
                b.append_data(&mut h, Path::new(KWS_MODEL_NAME).join(n), &b"abc"[..])
                    .unwrap();
            }
            b.into_inner().unwrap().finish().unwrap();
        }
        let target = dir.join("model");
        extract(&archive, &target).unwrap();
        assert!(present(&target));
        assert!(!target.join("README.md").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
