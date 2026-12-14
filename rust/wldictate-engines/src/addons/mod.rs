//! Optional engine parts downloaded on first use (`wldictate/addons.py`).
//!
//! Each part is pinned, checked against sha256 before anything is unpacked,
//! and installed once under `$XDG_DATA_HOME/wl-dictate/addons/<name>-<version>/`.
//! Install is atomic: a temp dir is renamed into place only after every
//! check passed. A download is a wheel (zip), a `.tar.gz`, or a plain file
//! kept as-is. An interrupted download resumes with an HTTP Range request
//! on the next attempt.

pub mod fetch;
mod pins;
mod unpack;

use std::fs;
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

pub use fetch::{DOWNLOAD_ATTEMPTS, NET_TIMEOUT_S, percent_decode};
pub use pins::{GGUF_REV, cuda, gguf_model, handsfree, vulkan, whisper};
pub use unpack::inside;

const MARKER: &str = "INSTALLED";

/// One pinned download (a wheel, a tarball or a plain file).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pin {
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

impl Pin {
    pub fn filename(&self) -> String {
        self.url.rsplit('/').next().unwrap_or(&self.url).to_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddOn {
    pub name: String,
    pub version: String,
    pub pins: Vec<Pin>,
    /// Archive member -> sha256 to extract (flat, into the add-on dir).
    /// Empty: unpack each wheel whole into `site/`; a download that is no
    /// archive is kept as-is.
    pub members: Vec<(String, String)>,
}

#[derive(Debug)]
pub enum Error {
    /// Download, checksum or unpack failure. The caller falls back.
    AddOn(String),
    /// Local file system failure.
    Io(io::Error),
    /// The progress or sleep callback asked to stop.
    Aborted,
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<zip::result::ZipError> for Error {
    fn from(e: zip::result::ZipError) -> Self {
        match e {
            zip::result::ZipError::Io(e) => Error::Io(e),
            other => Error::AddOn(other.to_string()),
        }
    }
}

/// `(file name, bytes done, total)`; `Err` stops the install.
pub type Progress<'a> = dyn FnMut(&str, u64, u64) -> Result<(), Error> + 'a;

pub fn root() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::home_dir()
                .unwrap_or_else(|| PathBuf::from("~"))
                .join(".local/share")
        });
    base.join("wl-dictate").join("addons")
}

pub fn addon_dir(addon: &AddOn) -> PathBuf {
    root().join(format!("{}-{}", addon.name, addon.version))
}

pub fn installed(addon: &AddOn) -> bool {
    addon_dir(addon).join(MARKER).is_file()
}

/// A fresh `0700` dir `<parent>/<prefix>XXXXXXXX` (`tempfile.mkdtemp`).
fn mkdtemp(parent: &Path, prefix: &str) -> io::Result<PathBuf> {
    loop {
        let suffix: String = crate::http::random_bytes::<4>()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let path = parent.join(format!("{prefix}{suffix}"));
        match fs::DirBuilder::new().mode(0o700).create(&path) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            other => return other.map(|()| path),
        }
    }
}

/// Download, verify and unpack `addon` (no-op when present).
pub fn install(
    addon: &AddOn,
    progress: &mut Progress<'_>,
    sleep: &mut dyn FnMut(f64) -> Result<(), Error>,
) -> Result<PathBuf, Error> {
    let target = addon_dir(addon);
    if installed(addon) {
        return Ok(target);
    }
    let parent = target.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let work = mkdtemp(parent, &format!(".{}-", addon.name))?;
    let result = (|| -> Result<(), Error> {
        for pin in &addon.pins {
            let path = work.join(pin.filename());
            fetch::download(pin, &path, progress, sleep)?;
            if unpack::unpack(addon, &path, &work)? {
                fs::remove_file(&path)?;
            }
        }
        fs::write(work.join(MARKER), format!("{}\n", addon.version))?;
        let _ = fs::remove_dir_all(&target); // a half-removed old copy
        fs::rename(&work, &target)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&work);
    }
    result.map(|()| target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_lookup() {
        let a = gguf_model("nemo-parakeet-tdt-0.6b-v3", "q8_0").unwrap();
        assert_eq!(a.name, "gguf-tdt-0.6b-v3-q8_0");
        assert_eq!(a.version, "07a08a3a405d");
        let e = gguf_model("x", "f16").unwrap_err();
        assert!(e.ends_with("known: nemo-parakeet-tdt-0.6b-v2, nemo-parakeet-tdt-0.6b-v3"));
    }

    #[test]
    fn decode_file_urls() {
        assert_eq!(percent_decode("/tmp/a%20b%C3%A9/x.whl"), "/tmp/a bé/x.whl");
        assert_eq!(percent_decode("/50%/z%2"), "/50%/z%2");
    }
}
