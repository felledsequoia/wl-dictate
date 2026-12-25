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

use std::fs::{self, File};
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

pub use fetch::{DOWNLOAD_ATTEMPTS, NET_TIMEOUT_S, percent_decode};
pub use pins::{GGUF_REV, cuda, gguf_model, handsfree, vulkan, whisper};
pub use unpack::inside;

const MARKER: &str = "INSTALLED";
/// Random bytes in a work dir name (`.<name>-` + twice as many hex digits).
const WORK_SUFFIX_BYTES: usize = 4;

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
        let suffix: String = crate::http::random_bytes::<WORK_SUFFIX_BYTES>()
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

/// `.<name>-XXXXXXXX`: a dir [`mkdtemp`] made for an install.
fn is_work_dir(name: &str) -> bool {
    let Some((stem, suffix)) = name.strip_prefix('.').and_then(|n| n.rsplit_once('-')) else {
        return false;
    };
    !stem.is_empty()
        && suffix.len() == 2 * WORK_SUFFIX_BYTES
        && suffix.bytes().all(|b| b.is_ascii_hexdigit())
}

/// An exclusive lock on dir `path`, held while the returned file lives;
/// `None` where the file system has no locks.
fn lock_dir(path: &Path) -> Option<File> {
    let dir = File::open(path).ok()?;
    dir.lock().ok()?;
    Some(dir)
}

/// Remove the work dirs of installs that died. A SIGKILL mid-download
/// leaves one with the partial download (the worker reads no `quit`
/// while it boots, so the tray kills it after a short wait), and the next
/// install starts a new one. A running install holds a lock on its dir.
fn sweep_dead(parent: &Path) {
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let is_dir = entry.file_type().is_ok_and(|t| t.is_dir()); // no link
        if !is_dir || !is_work_dir(&entry.file_name().to_string_lossy()) {
            continue;
        }
        let path = entry.path();
        let Ok(dir) = File::open(&path) else {
            continue;
        };
        if matches!(dir.try_lock(), Ok(())) {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

/// A fresh work dir for one install, locked while the file lives, after
/// removing dead ones. The lock on `parent` covers the sweep and the new
/// dir's create and lock, so no install's new dir is seen unlocked.
fn claim_work_dir(parent: &Path, name: &str) -> io::Result<(PathBuf, Option<File>)> {
    let parent_lock = lock_dir(parent);
    if parent_lock.is_some() {
        sweep_dead(parent); // without locks no dir is provably dead
    }
    let work = mkdtemp(parent, &format!(".{name}-"))?;
    let lock = lock_dir(&work);
    Ok((work, lock))
}

/// Download, verify and unpack `addon` (no-op when present).
pub fn install(
    addon: &AddOn,
    progress: &mut Progress<'_>,
    sleep: &mut dyn FnMut(f64) -> Result<(), Error>,
) -> Result<PathBuf, Error> {
    install_at(&addon_dir(addon), addon, progress, sleep)
}

/// [`install`] into `target`.
fn install_at(
    target: &Path,
    addon: &AddOn,
    progress: &mut Progress<'_>,
    sleep: &mut dyn FnMut(f64) -> Result<(), Error>,
) -> Result<PathBuf, Error> {
    if target.join(MARKER).is_file() {
        return Ok(target.to_path_buf());
    }
    let parent = target.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let (work, _lock) = claim_work_dir(parent, &addon.name)?;
    let result = (|| -> Result<(), Error> {
        for pin in &addon.pins {
            let path = work.join(pin.filename());
            fetch::download(pin, &path, progress, sleep)?;
            if unpack::unpack(addon, &path, &work)? {
                fs::remove_file(&path)?;
            }
        }
        fs::write(work.join(MARKER), format!("{}\n", addon.version))?;
        let _ = fs::remove_dir_all(target); // a half-removed old copy
        fs::rename(&work, target)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&work);
    }
    result.map(|()| target.to_path_buf())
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

    /// A fresh scratch dir for one test.
    fn scratch(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("wld-addons-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn work_dirs(root: &Path) -> Vec<String> {
        let names = fs::read_dir(root).unwrap().flatten();
        let names = names.map(|e| e.file_name().to_string_lossy().into_owned());
        names.filter(|n| is_work_dir(n)).collect()
    }

    #[test]
    fn a_new_install_removes_only_dead_work_dirs() {
        let root = scratch("sweep");
        let dead = root.join(".cuda-ort-0123abcd");
        fs::create_dir(&dead).unwrap();
        fs::write(dead.join("part.whl"), [0u8; 4096]).unwrap();
        let live = root.join(".handsfree-sherpa-89abcdef");
        fs::create_dir(&live).unwrap();
        let held = lock_dir(&live).expect("this file system has locks");
        let other = ["cuda-ort-1.32.0", ".cache", ".x-nothex12", ".-01234567"];
        for o in other {
            fs::create_dir(root.join(o)).unwrap();
        }
        std::os::unix::fs::symlink(&dead, root.join(".link-00000000")).unwrap();
        let (work, lock) = claim_work_dir(&root, "cuda-ort").unwrap();
        assert!(lock.is_some());
        assert!(!dead.exists(), "a dead install's partial download was kept");
        assert!(live.exists(), "a running install's work dir was removed");
        for o in other {
            assert!(root.join(o).exists(), "{o} was removed");
        }
        assert!(root.join(".link-00000000").symlink_metadata().is_ok());
        sweep_dead(&root); // the new dir is locked too
        assert!(work.exists());
        drop((held, lock));
        // Both dead now. A child another test forks holds a copy of a lock
        // until its exec, so the release can lag a moment.
        for _ in 0..200 {
            sweep_dead(&root);
            if !work.exists() && !live.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!work.exists() && !live.exists());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn install_clears_what_a_killed_install_left() {
        let root = scratch("install");
        let bytes: Vec<u8> = (0..(3u32 << 20)).map(|i| (i % 251) as u8).collect();
        let src = root.join("blob.bin");
        fs::write(&src, &bytes).unwrap();
        let pin = Pin {
            url: format!("file://{}", src.display()),
            sha256: fetch::sha256_file(&src).unwrap(),
            size: bytes.len() as u64,
        };
        let addon = AddOn {
            name: "t".into(),
            version: "1".into(),
            pins: vec![pin],
            members: vec![],
        };
        // What a SIGKILL mid-download leaves behind.
        let dead = root.join(".t-0badc0de");
        fs::create_dir(&dead).unwrap();
        fs::write(dead.join("blob.bin"), &bytes[..1 << 20]).unwrap();
        let target = root.join("t-1");
        let mut progress = |_: &str, _: u64, _: u64| Ok(());
        let got = install_at(&target, &addon, &mut progress, &mut |_| Ok(())).unwrap();
        assert_eq!(got, target);
        assert_eq!(fs::read(target.join("blob.bin")).unwrap(), bytes);
        assert!(target.join(MARKER).is_file());
        assert_eq!(work_dirs(&root), Vec::<String>::new(), "work dirs left");
        fs::remove_dir_all(&root).unwrap();
    }
}
