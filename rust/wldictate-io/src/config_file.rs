//! `wldictate/config.py` paths, `Config.load` and `Config.save`: the XDG
//! locations, the legacy-file migration and the atomic write. The merge
//! and validation are `wldictate_core::config::normalize`.

use std::ffi::OsString;
use std::io;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use wldictate_core::config::dump::dumps_indent;
use wldictate_core::config::raw::{Map, Raw};
use wldictate_core::config::{defaults, normalize};
use wldictate_core::pycompat::py_repr;
use wldictate_core::pyjson::loads;

use crate::lexicon_live::json_to_raw;

pub const APP_NAME: &str = "wl-dictate";

/// `os.path.expanduser("~/" + rel)`: `$HOME` when set (even empty), else
/// the passwd entry; trailing slashes of the home are dropped.
fn home_join(rel: &str) -> PathBuf {
    let home = match std::env::var_os("HOME") {
        Some(h) => h,
        None => std::env::home_dir().unwrap_or_else(|| "~".into()).into(),
    };
    let mut bytes = home.into_vec();
    while bytes.last() == Some(&b'/') {
        bytes.pop();
    }
    bytes.push(b'/');
    bytes.extend_from_slice(rel.as_bytes());
    PathBuf::from(OsString::from_vec(bytes))
}

/// `os.environ.get(var) or os.path.expanduser(default)`.
fn xdg(var: &str, default_rel: &str) -> PathBuf {
    match std::env::var_os(var) {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => home_join(default_rel),
    }
}

pub fn config_dir() -> PathBuf {
    xdg("XDG_CONFIG_HOME", ".config").join(APP_NAME)
}

pub fn config_path() -> PathBuf {
    config_dir().join("config.json")
}

pub fn state_dir() -> PathBuf {
    xdg("XDG_STATE_HOME", ".local/state").join(APP_NAME)
}

/// `$XDG_RUNTIME_DIR` when it is a directory, else `/tmp/wl-dictate-<uid>`.
pub fn runtime_dir() -> PathBuf {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(b) if !b.is_empty() && Path::new(&b).is_dir() => PathBuf::from(b),
        _ => PathBuf::from(format!(
            "/tmp/{APP_NAME}-{}",
            rustix::process::getuid().as_raw()
        )),
    }
}

pub fn socket_path() -> PathBuf {
    runtime_dir().join(format!("{APP_NAME}.sock"))
}

/// `_read_json`: the top-level object, `None` when unreadable, not UTF-8,
/// not JSON or not an object.
pub fn read_json(path: &Path) -> Option<Map> {
    read_json_why(path).ok()
}

/// [`read_json`] with the reason it failed.
fn read_json_why(path: &Path) -> Result<Map, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    match loads(&text).map(json_to_raw) {
        Ok(Raw::Map(m)) => Ok(m),
        Ok(_) => Err("not a JSON object".into()),
        Err(_) => Err("not valid JSON".into()),
    }
}

/// A clean config (`Config.to_dict()` shape) and its warnings.
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    pub config: Map,
    pub warnings: Vec<String>,
}

/// An OS error as Python raises it: errno, strerror and the file names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsError {
    pub errno: i32,
    pub strerror: String,
    pub filename: String,
    pub filename2: Option<String>,
}

impl std::fmt::Display for OsError {
    /// `str(OSError)`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (n, msg, name) = (self.errno, &self.strerror, py_repr(&self.filename));
        match &self.filename2 {
            Some(two) => write!(f, "[Errno {n}] {msg}: {name} -> {}", py_repr(two)),
            None => write!(f, "[Errno {n}] {msg}: {name}"),
        }
    }
}

fn os_error(e: &io::Error, path: &Path, path2: Option<&Path>) -> OsError {
    let text = e.to_string();
    OsError {
        errno: e.raw_os_error().unwrap_or(0),
        strerror: text.split(" (os error").next().unwrap_or(&text).to_owned(),
        filename: path.to_string_lossy().into_owned(),
        filename2: path2.map(|p| p.to_string_lossy().into_owned()),
    }
}

/// `Path.mkdir(parents=True, exist_ok=True)`, failing on the same path
/// as Python.
fn mkdir_parents(p: &Path) -> Result<(), OsError> {
    match std::fs::create_dir(p) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let parent = p.parent().filter(|q| !q.as_os_str().is_empty());
            let Some(parent) = parent.filter(|q| *q != p) else {
                return Err(os_error(&e, p, None));
            };
            mkdir_parents(parent)?;
            match std::fs::create_dir(p) {
                Err(e) if !p.is_dir() => Err(os_error(&e, p, None)),
                _ => Ok(()),
            }
        }
        Err(_) if p.is_dir() => Ok(()),
        Err(e) => Err(os_error(&e, p, None)),
    }
}

/// `<path><suffix>`.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Copies of unloadable config files kept before a save replaces them.
const BROKEN_SUFFIX: &str = ".broken";
const BROKEN_KEEP_MAX: u32 = 100;

/// Copy the file at `path` (it does not load) to the first free
/// `<path>.broken[.N]`; an earlier copy is never overwritten.
fn keep_broken(path: &Path) -> Result<(), OsError> {
    let mut src = std::fs::File::open(path).map_err(|e| os_error(&e, path, None))?;
    for n in 0..BROKEN_KEEP_MAX {
        let keep = match n {
            0 => with_suffix(path, BROKEN_SUFFIX),
            _ => with_suffix(path, &format!("{BROKEN_SUFFIX}.{n}")),
        };
        let new = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&keep);
        match new {
            Ok(mut dst) => {
                return io::copy(&mut src, &mut dst).map(drop).map_err(|e| {
                    let _ = std::fs::remove_file(&keep);
                    os_error(&e, &keep, None)
                });
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(os_error(&e, &keep, None)),
        }
    }
    let e = io::Error::from(io::ErrorKind::AlreadyExists);
    Err(os_error(&e, &with_suffix(path, BROKEN_SUFFIX), None))
}

/// A regular file (through symlinks) that does not load as a config.
fn is_broken_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file()) && read_json(path).is_none()
}

/// A temp file name no other writer uses: the tray, the settings window
/// and the word-fix dialog are separate processes, and two writers sharing
/// one temp file can interleave their writes and rename a mix into place.
fn tmp_path(path: &Path) -> PathBuf {
    static SEQ: AtomicU32 = AtomicU32::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    with_suffix(path, &format!(".{}-{n}.tmp", std::process::id()))
}

/// `Config.save` to `path`: write a temp file, then rename it over `path`.
/// A `path` that does not load (a hand edit with a typo, say) loaded as
/// defaults; it is kept as `<path>.broken` first, so saving those defaults
/// cannot destroy the only copy of the user's settings.
pub fn save_to(path: &Path, config: &Map) -> Result<(), OsError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        mkdir_parents(parent)?;
    }
    let tmp = tmp_path(path);
    let text = dumps_indent(&Raw::Map(config.clone())) + "\n";
    let written = write_and_rename(&tmp, path, text);
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

fn write_and_rename(tmp: &Path, path: &Path, text: String) -> Result<(), OsError> {
    std::fs::write(tmp, text).map_err(|e| os_error(&e, tmp, None))?;
    if is_broken_file(path) {
        keep_broken(path)?;
    }
    std::fs::rename(tmp, path).map_err(|e| os_error(&e, tmp, Some(path)))
}

pub fn save(config: &Map) -> Result<(), OsError> {
    save_to(&config_path(), config)
}

/// `Path.exists()`: stat (following links) succeeds.
fn exists(p: &Path) -> bool {
    std::fs::metadata(p).is_ok()
}

/// `Config.load` from `path`, migrating the first existing legacy file.
/// A `path` that exists but does not load gives defaults and a warning.
pub fn load_from(path: &Path, legacy: &[PathBuf]) -> Loaded {
    let mut migrated_from = None;
    let mut unusable = None;
    let raw = if exists(path) {
        match read_json_why(path) {
            Ok(m) => Some(m),
            Err(why) => {
                unusable = Some(why);
                None
            }
        }
    } else {
        let found = legacy.iter().find(|p| exists(p));
        let raw = found.and_then(|p| read_json(p));
        if raw.is_some() {
            migrated_from = found;
        }
        raw
    };
    let mut out = match raw {
        Some(m) => {
            let n = normalize(&Raw::Map(m));
            Loaded {
                config: n.config,
                warnings: n.warnings,
            }
        }
        None => Loaded {
            config: defaults::config(),
            warnings: vec![],
        },
    };
    if let Some(why) = unusable {
        let mut msg = format!(
            "{} could not be loaded ({why}); using defaults",
            path.display()
        );
        if std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
            let keep = with_suffix(path, BROKEN_SUFFIX);
            msg += &format!(". A save first copies it to {}", keep.display());
        }
        out.warnings.push(msg);
    }
    if let Some(from) = migrated_from {
        let msg = format!("migrated legacy config from {}", from.display());
        out.warnings.push(msg);
        if let Err(e) = save_to(path, &out.config) {
            out.warnings
                .push(format!("could not write migrated config: {e}"));
        }
    }
    out
}

pub fn load(legacy: &[PathBuf]) -> Loaded {
    load_from(&config_path(), legacy)
}

/// The legacy `config.json` next to the running binary.
pub fn legacy_paths() -> Vec<PathBuf> {
    let exe = std::env::current_exe().ok();
    let dir = exe.as_deref().and_then(Path::parent);
    dir.map(|d| vec![d.join("config.json")]).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use wldictate_core::config::raw::{Key, set};

    #[test]
    fn migrates_and_round_trips() {
        let dir = std::env::temp_dir().join(format!("wld-cfg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let legacy = dir.join("old.json");
        std::fs::write(&legacy, r#"{"engine": "whisper"}"#).unwrap();
        let path = dir.join("new/config.json");
        let got = load_from(&path, std::slice::from_ref(&legacy));
        assert!(got.warnings[0].starts_with("migrated legacy config from"));
        let again = load_from(&path, &[]);
        assert_eq!(again.config, got.config);
        assert!(again.warnings.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("wld-cfg-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn engine(m: &Map) -> Option<&Raw> {
        m.iter()
            .find(|(k, _)| *k == Key::str("engine"))
            .map(|(_, v)| v)
    }

    #[test]
    fn a_save_keeps_a_config_that_does_not_load() {
        let dir = scratch("broken");
        let path = dir.join("config.json");
        let typo = "{\"engine\": \"whisper\",}\n";
        std::fs::write(&path, typo).unwrap();
        let got = load_from(&path, &[]);
        assert!(
            got.warnings[0].contains("not valid JSON"),
            "{:?}",
            got.warnings
        );
        save_to(&path, &got.config).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join("config.json.broken")).unwrap(),
            typo
        );
        assert!(read_json(&path).is_some());
        // A later save of a good file makes no copy; a second broken file
        // gets the next free name.
        save_to(&path, &got.config).unwrap();
        assert!(!dir.join("config.json.broken.1").exists());
        std::fs::write(&path, "[]").unwrap();
        assert!(load_from(&path, &[]).warnings[0].contains("not a JSON object"));
        save_to(&path, &got.config).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join("config.json.broken.1")).unwrap(),
            "[]"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("config.json.broken")).unwrap(),
            typo
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_directory_in_the_way_is_an_error_and_is_not_copied() {
        let dir = scratch("dir");
        let path = dir.join("config.json");
        std::fs::create_dir(&path).unwrap();
        let got = load_from(&path, &[]);
        assert!(
            !got.warnings[0].contains(BROKEN_SUFFIX),
            "{:?}",
            got.warnings
        );
        assert!(save_to(&path, &got.config).is_err());
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, ["config.json"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn concurrent_saves_never_leave_a_mixed_file() {
        let dir = scratch("race");
        let path = dir.join("config.json");
        let configs: Vec<Map> = ["parakeet", "whisper"]
            .iter()
            .map(|e| {
                let mut m = defaults::config();
                set(&mut m, "engine", Raw::Str((*e).into()));
                m
            })
            .collect();
        std::thread::scope(|s| {
            for m in &configs {
                let path = &path;
                s.spawn(move || {
                    for _ in 0..200 {
                        save_to(path, m).unwrap();
                    }
                });
            }
            s.spawn(|| {
                for _ in 0..400 {
                    if let Some(m) = read_json(&path) {
                        assert!(configs.contains(&m), "a mixed config: {:?}", engine(&m));
                    }
                }
            });
        });
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, ["config.json"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
