//! `wldictate/config.py` paths, `Config.load` and `Config.save`: the XDG
//! locations, the legacy-file migration and the atomic write. The merge
//! and validation are `wldictate_core::config::normalize`.

use std::ffi::OsString;
use std::io;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};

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
    let text = std::fs::read_to_string(path).ok()?;
    match json_to_raw(loads(&text).ok()?) {
        Raw::Map(m) => Some(m),
        _ => None,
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

/// `Config.save` to `path`: write `<path stem>.json.tmp`, then rename.
pub fn save_to(path: &Path, config: &Map) -> Result<(), OsError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        mkdir_parents(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let text = dumps_indent(&Raw::Map(config.clone())) + "\n";
    std::fs::write(&tmp, text).map_err(|e| os_error(&e, &tmp, None))?;
    std::fs::rename(&tmp, path).map_err(|e| os_error(&e, &tmp, Some(path)))
}

pub fn save(config: &Map) -> Result<(), OsError> {
    save_to(&config_path(), config)
}

/// `Path.exists()`: stat (following links) succeeds.
fn exists(p: &Path) -> bool {
    std::fs::metadata(p).is_ok()
}

/// `Config.load` from `path`, migrating the first existing legacy file.
pub fn load_from(path: &Path, legacy: &[PathBuf]) -> Loaded {
    let mut migrated_from = None;
    let raw = if exists(path) {
        read_json(path)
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
}
