//! `wldictate/lexicon_live.py`, the file side: the mined word list, the
//! common-words file and the reload cache the formatter asks per delta.
//! Rebuilds only when the config or mined file changes on disk.

use std::collections::{HashMap, HashSet};
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use wldictate_core::config::normalize;
use wldictate_core::config::raw::{Key, Map, Raw};
use wldictate_core::lexicon_live::{PROTECT_RANK, SPAN_RANK, common_words, mined_entries};
use wldictate_core::pyjson::{Json, loads};

/// The mined file is not valid UTF-8 (Python raises UnicodeDecodeError).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinedDecodeError(pub String);

/// `$XDG_DATA_HOME/wl-dictate/lexicon.txt` (empty XDG_DATA_HOME ignored).
pub fn lexicon_path() -> PathBuf {
    let base = match std::env::var_os("XDG_DATA_HOME") {
        Some(b) if !b.is_empty() => PathBuf::from(b),
        _ => std::env::home_dir()
            .unwrap_or_else(|| "~".into())
            .join(".local/share"),
    };
    base.join("wl-dictate").join("lexicon.txt")
}

/// The mined words; empty when the file cannot be read.
pub fn read_mined(path: &Path) -> Result<Vec<String>, MinedDecodeError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(mined_entries(&text)),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => Err(MinedDecodeError(format!(
            "{}: not valid UTF-8",
            path.display()
        ))),
        Err(_) => Ok(vec![]),
    }
}

type Words = Arc<HashSet<String>>;

/// `load_common(limit)` (cached per file and limit; empty if unreadable).
pub fn load_common(path: &Path, limit: usize) -> Words {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, usize), Words>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let mut cache = cache.lock().unwrap_or_else(|p| p.into_inner());
    let key = (path.to_owned(), limit);
    let words = cache.entry(key).or_insert_with(|| {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        Arc::new(common_words(&text, limit))
    });
    words.clone()
}

/// (protected, frequent) sets for a new matcher.
pub fn common_sets(path: &Path) -> (HashSet<String>, HashSet<String>) {
    let protect = load_common(path, PROTECT_RANK);
    let frequent = load_common(path, SPAN_RANK);
    ((*protect).clone(), (*frequent).clone())
}

/// What `json.loads` gives, as a config value.
pub fn json_to_raw(v: Json) -> Raw {
    match v {
        Json::Null => Raw::None,
        Json::Bool(b) => Raw::Bool(b),
        Json::Int(t) => t.parse().map_or(Raw::BigInt(t), Raw::Int),
        Json::Float(f) => Raw::Float(f),
        Json::Str(s) => Raw::Str(s),
        Json::List(l) => Raw::List(l.into_iter().map(json_to_raw).collect()),
        Json::Obj(kv) => Raw::Map(
            kv.into_iter()
                .map(|(k, v)| (Key::str(&k), json_to_raw(v)))
                .collect(),
        ),
    }
}

/// `Config.from_dict(json.loads(read_text(path)))`, as the clean map;
/// `None` where Python's `except (OSError, ValueError)` keeps the last build.
pub fn load_config(path: &Path) -> Option<Map> {
    let text = std::fs::read_to_string(path).ok()?;
    let raw = loads(&text).ok()?;
    Some(normalize(&json_to_raw(raw)).config)
}

/// `path.stat().st_mtime`, 0.0 when it cannot be read.
pub fn mtime(path: &Path) -> f64 {
    std::fs::metadata(path).map_or(0.0, |m| m.mtime() as f64 + m.mtime_nsec() as f64 * 1e-9)
}

type Stamp = (String, f64, f64);

/// The reload cache. `T` is the built fixes object (the host's handle).
///
/// The lock is never held while building: a host build may run code that
/// waits on the host's own lock (Python's GIL). Two threads racing on a
/// change may both build; the last one stored wins.
pub struct Live<T> {
    state: Mutex<(Option<Stamp>, Arc<T>)>,
}

impl<T> Live<T> {
    pub fn new(initial: T) -> Self {
        Self {
            state: Mutex::new((None, Arc::new(initial))),
        }
    }

    fn current(&self, stamp: &Stamp) -> (bool, Arc<T>) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.0.as_ref() == Some(stamp), state.1.clone())
    }

    /// The fixes for the config at `path`, rebuilt with `build` when the
    /// config or mined file changed. A missing, unreadable or broken config
    /// keeps the last build; a `build` error is returned and retried next time.
    pub fn get<E>(
        &self,
        path: &str,
        build: impl FnOnce(&Map) -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        let p = Path::new(path);
        let stamp = (path.to_owned(), mtime(p), mtime(&lexicon_path()));
        let (same, last) = self.current(&stamp);
        if stamp.1 == 0.0 || same {
            return Ok(last);
        }
        let Some(cfg) = load_config(p) else {
            return Ok(last);
        };
        let built = Arc::new(build(&cfg)?);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = (Some(stamp), built.clone());
        Ok(built)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reloads_on_change_only() {
        let dir = std::env::temp_dir().join(format!("wld-lexlive-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        let p = path.to_str().unwrap();
        let live = Live::new(0);
        let mut n = 0;
        let mut get = |live: &Live<i32>| {
            live.get(p, |_| {
                n += 1;
                Ok::<_, ()>(n)
            })
        };
        assert_eq!(get(&live).map(|v| *v), Ok(0)); // missing file
        std::fs::write(&path, "{broken").unwrap();
        assert_eq!(get(&live).map(|v| *v), Ok(0));
        std::fs::write(&path, "{}").unwrap();
        assert_eq!(get(&live).map(|v| *v), Ok(1));
        assert_eq!(get(&live).map(|v| *v), Ok(1));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
