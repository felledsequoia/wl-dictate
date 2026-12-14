//! `wldictate/lexicon_live.py`, the file side: the mined word list, the
//! common-words file and the reload cache the formatter asks per delta.
//! Rebuilds only when the config or mined file changes on disk.

use std::collections::{HashMap, HashSet};
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use wldictate_core::config::normalize;
use wldictate_core::config::raw::{Key, Map, Raw, get};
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

/// `~` and `~/...` expanded (`os.path.expanduser` for the forms the config uses).
pub fn expand_user(path: &str) -> PathBuf {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty());
    match (path, home) {
        ("~", Some(home)) => PathBuf::from(home),
        (p, Some(home)) if p.starts_with("~/") => PathBuf::from(home).join(&p[2..]),
        _ => PathBuf::from(path),
    }
}

/// The mined file a config asks for: `lexicon.mined_path` (`~` expanded),
/// or the standard [`lexicon_path`] when that is empty or not a string.
pub fn mined_file(cfg: &Map) -> PathBuf {
    let set = match get(cfg, "lexicon") {
        Some(Raw::Map(l)) => match get(l, "mined_path") {
            Some(Raw::Str(s)) => s.trim().to_owned(),
            _ => String::new(),
        },
        _ => String::new(),
    };
    if set.is_empty() {
        lexicon_path()
    } else {
        expand_user(&set)
    }
}

/// The mined words; empty (with a warning on stderr, which is the worker
/// log) when the file is missing or cannot be read.
pub fn read_mined(path: &Path) -> Result<Vec<String>, MinedDecodeError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(mined_entries(&text)),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => Err(MinedDecodeError(format!(
            "{}: not valid UTF-8",
            path.display()
        ))),
        Err(e) => {
            let why = if e.kind() == io::ErrorKind::NotFound {
                "file not found".to_owned()
            } else {
                e.to_string()
            };
            eprintln!(
                "WARNING: lexicon: mined words file {}: {why}; skipping it",
                path.display()
            );
            Ok(vec![])
        }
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

/// (config path, config mtime, mined file the config asked for, its mtime).
type Stamp = (String, f64, PathBuf, f64);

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

    fn current(&self) -> (Option<Stamp>, Arc<T>) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.0.clone(), state.1.clone())
    }

    /// The fixes for the config at `path`, rebuilt with `build` when the
    /// config or the mined file it names changed (so a new
    /// `lexicon.mined_path` or an edit of that file applies on the next
    /// call). A missing, unreadable or broken config keeps the last build;
    /// a `build` error is returned and retried next time.
    pub fn get<E>(
        &self,
        path: &str,
        build: impl FnOnce(&Map) -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        let p = Path::new(path);
        let cfg_mtime = mtime(p);
        let (old, last) = self.current();
        let unchanged = |s: &Stamp| s.0 == path && s.1 == cfg_mtime && mtime(&s.2) == s.3;
        if cfg_mtime == 0.0 || old.as_ref().is_some_and(unchanged) {
            return Ok(last);
        }
        let Some(cfg) = load_config(p) else {
            return Ok(last);
        };
        let mined = mined_file(&cfg);
        let stamp = (path.to_owned(), cfg_mtime, mined.clone(), mtime(&mined));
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

    fn tmpdir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("wld-lex-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn mined_file_uses_the_config_path() {
        let cfg = |p: &str| {
            let mut c = wldictate_core::config::defaults::config();
            let lex = wldictate_core::config::raw::section(&mut c, "lexicon");
            wldictate_core::config::raw::set(lex, "mined_path", Raw::str(p));
            c
        };
        assert_eq!(mined_file(&cfg("")), lexicon_path());
        assert_eq!(mined_file(&cfg("  ")), lexicon_path());
        assert_eq!(mined_file(&cfg("/x/w.txt")), PathBuf::from("/x/w.txt"));
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        assert_eq!(mined_file(&cfg("~/w.txt")), home.join("w.txt"));
        assert_eq!(mined_file(&Map::new()), lexicon_path());
    }

    #[test]
    fn reader_reads_a_custom_file_and_survives_a_missing_one() {
        let dir = tmpdir("read");
        let file = dir.join("mine.txt");
        std::fs::write(&file, "Liedenbrock\n\n  \nHyprland\n").unwrap();
        assert_eq!(
            read_mined(&file),
            Ok(vec!["Liedenbrock".into(), "Hyprland".into()])
        );
        assert_eq!(read_mined(&dir.join("absent.txt")), Ok(vec![]));
        assert_eq!(read_mined(&dir), Ok(vec![])); // a directory: warn, no crash
        std::fs::write(&file, [0xff, 0xfe]).unwrap();
        assert!(read_mined(&file).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rebuilds_when_the_path_or_the_file_changes() {
        let dir = tmpdir("live");
        let (cfg, a, b) = (
            dir.join("config.json"),
            dir.join("a.txt"),
            dir.join("b.txt"),
        );
        let write_cfg = |p: &Path| {
            let json = format!(
                "{{\"lexicon\": {{\"mined_path\": {:?}}}}}",
                p.to_str().unwrap()
            );
            std::fs::write(&cfg, json).unwrap();
        };
        let live = Live::new(Vec::<String>::new());
        let get = |live: &Live<Vec<String>>| {
            live.get(cfg.to_str().unwrap(), |c| {
                read_mined(&mined_file(c)).map_err(|_| ())
            })
            .map(|v| (*v).clone())
        };
        std::fs::write(&a, "alpha\n").unwrap();
        std::fs::write(&b, "beta\n").unwrap();
        write_cfg(&a);
        assert_eq!(get(&live), Ok(vec!["alpha".to_owned()]));
        // Same config, the named file edited (mtime must move).
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&a, "alpha\ngamma\n").unwrap();
        assert_eq!(get(&live), Ok(vec!["alpha".to_owned(), "gamma".to_owned()]));
        // The path changes.
        std::thread::sleep(std::time::Duration::from_millis(20));
        write_cfg(&b);
        assert_eq!(get(&live), Ok(vec!["beta".to_owned()]));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
