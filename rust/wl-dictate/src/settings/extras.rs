//! The settings cards that are not one config value each (port of
//! `wldictate/settings_extras.py`): the contextual endpoint editor and the
//! cloud API-key store. The key itself never enters config.json.

use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::PathBuf;

use wldictate_core::config::raw::{Key, Map, Raw, get};
use wldictate_core::lexicon_live::{MAX_MINED_ENTRIES, mined_entries};
use wldictate_core::pycompat::strip;
use wldictate_io::lexicon_live::{expand_user as expand_home, lexicon_path};

/// `(config key, label, placeholder)`.
pub const PROFILE_FIELDS: [(&str, &str, &str); 4] = [
    ("base_url", "Base URL", "http://127.0.0.1:8890/v1"),
    ("model", "Model", "model id"),
    ("api_key_env", "Key environment variable", "OPENAI_API_KEY"),
    (
        "api_key_file",
        "Key file",
        "~/.config/wl-dictate/provider.key",
    ),
];
/// `(config value, label)`.
pub const BACKENDS: [(&str, &str); 2] =
    [("openai", "OpenAI-compatible"), ("anthropic", "Anthropic")];
const KEY_FILE_MODE: u32 = 0o600;
const KEY_DIR_MODE: u32 = 0o700;

/// The endpoints behind `contextual.profile`, edited one at a time.
#[derive(Debug, Clone, Default)]
pub struct Profiles {
    pub map: Map,
    pub shown: usize,
}

impl Profiles {
    /// `ProfileCard.load`.
    pub fn load(&mut self, data: &Map) {
        let ctx = match get(data, "contextual") {
            Some(Raw::Map(m)) => m.clone(),
            _ => Map::new(),
        };
        self.map = match get(&ctx, "profiles") {
            Some(Raw::Map(m)) => m.clone(),
            _ => Map::new(),
        };
        let wanted = get(&ctx, "profile").map_or("", Raw::as_str);
        self.shown = self.names().iter().position(|n| n == wanted).unwrap_or(0);
    }

    pub fn names(&self) -> Vec<String> {
        self.map.iter().map(|(k, _)| k.text.clone()).collect()
    }

    fn shown_map(&mut self) -> Option<&mut Map> {
        match self.map.get_mut(self.shown) {
            Some((_, Raw::Map(m))) => Some(m),
            _ => None,
        }
    }

    pub fn field(&self, key: &str) -> &str {
        match self.map.get(self.shown) {
            Some((_, Raw::Map(m))) => get(m, key).map_or("", Raw::as_str),
            _ => "",
        }
    }

    /// Store an edit of the shown endpoint (text fields are stripped).
    pub fn set(&mut self, key: &str, value: &str) {
        let value = if key == "backend" {
            value
        } else {
            strip(value)
        };
        if let Some(m) = self.shown_map() {
            wldictate_core::config::raw::set(m, key, Raw::str(value));
        }
    }

    pub fn backend_index(&self) -> usize {
        let b = self.field("backend");
        BACKENDS.iter().position(|(v, _)| *v == b).unwrap_or(0)
    }

    /// `ContextualProfile()`'s defaults under a new name; false when the
    /// name is empty or taken.
    pub fn add(&mut self, name: &str) -> bool {
        let name = strip(name);
        if name.is_empty() || self.names().iter().any(|n| n == name) {
            return false;
        }
        let blank = [
            ("backend", "openai"),
            ("base_url", ""),
            ("model", ""),
            ("api_key_env", ""),
            ("api_key_file", ""),
        ];
        let items = blank.iter().map(|(k, v)| (Key::str(k), Raw::str(v)));
        self.map.push((Key::str(name), Raw::Map(items.collect())));
        self.shown = self.map.len() - 1;
        true
    }

    /// `name: model or base_url`, for the "LLM endpoint" choice.
    pub fn labels(&self) -> Vec<(String, String)> {
        self.map
            .iter()
            .map(|(k, v)| {
                let Raw::Map(m) = v else {
                    return (k.text.clone(), k.text.clone());
                };
                let model = get(m, "model").map_or("", Raw::as_str);
                let what = if model.is_empty() {
                    get(m, "base_url").map_or("", Raw::as_str)
                } else {
                    model
                };
                (k.text.clone(), format!("{}: {what}", k.text))
            })
            .collect()
    }
}

/// `os.path.expanduser` for the `~/...` form the config uses.
pub fn expand_user(path: &str) -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    match (path.strip_prefix("~/"), home) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(path),
    }
}

/// Write `key` to `path` (`~` expanded), readable by the owner only.
pub fn write_key_file(path: &str, key: &str) -> std::io::Result<PathBuf> {
    let full = expand_user(path);
    if let Some(dir) = full.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(KEY_DIR_MODE)
            .create(dir)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(KEY_FILE_MODE)
        .open(&full)?;
    writeln!(file, "{}", strip(key))?;
    // An existing file keeps its old mode otherwise.
    std::fs::set_permissions(&full, std::fs::Permissions::from_mode(KEY_FILE_MODE))?;
    Ok(full)
}

/// The mined words file for the `lexicon.mined_path` text: that path
/// (`~` expanded), or the standard one when it is empty.
pub fn effective_words_path(setting: &str) -> PathBuf {
    let s = strip(setting);
    if s.is_empty() {
        lexicon_path()
    } else {
        expand_home(s)
    }
}

/// Create the words file empty (owner-only; the reader has no comment
/// syntax, so a header line would become a word) unless it exists.
pub fn ensure_words_file(path: &std::path::Path) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(KEY_DIR_MODE)
            .create(dir)?;
    }
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(KEY_FILE_MODE)
        .open(path)
    {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        other => other.map(drop),
    }
}

/// The path shown under "Words file" and what is in it.
pub fn words_file_status(setting: &str) -> String {
    let path = effective_words_path(setting);
    let shown = if strip(setting).is_empty() {
        format!("Default: {}", path.display())
    } else {
        path.display().to_string()
    };
    let state = match std::fs::read_to_string(&path) {
        Ok(text) => {
            let n = mined_entries(&text).len();
            let cap = if n >= MAX_MINED_ENTRIES {
                " (the limit)"
            } else {
                ""
            };
            format!("{n} word{}{cap}", if n == 1 { "" } else { "s" })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "file not found".to_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => "not a text file".to_owned(),
        Err(e) => format!("cannot read it ({})", e.kind()),
    };
    format!("{shown}\n{state}")
}

/// Where the cloud key would come from, in words.
pub fn key_status(cloud: &Map) -> String {
    let text = |k: &str| get(cloud, k).map_or("", Raw::as_str).to_owned();
    let file = text("api_key_file");
    if !file.is_empty()
        && std::fs::read_to_string(expand_user(&file)).is_ok_and(|s| !strip(&s).is_empty())
    {
        return format!("Key found in {file}.");
    }
    let env = text("api_key_env");
    let set = std::env::var(&env).is_ok_and(|v| !strip(&v).is_empty());
    if !env.is_empty() && set {
        return format!("Key found in ${env}.");
    }
    "No key: the cloud fallback stays off.".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use wldictate_core::config::defaults;

    #[test]
    fn profiles_edit_add_and_label() {
        let mut p = Profiles::default();
        p.load(&defaults::config());
        assert_eq!(p.names(), ["local", "openrouter", "local35", "anthropic"]);
        assert_eq!(p.shown, 0);
        assert_eq!(p.labels()[0].1, "local: qwen3.5-9b");
        p.set("model", "  big ");
        assert_eq!(p.field("model"), "big");
        assert!(!p.add("local") && !p.add("  "));
        assert!(p.add(" mine "));
        assert_eq!(p.shown, 4);
        assert_eq!(p.field("backend"), "openai");
        p.set("backend", "anthropic");
        assert_eq!(p.backend_index(), 1);
        assert_eq!(p.labels()[4], ("mine".into(), "mine: ".into()));
    }

    #[test]
    fn key_file_is_private_and_status_reads_it() {
        let dir = std::env::temp_dir().join(format!("wld-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub/k.key");
        let full = write_key_file(path.to_str().unwrap(), "  sekret \n").unwrap();
        let mode = std::fs::metadata(&full).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, KEY_FILE_MODE);
        let dmode = std::fs::metadata(full.parent().unwrap())
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(dmode & 0o777, KEY_DIR_MODE);
        assert_eq!(std::fs::read_to_string(&full).unwrap(), "sekret\n");
        let cloud = vec![(Key::str("api_key_file"), Raw::str(path.to_str().unwrap()))];
        assert!(key_status(&cloud).starts_with("Key found in "));
        assert_eq!(
            key_status(&vec![(
                Key::str("api_key_env"),
                Raw::str("WLD_SURELY_UNSET_VAR")
            )]),
            "No key: the cloud fallback stays off."
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn words_file_is_created_empty_private_and_never_clobbered() {
        let dir = std::env::temp_dir().join(format!("wld-words-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub/words.txt");
        assert!(words_file_status(path.to_str().unwrap()).ends_with("file not found"));
        ensure_words_file(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, KEY_FILE_MODE);
        std::fs::write(&path, "alpha\n\nbeta\n").unwrap();
        ensure_words_file(&path).unwrap();
        let status = words_file_status(path.to_str().unwrap());
        assert_eq!(status, format!("{}\n2 words", path.display()));
        assert!(words_file_status("").starts_with("Default: "));
        assert_eq!(effective_words_path(" "), lexicon_path());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
