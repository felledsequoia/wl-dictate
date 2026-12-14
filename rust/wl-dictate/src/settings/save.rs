//! Save semantics of the settings window.
//!
//! The Python window emitted `saved(original, edited)` and the tray merged
//! the *changed paths* into its live config (so a dragged OSD or a device
//! pick made meanwhile survives), validated through `Config.from_dict`,
//! saved, and restarted the worker when a non-live path changed. The Rust
//! window is its own process, so it does that merge itself against a fresh
//! read of `config.json`; the tray reloads the file after we exit.

use std::path::Path;

use wldictate_core::config::normalize;
use wldictate_core::config::raw::{Map, Raw, get, set};
use wldictate_io::config_file::{OsError, load_from, save_to};

use super::model::{changed_paths, get_path, needs_worker_restart, set_path};

const PROFILES_PREFIX: &str = "contextual.profiles.";
const UNKNOWN_KEY: &str = "unknown config key";

/// What a save changed, against the file as it was on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Saved {
    pub changed: Vec<String>,
    pub restart: bool,
}

/// Validation warnings that stop a save (unknown keys are only noise).
pub fn problems(data: &Map) -> Vec<String> {
    normalize(&Raw::Map(data.clone()))
        .warnings
        .into_iter()
        .filter(|w| !w.starts_with(UNKNOWN_KEY))
        .collect()
}

fn merge_changes(live: &Map, before: &Map, after: &Map) -> Map {
    let mut merged = live.clone();
    for path in changed_paths(before, after) {
        if path.starts_with(PROFILES_PREFIX) {
            if let Some(profiles) = get_path(after, "contextual.profiles") {
                set_path(&mut merged, "contextual.profiles", profiles.clone());
            }
        } else if let Some(value) = get_path(after, &path) {
            set_path(&mut merged, &path, value.clone());
        }
    }
    merged
}

/// Merge the edits (`before` -> `after`) into the config file at `path`.
pub fn persist(path: &Path, before: &Map, after: &Map) -> Result<Saved, OsError> {
    let live = load_from(path, &[]).config;
    let merged = merge_changes(&live, before, after);
    let mut new = normalize(&Raw::Map(merged)).config;
    let name = |m: &Map| get(m, "input_device_name").cloned();
    if name(&new) != name(&live) {
        set(&mut new, "input_device", Raw::None); // re-resolved by name at start
    }
    save_to(path, &new)?;
    let changed = changed_paths(&live, &new);
    let restart = needs_worker_restart(&changed);
    Ok(Saved { changed, restart })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wldictate_core::config::defaults;

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("wld-save-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("config.json")
    }

    #[test]
    fn merges_into_fresh_file_and_keeps_concurrent_edits() {
        let path = tmp("merge");
        let before = defaults::config();
        let mut on_disk = before.clone();
        set_path(&mut on_disk, "ui.osd_x", Raw::Int(40)); // tray dragged the pill
        save_to(&path, &on_disk).unwrap();
        let mut after = before.clone();
        set_path(&mut after, "ui.sound_cues", Raw::Bool(true));
        let saved = persist(&path, &before, &after).unwrap();
        assert_eq!(saved.changed, ["ui.sound_cues"]);
        assert!(!saved.restart);
        let got = load_from(&path, &[]).config;
        assert_eq!(get_path(&got, "ui.osd_x"), Some(&Raw::Int(40)));
        assert_eq!(get_path(&got, "ui.sound_cues"), Some(&Raw::Bool(true)));
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn restart_and_device_reset() {
        let path = tmp("restart");
        let before = defaults::config();
        let mut live = before.clone();
        set_path(&mut live, "input_device", Raw::Int(3));
        save_to(&path, &live).unwrap();
        let mut after = before.clone();
        set_path(&mut after, "input_device_name", Raw::str("Mic"));
        set_path(&mut after, "engine", Raw::str("whisper"));
        let saved = persist(&path, &before, &after).unwrap();
        assert!(saved.restart);
        let got = load_from(&path, &[]).config;
        assert_eq!(get_path(&got, "input_device"), Some(&Raw::None));
        assert_eq!(get_path(&got, "engine"), Some(&Raw::str("whisper")));
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn invalid_values_block_the_save() {
        let mut bad = defaults::config();
        set_path(&mut bad, "vad.onset", Raw::Float(7.0));
        assert!(!problems(&bad).is_empty());
        let mut unknown = defaults::config();
        set_path(&mut unknown, "vad.bogus", Raw::Bool(true));
        assert!(problems(&unknown).is_empty());
    }
}
