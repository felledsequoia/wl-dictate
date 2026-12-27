//! The slice of `wldictate/settings_schema.py` the tray needs: dotted-path
//! access to the config map, `changed_paths` and `needs_worker_restart`,
//! and the menu's choice lists. (The settings window keeps the rest of the
//! schema.)

use std::collections::BTreeMap;

use wldictate_core::config::raw::{Key, Map, Raw, get, get_mut};

/// Engine radio entries: `(value, label)`. The tray shows the label up to
/// " (" (see `tray_menu._build_quick`).
pub const ENGINE_CHOICES: [(&str, &str); 4] = [
    ("parakeet", "Parakeet"),
    ("whisper", "Whisper"),
    ("parakeet-batch", "Parakeet batch"),
    ("cloud", "Cloud API"),
];

/// Paths only the tray uses, or forwards to the worker without a restart
/// (`LIVE_PATHS`: every `live=True` setting plus the device and OSD spot).
pub const LIVE_PATHS: [&str; 18] = [
    "auto_update",
    "hands_free.wake_word",
    "hotkeys.contextual",
    "hotkeys.contextual_mode",
    "hotkeys.dictation",
    "hotkeys.dictation_mode",
    "input_device",
    "input_device_name",
    "lexicon.enabled",
    "lexicon.mined_path",
    "lexicon.use_mined",
    "lexicon.words",
    "ui.idle_stop_s",
    "ui.osd",
    "ui.osd_x",
    "ui.osd_y",
    "ui.sound_cues",
    "word_fixes",
];

/// Dict settings whose keys are user data, not setting names: compared whole.
const OPAQUE_MAPS: [&str; 2] = ["app_hints", "word_fixes"];

/// `get_path`: the value at a dotted path.
pub fn get_path<'a>(data: &'a Map, path: &str) -> Option<&'a Raw> {
    let mut parts = path.split('.');
    let mut cur = get(data, parts.next()?)?;
    for part in parts {
        match cur {
            Raw::Map(m) => cur = get(m, part)?,
            _ => return None,
        }
    }
    Some(cur)
}

/// `set_path`: replace the value at an existing dotted path. False when a
/// parent section is missing (Python raises KeyError there).
pub fn set_path(data: &mut Map, path: &str, value: Raw) -> bool {
    let (parents, leaf) = match path.rsplit_once('.') {
        Some((p, l)) => (p.split('.').collect::<Vec<_>>(), l),
        None => (vec![], path),
    };
    let mut node = data;
    for part in parents {
        match get_mut(node, part) {
            Some(Raw::Map(inner)) => node = inner,
            _ => return false,
        }
    }
    match get_mut(node, leaf) {
        Some(slot) => *slot = value,
        None => node.push((Key::str(leaf), value)),
    }
    true
}

fn flatten<'a>(data: &'a Map, prefix: &str, out: &mut BTreeMap<String, &'a Raw>) {
    for (key, value) in data {
        let path = format!("{prefix}{}", key.text);
        match value {
            Raw::Map(inner) if !OPAQUE_MAPS.contains(&key.text.as_str()) => {
                flatten(inner, &format!("{path}."), out);
            }
            _ => {
                out.insert(path, value);
            }
        }
    }
}

/// `changed_paths`: dotted paths whose values differ between two configs.
pub fn changed_paths(old: &Map, new: &Map) -> Vec<String> {
    let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
    flatten(old, "", &mut a);
    flatten(new, "", &mut b);
    let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .filter(|p| a.get(*p) != b.get(*p))
        .cloned()
        .collect()
}

/// True when a change touches anything the worker reads at startup.
pub fn needs_worker_restart(old: &Map, new: &Map) -> bool {
    changed_paths(old, new)
        .iter()
        .any(|p| !LIVE_PATHS.contains(&p.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wldictate_core::config::defaults;

    fn cfg() -> Map {
        defaults::config()
    }

    #[test]
    fn get_and_set_dotted_paths() {
        let mut c = cfg();
        assert!(set_path(&mut c, "ui.osd", Raw::Bool(false)));
        assert_eq!(get_path(&c, "ui.osd"), Some(&Raw::Bool(false)));
        assert!(!set_path(&mut c, "nope.x", Raw::None));
        assert_eq!(get_path(&c, "nope.x"), None);
    }

    #[test]
    fn live_change_needs_no_restart() {
        let old = cfg();
        for path in ["ui.osd", "hands_free.wake_word", "ui.idle_stop_s"] {
            let mut new = cfg();
            let flipped = match get_path(&old, path).unwrap() {
                Raw::Bool(b) => Raw::Bool(!b),
                _ => Raw::Float(12.5),
            };
            set_path(&mut new, path, flipped);
            assert_eq!(changed_paths(&old, &new), vec![path.to_string()]);
            assert!(!needs_worker_restart(&old, &new), "{path}");
        }
    }

    #[test]
    fn engine_change_restarts_worker() {
        let old = cfg();
        let mut new = cfg();
        set_path(&mut new, "engine", Raw::str("cloud"));
        assert!(needs_worker_restart(&old, &new));
        assert!(!needs_worker_restart(&old, &old));
    }

    #[test]
    fn opaque_maps_compare_whole() {
        let old = cfg();
        let mut new = cfg();
        let rules = Raw::Map(vec![(Key::str("heard"), Raw::str("wanted"))]);
        set_path(&mut new, "word_fixes", rules);
        assert_eq!(changed_paths(&old, &new), vec!["word_fixes".to_string()]);
        assert!(!needs_worker_restart(&old, &new));
    }
}
