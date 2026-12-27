//! Config values as the tray reads them (dotted paths into the clean config
//! map), and the snapshots handed to the core and the menu.

use wldictate_core::config::raw::Map;

use super::core::{Core, Live};
use super::menu::{Device, MenuState, TOGGLES};
use crate::cfg;

fn parts(path: &str) -> Vec<&str> {
    path.split('.').collect()
}

/// `contextual.enabled`, and only when the experimental flag unlocks it.
pub fn contextual_on(c: &Map) -> bool {
    crate::experimental::contextual() && flag(c, "contextual.enabled")
}

pub fn flag(c: &Map, path: &str) -> bool {
    cfg::bool_at(c, &parts(path), false)
}

pub fn text<'a>(c: &'a Map, path: &str) -> &'a str {
    cfg::str_at(c, &parts(path))
}

pub fn number(c: &Map, path: &str) -> f64 {
    cfg::f64_at(c, &parts(path), 0.0)
}

pub fn device(c: &Map) -> Option<i32> {
    cfg::device_at(c, &["input_device"])
}

pub fn live(c: &Map) -> Live {
    Live {
        contextual_enabled: contextual_on(c),
        sound_cues: flag(c, "ui.sound_cues"),
        idle_stop_s: number(c, "ui.idle_stop_s"),
    }
}

pub fn menu_state(c: &Map, core: &Core, devices: &[Device]) -> MenuState {
    let toggles = TOGGLES.map(|(path, _)| flag(c, path));
    let phrase = text(c, "hands_free.wake_phrase");
    MenuState {
        status: core.status_text(flag(c, "hands_free.wake_word"), phrase),
        mode: core.active_mode,
        contextual_enabled: contextual_on(c),
        wake_phrase: phrase.to_owned(),
        wake_word: flag(c, "hands_free.wake_word"),
        engine: text(c, "engine").to_owned(),
        typing_mode: text(c, "typing.mode").to_owned(),
        idle_unload_s: number(c, "model_idle_unload_s"),
        toggles,
        devices: devices.to_vec(),
        input_device: device(c),
        update: Default::default(), // the app fills it in
    }
}

/// Tooltip (`set_icon`): "Dictation: ON (contextual)", "OFF · say “…”",
/// then the device index.
pub fn tooltip(c: &Map, core: &Core) -> String {
    let active = core.is_dictating();
    let mut status = String::from(if active { "ON" } else { "OFF" });
    if active && core.active_mode == Some(super::core::Mode::Contextual) {
        status.push_str(" (contextual)");
    }
    if !active && flag(c, "hands_free.wake_word") {
        status.push_str(&format!(
            " \u{b7} say \u{201c}{}\u{201d}",
            text(c, "hands_free.wake_phrase")
        ));
    }
    let dev = device(c).map_or(String::new(), |d| format!(" ({d})"));
    format!("Dictation: {status}{dev}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experimental::test_force;
    use crate::tray::binds::wanted;
    use crate::tray::core::Mode;
    use crate::tray::schema::set_path;
    use std::time::Instant;
    use wldictate_core::config::{defaults, raw::Raw};

    fn enabled() -> Map {
        let mut c = defaults::config();
        set_path(&mut c, "contextual.enabled", Raw::Bool(true));
        c
    }

    #[test]
    fn locked_ignores_contextual_enabled_in_the_config() {
        let c = enabled();
        test_force::set(true);
        assert!(contextual_on(&c) && live(&c).contextual_enabled);
        test_force::set(false);
        assert!(!contextual_on(&c));
        assert!(!live(&c).contextual_enabled);
        let core = Core::new(live(&c), Instant::now());
        assert!(!menu_state(&c, &core, &[]).contextual_enabled);
        // No contextual bind is requested, whatever the hotkey config says.
        let binds = wanted(
            ("CTRL + ALT + F", "toggle"),
            ("CTRL + ALT + D", "hold"),
            contextual_on(&c),
        );
        assert!(binds.iter().all(|b| b.id != "contextual"), "{binds:?}");
        assert_eq!(binds.len(), 1);
        test_force::set(true);
    }

    #[test]
    fn locked_contextual_verbs_get_the_neutral_toast() {
        use crate::tray::core::Act;
        test_force::set(false);
        let c = enabled();
        let mut core = Core::new(live(&c), Instant::now());
        let want = vec![Act::Notify(crate::experimental::UNAVAILABLE.into())];
        assert_eq!(core.toggle(Mode::Contextual), want);
        assert_eq!(core.hold_start(Mode::Contextual), want);
        assert!(!crate::experimental::UNAVAILABLE.contains("contextual.enabled"));
        test_force::set(true);
    }
}
