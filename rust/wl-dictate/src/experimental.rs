//! Unfinished features, hidden from users unless switched on for debugging.
//!
//! `WL_DICTATE_EXPERIMENTAL=contextual` (or `1`) unlocks contextual (LLM)
//! dictation: its Settings page, hotkey rows, tray menu item, hotkey and the
//! worker's LLM rewrite. Without it, `contextual.enabled` reads as false
//! everywhere, whatever the config file says. [SFT][CA]

/// What a locked contextual verb answers (no mention of config keys).
pub const UNAVAILABLE: &str = "Contextual dictation is not available in this build";

/// Comma-separated feature names, or `1` for all.
pub const ENV: &str = "WL_DICTATE_EXPERIMENTAL";

/// Contextual dictation is unlocked for this process.
pub fn contextual() -> bool {
    #[cfg(test)]
    if let Some(forced) = test_force::get() {
        return forced;
    }
    std::env::var(ENV).is_ok_and(|v| unlocks(&v, "contextual"))
}

/// Tests exercise the contextual code paths: unlocked by default, and a
/// test can lock it for its own thread (no process-wide env changes).
#[cfg(test)]
pub mod test_force {
    use std::cell::Cell;

    thread_local!(static FORCE: Cell<Option<bool>> = const { Cell::new(Some(true)) });

    pub fn get() -> Option<bool> {
        FORCE.with(Cell::get)
    }

    pub fn set(on: bool) {
        FORCE.with(|f| f.set(Some(on)));
    }
}

fn unlocks(value: &str, feature: &str) -> bool {
    value
        .split(',')
        .map(str::trim)
        .any(|f| f == "1" || f == feature)
}

/// The one `contextual.*` setting that Whisper also reads.
pub const VOCABULARY: &str = "contextual.vocabulary";

/// Setting paths that belong to contextual dictation.
pub fn is_contextual_path(path: &str) -> bool {
    // `contextual.vocabulary` also biases Whisper, so it stays editable.
    (path.starts_with("contextual.") && path != VOCABULARY)
        || path.starts_with("hotkeys.contextual")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_that_unlock() {
        assert!(unlocks("1", "contextual"));
        assert!(unlocks("contextual", "contextual"));
        assert!(unlocks("other, contextual", "contextual"));
        assert!(!unlocks("", "contextual"));
        assert!(!unlocks("0", "contextual"));
        assert!(!unlocks("contextualx", "contextual"));
    }

    #[test]
    fn contextual_paths() {
        assert!(is_contextual_path("contextual.enabled"));
        assert!(is_contextual_path("hotkeys.contextual_mode"));
        assert!(!is_contextual_path("hotkeys.dictation"));
        assert!(!is_contextual_path(VOCABULARY));
    }
}
