//! The desktop entry the shortcuts portal needs. A program outside a sandbox
//! has no app id; GNOME refuses global shortcuts without one ("An app id is
//! required") and `org.freedesktop.host.portal.Registry.Register` only
//! accepts an id that has a `<id>.desktop` file. The entry also names the
//! app in the confirmation dialog. It is written once to the user's own
//! applications dir (no root), and rewritten when the binary moves. [SFT]

use std::path::{Path, PathBuf};

use crate::settings::ui::APP_ID;

const NAME: &str = "wl-dictate";
const COMMENT: &str = "Realtime voice dictation";

/// `<data home>/applications`, from `XDG_DATA_HOME` or `~/.local/share`.
pub fn applications_dir() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    let base = var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| var("HOME").map(|h| Path::new(&h).join(".local/share")))?;
    Some(base.join("applications"))
}

/// The entry's text; `exe` must be an absolute path without spaces issues
/// (it is quoted for the Exec key).
pub fn entry_text(exe: &Path) -> String {
    let exe = exe
        .display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    format!(
        "[Desktop Entry]\nType=Application\nName={NAME}\nComment={COMMENT}\n\
         Exec=\"{exe}\" --settings\nIcon=audio-input-microphone\nTerminal=false\n\
         NoDisplay=true\nCategories=AudioVideo;Utility;\n"
    )
}

/// Make sure `<dir>/<APP_ID>.desktop` holds the current entry.
pub fn ensure_in(dir: &Path, exe: &Path) -> std::io::Result<()> {
    let file = dir.join(format!("{APP_ID}.desktop"));
    let text = entry_text(exe);
    if std::fs::read_to_string(&file).is_ok_and(|old| old == text) {
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{APP_ID}.desktop.new"));
    std::fs::write(&tmp, text)?;
    std::fs::rename(tmp, file)
}

/// [`ensure_in`] for this user and this binary; failures are only logged
/// (the bind then reports what the portal says).
pub fn ensure() {
    let (Some(dir), Ok(exe)) = (applications_dir(), std::env::current_exe()) else {
        return;
    };
    if let Err(e) = ensure_in(&dir, &exe) {
        eprintln!("hotkeys: could not write the desktop entry: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_is_written_once_and_rewritten_when_the_binary_moves() {
        let dir = std::env::temp_dir().join(format!("wld-appinfo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        ensure_in(&dir, Path::new("/opt/a/wl-dictate")).unwrap();
        let file = dir.join("wl-dictate.desktop");
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("Exec=\"/opt/a/wl-dictate\" --settings"));
        assert!(text.starts_with("[Desktop Entry]\nType=Application\n"));
        ensure_in(&dir, Path::new("/opt/a/wl-dictate")).unwrap();
        ensure_in(&dir, Path::new("/opt/b/wl-dictate")).unwrap();
        assert!(std::fs::read_to_string(&file).unwrap().contains("/opt/b/"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
