//! The production typing device (`WtypeEmitter` in `wldictate/emitter.py`):
//! the persistent virtual keyboard first, the `wtype` subprocess as the
//! always-available fallback, and a clipboard + Ctrl+V fast path for large
//! replacements in Electron/Chromium apps.
//!
//! All side effects go through [`Host`] (subprocesses, clipboard, focused
//! window, the shared virtual keyboard, stderr), so the decision logic
//! here is identical whoever performs them.

/// Bulk rewrites at/above this many typed characters go through the
/// clipboard paste fast path (where the focused app supports Ctrl+V): ~6
/// ms/char keystroking turns a 200-char LLM replacement into >1 s of
/// visible churn; paste is one keystroke.
pub const PASTE_MIN_CHARS: usize = 120;

/// How long after Ctrl+V before the previous clipboard is restored. Paste
/// consumers read the clipboard when handling the paste event; restoring
/// too early races them.
pub const CLIPBOARD_RESTORE_DELAY_S: f64 = 0.4;

/// Typing settings (the `WtypeEmitter` constructor's).
#[derive(Debug, Clone)]
pub struct Config {
    /// Per-keystroke delay (`wtype -d`), paces bursts for slow consumers.
    pub delay_ms: i64,
    /// Settle delay before the first keystroke of each call (`wtype -s`).
    pub press_delay_ms: i64,
    pub electron_workaround: bool,
    /// Lowercased window-class substrings that accept Ctrl+V paste.
    pub electron_classes: Vec<String>,
}

/// (exit code, stderr) of a finished subprocess, or why it did not run.
pub type RunOutcome<E> = Result<(i64, String), RunError<E>>;

/// A failed subprocess launch; each carries the exception text.
#[derive(Debug)]
pub enum RunError<E> {
    Timeout(String),
    NotFound(String),
    Os(String),
    /// Any other failure (Python: propagates out of `rewrite`).
    Other(E, String),
}

impl<E> RunError<E> {
    /// The exception text.
    pub fn text(&self) -> &str {
        match self {
            Self::Timeout(m) | Self::NotFound(m) | Self::Os(m) | Self::Other(_, m) => m,
        }
    }
}

/// What the clipboard held before a bulk paste replaces it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Clipboard {
    /// Nothing copied: paste, nothing to put back.
    #[default]
    Empty,
    /// Plain text: paste, then put it back.
    Text(String),
    /// Content that a text copy would destroy or leak (an image, copied
    /// files, a password-manager entry), or that could not be read: never
    /// paste over it.
    Keep,
}

/// MIME types whose clipboard content a plain-text copy would lose: the
/// bytes (media), the file list, or the password-manager hint that keeps
/// a secret out of clipboard history (wl-clipboard's `--sensitive`).
const NOT_TEXT_RESTORABLE: [&str; 6] = [
    "image/",
    "audio/",
    "video/",
    "x-special/",
    "text/uri-list",
    "x-kde-passwordManagerHint",
];

/// Whether a clipboard offering these MIME types survives being read as
/// text and copied back: it offers text (wl-clipboard's own test) and
/// nothing [`NOT_TEXT_RESTORABLE`]. Rich-text variants (text/html) still
/// come back as plain text only.
pub fn text_restorable<S: AsRef<str>>(types: &[S]) -> bool {
    let textual =
        |t: &str| t.starts_with("text/") || matches!(t, "TEXT" | "STRING" | "UTF8_STRING");
    let lossy = |t: &str| NOT_TEXT_RESTORABLE.iter().any(|p| t.starts_with(p));
    types.iter().any(|t| textual(t.as_ref())) && !types.iter().any(|t| lossy(t.as_ref()))
}

/// The shared virtual keyboard. Errors carry the failure text.
pub trait Keyboard<E> {
    fn keys_sent(&mut self) -> Result<u64, E>;
    fn type_backspaces(&mut self, count: i64, delay_ms: i64) -> Result<(), String>;
    fn type_text(&mut self, text: &str, delay_ms: i64) -> Result<(), String>;
    fn press_named(&mut self, keysym: &str) -> Result<(), String>;
    fn ctrl_tap(&mut self, ch: &str) -> Result<(), String>;
}

pub trait Host {
    type Err;
    type Kb: Keyboard<Self::Err>;
    /// The shared virtual keyboard, or None (unavailable / disabled).
    fn vkbd(&mut self) -> Result<Option<Self::Kb>, Self::Err>;
    /// Runtime failure on the keyboard: drop it so the next call reconnects.
    fn vkbd_failed(&mut self, err: &str) -> Result<(), Self::Err>;
    /// Run `argv` (text on stdin when `input` is set): (exit code, stderr).
    fn run(
        &mut self,
        argv: &[String],
        input: Option<&str>,
    ) -> Result<RunOutcome<Self::Err>, Self::Err>;
    fn focused_class(&mut self) -> Result<String, Self::Err>;
    /// The clipboard a bulk paste is about to replace.
    fn read_clipboard(&mut self) -> Result<Clipboard, Self::Err>;
    /// Put a bulk paste's text on the clipboard. After a successful write,
    /// `restore_clipboard_later` always follows when `read_clipboard` gave
    /// [`Clipboard::Text`].
    fn write_clipboard(&mut self, text: &str) -> Result<bool, Self::Err>;
    /// Write `previous` back to the clipboard after the restore delay.
    fn restore_clipboard_later(&mut self, previous: String) -> Result<(), Self::Err>;
    /// One line to stderr.
    fn log(&mut self, msg: &str) -> Result<(), Self::Err>;
}

/// Outcome of a virtual-keyboard attempt.
enum Vk {
    Done,
    /// Failed before any key landed: the subprocess may retry.
    Retry,
    /// Failed after keys may have landed: screen state unknown.
    Partial,
}

/// Run `f` on the keyboard (if any), mapping a failure by whether keys landed.
fn try_vkbd<H: Host>(
    host: &mut H,
    f: impl FnOnce(&mut H::Kb) -> Result<(), String>,
) -> Result<Vk, H::Err> {
    let Some(mut kb) = host.vkbd()? else {
        return Ok(Vk::Retry);
    };
    let before = kb.keys_sent()?;
    let Err(e) = f(&mut kb) else {
        return Ok(Vk::Done);
    };
    host.vkbd_failed(&e)?;
    Ok(if kb.keys_sent()? != before {
        Vk::Partial
    } else {
        Vk::Retry
    })
}

fn wtype_head(cfg: &Config) -> Vec<String> {
    let mut cmd = vec!["wtype".to_string()];
    if cfg.press_delay_ms > 0 {
        cmd.extend(["-s".into(), cfg.press_delay_ms.to_string()]);
    }
    cmd
}

/// BackSpace keys, each paced by `-s` (Electron drops keys that arrive
/// too fast; `-d` paces only text typing).
fn push_backspaces(cmd: &mut Vec<String>, cfg: &Config, count: i64) {
    for _ in 0..count.max(0) {
        if cfg.delay_ms > 0 {
            cmd.extend(["-s".into(), cfg.delay_ms.to_string()]);
        }
        cmd.extend(["-k".into(), "BackSpace".into()]);
    }
}

/// The `wtype` argv deleting `backspaces` chars then typing stdin text.
///
/// wtype processes argv sequentially, so the BackSpace keys land before
/// the stdin text (the trailing `-`). Text goes on stdin via `-` rather
/// than as an argv word: text beginning with "-" (a spoken dash) would
/// otherwise be misparsed as a flag ("Missing argument to -foo").
pub fn rewrite_argv(cfg: &Config, backspaces: i64, has_text: bool) -> Vec<String> {
    let mut cmd = wtype_head(cfg);
    if cfg.delay_ms > 0 {
        cmd.extend(["-d".into(), cfg.delay_ms.to_string()]);
    }
    push_backspaces(&mut cmd, cfg, backspaces);
    if has_text {
        cmd.push("-".into());
    }
    cmd
}

/// Backspaces then the Ctrl+V chord.
pub fn paste_argv(cfg: &Config, backspaces: i64) -> Vec<String> {
    let mut cmd = wtype_head(cfg);
    push_backspaces(&mut cmd, cfg, backspaces);
    let settle = cfg.delay_ms.max(10).to_string();
    cmd.extend(["-s", &settle, "-M", "ctrl", "-k", "v", "-m", "ctrl"].map(String::from));
    cmd
}

/// Delete `backspaces` chars then type `text`. Some(typed) or None.
pub fn rewrite<H: Host>(
    host: &mut H,
    cfg: &Config,
    backspaces: i64,
    text: &str,
) -> Result<Option<String>, H::Err> {
    let backspaces = backspaces.max(0);
    if backspaces == 0 && text.is_empty() {
        return Ok(Some(String::new()));
    }
    let delay = cfg.delay_ms;
    let vk = try_vkbd(host, |kb| {
        kb.type_backspaces(backspaces, delay)?;
        kb.type_text(text, delay)
    })?;
    match vk {
        Vk::Done => return Ok(Some(text.to_string())),
        Vk::Partial => return Ok(None), // keys may have landed: state unknown
        Vk::Retry => {}                 // nothing delivered: safe to retry via the subprocess
    }
    let cmd = rewrite_argv(cfg, backspaces, !text.is_empty());
    let msg = match host.run(&cmd, Some(text))? {
        Ok((0, _)) => return Ok(Some(text.to_string())),
        Ok((code, stderr)) => {
            let detail = stderr.trim();
            let detail = if detail.is_empty() {
                format!("exit code {code}")
            } else {
                detail.to_string()
            };
            format!("wtype failed: {detail}")
        }
        Err(RunError::Timeout(_)) => "wtype timed out".into(),
        Err(RunError::NotFound(_)) => "wtype is not installed".into(),
        Err(RunError::Os(e)) => format!("wtype failed to launch: {e}"),
        Err(RunError::Other(err, _)) => return Err(err),
    };
    host.log(&msg)?;
    Ok(None)
}

/// Large replacement: clipboard + Ctrl+V where the app supports it.
///
/// Only for Electron/Chromium apps (slowest to keystroke into AND reliably
/// Ctrl+V-pasteable). Terminals/editors keep plain keystroking: Ctrl+V is
/// not paste there. The previous clipboard is restored shortly after the
/// paste lands; a clipboard that would not survive that ([`Clipboard::Keep`])
/// is left alone and the text is keystroked. Falls back to plain rewrite
/// on any failure.
pub fn rewrite_bulk<H: Host>(
    host: &mut H,
    cfg: &Config,
    backspaces: i64,
    text: &str,
) -> Result<Option<String>, H::Err> {
    if text.chars().count() < PASTE_MIN_CHARS || !cfg.electron_workaround {
        return rewrite(host, cfg, backspaces, text);
    }
    let focused = host.focused_class()?.to_lowercase();
    if focused.is_empty() || !cfg.electron_classes.iter().any(|c| focused.contains(c)) {
        return rewrite(host, cfg, backspaces, text);
    }
    let previous = match host.read_clipboard()? {
        Clipboard::Keep => return rewrite(host, cfg, backspaces, text),
        Clipboard::Empty => None,
        Clipboard::Text(t) => Some(t),
    };
    if !host.write_clipboard(text)? {
        return rewrite(host, cfg, backspaces, text);
    }
    let delay = cfg.delay_ms;
    let vk = try_vkbd(host, |kb| {
        kb.type_backspaces(backspaces.max(0), delay)?;
        kb.ctrl_tap("v")
    })?;
    let ok = match vk {
        Vk::Done => true,
        Vk::Partial => false, // some keys delivered: never retry
        Vk::Retry => match host.run(&paste_argv(cfg, backspaces), None)? {
            Ok((code, _)) => code == 0,
            Err(e) => {
                host.log(&format!("wtype paste failed: {}", e.text()))?;
                false
            }
        },
    };
    if let Some(previous) = previous {
        host.restore_clipboard_later(previous)?;
    }
    // On failure backspaces may have landed: the caller treats it as failure.
    Ok(ok.then(|| text.to_string()))
}

/// Press a named key (e.g. "Return").
pub fn press_key<H: Host>(host: &mut H, cfg: &Config, keysym: &str) -> Result<bool, H::Err> {
    match try_vkbd(host, |kb| kb.press_named(keysym))? {
        Vk::Done => return Ok(true),
        Vk::Partial => return Ok(false), // may have landed: don't risk a double press
        Vk::Retry => {}
    }
    let mut cmd = wtype_head(cfg);
    cmd.extend(["-k".into(), keysym.to_string()]);
    match host.run(&cmd, None)? {
        Ok((code, _)) => Ok(code == 0),
        Err(e) => {
            host.log(&format!("wtype key press failed: {}", e.text()))?;
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests;
