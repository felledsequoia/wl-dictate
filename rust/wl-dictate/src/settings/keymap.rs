//! Turns a slint key event (text + modifiers) into a Hyprland key combo
//! for the "Set…" capture of the Hotkeys rows. [IV][CMV]

use slint::platform::Key;
use wldictate_core::hotkey::Combo;

/// What one key press means to the capture overlay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Capture {
    /// A modifier alone, or a key Hyprland cannot name: keep waiting.
    Ignore,
    /// Esc: leave the setting as it was.
    Cancel,
    /// Backspace / Delete: turn the hotkey off.
    Off,
    /// A finished combo in canonical form.
    Combo(String),
}

/// Held modifiers of the event.
#[derive(Debug, Clone, Copy, Default)]
pub struct Held {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub meta: bool,
}

/// Named keys: slint code point -> Hyprland (xkb) key name.
const NAMED: [(Key, &str); 17] = [
    (Key::Tab, "Tab"),
    (Key::Return, "Return"),
    (Key::Space, "space"),
    (Key::Insert, "Insert"),
    (Key::Home, "Home"),
    (Key::End, "End"),
    (Key::PageUp, "Prior"),
    (Key::PageDown, "Next"),
    (Key::UpArrow, "Up"),
    (Key::DownArrow, "Down"),
    (Key::LeftArrow, "Left"),
    (Key::RightArrow, "Right"),
    (Key::Pause, "Pause"),
    (Key::ScrollLock, "Scroll_Lock"),
    (Key::SysReq, "Sys_Req"),
    (Key::Menu, "Menu"),
    (Key::CapsLock, "Caps_Lock"),
];

const FUNCTION: [Key; 24] = [
    Key::F1,
    Key::F2,
    Key::F3,
    Key::F4,
    Key::F5,
    Key::F6,
    Key::F7,
    Key::F8,
    Key::F9,
    Key::F10,
    Key::F11,
    Key::F12,
    Key::F13,
    Key::F14,
    Key::F15,
    Key::F16,
    Key::F17,
    Key::F18,
    Key::F19,
    Key::F20,
    Key::F21,
    Key::F22,
    Key::F23,
    Key::F24,
];

/// Modifier presses on their own: keep waiting for the real key.
const MODIFIER_KEYS: [Key; 8] = [
    Key::Control,
    Key::ControlR,
    Key::Shift,
    Key::ShiftR,
    Key::Alt,
    Key::AltGr,
    Key::Meta,
    Key::MetaR,
];

/// Punctuation keysym names.
const PUNCT: [(char, &str); 11] = [
    ('-', "minus"),
    ('=', "equal"),
    (',', "comma"),
    ('.', "period"),
    ('/', "slash"),
    (';', "semicolon"),
    ('\'', "apostrophe"),
    ('[', "bracketleft"),
    (']', "bracketright"),
    ('\\', "backslash"),
    ('`', "grave"),
];

fn is(c: char, key: Key) -> bool {
    c == char::from(key)
}

/// The key name for one character of event text.
fn key_name(c: char, ctrl: bool) -> Option<String> {
    if let Some((_, n)) = NAMED.iter().find(|(k, _)| is(c, *k)) {
        return Some((*n).to_owned());
    }
    if let Some(i) = FUNCTION.iter().position(|k| is(c, *k)) {
        return Some(format!("F{}", i + 1));
    }
    if let Some((_, n)) = PUNCT.iter().find(|(p, _)| *p == c) {
        return Some((*n).to_owned());
    }
    // Ctrl+letter arrives as the control character on some stacks.
    if ctrl && ('\u{1}'..='\u{1a}').contains(&c) {
        return Some(char::from(b'A' + (c as u8 - 1)).to_string());
    }
    c.is_ascii_alphanumeric()
        .then(|| c.to_ascii_uppercase().to_string())
}

/// Interpret one key press.
pub fn capture(text: &str, held: Held) -> Capture {
    let mut chars = text.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
        return Capture::Ignore;
    };
    if is(c, Key::Escape) {
        return Capture::Cancel;
    }
    if is(c, Key::Backspace) || is(c, Key::Delete) {
        return Capture::Off;
    }
    if MODIFIER_KEYS.iter().any(|k| is(c, *k)) {
        return Capture::Ignore;
    }
    let Some(key) = key_name(c, held.ctrl) else {
        return Capture::Ignore;
    };
    let mut parts: Vec<&str> = Vec::new();
    for (on, name) in [
        (held.meta, "SUPER"),
        (held.ctrl, "CTRL"),
        (held.alt, "ALT"),
        (held.shift, "SHIFT"),
    ] {
        if on {
            parts.push(name);
        }
    }
    parts.push(&key);
    Combo::parse(&parts.join(" + ")).map_or(Capture::Ignore, |c| Capture::Combo(c.canonical()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press(key: impl Into<char>, held: Held) -> Capture {
        capture(&key.into().to_string(), held)
    }

    fn combo(s: &str) -> Capture {
        Capture::Combo(s.into())
    }

    #[test]
    fn pause_alone_and_with_modifiers() {
        assert_eq!(press(Key::Pause, Held::default()), combo("Pause"));
        let h = Held {
            ctrl: true,
            alt: true,
            ..Held::default()
        };
        assert_eq!(press(Key::Tab, h), combo("CTRL + ALT + Tab"));
        assert_eq!(capture("f", h), combo("CTRL + ALT + F"));
        assert_eq!(capture("\u{6}", h), combo("CTRL + ALT + F"));
        assert_eq!(
            press(Key::F24, Held { meta: true, ..h }),
            combo("SUPER + CTRL + ALT + F24")
        );
    }

    #[test]
    fn special_keys() {
        let none = Held::default();
        assert_eq!(press(Key::Escape, none), Capture::Cancel);
        assert_eq!(press(Key::Backspace, none), Capture::Off);
        assert_eq!(press(Key::Delete, none), Capture::Off);
        assert_eq!(press(Key::Control, none), Capture::Ignore);
        assert_eq!(press(Key::Shift, none), Capture::Ignore);
        assert_eq!(capture("", none), Capture::Ignore);
        assert_eq!(capture("!", none), Capture::Ignore);
        assert_eq!(press(Key::ScrollLock, none), combo("Scroll_Lock"));
        assert_eq!(press(Key::PageUp, none), combo("Prior"));
        assert_eq!(press(Key::Space, none), combo("space"));
        assert_eq!(
            capture(
                "-",
                Held {
                    shift: true,
                    ..none
                }
            ),
            combo("SHIFT + minus")
        );
    }
}
