//! Turns a key press into a Hyprland key combo for the "Set…" capture of
//! the Hotkeys rows. Two sources: a slint key event (text + modifiers), and
//! a raw xkb keysym for keys slint drops because winit has no name for them
//! (XF86NotificationCenter, XF86PickupPhone, ... on laptop hotkey rows).
//! The keysym route is the xkb name itself, so it works on any Wayland
//! compositor (and the XDG GlobalShortcuts portal accepts the same names).
//! [IV][CMV]

use slint::platform::Key;
use wldictate_core::hotkey::Combo;
use xkeysym::Keysym;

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
    combo_with(&key, held)
}

/// xkeysym's name prefix for core keysyms (`XK_F19` -> `F19`).
const XK_PREFIX: &str = "XK_";
/// xkeysym's name prefix for vendor keysyms; xkb (and Hyprland, and the
/// portal) spell them `XF86…` (`XF86XK_NotificationCenter` ->
/// `XF86NotificationCenter`).
const XF86_PREFIX: &str = "XF86XK_";
/// The xkb spelling of the vendor keysym prefix.
const XF86_NAME: &str = "XF86";

/// The xkb name of a raw keysym, as Hyprland binds and XDG triggers spell
/// it; `None` for NoSymbol / VoidSymbol and keysyms without a name.
pub fn keysym_name(raw: u32) -> Option<String> {
    let sym = Keysym::new(raw);
    if sym == Keysym::NoSymbol || sym == Keysym::VoidSymbol {
        return None;
    }
    let name = sym.name()?;
    if let Some(rest) = name.strip_prefix(XF86_PREFIX) {
        return Some(format!("{XF86_NAME}{rest}"));
    }
    name.strip_prefix(XK_PREFIX).map(str::to_owned)
}

/// Interpret a press slint could not deliver: the raw xkb keysym winit
/// reported (`Key::Unidentified(NativeKey::Xkb(..))`).
pub fn capture_keysym(raw: u32, held: Held) -> Capture {
    keysym_name(raw).map_or(Capture::Ignore, |key| combo_with(&key, held))
}

/// Interpret a press by its xkb keycode (`code:NNN`, as `wev` shows it):
/// the fallback for keys with no unambiguous keysym name.
pub fn capture_code(keycode: u32, held: Held) -> Capture {
    combo_with(&format!("code:{keycode}"), held)
}

/// `key` with the held modifiers, in canonical form; `Ignore` when the
/// result is not a valid combo.
fn combo_with(key: &str, held: Held) -> Capture {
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
    parts.push(key);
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

    #[test]
    fn keysym_names_use_xkb_spelling() {
        assert_eq!(
            keysym_name(xkeysym::key::XF86_NotificationCenter).as_deref(),
            Some("XF86NotificationCenter")
        );
        assert_eq!(
            keysym_name(xkeysym::key::XF86_PickupPhone).as_deref(),
            Some("XF86PickupPhone")
        );
        assert_eq!(keysym_name(xkeysym::key::F19).as_deref(), Some("F19"));
        assert_eq!(keysym_name(xkeysym::key::NoSymbol), None);
        assert_eq!(keysym_name(xkeysym::key::VoidSymbol), None);
    }

    #[test]
    fn keycode_presses() {
        let held = Held {
            ctrl: true,
            ..Held::default()
        };
        assert_eq!(capture_code(156, held), combo("CTRL + code:156"));
    }

    #[test]
    fn raw_keysym_presses() {
        let none = Held::default();
        assert_eq!(
            capture_keysym(xkeysym::key::XF86_NotificationCenter, none),
            combo("XF86NotificationCenter")
        );
        let h = Held {
            meta: true,
            shift: true,
            ..none
        };
        assert_eq!(
            capture_keysym(xkeysym::key::XF86_HangupPhone, h),
            combo("SUPER + SHIFT + XF86HangupPhone")
        );
        assert_eq!(
            capture_keysym(xkeysym::key::NoSymbol, none),
            Capture::Ignore
        );
    }
}
