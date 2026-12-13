//! Keymap of the virtual keyboard: every physical US key at its REAL evdev
//! scancode (two-level where a shifted partner exists), exotic unicode in
//! LRU slots. See `wldictate/vkbd.py` (module docstring) for why real
//! scancodes matter (Chromium's DOM `event.code`, scancode-matching media
//! binds: a capital 'I' at KEY_MUTE muted the audio).

use std::collections::HashMap;
use std::sync::OnceLock;

/// Real-modifier bitmasks in the fixed core order (Shift=1, Lock=2, Control=4).
pub const MOD_SHIFT: u32 = 1;
pub const MOD_CONTROL: u32 = 4;

/// Unshifted rows of a US keyboard and the evdev code of their first key.
const ROWS: [(&str, u16); 4] = [
    ("1234567890-=", 2),  // KEY_1 .. KEY_EQUAL
    ("qwertyuiop[]", 16), // KEY_Q .. KEY_RIGHTBRACE
    ("asdfghjkl;'`", 30), // KEY_A .. KEY_GRAVE
    ("\\zxcvbnm,./", 43), // KEY_BACKSLASH .. KEY_SLASH
];
const NAMED: [(&str, u16); 4] = [
    ("Escape", 1),
    ("BackSpace", 14),
    ("Tab", 15),
    ("Return", 28),
];
const KEY_SPACE: u16 = 57;
/// Shifted partners of the non-letter base keys, position for position.
const SHIFT_PAIRS: (&str, &str) = ("1234567890-=[];'`\\,./", "!@#$%^&*()_+{}:\"~|<>?");

/// Wire codes for exotic keysyms: ONLY scancodes undefined in
/// linux/input-event-codes.h (84, 195-199) plus the inert KEY_F13..F24
/// block. LRU-evicted when full; each new sym re-uploads the keymap.
pub const DYN_CODES: [u16; 18] = [
    84, 195, 196, 197, 198, 199, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194,
];

struct Tables {
    /// keysym spec -> real evdev code.
    evdev: HashMap<String, u16>,
    /// shifted ASCII char -> its unshifted base char.
    shift_base: HashMap<char, char>,
    /// (sym, code, shifted sym) for every physical key, by code.
    static_keys: Vec<(String, u16, Option<String>)>,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut evdev: HashMap<String, u16> =
            NAMED.iter().map(|&(s, c)| (s.to_string(), c)).collect();
        for (chars, base) in ROWS {
            for (i, ch) in chars.chars().enumerate() {
                evdev.insert(hex_sym(ch as u32), base + i as u16);
            }
        }
        evdev.insert(hex_sym(0x20), KEY_SPACE);
        let mut shift_base: HashMap<char, char> =
            ('a'..='z').map(|c| (c.to_ascii_uppercase(), c)).collect();
        for (b, s) in SHIFT_PAIRS.0.chars().zip(SHIFT_PAIRS.1.chars()) {
            shift_base.insert(s, b);
        }
        let shift_of: HashMap<char, char> = shift_base.iter().map(|(&s, &b)| (b, s)).collect();
        let mut by_code: Vec<(&String, &u16)> = evdev.iter().collect();
        by_code.sort_by_key(|&(_, c)| *c);
        let static_keys = by_code
            .into_iter()
            .map(|(sym, &code)| {
                let shifted = sym
                    .strip_prefix("0x")
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                    .filter(|cp| (0x20..=0x7E).contains(cp))
                    .and_then(char::from_u32)
                    .and_then(|c| shift_of.get(&c))
                    .map(|&s| hex_sym(s as u32));
                (sym.clone(), code, shifted)
            })
            .collect();
        Tables {
            evdev,
            shift_base,
            static_keys,
        }
    })
}

fn hex_sym(keysym: u32) -> String {
    format!("0x{keysym:08x}")
}

/// Hex keysym literal for one character (xkb's grammar rejects `U+XXXX`).
/// Printable ASCII maps to itself, everything else to the unicode keysym
/// 0x0100_0000 | cp: the values `xkb_utf32_to_keysym` produces for wtype.
pub fn sym_for_char(ch: char) -> String {
    match ch {
        '\n' => "Return".into(),
        '\t' => "Tab".into(),
        _ => {
            let cp = ch as u32;
            hex_sym(if (0x20..=0x7E).contains(&cp) {
                cp
            } else {
                0x0100_0000 | cp
            })
        }
    }
}

/// Real evdev code of a physical key's keysym.
pub fn evdev_code(sym: &str) -> Option<u16> {
    tables().evdev.get(sym).copied()
}

/// Exotic keysym slots plus the static block.
#[derive(Debug, Clone, Default)]
pub struct Keymap {
    /// Exotic keysym -> wire code, least recently used first.
    sym_code: Vec<(String, u16)>,
}

impl Keymap {
    /// A keymap holding these exotic slots (LRU order, oldest first).
    pub fn from_sym_code(sym_code: Vec<(String, u16)>) -> Self {
        Self { sym_code }
    }

    /// Exotic syms in LRU order (oldest first).
    pub fn sym_code(&self) -> &[(String, u16)] {
        &self.sym_code
    }

    /// Wire code for an exotic keysym and whether the keymap changed (must
    /// be re-uploaded). Reuse refreshes recency; when every slot is taken
    /// the least recently used sym is evicted.
    pub fn exotic_code(&mut self, sym: &str) -> (u16, bool) {
        if let Some(i) = self.sym_code.iter().position(|(s, _)| s == sym) {
            let entry = self.sym_code.remove(i);
            let code = entry.1;
            self.sym_code.push(entry);
            return (code, false);
        }
        let free = DYN_CODES
            .iter()
            .copied()
            .find(|c| !self.sym_code.iter().any(|(_, u)| u == c));
        let code = free.unwrap_or_else(|| self.sym_code.remove(0).1);
        self.sym_code.push((sym.to_string(), code));
        (code, true)
    }

    /// (wire code, modifier mask, keymap changed) delivering one character.
    /// Shifted ASCII is Shift + its real base key; unshifted ASCII and named
    /// whitespace hit their own scancodes; exotic unicode takes an LRU slot.
    pub fn char_plan(&mut self, ch: char) -> (u16, u32, bool) {
        let t = tables();
        if let Some(&base) = t.shift_base.get(&ch) {
            return (t.evdev[&sym_for_char(base)], MOD_SHIFT, false);
        }
        let sym = sym_for_char(ch);
        if let Some(&code) = t.evdev.get(&sym) {
            return (code, 0, false);
        }
        let (code, changed) = self.exotic_code(&sym);
        (code, 0, changed)
    }

    /// Wire code of a named keysym (e.g. "Return"), allocating if exotic.
    pub fn named_code(&mut self, keysym: &str) -> (u16, bool) {
        match evdev_code(keysym) {
            Some(code) => (code, false),
            None => self.exotic_code(keysym),
        }
    }

    /// The xkb keymap text uploaded to the compositor.
    pub fn keymap_text(&self) -> String {
        let mut dyn_: Vec<&(String, u16)> = self.sym_code.iter().collect();
        dyn_.sort_by_key(|(_, c)| *c);
        let statics = &tables().static_keys;
        let mut l: Vec<String> = vec![
            "xkb_keymap {".into(),
            "xkb_keycodes \"(unnamed)\" {".into(),
            "minimum = 8;".into(),
            "maximum = 255;".into(),
        ];
        let codes = statics.iter().map(|k| k.1).chain(dyn_.iter().map(|d| d.1));
        l.extend(codes.map(|c| format!("<K{c}> = {};", c + 8)));
        l.extend([
            "};".into(),
            "xkb_types \"(unnamed)\" { include \"complete\" };".into(),
            "xkb_compatibility \"(unnamed)\" { include \"complete\" };".into(),
            "xkb_symbols \"(unnamed)\" {".into(),
        ]);
        for (sym, code, shifted) in statics {
            l.push(match shifted {
                Some(sh) => format!("key <K{code}> {{[{sym}, {sh}]}};"),
                None => format!("key <K{code}> {{[{sym}]}};"),
            });
        }
        l.extend(dyn_.iter().map(|(s, c)| format!("key <K{c}> {{[{s}]}};")));
        l.extend(["};".into(), "};".into(), String::new()]);
        l.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syms_and_plans() {
        assert_eq!(sym_for_char('A'), "0x00000041");
        assert_eq!(sym_for_char('é'), "0x010000e9");
        assert_eq!(sym_for_char('😀'), "0x0101f600");
        assert_eq!(sym_for_char('\n'), "Return");
        let mut k = Keymap::default();
        assert_eq!(k.char_plan('a'), (30, 0, false));
        assert_eq!(k.char_plan('A'), (30, MOD_SHIFT, false));
        assert_eq!(k.char_plan('I'), (23, MOD_SHIFT, false));
        assert_eq!(k.char_plan('!'), (2, MOD_SHIFT, false));
        assert_eq!(k.char_plan(' '), (57, 0, false));
        assert_eq!(k.char_plan('\n'), (28, 0, false));
    }

    #[test]
    fn lru_slots() {
        let mut k = Keymap::default();
        let (code, _, up) = k.char_plan('é');
        assert!(up && DYN_CODES.contains(&code));
        assert_eq!(k.char_plan('é'), (code, 0, false));
        for i in 0..DYN_CODES.len() - 1 {
            k.char_plan(char::from_u32(0x4E00 + i as u32).unwrap());
        }
        assert_eq!(k.char_plan('œ').0, code);
        assert!(!k.sym_code().iter().any(|(s, _)| s == "0x010000e9"));
    }

    #[test]
    fn keymap_text_has_real_codes() {
        let t = Keymap::default().keymap_text();
        assert!(t.contains("<K57> = 65;"));
        assert!(t.contains("key <K57> {[0x00000020]};"));
        assert!(t.contains("key <K28> {[Return]};"));
        assert!(t.contains("key <K30> {[0x00000061, 0x00000041]};"));
        assert!(t.contains("key <K2> {[0x00000031, 0x00000021]};"));
    }
}
