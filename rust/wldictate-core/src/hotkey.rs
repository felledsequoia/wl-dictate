//! Hotkey strings in Hyprland's Lua key syntax (`"CTRL + ALT + F"`):
//! parse, validate, canonical form and the modmask Hyprland reports in
//! `hyprctl -j binds`. Empty text means "off". [IV][CMV]

/// Modifier name -> `hyprctl binds` modmask bit, in canonical order.
const MODIFIERS: [(&str, u32); 8] = [
    ("SUPER", 64),
    ("CTRL", 4),
    ("ALT", 8),
    ("SHIFT", 1),
    ("CAPS", 2),
    ("MOD2", 16),
    ("MOD3", 32),
    ("MOD5", 128),
];

/// Spellings that mean one of [`MODIFIERS`].
const ALIASES: [(&str, &str); 6] = [
    ("CONTROL", "CTRL"),
    ("WIN", "SUPER"),
    ("META", "SUPER"),
    ("LOGO", "SUPER"),
    ("MOD4", "SUPER"),
    ("MOD1", "ALT"),
];

/// A parsed trigger: modifier set + key name, independent of any
/// compositor's syntax (see [`KeySpec::to_hyprland`], [`KeySpec::to_xdg_trigger`]).
pub type KeySpec = Combo;

/// A parsed, non-empty hotkey.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Combo {
    /// Canonical modifier names, in [`MODIFIERS`] order, no duplicates.
    pub mods: Vec<&'static str>,
    /// The key token (single letters upper-cased).
    pub key: String,
}

fn title_case(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or_else(String::new, |c| {
        c.to_string() + &chars.as_str().to_ascii_lowercase()
    })
}

fn modifier(token: &str) -> Option<&'static str> {
    let up = token.to_ascii_uppercase();
    let name = ALIASES
        .iter()
        .find(|(alias, _)| *alias == up)
        .map_or(up.as_str(), |(_, real)| real);
    MODIFIERS.iter().map(|(n, _)| *n).find(|n| *n == name)
}

/// Letters, digits, `_`, plus the `code:NN` / `mouse:NNN` forms.
fn valid_key(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

impl Combo {
    /// Parse `"MOD + MOD + KEY"`. Err carries the reason.
    pub fn parse(text: &str) -> Result<Self, String> {
        let parts: Vec<&str> = text.split('+').map(str::trim).collect();
        if parts.iter().any(|p| p.is_empty()) {
            return Err("empty part".into());
        }
        let (key, mods) = parts.split_last().ok_or("empty")?;
        if modifier(key).is_some() {
            return Err(format!("'{key}' is a modifier; add a key"));
        }
        if !valid_key(key) {
            return Err(format!("bad key '{key}'"));
        }
        let mut found = Vec::new();
        for m in mods {
            found.push(modifier(m).ok_or_else(|| format!("unknown modifier '{m}'"))?);
        }
        let ordered = MODIFIERS
            .iter()
            .map(|(n, _)| *n)
            .filter(|n| found.contains(n))
            .collect();
        let key = if key.len() == 1 {
            key.to_ascii_uppercase()
        } else {
            (*key).to_owned()
        };
        Ok(Self { mods: ordered, key })
    }

    /// `"CTRL + ALT + F"`.
    pub fn canonical(&self) -> String {
        let mut parts: Vec<&str> = self.mods.clone();
        parts.push(&self.key);
        parts.join(" + ")
    }

    /// Hyprland's modmask for the modifiers.
    pub fn modmask(&self) -> u32 {
        MODIFIERS
            .iter()
            .filter(|(n, _)| self.mods.contains(n))
            .map(|(_, bit)| bit)
            .sum()
    }

    /// Hyprland Lua syntax: `"CTRL + ALT + F"`.
    pub fn to_hyprland(&self) -> String {
        self.canonical()
    }

    /// Human text for messages: `"Ctrl+Alt+F"`, `"Pause"`.
    pub fn display(&self) -> String {
        let mut parts: Vec<String> = self.mods.iter().map(|m| title_case(m)).collect();
        parts.push(self.key.replace('_', " "));
        parts.join("+")
    }

    /// XDG GlobalShortcuts trigger text: `"CTRL+ALT+F"`, Super as `LOGO`.
    /// Empty for `code:NN` / `mouse:NNN` keys, which have no keysym name the
    /// portal could parse (the desktop's dialog then asks for the key).
    pub fn to_xdg_trigger(&self) -> String {
        if self.key.contains(':') {
            return String::new();
        }
        let mut parts: Vec<&str> = self
            .mods
            .iter()
            .map(|m| if *m == "SUPER" { "LOGO" } else { m })
            .collect();
        parts.push(&self.key);
        parts.join("+")
    }

    /// Classic `hyprland.conf` form: `"CTRL ALT, F"`.
    pub fn classic(&self) -> String {
        format!("{}, {}", self.mods.join(" "), self.key)
    }
}

/// Canonical text of a setting value; `""` stays `""` (off).
pub fn normalize(text: &str) -> Result<String, String> {
    if text.trim().is_empty() {
        return Ok(String::new());
    }
    Combo::parse(text).map(|c| c.canonical())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keycode_keys_have_no_xdg_trigger() {
        let c = Combo::parse("SUPER + code:156").unwrap();
        assert_eq!(c.to_xdg_trigger(), "");
        assert_eq!(
            Combo::parse("XF86AudioPlay").unwrap().to_xdg_trigger(),
            "XF86AudioPlay"
        );
    }

    #[test]
    fn parses_and_canonicalises() {
        let c = Combo::parse("alt+ctrl + f").unwrap();
        assert_eq!(c.canonical(), "CTRL + ALT + F");
        assert_eq!(c.modmask(), 12);
        assert_eq!(c.classic(), "CTRL ALT, F");
        assert_eq!(Combo::parse("Pause").unwrap().modmask(), 0);
        assert_eq!(Combo::parse("Pause").unwrap().canonical(), "Pause");
        assert_eq!(
            Combo::parse("super + control + shift + F24")
                .unwrap()
                .modmask(),
            69
        );
        assert_eq!(
            Combo::parse("CTRL + CTRL + Tab").unwrap().canonical(),
            "CTRL + Tab"
        );
    }

    #[test]
    fn xdg_and_hyprland_forms() {
        let c = KeySpec::parse("super + alt + ctrl + f").unwrap();
        assert_eq!(c.to_hyprland(), "SUPER + CTRL + ALT + F");
        assert_eq!(c.to_xdg_trigger(), "LOGO+CTRL+ALT+F");
        assert_eq!(KeySpec::parse("Pause").unwrap().to_xdg_trigger(), "Pause");
    }

    #[test]
    fn display_is_human_text() {
        assert_eq!(
            KeySpec::parse("alt+ctrl+f").unwrap().display(),
            "Ctrl+Alt+F"
        );
        assert_eq!(KeySpec::parse("Pause").unwrap().display(), "Pause");
        assert_eq!(
            KeySpec::parse("SUPER + SHIFT + Scroll_Lock")
                .unwrap()
                .display(),
            "Super+Shift+Scroll Lock"
        );
    }

    #[test]
    fn every_modifier_has_its_bit() {
        for (name, bit) in MODIFIERS {
            let c = Combo::parse(&format!("{name} + x")).unwrap();
            assert_eq!(c.modmask(), bit, "{name}");
        }
        assert_eq!(Combo::parse("WIN + MOD1 + a").unwrap().modmask(), 72);
    }

    #[test]
    fn rejects_bad_text() {
        for bad in [
            "CTRL +",
            "+ F",
            "CTRL + + F",
            "CTRL",
            "FOO + F",
            "CTRL + a b",
            "CTRL + é",
            "CTRL + [x",
        ] {
            assert!(Combo::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn normalize_allows_off() {
        assert_eq!(normalize("  "), Ok(String::new()));
        assert_eq!(normalize("ctrl+alt+d"), Ok("CTRL + ALT + D".into()));
        assert!(normalize("nope + x").is_err());
    }
}
