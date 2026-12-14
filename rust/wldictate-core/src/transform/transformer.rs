//! `Transformer` decisions (`wldictate/transform.py`, part 5): profile
//! checks, the per-session system prompt, app hints, the screenshot policy,
//! history turns and error wrapping. The call flow (generators, exception
//! propagation) stays with the host.

use super::prompt::SYSTEM_PROMPT;
use crate::pycompat::strip;

/// Why a profile can't be used; `None` when it can.
pub fn profile_error(name: &str, exists: bool, model: &str) -> Option<String> {
    if !exists {
        return Some(format!("unknown contextual profile '{name}'"));
    }
    if model.is_empty() {
        return Some(format!(
            "contextual profile '{name}' has no model configured"
        ));
    }
    None
}

/// Static base + who the speaker is + their vocabulary. Stable for the
/// session, so the KV-cache prefix holds.
pub fn system_prompt(persona: &str, vocabulary: &[String]) -> String {
    let mut system = SYSTEM_PROMPT.to_owned();
    let persona = strip(persona);
    if !persona.is_empty() {
        system += &format!("\nABOUT THE SPEAKER:\n{persona}\n");
    }
    if !vocabulary.is_empty() {
        system +=
            "\nSPEAKER VOCABULARY (names/terms that may be misheard; prefer these spellings): ";
        system += &vocabulary.join(", ");
        system += "\n";
    }
    system
}

/// `{k.lower(): v for k, v in hints.items()}`: a later duplicate key keeps
/// the first key's position but takes the later value.
pub fn lower_hints(hints: Vec<(String, String)>) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::with_capacity(hints.len());
    for (k, v) in hints {
        let k = k.to_lowercase();
        match out.iter_mut().find(|(o, _)| *o == k) {
            Some(slot) => slot.1 = v,
            None => out.push((k, v)),
        }
    }
    out
}

/// The first hint whose (lowercased) key occurs in the window class.
pub fn app_hint<'a>(hints: &'a [(String, String)], window_class: &str) -> &'a str {
    let cls = window_class.to_lowercase();
    if cls.is_empty() {
        return "";
    }
    hints
        .iter()
        .find(|(needle, _)| cls.contains(needle.as_str()))
        .map_or("", |(_, hint)| hint.as_str())
}

/// Screenshot policy: "local" keeps images on-machine (privacy default);
/// "always" also sends them to cloud profiles; anything else never.
pub fn include_screenshot(policy: &str, backend_is_local: bool) -> bool {
    policy == "always" || (policy == "local" && backend_is_local)
}

/// A backend failure that isn't already a `TransformError`.
pub fn wrap_error(type_name: &str, message: &str) -> String {
    format!("{type_name}: {message}")
}

pub const EMPTY_OUTPUT: &str = "empty transform output";

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> String {
        v.to_owned()
    }

    #[test]
    fn prompt_hints_and_policy() {
        let p = system_prompt("  me \n", &[s("Hyprland"), s("uv")]);
        assert!(p.ends_with("\nABOUT THE SPEAKER:\nme\n\nSPEAKER VOCABULARY (names/terms that may be misheard; prefer these spellings): Hyprland, uv\n"));
        assert_eq!(system_prompt(" ", &[]), SYSTEM_PROMPT);
        let h = lower_hints(vec![
            (s("Kitty"), s("a")),
            (s("vesk"), s("b")),
            (s("KITTY"), s("c")),
        ]);
        assert_eq!(h, [(s("kitty"), s("c")), (s("vesk"), s("b"))]);
        assert_eq!(app_hint(&h, "Vesktop"), "b");
        assert_eq!(app_hint(&h, ""), "");
        assert!(include_screenshot("local", true) && !include_screenshot("local", false));
        assert!(include_screenshot("always", false) && !include_screenshot("off", true));
        assert_eq!(
            profile_error("x", true, ""),
            Some(s("contextual profile 'x' has no model configured"))
        );
    }
}
