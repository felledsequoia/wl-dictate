//! `ContextualConfig.apply_dict` and `.validate`: the contextual section
//! owns its round-trip because `profiles` is a dict of sections.

use super::defaults::{local_profile, profile};
use super::raw::{self, Key, Map, Raw, get_mut, set};

/// Merge a user-provided contextual section over the current one.
pub fn apply(ctx: &mut Map, user: &Map, warnings: &mut Vec<String>) {
    for (key, value) in user {
        let name = if key.is_str { key.text.as_str() } else { "" };
        match name {
            "vocabulary" if value.is_str_list() => set(ctx, name, value.clone()),
            "vocabulary" => warnings.push("invalid contextual.vocabulary; keeping default".into()),
            "app_hints" if value.is_str_map() => set(ctx, name, value.clone()),
            "app_hints" => warnings.push("invalid contextual.app_hints; keeping default".into()),
            "profiles" => apply_profiles(ctx, value, warnings),
            _ => apply_scalar(ctx, key, value, warnings),
        }
    }
}

fn apply_scalar(ctx: &mut Map, key: &Key, value: &Raw, warnings: &mut Vec<String>) {
    const BOOLS: &[&str] = &["enabled", "auto_select", "stream", "notify"];
    const INTS: &[&str] = &["max_output_tokens", "context_max_chars", "min_silence_ms"];
    const STRS: &[&str] = &["profile", "screenshot", "persona"];
    let name = key.text.as_str();
    let accepted = if !key.is_str {
        None
    } else if BOOLS.contains(&name) {
        Some(matches!(value, Raw::Bool(_)).then(|| value.clone()))
    } else if INTS.contains(&name) {
        Some(matches!(value, Raw::Int(_) | Raw::BigInt(_)).then(|| value.clone()))
    } else if STRS.contains(&name) {
        Some(matches!(value, Raw::Str(_)).then(|| value.clone()))
    } else if name == "timeout_s" {
        Some(value.as_number().map(Raw::Float))
    } else {
        None
    };
    match accepted {
        None => warnings.push(format!("unknown config key ignored: contextual.{name}")),
        Some(None) => warnings.push(format!(
            "invalid value for contextual.{name}; keeping default"
        )),
        Some(Some(v)) => set(ctx, name, v),
    }
}

fn apply_profiles(ctx: &mut Map, value: &Raw, warnings: &mut Vec<String>) {
    let Raw::Map(user) = value else {
        warnings.push("invalid contextual.profiles; keeping defaults".into());
        return;
    };
    let profiles = raw::section(ctx, "profiles");
    for (name, praw) in user {
        let Raw::Map(fields) = praw.clone() else {
            warnings.push(format!(
                "invalid contextual profile entry {}; ignored",
                name.repr
            ));
            continue;
        };
        if !name.is_str {
            warnings.push(format!(
                "invalid contextual profile entry {}; ignored",
                name.repr
            ));
            continue;
        }
        if get_mut(profiles, &name.text).is_none() {
            set(profiles, &name.text, profile("openai", "", "", "", ""));
        }
        let target = raw::section(profiles, &name.text);
        for (k, v) in &fields {
            let path = format!("contextual.profiles.{}.{}", name.text, k.text);
            if !k.is_str || raw::get(target, &k.text).is_none() {
                warnings.push(format!("unknown config key ignored: {path}"));
            } else if matches!(v, Raw::Str(_)) {
                set(target, &k.text, v.clone());
            } else {
                warnings.push(format!("invalid value for {path}; keeping default"));
            }
        }
    }
}

/// `ContextualConfig.validate`.
pub fn validate(ctx: &mut Map, warnings: &mut Vec<String>) {
    let chosen = raw::text(ctx, "profile").to_owned();
    if raw::get(raw::section(ctx, "profiles"), &chosen).is_none() {
        warnings.push(format!(
            "unknown contextual.profile '{chosen}'; using 'local'"
        ));
        set(ctx, "profile", Raw::str("local"));
        let profiles = raw::section(ctx, "profiles");
        if raw::get(profiles, "local").is_none() {
            set(profiles, "local", local_profile());
        }
    }
    let timeout = raw::num(ctx, "timeout_s");
    if !(0.5..=60.0).contains(&timeout) {
        warnings.push("contextual.timeout_s out of range [0.5, 60]; using 10".into());
        set(ctx, "timeout_s", Raw::Float(10.0));
    }
    let shot = raw::text(ctx, "screenshot").to_owned();
    if !["off", "local", "always"].contains(&shot.as_str()) {
        warnings.push(format!(
            "invalid contextual.screenshot '{shot}'; using 'local'"
        ));
        set(ctx, "screenshot", Raw::str("local"));
    }
    for (name, p) in raw::section(ctx, "profiles").iter_mut() {
        let Raw::Map(p) = p else { continue };
        let backend = raw::text(p, "backend").to_owned();
        if backend != "openai" && backend != "anthropic" {
            warnings.push(format!(
                "invalid backend '{backend}' in contextual profile '{}'; using 'openai'",
                name.text
            ));
            set(p, "backend", Raw::str("openai"));
        }
    }
}
