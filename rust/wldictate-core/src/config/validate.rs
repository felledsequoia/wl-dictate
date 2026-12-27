//! `Config._validate`: reset out-of-range values to their defaults, with a
//! warning each.

use super::contextual;
use super::defaults::{
    AUTO_UPDATE_MODES, DEFAULT_CONTEXTUAL, DEFAULT_DICTATION, DEVICES, ENGINES, HOTKEY_MODES,
    PARAKEET_PRECISIONS, VULKAN_PRECISIONS,
};
use super::raw::{self, Map, Raw, num, set, text};
use crate::hotkey;
use crate::pycompat::{collapse_spaces, strip};

const COMPUTE_TYPES: &[&str] = &["auto", "float16", "float32", "int8", "int8_float16"];

/// Reset `m[key]` to `fallback` with `msg` unless `value` passes `ok`.
fn check_num(
    m: &mut Map,
    key: &str,
    ok: impl Fn(f64) -> bool,
    fallback: f64,
    msg: &str,
    w: &mut Vec<String>,
) {
    if !ok(num(m, key)) {
        w.push(msg.to_owned());
        set(m, key, Raw::Float(fallback));
    }
}

/// Reset `m[key]` to `fallback` unless its text is one of `allowed`.
/// `msg` gets the bad value in place of `{}`.
fn check_choice(
    m: &mut Map,
    key: &str,
    allowed: &[&str],
    fallback: &str,
    msg: &str,
    w: &mut Vec<String>,
) {
    let value = text(m, key).to_owned();
    if !allowed.contains(&value.as_str()) {
        w.push(msg.replacen("{}", &value, 1));
        set(m, key, Raw::str(fallback));
    }
}

pub fn all(cfg: &mut Map, w: &mut Vec<String>) {
    check_choice(
        cfg,
        "engine",
        ENGINES,
        "parakeet",
        "invalid engine '{}'; using 'parakeet'",
        w,
    );
    let msg = "model_idle_unload_s out of range [0, 86400]; using 0";
    check_num(
        cfg,
        "model_idle_unload_s",
        |v| (0.0..=86400.0).contains(&v),
        0.0,
        msg,
        w,
    );
    hands_free(raw::section(cfg, "hands_free"), w);
    let msg = "cloud.timeout_s out of range [1, 60]; using 10";
    check_num(
        raw::section(cfg, "cloud"),
        "timeout_s",
        |v| (1.0..=60.0).contains(&v),
        10.0,
        msg,
        w,
    );
    check_choice(
        cfg,
        "device",
        DEVICES,
        "auto",
        "invalid device '{}'; using 'auto'",
        w,
    );
    let msg = "invalid vulkan_precision '{}'; using 'f16'";
    check_choice(cfg, "vulkan_precision", VULKAN_PRECISIONS, "f16", msg, w);
    let msg = "invalid parakeet_precision '{}'; using 'fp32'";
    check_choice(
        cfg,
        "parakeet_precision",
        PARAKEET_PRECISIONS,
        "fp32",
        msg,
        w,
    );
    // A typo must not turn installs on: fall back to asking.
    let msg = "invalid auto_update '{}'; using 'notify'";
    check_choice(cfg, "auto_update", AUTO_UPDATE_MODES, "notify", msg, w);
    gpu(cfg, w);
    let msg = "invalid compute_type '{}'; using 'auto'";
    check_choice(cfg, "compute_type", COMPUTE_TYPES, "auto", msg, w);
    typing_and_vad(cfg, w);
    streaming(raw::section(cfg, "streaming"), w);
    vad_numbers(raw::section(cfg, "vad"), w);
    hotkeys(raw::section(cfg, "hotkeys"), w);
    contextual::validate(raw::section(cfg, "contextual"), w);
}

/// Each hotkey must parse (or be empty = off); stored in canonical form.
fn hotkeys(h: &mut Map, w: &mut Vec<String>) {
    for mode in ["dictation_mode", "contextual_mode"] {
        let msg = format!("invalid hotkeys.{mode} '{{}}'; using 'toggle'");
        check_choice(h, mode, HOTKEY_MODES, "toggle", &msg, w);
    }
    for (key, fallback) in [
        ("dictation", DEFAULT_DICTATION),
        ("contextual", DEFAULT_CONTEXTUAL),
    ] {
        match hotkey::normalize(text(h, key)) {
            Ok(canon) => set(h, key, Raw::Str(canon)),
            Err(why) => {
                let bad = text(h, key).to_owned();
                w.push(format!(
                    "invalid hotkeys.{key} '{bad}' ({why}); using '{fallback}'"
                ));
                set(h, key, Raw::str(fallback));
            }
        }
    }
}

fn gpu(cfg: &mut Map, w: &mut Vec<String>) {
    let value = strip(text(cfg, "gpu")).to_lowercase();
    if !value.is_empty() && !is_pci_address(&value) {
        w.push(format!("invalid gpu '{value}'; using automatic"));
        set(cfg, "gpu", Raw::str(""));
    } else {
        set(cfg, "gpu", Raw::Str(value));
    }
}

/// `gpus.PCI_ADDRESS.fullmatch`: `[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]`.
fn is_pci_address(s: &str) -> bool {
    let hex = |p: &str, n: usize| {
        p.len() == n && p.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    };
    let parts: Vec<&str> = s.split(':').collect();
    let [domain, bus, rest] = parts.as_slice() else {
        return false;
    };
    let Some((dev, func)) = rest.split_once('.') else {
        return false;
    };
    hex(domain, 4) && hex(bus, 2) && hex(dev, 2) && matches!(func.as_bytes(), [b'0'..=b'7'])
}

fn typing_and_vad(cfg: &mut Map, w: &mut Vec<String>) {
    let typing = raw::section(cfg, "typing");
    let msg = "unsupported typing.mode '{}'; using 'correcting'";
    check_choice(
        typing,
        "mode",
        &["commit", "correcting", "settled"],
        "correcting",
        msg,
        w,
    );
    let msg = "invalid typing.backend '{}'; using 'auto'";
    check_choice(
        typing,
        "backend",
        &["auto", "vkbd", "wtype"],
        "auto",
        msg,
        w,
    );
    let msg = "invalid vad.backend '{}'; using 'auto'";
    let vad = raw::section(cfg, "vad");
    check_choice(
        vad,
        "backend",
        &["auto", "silero", "energy"],
        "auto",
        msg,
        w,
    );
}

fn streaming(s: &mut Map, w: &mut Vec<String>) {
    let msg = "streaming.infer_interval_s out of range [0.1, 5]; using 0.5";
    check_num(
        s,
        "infer_interval_s",
        |v| (0.1..=5.0).contains(&v),
        0.5,
        msg,
        w,
    );
    let interval = num(s, "infer_interval_s");
    let msg = "streaming.min_infer_interval_s out of range; using infer_interval_s";
    check_num(
        s,
        "min_infer_interval_s",
        |v| (0.1..=interval).contains(&v),
        interval,
        msg,
        w,
    );
    let msg = "streaming.max_buffer_s out of range [2, 30]; using 8";
    check_num(
        s,
        "max_buffer_s",
        |v| (2.0..=30.0).contains(&v),
        8.0,
        msg,
        w,
    );
    let msg = "streaming.tail_confidence_min out of range [0, 1]; using 0.3";
    check_num(
        s,
        "tail_confidence_min",
        |v| (0.0..=1.0).contains(&v),
        0.3,
        msg,
        w,
    );
    let msg = "streaming.audio_context_s out of range [0, 10]; using 6";
    check_num(
        s,
        "audio_context_s",
        |v| (0.0..=10.0).contains(&v),
        6.0,
        msg,
        w,
    );
    let msg = "streaming.hold_period_s out of range [0, 30]; using 3";
    check_num(
        s,
        "hold_period_s",
        |v| (0.0..=30.0).contains(&v),
        3.0,
        msg,
        w,
    );
}

fn vad_numbers(v: &mut Map, w: &mut Vec<String>) {
    let negative = match raw::get(v, "speculative_silence_ms") {
        Some(Raw::Int(n)) => *n < 0,
        Some(Raw::BigInt(s)) => s.starts_with('-'),
        _ => false,
    };
    if negative {
        w.push("vad.speculative_silence_ms negative; using 200".into());
        set(v, "speculative_silence_ms", Raw::Int(200));
    }
    let (onset, offset) = (num(v, "onset"), num(v, "offset"));
    if !(0.0 < offset && offset <= onset && onset <= 1.0) {
        w.push("vad onset/offset invalid; using defaults".into());
        set(v, "onset", Raw::Float(0.5));
        set(v, "offset", Raw::Float(0.35));
    }
}

/// `handsfree.normalize_phrase`: lowercase words only; "" when none.
pub fn normalize_phrase(phrase: &str) -> String {
    let kept: String = phrase
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || *c == ' ')
        .collect();
    collapse_spaces(&kept)
}

fn hands_free(h: &mut Map, w: &mut Vec<String>) {
    if normalize_phrase(text(h, "wake_phrase")).is_empty() {
        w.push("hands_free.wake_phrase has no words; using 'hey dictate'".into());
        set(h, "wake_phrase", Raw::str("hey dictate"));
    }
    let stop = text(h, "stop_phrase");
    if !stop.is_empty() && normalize_phrase(stop).is_empty() {
        w.push("hands_free.stop_phrase has no words; disabling it".into());
        set(h, "stop_phrase", Raw::str(""));
    }
    let msg = "hands_free.wake_threshold out of range (0, 1); using 0.15";
    check_num(h, "wake_threshold", |v| 0.0 < v && v < 1.0, 0.15, msg, w);
    let msg = "hands_free.wake_score out of range [0.5, 5]; using 2";
    check_num(h, "wake_score", |v| (0.5..=5.0).contains(&v), 2.0, msg, w);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci() {
        assert!(is_pci_address("0000:0a:00.0"));
        assert!(!is_pci_address("0000:0a:00.8") && !is_pci_address("0000:0A:00.0"));
        assert!(!is_pci_address("0000:0a:00.0x") && !is_pci_address("0a:00.0"));
    }

    #[test]
    fn phrases() {
        assert_eq!(normalize_phrase("  Hey,  Dictate! "), "hey dictate");
        assert_eq!(normalize_phrase("123 ..."), "");
    }
}
