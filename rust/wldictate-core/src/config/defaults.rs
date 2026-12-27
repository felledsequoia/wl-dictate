//! Default config, in `Config.to_dict()` order. Field types come from these
//! defaults, as in Python (`isinstance(current, ...)`). Comments explaining
//! each field live in `wldictate/config.py` while the dataclasses do.

use super::raw::{Map, Raw, map};

pub const ENGINES: &[&str] = &["parakeet", "whisper", "parakeet-batch", "cloud"];
pub const DEVICES: &[&str] = &["auto", "cuda", "vulkan", "cpu"];
pub const VULKAN_PRECISIONS: &[&str] = &["f16", "q8_0"];
/// Parakeet ONNX exports (CUDA and CPU): `parakeet_models::PRECISIONS`.
pub const PARAKEET_PRECISIONS: &[&str] = &["fp32", "fp16", "q8"];
/// New releases: install them, only announce them, or never look.
pub const AUTO_UPDATE_MODES: &[&str] = &["install", "notify", "off"];
/// Sections with generic scalar (de)serialization (`Config._NESTED`).
pub const NESTED: &[&str] = &[
    "streaming",
    "vad",
    "typing",
    "audio",
    "ui",
    "hands_free",
    "cloud",
    "lexicon",
    "hotkeys",
];

/// Default keys, in Hyprland Lua syntax ("" would be off).
pub const DEFAULT_DICTATION: &str = "CTRL + ALT + F";
pub const DEFAULT_CONTEXTUAL: &str = "CTRL + ALT + D";
/// What a hotkey does: press to start and press to stop, or hold.
pub const HOTKEY_MODES: &[&str] = &["toggle", "hold"];

fn s(v: &str) -> Raw {
    Raw::str(v)
}

fn f(v: f64) -> Raw {
    Raw::Float(v)
}

fn i(v: i128) -> Raw {
    Raw::Int(v)
}

fn b(v: bool) -> Raw {
    Raw::Bool(v)
}

fn streaming() -> Map {
    map(vec![
        ("enabled", b(true)),
        ("infer_interval_s", f(0.5)),
        ("min_infer_interval_s", f(0.25)),
        ("min_new_audio_s", f(0.3)),
        ("max_buffer_s", f(8.0)),
        ("verify_trims", b(true)),
        ("tail_confidence_min", f(0.3)),
        ("audio_context_s", f(6.0)),
        ("hold_period_s", f(3.0)),
    ])
}

fn vad() -> Map {
    map(vec![
        ("backend", s("auto")),
        ("onset", f(0.5)),
        ("offset", f(0.35)),
        ("onset_frames", i(2)),
        ("min_silence_ms", i(800)),
        ("speculative_silence_ms", i(200)),
        ("pre_roll_ms", i(320)),
        ("min_speech_s", f(0.3)),
        ("max_utterance_s", f(120.0)),
    ])
}

const ELECTRON_APPS: &[&str] = &[
    "vesktop", "discord", "webcord", "legcord", "chromium", "chrome", "electron", "slack",
    "element", "signal",
];

fn typing() -> Map {
    map(vec![
        ("mode", s("correcting")),
        ("backend", s("auto")),
        ("wtype_timeout_s", f(10.0)),
        ("wtype_delay_ms", i(6)),
        ("wtype_press_delay_ms", i(0)),
        ("electron_workaround", b(true)),
        (
            "electron_app_classes",
            Raw::List(ELECTRON_APPS.iter().map(|a| s(a)).collect()),
        ),
        ("sentence_trailing_space", b(true)),
        ("full_stops", b(true)),
        ("final_full_stop", b(true)),
        ("capitalize_sentences", b(true)),
    ])
}

fn ui() -> Map {
    map(vec![
        ("osd", b(true)),
        ("sound_cues", b(false)),
        ("idle_stop_s", f(0.0)),
        ("osd_x", i(-1)),
        ("osd_y", i(-1)),
    ])
}

fn hands_free() -> Map {
    map(vec![
        ("wake_word", b(false)),
        ("wake_phrase", s("hey dictate")),
        ("stop_phrase", s("stop dictation")),
        ("wake_threshold", f(0.15)),
        ("wake_score", f(2.0)),
    ])
}

fn cloud() -> Map {
    map(vec![
        ("fallback", b(true)),
        ("base_url", s("https://api.groq.com/openai/v1")),
        ("model", s("whisper-large-v3-turbo")),
        ("api_key_env", s("GROQ_API_KEY")),
        ("api_key_file", s("~/.config/wl-dictate/groq.key")),
        ("language", s("en")),
        ("timeout_s", f(10.0)),
    ])
}

/// `ContextualProfile(...)`.
pub fn profile(backend: &str, base_url: &str, model: &str, key_env: &str, key_file: &str) -> Raw {
    Raw::Map(map(vec![
        ("backend", s(backend)),
        ("base_url", s(base_url)),
        ("model", s(model)),
        ("api_key_env", s(key_env)),
        ("api_key_file", s(key_file)),
    ]))
}

pub fn local_profile() -> Raw {
    profile("openai", "http://127.0.0.1:8890/v1", "qwen3.5-9b", "", "")
}

fn profiles() -> Map {
    map(vec![
        ("local", local_profile()),
        (
            "openrouter",
            profile(
                "openai",
                "https://openrouter.ai/api/v1",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "OPENAI_API_KEY",
                "~/.config/wl-dictate/openrouter.key",
            ),
        ),
        (
            "local35",
            profile(
                "openai",
                "http://127.0.0.1:8888/v1",
                "qwen36-35b-a3b",
                "",
                "",
            ),
        ),
        (
            "anthropic",
            profile(
                "anthropic",
                "",
                "claude-haiku-4-5",
                "ANTHROPIC_API_KEY",
                "~/.config/wl-dictate/anthropic.key",
            ),
        ),
    ])
}

fn contextual() -> Map {
    map(vec![
        ("enabled", b(false)),
        ("profile", s("local")),
        ("auto_select", b(true)),
        ("timeout_s", f(10.0)),
        ("max_output_tokens", i(1000)),
        ("context_max_chars", i(4000)),
        ("screenshot", s("local")),
        ("stream", b(true)),
        ("min_silence_ms", i(800)),
        ("notify", b(true)),
        ("persona", s("")),
        ("vocabulary", Raw::List(vec![])),
        ("app_hints", Raw::Map(vec![])),
        ("profiles", Raw::Map(profiles())),
    ])
}

/// `Config().to_dict()`.
pub fn config() -> Map {
    map(vec![
        ("engine", s("parakeet")),
        ("parakeet_model", s("nemo-parakeet-tdt-0.6b-v2")),
        ("model", s("large-v3-turbo")),
        ("device", s("auto")),
        ("vulkan_precision", s("f16")),
        ("parakeet_precision", s("fp32")),
        ("gpu", s("")),
        ("word_fixes", Raw::Map(vec![])),
        ("compute_type", s("auto")),
        ("model_idle_unload_s", f(0.0)),
        ("auto_update", s("install")),
        ("input_device", Raw::None),
        ("input_device_name", Raw::None),
        ("streaming", Raw::Map(streaming())),
        ("vad", Raw::Map(vad())),
        ("typing", Raw::Map(typing())),
        (
            "audio",
            Raw::Map(map(vec![("persistent_capture", b(true))])),
        ),
        ("ui", Raw::Map(ui())),
        ("hands_free", Raw::Map(hands_free())),
        ("cloud", Raw::Map(cloud())),
        (
            "lexicon",
            Raw::Map(map(vec![
                ("enabled", b(false)),
                ("use_mined", b(true)),
                // Empty: the standard `$XDG_DATA_HOME/wl-dictate/lexicon.txt`.
                ("mined_path", s("")),
                ("words", Raw::List(vec![])),
            ])),
        ),
        (
            "hotkeys",
            Raw::Map(map(vec![
                ("dictation", s(DEFAULT_DICTATION)),
                ("dictation_mode", s("toggle")),
                ("contextual", s(DEFAULT_CONTEXTUAL)),
                ("contextual_mode", s("toggle")),
            ])),
        ),
        ("contextual", Raw::Map(contextual())),
    ])
}
