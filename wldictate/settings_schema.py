"""Declarative description of every user-facing setting (no Qt here).

The settings window builds its pages from :data:`PAGES`; the tray uses
:func:`needs_worker_restart` to decide how to apply a saved change. Keeping
the schema pure makes it testable and keeps the window code generic.

Values travel as plain dicts (``Config.to_dict()``), addressed by dotted
paths such as ``"hands_free.wake_phrase"``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from .config import ENGINES


@dataclass(frozen=True)
class Setting:
    """One editable value.

    kind: bool | int | float | str | choice | combo (editable choice) |
    text (multi-line) | list (one item per line) | map ("key: value" lines) |
    device (input microphone) | profile (contextual profile name) |
    gpu (graphics card, by PCI address) | fixes (word fixes, "a -> b" lines).
    """

    path: str
    label: str
    kind: str
    help: str = ""
    choices: tuple[tuple[str, str], ...] = ()  # (value, label)
    minimum: float = 0
    maximum: float = 0
    step: float = 1
    decimals: int = 2
    suffix: str = ""
    special_zero: str = ""  # spin box text shown for 0 (e.g. "Never")
    # Applied without restarting the worker (the tray reads it live).
    live: bool = False
    placeholder: str = ""


@dataclass(frozen=True)
class Group:
    title: str
    settings: tuple[Setting, ...]


@dataclass(frozen=True)
class Page:
    key: str
    title: str
    icon: str  # freedesktop icon theme name
    subtitle: str
    groups: tuple[Group, ...] = field(default_factory=tuple)


def _c(*pairs: str) -> tuple[tuple[str, str], ...]:
    """choices("a", "A label", "b", "B label") -> ((a, A), (b, B))."""
    return tuple(zip(pairs[::2], pairs[1::2], strict=True))


ENGINE_CHOICES = _c(
    "parakeet",
    "Parakeet (live, fastest, recommended)",
    "whisper",
    "Whisper (live, supports vocabulary biasing)",
    "parakeet-batch",
    "Parakeet batch (text after you stop)",
    "cloud",
    "Cloud API (audio leaves this machine)",
)
assert {c[0] for c in ENGINE_CHOICES} == set(ENGINES)

WHISPER_MODELS = _c(
    "auto",
    "auto (pick for this hardware)",
    "tiny.en",
    "tiny.en",
    "base.en",
    "base.en",
    "small.en",
    "small.en",
    "distil-small.en",
    "distil-small.en",
    "medium.en",
    "medium.en",
    "large-v3-turbo",
    "large-v3-turbo",
    "large-v3",
    "large-v3",
)

PAGES: tuple[Page, ...] = (
    Page(
        "general",
        "General",
        "audio-input-microphone",
        "Engine, microphone and model memory",
        (
            Group(
                "Speech recognition",
                (
                    Setting(
                        "engine",
                        "Engine",
                        "choice",
                        choices=ENGINE_CHOICES,
                        help="Parakeet types while you talk and punctuates itself.",
                    ),
                    Setting(
                        "device",
                        "Compute device",
                        "choice",
                        choices=_c(
                            "auto",
                            "Automatic",
                            "cuda",
                            "NVIDIA GPU (CUDA)",
                            "vulkan",
                            "Any GPU (Vulkan)",
                            "cpu",
                            "CPU",
                        ),
                        help="Automatic uses CUDA on NVIDIA and Vulkan on AMD.",
                    ),
                    Setting(
                        "gpu",
                        "GPU",
                        "gpu",
                        help="Which graphics card runs the speech model.",
                    ),
                    Setting(
                        "vulkan_precision",
                        "Vulkan precision",
                        "choice",
                        choices=_c(
                            "f16",
                            "f16 (faster, 1.4 GB)",
                            "q8_0",
                            "q8_0 (smaller, 0.9 GB)",
                        ),
                        help="Parakeet on Vulkan only. Downloads the model once.",
                    ),
                    Setting(
                        "parakeet_model",
                        "Parakeet model",
                        "str",
                        help="Any onnx-asr model name.",
                    ),
                    Setting(
                        "model",
                        "Whisper model",
                        "combo",
                        choices=WHISPER_MODELS,
                        help="Whisper engine only. Any faster-whisper model id works.",
                    ),
                    Setting(
                        "compute_type",
                        "Whisper precision",
                        "choice",
                        choices=_c(
                            "auto",
                            "Automatic",
                            "float16",
                            "float16",
                            "float32",
                            "float32",
                            "int8",
                            "int8",
                            "int8_float16",
                            "int8_float16",
                        ),
                    ),
                ),
            ),
            Group(
                "Microphone",
                (
                    Setting(
                        "input_device_name",
                        "Input device",
                        "device",
                        help="Matched by name, so it survives device renumbering.",
                        live=True,
                    ),
                    Setting(
                        "audio.persistent_capture",
                        "Keep the microphone open",
                        "bool",
                        help="Avoids USB audio glitches on toggle. Audio is discarded while off.",
                    ),
                ),
            ),
            Group(
                "Memory",
                (
                    Setting(
                        "model_idle_unload_s",
                        "Unload model when idle",
                        "int",
                        minimum=0,
                        maximum=86400,
                        step=60,
                        suffix=" s",
                        special_zero="Never",
                        help="Frees GPU memory (~3.6 GB for Parakeet). Reload takes ~4 s;"
                        " your speech is buffered meanwhile.",
                    ),
                ),
            ),
        ),
    ),
    Page(
        "handsfree",
        "Hands-free",
        "audio-input-microphone-high",
        "Wake phrase and stop phrase",
        (
            Group(
                "Wake word",
                (
                    Setting(
                        "hands_free.wake_word",
                        "Listen for the wake phrase",
                        "bool",
                        live=True,
                        help="A small keyword spotter runs on the CPU (~3 % of one core)"
                        " while dictation is off.",
                    ),
                    Setting(
                        "hands_free.wake_phrase",
                        "Wake phrase",
                        "str",
                        placeholder="hey dictate",
                        help="Any English phrase. Two or three distinct words work best.",
                    ),
                    Setting(
                        "hands_free.stop_phrase",
                        "Stop phrase",
                        "str",
                        placeholder="(disabled)",
                        help="Say it to end dictation. Leave empty to disable.",
                    ),
                ),
            ),
            Group(
                "Sensitivity",
                (
                    Setting(
                        "hands_free.wake_threshold",
                        "Trigger threshold",
                        "float",
                        minimum=0.01,
                        maximum=0.99,
                        step=0.01,
                        decimals=2,
                        help="Lower = triggers more easily (and more false triggers).",
                    ),
                    Setting(
                        "hands_free.wake_score",
                        "Phrase boost",
                        "float",
                        minimum=0.5,
                        maximum=5.0,
                        step=0.1,
                        decimals=1,
                        help="Higher = more eager to hear the phrase.",
                    ),
                ),
            ),
        ),
    ),
    Page(
        "typing",
        "Typing",
        "input-keyboard",
        "How text reaches the focused window",
        (
            Group(
                "Behaviour",
                (
                    Setting(
                        "typing.mode",
                        "Typing mode",
                        "choice",
                        choices=_c(
                            "correcting",
                            "Live correcting (words fix themselves in place)",
                            "commit",
                            "Append only (never rewrites, ~1 s behind)",
                        ),
                    ),
                    Setting(
                        "typing.capitalize_sentences", "Capitalize sentences", "bool"
                    ),
                    Setting(
                        "word_fixes",
                        "Word fixes",
                        "fixes",
                        help="One per line: heard -> wanted. Whole words, any engine.",
                        placeholder="wild dictate -> wl-dictate",
                        live=True,
                    ),
                    Setting(
                        "lexicon.enabled",
                        "Fix words that sound like my words",
                        "bool",
                        help="Corrects near-misses of your names and jargon (from Word fixes, "
                        "the vocabulary and the mined list). Off by default.",
                        live=True,
                    ),
                    Setting(
                        "lexicon.use_mined",
                        "Include words mined from my own text",
                        "bool",
                        help="Reads ~/.local/share/wl-dictate/lexicon.txt (utils/mine_lexicon.py).",
                        live=True,
                    ),
                    Setting(
                        "typing.sentence_trailing_space",
                        "Space after a finished sentence",
                        "bool",
                    ),
                ),
            ),
            Group(
                "Keystroke delivery",
                (
                    Setting(
                        "typing.backend",
                        "Keyboard backend",
                        "choice",
                        choices=_c(
                            "auto",
                            "Automatic",
                            "vkbd",
                            "Virtual keyboard (persistent)",
                            "wtype",
                            "wtype subprocess",
                        ),
                    ),
                    Setting(
                        "typing.wtype_delay_ms",
                        "Delay per key",
                        "int",
                        minimum=0,
                        maximum=100,
                        suffix=" ms",
                    ),
                    Setting(
                        "typing.wtype_press_delay_ms",
                        "Delay before first key",
                        "int",
                        minimum=0,
                        maximum=500,
                        suffix=" ms",
                    ),
                    Setting(
                        "typing.wtype_timeout_s",
                        "Typing timeout",
                        "float",
                        minimum=1,
                        maximum=60,
                        step=0.5,
                        decimals=1,
                        suffix=" s",
                    ),
                ),
            ),
            Group(
                "Electron apps",
                (
                    Setting(
                        "typing.electron_workaround",
                        "Paste long replacements",
                        "bool",
                        help="Discord, Slack and other Electron apps get Ctrl+V instead of"
                        " slow keystrokes.",
                    ),
                    Setting(
                        "typing.electron_app_classes",
                        "Electron window classes",
                        "list",
                        help="One window class per line.",
                    ),
                ),
            ),
        ),
    ),
    Page(
        "detection",
        "Speech detection",
        "audio-volume-high",
        "When an utterance starts and ends",
        (
            Group(
                "Voice activity",
                (
                    Setting(
                        "vad.backend",
                        "Detector",
                        "choice",
                        choices=_c(
                            "auto",
                            "Automatic",
                            "silero",
                            "Silero (neural)",
                            "energy",
                            "Energy (loudness)",
                        ),
                    ),
                    Setting(
                        "vad.min_silence_ms",
                        "Pause that ends an utterance",
                        "int",
                        minimum=100,
                        maximum=5000,
                        step=50,
                        suffix=" ms",
                    ),
                    Setting(
                        "vad.speculative_silence_ms",
                        "Start final decode after",
                        "int",
                        minimum=0,
                        maximum=2000,
                        step=50,
                        suffix=" ms",
                        special_zero="Off",
                    ),
                    Setting(
                        "vad.pre_roll_ms",
                        "Pre-roll",
                        "int",
                        minimum=0,
                        maximum=2000,
                        step=10,
                        suffix=" ms",
                    ),
                    Setting(
                        "vad.min_speech_s",
                        "Shortest speech kept",
                        "float",
                        minimum=0.0,
                        maximum=5.0,
                        step=0.05,
                        suffix=" s",
                    ),
                    Setting(
                        "vad.max_utterance_s",
                        "Longest utterance",
                        "float",
                        minimum=5,
                        maximum=600,
                        step=5,
                        decimals=0,
                        suffix=" s",
                    ),
                ),
            ),
            Group(
                "Thresholds",
                (
                    Setting(
                        "vad.onset",
                        "Speech onset",
                        "float",
                        minimum=0.01,
                        maximum=1.0,
                        step=0.05,
                    ),
                    Setting(
                        "vad.offset",
                        "Speech offset",
                        "float",
                        minimum=0.01,
                        maximum=1.0,
                        step=0.05,
                    ),
                    Setting(
                        "vad.onset_frames", "Onset frames", "int", minimum=1, maximum=20
                    ),
                ),
            ),
        ),
    ),
    Page(
        "streaming",
        "Streaming",
        "media-playlist-repeat",
        "Live re-decoding while you talk",
        (
            Group(
                "Live text",
                (
                    Setting(
                        "streaming.enabled",
                        "Type while I talk",
                        "bool",
                        help="Off = text appears after each pause.",
                    ),
                    Setting(
                        "streaming.infer_interval_s",
                        "Re-decode every (max)",
                        "float",
                        minimum=0.1,
                        maximum=5.0,
                        step=0.05,
                        suffix=" s",
                    ),
                    Setting(
                        "streaming.min_infer_interval_s",
                        "Re-decode every (min)",
                        "float",
                        minimum=0.1,
                        maximum=5.0,
                        step=0.05,
                        suffix=" s",
                    ),
                    Setting(
                        "streaming.min_new_audio_s",
                        "New audio per decode",
                        "float",
                        minimum=0.05,
                        maximum=5.0,
                        step=0.05,
                        suffix=" s",
                    ),
                    Setting(
                        "streaming.tail_confidence_min",
                        "Hold uncertain words below",
                        "float",
                        minimum=0.0,
                        maximum=1.0,
                        step=0.05,
                    ),
                ),
            ),
            Group(
                "Long speech and pauses",
                (
                    Setting(
                        "streaming.max_buffer_s",
                        "Decode window",
                        "float",
                        minimum=2,
                        maximum=30,
                        step=0.5,
                        decimals=1,
                        suffix=" s",
                    ),
                    Setting("streaming.verify_trims", "Verify buffer cuts", "bool"),
                    Setting(
                        "streaming.audio_context_s",
                        "Pause continuity context",
                        "float",
                        minimum=0,
                        maximum=10,
                        step=0.5,
                        decimals=1,
                        suffix=" s",
                        special_zero="Off",
                    ),
                    Setting(
                        "streaming.hold_period_s",
                        "Hold full stop at a pause",
                        "float",
                        minimum=0,
                        maximum=30,
                        step=0.5,
                        decimals=1,
                        suffix=" s",
                        special_zero="Off",
                    ),
                ),
            ),
        ),
    ),
    Page(
        "contextual",
        "Contextual",
        "accessories-text-editor",
        "LLM rewrite of each utterance (Ctrl+Alt+D)",
        (
            Group(
                "Mode",
                (
                    Setting(
                        "contextual.enabled", "Enable contextual dictation", "bool"
                    ),
                    Setting("contextual.profile", "LLM endpoint", "profile"),
                    Setting(
                        "contextual.auto_select",
                        "Fall back when the endpoint can't run here",
                        "bool",
                    ),
                    Setting(
                        "contextual.stream", "Type the rewrite as it generates", "bool"
                    ),
                    Setting(
                        "contextual.screenshot",
                        "Attach a window screenshot",
                        "choice",
                        choices=_c(
                            "off",
                            "Never",
                            "local",
                            "Only for local models",
                            "always",
                            "Always",
                        ),
                    ),
                    Setting("contextual.notify", "Show notifications", "bool"),
                ),
            ),
            Group(
                "Limits",
                (
                    Setting(
                        "contextual.timeout_s",
                        "Timeout",
                        "float",
                        minimum=0.5,
                        maximum=60,
                        step=0.5,
                        decimals=1,
                        suffix=" s",
                    ),
                    Setting(
                        "contextual.max_output_tokens",
                        "Max output tokens",
                        "int",
                        minimum=16,
                        maximum=32000,
                        step=50,
                    ),
                    Setting(
                        "contextual.context_max_chars",
                        "Context size",
                        "int",
                        minimum=0,
                        maximum=100000,
                        step=500,
                        suffix=" chars",
                    ),
                    Setting(
                        "contextual.min_silence_ms",
                        "Pause that ends a message",
                        "int",
                        minimum=0,
                        maximum=10000,
                        step=100,
                        suffix=" ms",
                        special_zero="Same as standard",
                    ),
                ),
            ),
            Group(
                "Personal style",
                (
                    Setting(
                        "contextual.persona",
                        "About you",
                        "text",
                        placeholder="I'm Taz. Casual with friends. Sign work emails 'T'.",
                    ),
                    Setting(
                        "contextual.vocabulary",
                        "Vocabulary",
                        "list",
                        help="Names and jargon, one per line. Also biases Whisper.",
                    ),
                    Setting(
                        "contextual.app_hints",
                        "Per-app hints",
                        "map",
                        help="One per line: window-class: instruction",
                        placeholder="vesktop: very casual, emoji fine",
                    ),
                ),
            ),
        ),
    ),
    Page(
        "cloud",
        "Cloud",
        "network-server",
        "Transcription API for machines without a GPU",
        (
            Group(
                "Fallback",
                (
                    Setting(
                        "cloud.fallback",
                        "Use the cloud when there is no NVIDIA GPU",
                        "bool",
                        help="Only with an API key. Each finished utterance is uploaded.",
                    ),
                    Setting("cloud.base_url", "API base URL", "str"),
                    Setting("cloud.model", "Model", "str"),
                    Setting(
                        "cloud.language", "Language", "str", placeholder="auto-detect"
                    ),
                    Setting(
                        "cloud.timeout_s",
                        "Timeout",
                        "float",
                        minimum=1,
                        maximum=60,
                        step=1,
                        decimals=0,
                        suffix=" s",
                    ),
                ),
            ),
            Group(
                "API key",
                (
                    Setting("cloud.api_key_env", "Environment variable", "str"),
                    Setting("cloud.api_key_file", "Key file", "str"),
                ),
            ),
        ),
    ),
    Page(
        "interface",
        "Interface",
        "preferences-desktop",
        "Indicators, sounds and auto-stop",
        (
            Group(
                "Feedback",
                (
                    Setting("ui.osd", "Show the dictating pill", "bool", live=True),
                    Setting(
                        "ui.sound_cues", "Play start/stop sounds", "bool", live=True
                    ),
                    Setting(
                        "ui.idle_stop_s",
                        "Auto-stop after silence",
                        "float",
                        live=True,
                        minimum=0,
                        maximum=3600,
                        step=15,
                        decimals=0,
                        suffix=" s",
                        special_zero="Never",
                    ),
                ),
            ),
        ),
    ),
)

#: Paths that only the tray uses (or that the tray forwards to the worker
#: without a restart). Everything else is read by the worker at startup.
LIVE_PATHS = frozenset(
    s.path for page in PAGES for group in page.groups for s in group.settings if s.live
) | {"input_device", "ui.osd_x", "ui.osd_y"}


def all_settings() -> list[Setting]:
    return [s for page in PAGES for group in page.groups for s in group.settings]


def get_path(data: dict[str, Any], path: str) -> Any:
    node: Any = data
    for part in path.split("."):
        node = node[part]
    return node


def set_path(data: dict[str, Any], path: str, value: Any) -> None:
    *parents, leaf = path.split(".")
    node = data
    for part in parents:
        node = node[part]
    node[leaf] = value


#: Dict settings whose keys are user data, not setting names: compared whole.
_OPAQUE_MAPS = ("app_hints", "word_fixes")


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and key not in _OPAQUE_MAPS:
            out.update(_flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def changed_paths(old: dict[str, Any], new: dict[str, Any]) -> set[str]:
    a, b = _flatten(old), _flatten(new)
    return {p for p in a.keys() | b.keys() if a.get(p) != b.get(p)}


def needs_worker_restart(old: dict[str, Any], new: dict[str, Any]) -> bool:
    """True when a change touches anything the worker reads at startup."""
    return any(p not in LIVE_PATHS for p in changed_paths(old, new))


def with_defaults(
    page: Page, current: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    """Copy of ``current`` with every setting on ``page`` reset to default."""
    out = copy.deepcopy(current)
    for group in page.groups:
        for s in group.settings:
            if s.kind == "device":
                continue  # "default" for a microphone is meaningless
            set_path(out, s.path, copy.deepcopy(get_path(defaults, s.path)))
    return out


def parse_map(text: str) -> dict[str, str]:
    """``"key: value"`` lines -> dict; blank/invalid lines are skipped."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and value.strip():
            out[key.strip()] = value.strip()
    return out


def format_map(data: dict[str, str]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in data.items())


def parse_list(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]
