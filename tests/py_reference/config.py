"""Configuration: XDG-located config.json with validation and legacy migration.

The config lives at ``$XDG_CONFIG_HOME/wl-dictate/config.json`` (default
``~/.config/wl-dictate/config.json``).  On first run, a legacy ``config.json``
sitting next to the binary or the source tree is migrated automatically.

``Config.from_dict`` (type checks and validation, including the allowed
values below) is implemented in Rust (``rust/wldictate-core/src/config/``);
the dataclasses, paths, load and save stay here until the worker is Rust.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import wldictate_native as _native

APP_NAME = "wl-dictate"
ENGINES = ("parakeet", "whisper", "parakeet-batch", "cloud")
DEVICES = ("auto", "cuda", "vulkan", "cpu")

VULKAN_PRECISIONS = ("f16", "q8_0")


# ── Paths ────────────────────────────────────────────────────────────────────


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return Path(base) / APP_NAME


def config_path() -> Path:
    return config_dir() / "config.json"


def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return Path(base) / APP_NAME


def runtime_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    if base and os.path.isdir(base):
        return Path(base)
    # Fallback for odd sessions: something user-private and writable.
    return Path(f"/tmp/{APP_NAME}-{os.getuid()}")


def socket_path() -> Path:
    return runtime_dir() / f"{APP_NAME}.sock"


def legacy_socket_paths() -> list[Path]:
    """Old socket locations (next to binary / script) kept for compat."""
    paths = []
    for d in (
        os.path.dirname(os.path.abspath(sys.executable)),
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ):
        paths.append(Path(d) / ".dictation.sock")
    return paths


def _legacy_config_paths() -> list[Path]:
    return [
        Path(os.path.dirname(os.path.abspath(sys.executable))) / "config.json",
        Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        / "config.json",
    ]


# ── Schema ───────────────────────────────────────────────────────────────────


@dataclass
class StreamingConfig:
    enabled: bool = True
    # Maximum re-decode cadence; the effective cadence adapts down to
    # min_infer_interval_s when the model decodes fast (1.5x measured decode
    # time), so short utterances on a fast GPU tick tighter than this.
    infer_interval_s: float = 0.5
    min_infer_interval_s: float = 0.25
    min_new_audio_s: float = 0.3
    # Committed audio is trimmed out of the buffer beyond this: smaller
    # windows decode faster (every tick re-decodes the whole window).
    max_buffer_s: float = 8.0
    # Decoder-verify each buffer-trim cut (two short decodes per trim) so a
    # trim never drops or duplicates the word at the cut.
    verify_trims: bool = True
    # Correcting mode: trailing hypothesis words with probability below this
    # are held off the screen until a second decode confirms them; the
    # words that visibly flicker are exactly the low-confidence ones, and
    # holding them one round costs no real latency. 0 disables.
    tail_confidence_min: float = 0.3
    # Pause continuity: seconds of the previous utterance's audio decoded as
    # context with the next one, so speech after a pause continues the
    # sentence instead of starting a new one. 0 disables.
    audio_context_s: float = 6.0
    # Correcting mode: a full stop Whisper puts at a pause is held off the
    # screen. Speech resuming within this many seconds decides it in context;
    # a longer pause (or stopping dictation) types it. 0 disables.
    hold_period_s: float = 3.0


@dataclass
class VadConfig:
    backend: str = "auto"  # auto | silero | energy
    onset: float = 0.5
    offset: float = 0.35
    onset_frames: int = 2
    # Pause that ends an utterance. 500 ms split normal mid-sentence pauses
    # into fragments that Whisper decoded as separate sentences; 800 ms keeps
    # a breath inside one utterance. The speculative decode below still starts
    # at 200 ms, so final-text latency barely moves.
    min_silence_ms: int = 800
    # Speculative finalize: start the final decode after this much silence
    # (while still counting toward min_silence_ms). If the pause holds, the
    # final text lands the instant the utterance ends; if you resume speaking,
    # the speculative decode is discarded. 0 disables.
    speculative_silence_ms: int = 200
    pre_roll_ms: int = 320
    min_speech_s: float = 0.3
    # Length cap per engine utterance. Hitting it no longer chops your
    # message: the gate rolls seamlessly into a new utterance (no onset gap)
    # and contextual mode transforms the whole chain as one message. Buffer
    # trimming bounds decode cost, so this is just a state-bounding safety.
    max_utterance_s: float = 120.0


@dataclass
class TypingConfig:
    mode: str = "correcting"  # correcting (live rewrite) | commit (append-only)
    # Keystroke device: "auto" prefers a persistent in-process virtual
    # keyboard (one Wayland connection for the worker lifetime; no
    # per-rewrite process spawn, no fresh-connection Electron space drop)
    # and falls back to the wtype subprocess when unavailable. "wtype"
    # forces the subprocess path; "vkbd" forces the persistent device.
    backend: str = "auto"  # auto | vkbd | wtype
    wtype_timeout_s: float = 10.0
    # Per-keystroke delay (ms) passed to `wtype -d`. Electron/Chromium apps
    # (Vesktop, Discord, VSCode, Slack) drop characters; usually spaces and
    # punctuation; when keystrokes arrive too fast; a small delay fixes it.
    # 0 = no delay (fastest; fine for native GTK/Qt fields).
    wtype_delay_ms: int = 6
    # Settle delay (ms) BEFORE the first keystroke of each wtype call, passed
    # as `wtype -s`. Empirically this does NOT fix Electron's leading-space
    # drop (see electron_workaround below); kept as a knob for other slow
    # compositor paths. 0 = disabled.
    wtype_press_delay_ms: int = 0
    # When the focused window is one of electron_app_classes, large one-shot
    # replacements (contextual transforms) are delivered as a clipboard
    # paste (Ctrl+V) instead of keystroked; Electron apps are the slowest
    # to keystroke into AND reliably paste-capable. Terminals/editors always
    # keystroke (Ctrl+V is not paste there).
    electron_workaround: bool = True
    electron_app_classes: list[str] = field(
        default_factory=lambda: [
            "vesktop",
            "discord",
            "webcord",
            "legcord",
            "chromium",
            "chrome",
            "electron",
            "slack",
            "element",
            "signal",
        ]
    )
    # Type a single trailing space after sentence-final punctuation when an
    # utterance ends, so manual typing can continue naturally.
    sentence_trailing_space: bool = True
    # Capitalize the first letter of each sentence (utterance start and after
    # . ! ?). Whisper often lowercases the word after a pause.
    capitalize_sentences: bool = True


@dataclass
class ContextualProfile:
    """One LLM endpoint for contextual dictation.

    backend "openai" is any OpenAI-compatible server (local llama.cpp
    llama-server, OpenRouter, ...); backend "anthropic" uses the
    Anthropic Messages API. The API key is read from ``api_key_file`` (preferred;
    systemd-friendly; ``~`` is expanded) or the ``api_key_env`` environment
    variable. Both empty means no key (fine for a local server).
    """

    backend: str = "openai"  # openai (OpenAI-compatible) | anthropic
    base_url: str = ""  # unused for the anthropic backend
    model: str = ""
    api_key_env: str = ""
    api_key_file: str = ""


def _default_contextual_profiles() -> dict[str, ContextualProfile]:
    return {
        "local": ContextualProfile(
            backend="openai",
            base_url="http://127.0.0.1:8890/v1",
            model="qwen3.5-9b",  # matches scripts/llama-contextual.sh --alias
        ),
        "openrouter": ContextualProfile(
            backend="openai",
            base_url="https://openrouter.ai/api/v1",
            model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            api_key_env="OPENAI_API_KEY",
            api_key_file="~/.config/wl-dictate/openrouter.key",
        ),
        "local35": ContextualProfile(
            backend="openai",
            # The q35-fast llama-server (Qwen3.6-35B): much smarter transforms
            # when it's running; text-only unless its mmproj is loaded.
            base_url="http://127.0.0.1:8888/v1",
            model="qwen36-35b-a3b",
        ),
        "anthropic": ContextualProfile(
            backend="anthropic",
            # claude-haiku-4-5: latency-appropriate for per-utterance
            # dictation transforms; change to any Claude model id.
            model="claude-haiku-4-5",
            api_key_env="ANTHROPIC_API_KEY",
            api_key_file="~/.config/wl-dictate/anthropic.key",
        ),
    }


@dataclass
class ContextualConfig:
    """Contextual dictation (Ctrl+Alt+D): LLM transform of each utterance."""

    # Off by default: needs a running LLM endpoint (see profiles). When off,
    # the tray hides the menu entry, installs no Ctrl+Alt+D bind and ignores
    # contextual toggles; the worker skips LLM profile selection.
    enabled: bool = False
    profile: str = "local"  # key into profiles; switching endpoints is one field
    # Auto-pick a runnable profile at worker startup: if the configured profile
    # is a local model this machine can't run (checked against detected VRAM/
    # RAM), fall back to the largest local model that fits, then to a cloud
    # profile. Set false to always honour ``profile`` as-is.
    auto_select: bool = True
    timeout_s: float = 10.0  # whole LLM budget; on timeout the Whisper text stays
    max_output_tokens: int = 1000
    context_max_chars: int = 4000  # per-source cap for selection/clipboard
    # Attach a screenshot of the focused window (vision models see the
    # conversation you're replying to). "local": only for local endpoints
    # (privacy default) | "always": also cloud profiles | "off".
    screenshot: str = "local"
    # Stream the replacement: tokens are typed as they generate (perceived
    # latency = time-to-first-token) instead of waiting for the full output.
    stream: bool = True
    # Pause length that ends an utterance in CONTEXTUAL mode. Longer than the
    # standard vad.min_silence_ms so thinking pauses don't fragment your
    # message into separate transforms. 0 = use vad.min_silence_ms.
    min_silence_ms: int = 800
    notify: bool = True  # "Transforming…" / error toasts via notify-send
    # Who is speaking: name, tone preferences, sign-offs; included in the
    # transform system prompt so replies sound like YOU.
    # e.g. "I'm Taz. Casual with friends, lowercase ok. Sign work emails 'T'."
    persona: str = ""
    # Names/jargon the speech recognizer and the transform should know
    # (project names, people, technical terms). Also biases Whisper decoding,
    # so these words stop being misheard in BOTH dictation modes.
    vocabulary: list[str] = field(default_factory=list)
    # Per-app guidance: substring of the window class -> extra instruction.
    # e.g. {"vesktop": "very casual, emoji fine", "betterbird": "professional email tone"}
    app_hints: dict[str, str] = field(default_factory=dict)
    profiles: dict[str, ContextualProfile] = field(
        default_factory=_default_contextual_profiles
    )

    # dict[str, dataclass] doesn't fit Config's generic scalar serializer,
    # so this section owns its own to_dict (special-cased in Config).

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "enabled": self.enabled,
            "profile": self.profile,
            "auto_select": self.auto_select,
            "timeout_s": self.timeout_s,
            "max_output_tokens": self.max_output_tokens,
            "context_max_chars": self.context_max_chars,
            "screenshot": self.screenshot,
            "stream": self.stream,
            "min_silence_ms": self.min_silence_ms,
            "notify": self.notify,
            "persona": self.persona,
            "vocabulary": list(self.vocabulary),
            "app_hints": dict(self.app_hints),
            "profiles": {name: dict(vars(p)) for name, p in self.profiles.items()},
        }
        return out


@dataclass
class UiConfig:
    # On-screen status pill ("● Dictating…" / mode); the tray icon alone is
    # easy to miss; this gives an unmissable are-we-listening indicator.
    osd: bool = True
    # Play freedesktop start/stop sounds on toggle (paplay).
    sound_cues: bool = False
    # Auto-stop dictation after this many seconds with no committed speech
    # (mic privacy / battery). 0 = never.
    idle_stop_s: float = 0.0
    # OSD pill position in global layout pixels, saved when you drag it.
    # -1 = default placement.
    osd_x: int = -1
    osd_y: int = -1


@dataclass
class AudioConfig:
    # Keep the microphone stream open across dictation toggles. Opening and
    # closing a USB mic renegotiates isochronous bandwidth on its USB
    # controller, which audibly disrupts *other* audio devices on the same
    # controller. Persistent capture negotiates once and never again (frames
    # are discarded while dictation is off). Set false to fully release the
    # mic whenever dictation is off.
    persistent_capture: bool = True


@dataclass
class HandsFreeConfig:
    # Say the wake phrase to start dictating (the mic stays open and a small
    # keyword spotter runs on the CPU, ~2 % of one core, while dictation is
    # off). Toggle from the tray menu. Any English phrase works.
    wake_word: bool = False
    wake_phrase: str = "hey dictate"
    # Say this to end dictation; "" disables. With the wake word on, the
    # keyword spotter hears it; otherwise it works as an exact-utterance
    # voice command (correcting typing mode).
    stop_phrase: str = "stop dictation"
    # Spotter tuning (sherpa-onnx): lower threshold / higher score = more
    # sensitive. Defaults measured: 0 false fires on 12.7 min of speech.
    wake_threshold: float = 0.15
    wake_score: float = 2.0


@dataclass
class CloudConfig:
    # Machines with no usable NVIDIA GPU run the local model on the CPU,
    # which is slow. With fallback on AND an API key present, such machines
    # send each finished utterance to this OpenAI-compatible endpoint
    # instead. engine "cloud" forces it on any machine. Audio leaves the
    # machine; no key, no upload.
    fallback: bool = True
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "whisper-large-v3-turbo"
    api_key_env: str = "GROQ_API_KEY"
    api_key_file: str = "~/.config/wl-dictate/groq.key"
    language: str = "en"  # "" = auto-detect
    timeout_s: float = 10.0


@dataclass
class LexiconConfig:
    """Personal lexicon: fix words that sound like yours (wldictate/lexicon.py)."""

    enabled: bool = False
    # Also use the list mined from your own text (utils/mine_lexicon.py).
    use_mined: bool = True


@dataclass
class Config:
    # Live streaming (text appears while you talk): "parakeet" (default,
    # Parakeet TDT; 3-5x faster per decode than whisper, punctuates) or
    # "whisper" (faster-whisper `model` below; needed for `vocabulary`
    # biasing). "parakeet-batch": record until stop, decode once. "cloud":
    # OpenAI-compatible API (see ``cloud``), final decodes only.
    engine: str = "parakeet"
    parakeet_model: str = "nemo-parakeet-tdt-0.6b-v2"
    model: str = "large-v3-turbo"
    # auto: NVIDIA -> ONNX Runtime + CUDA; AMD -> parakeet.cpp + Vulkan;
    # otherwise CPU. "vulkan" forces parakeet.cpp + Vulkan on any GPU
    # (Parakeet engines only; Whisper treats it as auto).
    device: str = "auto"  # auto | cuda | vulkan | cpu
    # parakeet.cpp model weights on Vulkan: "f16" (measured faster) or
    # "q8_0" (smaller download and VRAM, same accuracy on LibriSpeech).
    vulkan_precision: str = "f16"
    # PCI address of the GPU to run on ("0000:0a:00.0"); "" = automatic.
    # See wldictate/gpus.py. Applies to CUDA and Vulkan.
    gpu: str = ""
    # Word fixes: {"heard": "wanted"}, applied to recognized text in every
    # engine (wldictate/wordfix.py). Read live; no worker restart needed.
    word_fixes: dict[str, str] = field(default_factory=dict)
    compute_type: str = "auto"  # auto -> float16 on cuda, int8 on cpu
    # Free the ASR model's memory (Parakeet on CUDA: ~3.6 GB of VRAM) after
    # this many seconds without dictation; it reloads when dictation starts
    # (speech is buffered meanwhile). 0 = keep it loaded forever.
    model_idle_unload_s: float = 0.0
    # Device indices shift as PulseAudio/PipeWire streams appear/disappear, so
    # the name is authoritative; the index is a hint from the last resolution.
    input_device: int | None = None
    input_device_name: str | None = None
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    typing: TypingConfig = field(default_factory=TypingConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    hands_free: HandsFreeConfig = field(default_factory=HandsFreeConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)
    lexicon: LexiconConfig = field(default_factory=LexiconConfig)
    # Special-cased in to_dict/from_dict (owns its own round-trip).
    contextual: ContextualConfig = field(default_factory=ContextualConfig)

    # Populated by load(); not serialized.
    warnings: list[str] = field(default_factory=list, repr=False)

    # ── (De)serialization ────────────────────────────────────────────────

    _NESTED = {
        "streaming": StreamingConfig,
        "vad": VadConfig,
        "typing": TypingConfig,
        "audio": AudioConfig,
        "ui": UiConfig,
        "hands_free": HandsFreeConfig,
        "cloud": CloudConfig,
        "lexicon": LexiconConfig,
    }

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "engine": self.engine,
            "parakeet_model": self.parakeet_model,
            "model": self.model,
            "device": self.device,
            "vulkan_precision": self.vulkan_precision,
            "gpu": self.gpu,
            "word_fixes": dict(self.word_fixes),
            "compute_type": self.compute_type,
            "model_idle_unload_s": self.model_idle_unload_s,
            "input_device": self.input_device,
            "input_device_name": self.input_device_name,
        }
        for name in self._NESTED:
            out[name] = dict(vars(getattr(self, name)))
        out["contextual"] = self.contextual.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        """Merge ``raw`` over the defaults: a bad value warns and keeps the
        default, an out-of-range one is reset (Rust: ``config/``)."""
        data, warnings = _native.config_normalize(raw)
        cfg = cls._from_clean(data)
        cfg.warnings = warnings
        return cfg

    @classmethod
    def _from_clean(cls, data: dict[str, Any]) -> Config:
        """Build from an already validated ``to_dict()``-shaped dict."""
        ctx = dict(data["contextual"])
        ctx["profiles"] = {
            n: ContextualProfile(**p) for n, p in ctx["profiles"].items()
        }
        nested = {name: section(**data[name]) for name, section in cls._NESTED.items()}
        scalars = {
            k: v for k, v in data.items() if k not in nested and k != "contextual"
        }
        return cls(**scalars, **nested, contextual=ContextualConfig(**ctx))

    # ── Load/save ────────────────────────────────────────────────────────

    @classmethod
    def load(cls) -> Config:
        """Load config from XDG path, migrating a legacy file if present."""
        path = config_path()
        raw: dict[str, Any] | None = None
        migrated_from: Path | None = None

        if path.exists():
            raw = _read_json(path)
        else:
            for legacy in _legacy_config_paths():
                if legacy.exists():
                    raw = _read_json(legacy)
                    if raw is not None:
                        migrated_from = legacy
                    break

        if raw is None:
            cfg = cls()
        else:
            cfg = cls.from_dict(raw)

        if migrated_from is not None:
            cfg.warnings.append(f"migrated legacy config from {migrated_from}")
            try:
                cfg.save()
            except OSError as e:
                cfg.warnings.append(f"could not write migrated config: {e}")
        return cfg

    def save(self) -> None:
        path = config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")
        os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None
