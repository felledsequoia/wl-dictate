"""wl-dictate Rust core (rust/), built as wldictate_native. One section per ported module."""

import os

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol, Self

# wldictate/notify.py

def notify(
    message: str, *, title: str = "Dictation Tool", timeout_ms: int = 3000
) -> None:
    """Show a desktop notification over D-Bus. Returns at once; best effort."""

def flush(timeout_ms: int = 1000) -> bool:
    """Wait up to timeout_ms for toasts still being sent. True when none is left."""

# wldictate/commands.py
def match_command(text: str) -> str | None:
    """Action id when text is exactly a voice command, else None."""

def strip_literal(text: str) -> str | None:
    """Text with the leading "literally" guard removed, or None."""

# wldictate/phonetic.py
def phonetic_key(text: str) -> str:
    """Sound-alike key of text (letters only; case, spaces, hyphens ignored)."""

def edit_distance(a: str, b: str, limit: int | None = None) -> int:
    """Levenshtein distance; returns limit + 1 early once it must exceed limit."""

def similarity(a: str, b: str) -> float:
    """Spelling similarity in [0, 1]: 1 - edit distance / longer length."""

# wldictate/wordfix.py
RULE_SEP: str

class WordFixer:
    """Compiled set of rules. Immutable; cheap to apply."""

    def __init__(self, rules: Mapping[object, object]) -> None: ...
    @property
    def rules(self) -> dict[str, str]: ...
    def __bool__(self) -> bool: ...
    def apply(self, text: str) -> str: ...

def parse_rules(text: str) -> dict[str, str]:
    """heard -> wanted lines to a dict. Blank or invalid lines are skipped."""

def format_rules(rules: Mapping[object, object]) -> str:
    """A mapping to heard -> wanted lines."""

# wldictate/lexicon.py

class LexiconMatcher:
    """Indexed lexicon; apply corrects text. Immutable once built."""

    def __new__(
        cls, entries: Iterable[object], common: Iterable[str], frequent: Iterable[str]
    ): ...
    @property
    def size(self) -> int: ...
    def __bool__(self) -> bool: ...
    def apply(self, text: str) -> str: ...

def letters(text: str) -> str:
    """text lowercased, letters a-z only."""

# wldictate/textproc.py
class _Fixer(Protocol):
    def apply(self, text: str) -> str: ...

class TextFormatter:
    """Stateful formatter turning commit deltas into typeable text."""

    def __init__(
        self,
        *,
        sentence_trailing_space: bool = True,
        capitalize_sentences: bool = True,
        fixes: Callable[[], _Fixer] | None = None,
    ) -> None: ...
    def on_utterance_start(self) -> None: ...
    def set_lead(self, lead: str) -> None: ...
    def terminal(self, punct: str) -> str: ...
    def format_delta(self, raw: str) -> str: ...
    def reseed(self, text: str) -> None: ...
    def peek(self, raw: str) -> str: ...
    def end_utterance(self) -> str: ...

def clean_text(text: str, *, utterance_start: bool) -> str:
    """Normalize one chunk of raw transcript text."""

# wldictate/config.py
def config_normalize(raw: object) -> tuple[dict[str, object], list[str]]:
    """Config.from_dict(raw) as (Config().to_dict()-shaped dict, warnings)."""

def normalize_phrase(phrase: str) -> str:
    """handsfree.normalize_phrase: lowercase words only; "" when none."""

# wldictate/coverage.py, wldictate/trimcut.py (audio: float32 buffer)

class _Word(Protocol):
    text: str
    start: float
    end: float
    prob: float

MAX_UNCOVERED_S: float
VERIFY_WINDOW_S: float
MAX_CANDIDATES: int
FORCE_TRIM_FACTOR: float

def speech_frames(audio: object) -> list[bool]:
    """Mask over 20 ms frames: True where the audio is speech-loud."""

def uncovered_speech_s(audio: object, words: Iterable[_Word]) -> float:
    """Seconds of speech-loud audio not within reach of any decoded word."""

def lost_speech(audio: object, words: Iterable[_Word]) -> float:
    """Seconds of speech the decode missed (all of it for an empty decode)."""

def gap_cut(audio: object, word: _Word, nxt: _Word | None) -> int:
    """Sample index of the quietest 20 ms between word and nxt."""

def candidate_indices(texts: list[str], sentence_end: list[str]) -> list[int]:
    """Committed-word indices to cut after, best first."""

def verify_cut(
    decode: Callable[[object], list[_Word]],
    audio: object,
    cut: int,
    left_word: str,
    right_word: str | None,
    normalize: Callable[[str], str],
) -> bool:
    """True if decode hears left_word last before cut and right_word first after it."""

# wldictate/streaming.py

FINAL_DECODE_TIMEOUT_S: float

def streaming_normalize(text: str) -> str:
    """Normalization for word agreement: compare by content, not rendering."""

class DecodeFuture:
    """A native decode job (``concurrent.futures.Future`` subset)."""
    def done(self) -> bool: ...
    def result(self, timeout: float | None = None) -> list[Any]: ...

class StreamingSession:
    """One engine instance per audio session; handles many utterances."""
    def __init__(
        self,
        transcriber: Any,
        formatter: Any,
        emitter: Any,
        *,
        infer_interval_s: float = 0.5,
        min_infer_interval_s: float | None = None,
        min_new_audio_s: float = 0.3,
        max_buffer_s: float = 12.0,
        min_speech_s: float = 0.3,
        streaming_enabled: bool = True,
        correcting: bool = False,
        tail_confidence_min: float = 0.3,
        verify_trims: bool = False,
        audio_context_s: float = 0.0,
        hold_period_s: float = 0.0,
        on_commit: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        clock: Callable[[], float] | None = None,
        _pool: Callable[..., Any] | None = None,
        _timer: Any = None,
    ) -> None: ...
    def start_utterance(self, carry: bool = False) -> None: ...
    def feed(self, frames: Iterable[object]) -> None: ...
    def tick(self) -> None: ...
    def speculate_final(self) -> None: ...
    def cancel_speculation(self) -> None: ...
    def finalize(self) -> str | None: ...
    def discard_pending_period(self) -> None: ...
    def stop(self) -> None: ...

# wldictate/hypr.py

class FocusTracker:
    """Cached (class, title) of the focused window, fed by socket2 events."""
    def __init__(self, socket2_path: str, socket1_path: str) -> None: ...
    @property
    def ok(self) -> bool: ...
    def focused(self) -> tuple[str, str]: ...
    def close(self) -> None: ...

def hypr_instance_dir(env: Mapping[str, str]) -> str | None:
    """Directory holding Hyprland's IPC sockets, or None when not Hyprland."""

def parse_activewindow_event(line: str) -> tuple[str, str] | None:
    """``activewindow>>CLASS,TITLE`` -> (class, title); None for other events."""

# wldictate/render.py

class RenderThread:
    """Render thread: latest-wins publishes plus ordered barrier jobs."""
    def __init__(
        self, wrapped: Any, on_error: Callable[[str], None] | None = None
    ) -> None: ...
    def publish(self, desired: str, max_backspaces: int | None = None) -> None: ...
    def call(self, fn: Callable[[], Any], supersede: bool = False) -> Any: ...
    def post(self, fn: Callable[[], Any]) -> None: ...
    def close(self, timeout: float = 10.0) -> bool: ...

# wldictate/vkbd.py

class VkbdUnavailable(RuntimeError):
    """The virtual keyboard cannot be set up (no compositor support, ...)."""

class VkbdError(RuntimeError):
    """A runtime failure on an established connection."""

VKBD_DYN_CODES: list[int]

class VirtualKeyboard:
    """One long-lived zwp_virtual_keyboard_v1 (all calls serialized)."""
    def __init__(self, path: str, timeout_s: float = 3.0) -> None: ...
    @property
    def keys_sent(self) -> int: ...
    def sym_code(self) -> list[tuple[str, int]]: ...
    def char_plan(self, ch: str) -> tuple[int, int]: ...
    def upload_keymap(self) -> None: ...
    def drain(self) -> None: ...
    def type_backspaces(self, count: int, delay_ms: int = 0) -> None: ...
    def type_text(self, text: str, delay_ms: int = 0) -> None: ...
    def press_named(self, keysym: str, delay_ms: int = 0) -> None: ...
    def ctrl_tap(self, ch: str) -> None: ...
    def close(self) -> None: ...

def vkbd_socket_path(env: Mapping[str, str]) -> str: ...
def vkbd_sym_for_char(ch: str) -> str: ...
def vkbd_char_plan(
    ch: str, sym_code: list[tuple[str, int]]
) -> tuple[int, int, list[tuple[str, int]], bool]: ...
def vkbd_keymap_text(sym_code: list[tuple[str, int]]) -> str: ...
def vkbd_pad(data: bytes) -> bytes: ...
def vkbd_marshal_string(s: str) -> bytes: ...
def vkbd_parse_event(
    obj: int, opcode: int, payload: bytes, registry: int, callbacks: set[int]
) -> tuple | None: ...

# wldictate/emitter.py

MAX_BACKSPACES: int
PASTE_MIN_CHARS: int
CLIPBOARD_RESTORE_DELAY_S: float

class Regions:
    """Correcting-mode screen regions (CorrectingEmitter state)."""
    def __init__(self) -> None: ...
    def begin_utterance(self, carry: bool = False) -> None: ...
    @property
    def previous_len(self) -> int: ...
    def merge_previous(self) -> bool: ...
    @property
    def logical(self) -> str: ...
    @property
    def previous_logical(self) -> str: ...
    @property
    def frozen(self) -> bool: ...
    def reset_regions(self) -> None: ...
    def plan(self, desired: str, cap: int) -> tuple[int, int, str] | None: ...
    def commit(self, keep: int, typed: str) -> None: ...
    def freeze(self) -> None: ...

def wtype_rewrite(emitter: object, backspaces: int, text: str) -> str | None: ...
def wtype_rewrite_bulk(emitter: object, backspaces: int, text: str) -> str | None: ...
def wtype_press_key(emitter: object, keysym: str) -> bool: ...

# wldictate/vad.py

class VadUnavailableError(RuntimeError):
    """The configured VAD backend cannot run here."""

VAD_FRAME_SAMPLES: int

class EnergyVad:
    def __init__(self) -> None: ...
    def reset(self) -> None: ...
    def prob(self, frame: object) -> float: ...

class SileroVad:
    def __init__(self, lib: str, model: str) -> None: ...
    def reset(self) -> None: ...
    def prob(self, frame: object) -> float: ...

_GateOutcome = tuple[list[object], bool, bool, bool, bool, bool, bool]

class VadGateCore:
    def __init__(
        self,
        onset: float,
        offset: float,
        onset_frames: float,
        min_silence_ms: float,
        pre_roll_ms: float,
        max_utterance_s: float,
        speculative_silence_ms: float,
    ) -> None: ...
    @property
    def in_speech(self) -> bool: ...
    def reset(self) -> None: ...
    def process(self, frame: object, p: float) -> _GateOutcome: ...
    def flush(self) -> _GateOutcome: ...

# wldictate/audio.py

AUDIO_QUEUE_MAX_SECONDS: float

def lowpass_taps(numtaps: int, cutoff: float) -> bytes: ...
def audio_devices() -> list[tuple[str, int, int, float]]: ...
def audio_input_device(device: int | None = None) -> tuple[str, int, int, float]: ...
def audio_resolve_name(name: str) -> int | None: ...
def audio_list_inputs() -> list[tuple[int, str, int]]: ...
def audio_queue_chunks(rate: float) -> int: ...

class FirDecimator:
    NUMTAPS: int
    def __init__(self, factor: int) -> None: ...
    def taps(self) -> bytes: ...
    def process(self, chunk: object) -> bytearray: ...

class LinearResampler:
    def __init__(self, in_rate: float) -> None: ...
    def process(self, chunk: object) -> bytearray: ...

class AudioCaptureCore:
    def __init__(self, device: int | None = None) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    @property
    def active(self) -> bool: ...
    @property
    def device(self) -> int | None: ...
    @property
    def sample_rate_in(self) -> int: ...
    @property
    def device_name(self) -> str | None: ...
    def take_dropped(self) -> int: ...
    def flush(self) -> None: ...
    def get_frames(self, timeout: float) -> bytearray: ...

# wldictate/handsfree.py

def hf_normalize_phrase(phrase: str) -> str: ...
def hf_strip_trailing_phrase(text: str, phrase: str) -> str | None: ...
def hf_usable_phrases(phrases: list[tuple[str, str]]) -> list[tuple[str, str]]: ...
def hf_keywords_text(
    bpe_model: str | os.PathLike[str], phrases: list[tuple[str, str]]
) -> str: ...
def spm_encode(bpe_model: str | os.PathLike[str], text: str) -> list[str]: ...

class KeywordStreamCore:
    def feed(self, frame: object) -> str | None: ...

class KeywordSpotterCore:
    def __init__(
        self,
        lib: str | os.PathLike[str],
        tokens: str | os.PathLike[str],
        encoder: str | os.PathLike[str],
        decoder: str | os.PathLike[str],
        joiner: str | os.PathLike[str],
        keywords: str,
        threshold: float,
        score: float,
    ) -> None: ...
    def create_stream(self) -> KeywordStreamCore: ...

# wldictate/gpus.py

def gpus_list(
    drm: str | os.PathLike[str] | None = None,
    nvidia_info: str | os.PathLike[str] | None = None,
) -> list[tuple[int, str, str, str]]: ...
def gpus_cuda_visible(
    gpu: tuple[int, str, str, str], gpus: list[tuple[int, str, str, str]]
) -> str: ...

# wldictate/httpclient.py, wldictate/cloud.py

HTTP_USER_AGENT: str

class NativeHttpError(Exception): ...

def http_post_multipart(
    url: str,
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
    headers: list[tuple[str, str]],
    timeout_s: float,
) -> dict: ...
def http_backoff(attempt: int) -> float: ...
def cloud_post(
    url: str,
    api_key: str,
    fields: list[tuple[str, str]],
    wav: bytes,
    timeout_s: float,
) -> dict: ...
def cloud_encode_wav(audio: object) -> bytes: ...
def cloud_wav_from_pcm(pcm: bytes) -> bytes: ...
def cloud_text_to_words(
    text: str, duration_s: float
) -> list[tuple[str, float, float]]: ...

# wldictate/addons.py

class NativeAddOnError(Exception): ...

_AddOnT = tuple[str, str, list[tuple[str, str, int]], list[tuple[str, str]]]

def addons_pinned() -> list[tuple[str, _AddOnT]]: ...
def addons_gguf(model_name: str, precision: str) -> _AddOnT: ...
def addons_root() -> str: ...
def addons_install(
    addon: _AddOnT,
    progress: Callable[[str, int, int], None] | None,
    sleep: Callable[[float], None],
) -> str: ...

# wldictate/hardware.py

HW_WHISPER_AUTO: str
HW_WHISPER_CPU_MODEL: str
HW_PROBE_TIMEOUT_S: float

def hw_run(cmd: list[str], timeout_s: float) -> str | None: ...
def hw_parse_nvidia(out: str) -> tuple[int, str]: ...
def hw_parse_rocm(out: str) -> tuple[int, str]: ...
def hw_parse_meminfo(text: str) -> int: ...
def hw_local_tiers() -> list[tuple[str, str, str, int, int]]: ...
def hw_whisper_tiers() -> list[tuple[int, str]]: ...
def hw_recommend(res: tuple[int, int, str]) -> int | None: ...
def hw_select_whisper(
    model: str, res: tuple[int, int, str], cuda: bool
) -> tuple[str, str | None]: ...
def hw_estimate_floor(model: str) -> tuple[int, int]: ...
def hw_is_cloud(profile: tuple[str, str, str, str]) -> bool: ...
def hw_profile_floor(profile: tuple[str, str, str, str]) -> tuple[int, int]: ...
def hw_profile_fits(
    profile: tuple[str, str, str, str], res: tuple[int, int, str]
) -> bool: ...
def hw_select_profile(
    current: str, profiles: list[tuple[str, str, str, str]], res: tuple[int, int, str]
) -> tuple[str, str | None]: ...

# wldictate/parakeet.py

class NativeParakeet:
    def __init__(
        self,
        lib: str | os.PathLike[str],
        encoder: str | os.PathLike[str],
        decoder_joint: str | os.PathLike[str],
        vocab: str | os.PathLike[str],
        config: str | os.PathLike[str] | None,
        preprocessor: str | os.PathLike[str],
        cuda: bool,
    ) -> None: ...
    @property
    def device(self) -> str: ...
    def recognize(
        self, audio: object
    ) -> tuple[list[str], list[float], list[float], list[float]]: ...

# wldictate/parakeet_cpp.py

class NativeParakeetCppError(RuntimeError): ...

_DocWord = tuple[str, float, float, float]

class ParakeetCppContext:
    def decode(self, audio: object) -> tuple[str, list[_DocWord]]: ...
    def close(self) -> None: ...

class ParakeetCppLib:
    def __init__(self, path: str | os.PathLike[str]) -> None: ...
    def device(self, name: str) -> str | None: ...
    def device_for_pci(self, pci: str) -> str | None: ...
    def load(self, gguf: str | os.PathLike[str]) -> ParakeetCppContext: ...

def parakeet_cpp_doc_to_words(doc: str) -> list[_DocWord]: ...

# wldictate/model_holder.py

class NativeModelHolder:
    def __init__(
        self,
        loader: Callable[[], Any],
        idle_unload_s: float,
        log: Callable[[str], None],
    ) -> None: ...
    @property
    def loaded(self) -> bool: ...
    @property
    def last_used(self) -> float: ...
    def current(self) -> Any | None: ...
    def adopt(self, inner: Any) -> None: ...
    def ensure(self) -> Any: ...
    def touch(self) -> None: ...
    def take_if_idle(self, now: float | None = None) -> Any | None: ...

# wldictate/batch.py

def batch_run_session(
    *,
    onset: float,
    min_speech_s: float,
    make_vad: Callable[[], Any],
    captures: Any,
    device: int | None,
    device_name: str | None,
    stop_event: Any,
    transcriber: Any,
    format: Callable[[str], str],
    type_text: Callable[[str], None],
    emit: Callable[..., None],
    clock: Any,
) -> None: ...

# wldictate/worker.py

BATCH_DECODE_BUDGET_S: float

def worker_handle_final(
    final_: str | None,
    emitter: Any,
    formatter: Any,
    coordinator: Any | None,
    correcting: bool,
    merge_all: bool,
    stop_phrase: str,
) -> bool: ...
def worker_finish_voice_stop(
    final_: str | None,
    emitter: Any,
    formatter: Any,
    coordinator: Any | None,
    correcting: bool,
    phrase: str,
    merge_all: bool,
) -> bool: ...
def worker_execute_voice_command(action: str, emitter: Any, formatter: Any) -> None: ...
def worker_session_join_timeout(
    contextual_timeout_s: float, batch_engine: bool
) -> float: ...

class CaptureManagerCore:
    def __new__(cls, persistent: bool, open: Callable[[int | None], Any]) -> Self: ...
    def acquire(
        self, device: int | None, device_name: str | None = None, *, flush: bool = True
    ) -> Any: ...
    def release(self) -> None: ...
    def invalidate(self) -> None: ...
    def shutdown(self) -> None: ...
    @property
    def _capture(self) -> Any | None: ...

def worker_run_session(
    *,
    emit: Callable[..., None],
    log: Callable[[str], None],
    captures: Any,
    device: int | None,
    device_name: str | None,
    keep_buffer: bool,
    ensure_model: Callable[[], None],
    stop_event: Any,
    gate: Any,
    session: Any,
    emitter: Any,
    formatter: Any,
    coordinator: Any | None,
    correcting: bool,
    stop_phrase: str,
    stop_stream: Any | None,
    stop_key: str,
    clock: Any,
) -> None: ...

CLOUD_ENGINE: str
BATCH_ENGINE: str
PARAKEET_ENGINES: list[str]

def worker_pick_engine(settings_: dict[str, Any], fns: dict[str, Any]) -> str: ...
def worker_load_engine(
    settings_: dict[str, Any], fns: dict[str, Any]
) -> tuple[Any | None, str]: ...
def worker_load_named(engine: str, fns: dict[str, Any]) -> Any: ...
def worker_load_parakeet(model: str, fns: dict[str, Any]) -> Any: ...
def worker_load_cloud(
    settings_: dict[str, Any], model: str, base_url: str, fns: dict[str, Any]
) -> Any: ...
def worker_resolve_by_name(name: str, fallback: Any, fns: dict[str, Any]) -> Any: ...
def worker_whisper_plan(
    device: str, model: str, note: str
) -> tuple[str, list[str]]: ...
def worker_pin_message(label: str | None, gpu_id: str) -> str: ...
def worker_run(*, contextual_enabled: bool, fns: dict[str, Any]) -> int: ...

TRANSFORM_SYSTEM_PROMPT: str
TRANSFORM_REVISE_MARKER: str

def transform_truncate(text: str, max_chars: int) -> str: ...
def transform_user_prefix(
    window_class: str,
    window_title: str,
    selection: str,
    clipboard: str,
    hint: str = "",
) -> str: ...
def transform_clean_output(text: str) -> str: ...
def transform_clean_partial(raw: str) -> tuple[str, bool]: ...
def transform_capture_context(
    *, max_chars: int, include_screenshot: bool, fns: dict[str, Any]
) -> tuple[str, str, str, str, bytes | None]: ...
def transform_capture_screenshot(fns: dict[str, Any]) -> bytes | None: ...
def transform_wl_paste(args: list[str], fns: dict[str, Any]) -> str: ...

class SseStream:
    def __iter__(self) -> SseStream: ...
    def __next__(self) -> tuple[str | None, Any]: ...
    def close(self) -> None: ...

def http_post_json(
    url: str, body: bytes, headers: list[tuple[str, str]], timeout_s: float
) -> dict[str, Any]: ...
def http_stream_sse(
    url: str, body: bytes, headers: list[tuple[str, str]], timeout_s: float
) -> SseStream: ...

class TransformStream:
    def __init__(self, anthropic: bool, errs: dict[str, Any]) -> None: ...
    def step(self, event: Any, data: Any) -> Any: ...
    def finish(self) -> None: ...

def transform_openai_endpoint(
    base_url: str, api_key: str
) -> tuple[bool, bool, str, dict[str, str]]: ...
def transform_anthropic_headers(api_key: str) -> dict[str, str]: ...
def transform_openai_body(
    system: str,
    messages: Any,
    model: str,
    max_tokens: int,
    openrouter: bool,
    stream: bool = False,
) -> dict[str, Any]: ...
def transform_anthropic_body(
    system: str, messages: Any, model: str, max_tokens: int, stream: bool = False
) -> dict[str, Any]: ...
def transform_user_content(
    anthropic: bool, prefix: str, transcript: str, screenshot: bytes | None
) -> Any: ...
def transform_complete(anthropic: bool, reply: Any, errs: dict[str, Any]) -> Any: ...
def transform_resolve_api_key(
    key_file: str, key_env: str, fns: dict[str, Any]
) -> str: ...
def transform_choose_backend(
    backend: str, base_url: str, key: str, key_env: str, key_file: str
) -> tuple[str, str]: ...
