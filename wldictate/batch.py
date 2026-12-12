"""Whole-recording dictation: record until stop, decode once, type once.

Opt-in engine (``engine: "parakeet"``). Whisper-style streaming re-decodes short VAD utterances
while you speak, and every pause looks like a sentence end to the model
(stray capitals and full stops, clipped words). Here the full recording is
decoded in one pass by NVIDIA Parakeet TDT (ONNX via ``onnx-asr``), which
punctuates and capitalizes itself. Benchmarked on LibriSpeech (RTX 3090):
lower WER than Whisper large-v3-turbo, ~0.005 RTF on GPU — a 30 s dictation
decodes in ~0.15 s after the stop key.

Trade-off: no text appears until you stop. Set ``engine: "whisper"`` for the
live streaming engine.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from .emitter import make_emitter
from .textproc import TextFormatter
from .transcriber import SAMPLE_RATE
from .vad import make_vad

PARAKEET_DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v2"
_CUDA_EP = "CUDAExecutionProvider"
_CPU_EP = "CPUExecutionProvider"
# Parakeet uses full attention: memory grows with input length, so long
# recordings are decoded in chunks cut at the quietest point near the limit.
MAX_CHUNK_S = 120.0
SPLIT_SEARCH_S = 20.0
_QUIET_WINDOW = SAMPLE_RATE // 10  # 0.1 s energy windows for split search
# Upper bound for decoding one recording, used by the worker's join timeout
# (CPU worst case: RTF ~0.06, so 10 min of audio ≈ 36 s).
BATCH_DECODE_BUDGET_S = 60.0

Emit = Callable[..., None]


class Recognizer(Protocol):
    def recognize(self, audio: np.ndarray) -> str: ...


class ParakeetTranscriber:
    """Parakeet TDT via onnx-asr: whole audio in, punctuated text out."""

    def __init__(self, model_name: str = PARAKEET_DEFAULT_MODEL, device: str = "auto") -> None:
        self._model_name = model_name
        self._device_pref = device
        self._model = None
        self.device = "unloaded"

    def _providers(self) -> list[str]:
        import onnxruntime

        if self._device_pref == "cpu":
            return [_CPU_EP]
        if _CUDA_EP in onnxruntime.get_available_providers():
            return [_CUDA_EP, _CPU_EP]
        return [_CPU_EP]

    def load(self) -> None:
        import onnx_asr

        providers = self._providers()
        self._model = onnx_asr.load_model(self._model_name, providers=providers)
        # onnxruntime silently drops the CUDA EP when CUDA/cuDNN libs fail to
        # load; report the provider the sessions actually got.
        active = _session_providers(self._model)
        self.device = "cuda" if _CUDA_EP in active else "cpu"

    def warmup(self) -> float:
        """One throwaway decode (CUDA kernels, arenas); returns its seconds."""
        rng = np.random.default_rng(0)
        audio = (rng.standard_normal(SAMPLE_RATE) * 0.01).astype(np.float32)
        t0 = time.monotonic()
        self.recognize(audio)
        return time.monotonic() - t0

    def recognize(self, audio: np.ndarray) -> str:
        """Decode 16 kHz float32 mono audio of any length."""
        if self._model is None:
            raise RuntimeError("model not loaded")
        parts = [
            self._model.recognize(chunk, sample_rate=SAMPLE_RATE).strip()
            for chunk in split_long(audio)
        ]
        return " ".join(p for p in parts if p)


def _session_providers(obj, depth: int = 4) -> set[str]:
    """Providers of every onnxruntime session reachable from ``obj``."""
    import onnxruntime

    if isinstance(obj, onnxruntime.InferenceSession):
        return set(obj.get_providers())
    if depth == 0 or not hasattr(obj, "__dict__"):
        return set()
    found: set[str] = set()
    for value in vars(obj).values():
        found |= _session_providers(value, depth - 1)
    return found


def _quietest(audio: np.ndarray, lo: int, hi: int) -> int:
    """Sample index at the centre of the lowest-energy window in [lo, hi)."""
    n = (hi - lo) // _QUIET_WINDOW
    if n < 1:
        return hi
    windows = audio[lo : lo + n * _QUIET_WINDOW].reshape(n, _QUIET_WINDOW)
    best = int(np.argmin(np.mean(windows * windows, axis=1)))
    return lo + best * _QUIET_WINDOW + _QUIET_WINDOW // 2


def split_long(
    audio: np.ndarray, max_s: float = MAX_CHUNK_S, search_s: float = SPLIT_SEARCH_S
) -> list[np.ndarray]:
    """Cut audio longer than ``max_s`` at the quietest point of the last
    ``search_s`` before each limit, so cuts land in pauses, not words."""
    max_n = int(max_s * SAMPLE_RATE)
    search_n = min(int(search_s * SAMPLE_RATE), max_n // 2)
    chunks: list[np.ndarray] = []
    start = 0
    while len(audio) - start > max_n:
        cut = _quietest(audio, start + max_n - search_n, start + max_n)
        chunks.append(audio[start:cut])
        start = cut
    chunks.append(audio[start:])
    return chunks


class _Recording:
    """Collects frames and counts speech frames (VAD) while recording."""

    def __init__(self, vad, onset: float) -> None:
        self._vad = vad
        self._onset = onset
        self.frames: list[np.ndarray] = []
        self.speech_frames = 0

    def add(self, frame: np.ndarray) -> None:
        self.frames.append(frame)
        if self._vad.prob(frame) >= self._onset:
            self.speech_frames += 1

    def speech_s(self) -> float:
        return self.speech_frames * len(self.frames[0]) / SAMPLE_RATE if self.frames else 0.0

    def audio(self) -> np.ndarray:
        return np.concatenate(self.frames) if self.frames else np.zeros(0, np.float32)


def _record(capture, recording: _Recording, stop_event: threading.Event, emit: Emit) -> None:
    emit("listening")
    last_drop_warn = 0.0
    while not stop_event.is_set():
        for frame in capture.get_frames(timeout=0.05):
            recording.add(frame)
        dropped = capture.take_dropped()
        if dropped and time.monotonic() - last_drop_warn > 5.0:
            emit("error", msg=f"audio overrun: dropped {dropped} chunks")
            last_drop_warn = time.monotonic()
    # The stop key lands right after the last word: keep what is queued.
    for frame in capture.get_frames(timeout=0.05):
        recording.add(frame)


def format_transcript(raw: str, cfg) -> str:
    """Session-fresh spacing/cleanup (same rules as streaming output)."""
    formatter = TextFormatter(
        sentence_trailing_space=cfg.typing.sentence_trailing_space,
        capitalize_sentences=cfg.typing.capitalize_sentences,
    )
    formatter.on_utterance_start()
    text = formatter.format_delta(raw)
    return text + formatter.end_utterance() if text else ""


def _type_text(cfg, text: str, emit: Emit) -> None:
    emitter = make_emitter(
        "commit",
        wtype_timeout_s=cfg.typing.wtype_timeout_s,
        wtype_delay_ms=cfg.typing.wtype_delay_ms,
        wtype_press_delay_ms=cfg.typing.wtype_press_delay_ms,
        electron_workaround=cfg.typing.electron_workaround,
        electron_classes=cfg.typing.electron_app_classes,
        backend=cfg.typing.backend,
    )
    try:
        if not emitter.emit(text):
            emit("error", msg="typing failed")
    finally:
        emitter.close()


def _transcribe(cfg, transcriber: Recognizer, rec: _Recording, emit: Emit) -> None:
    if rec.speech_s() < cfg.vad.min_speech_s:
        emit("log", msg=f"no speech detected ({rec.speech_s():.2f}s); nothing typed")
        return
    audio = rec.audio()
    t0 = time.monotonic()
    raw = transcriber.recognize(audio)
    decode_s = time.monotonic() - t0
    emit("log", msg=f"decoded {len(audio) / SAMPLE_RATE:.1f}s audio in {decode_s:.2f}s")
    text = format_transcript(raw, cfg)
    if text:
        _type_text(cfg, text, emit)
        emit("commit", text=text)


def run_batch_session(
    cfg,
    transcriber: Recognizer,
    captures,
    device: int | None,
    device_name: str | None,
    stop_event: threading.Event,
    emit: Emit,
) -> None:
    """Record until ``stop_event``, then decode once and type the result.

    ``captures`` is the worker's capture manager (acquire/release/invalidate);
    ``emit(ev, text=..., msg=...)`` reports protocol events to the tray.
    """
    try:
        recording = _Recording(make_vad(cfg.vad.backend), cfg.vad.onset)
        capture = captures.acquire(device, device_name)
        try:
            _record(capture, recording, stop_event, emit)
            captures.release()
        except Exception:
            captures.invalidate()
            raise
        _transcribe(cfg, transcriber, recording, emit)
    except Exception as e:
        emit("error", msg=f"session failed: {e}")
    finally:
        emit("stopped")
