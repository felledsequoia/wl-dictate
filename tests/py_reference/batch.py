"""REFERENCE ONLY: wldictate/batch.py before the Rust port (0824baa).

Whole-recording dictation: record until stop, decode once, type once.

Opt-in engine (``engine: "parakeet-batch"``). The full recording is decoded
in one pass by Parakeet TDT, so pauses cannot split sentences; a 30 s
dictation decodes in ~0.15 s on GPU after the stop key.

Trade-off: no text appears until you stop. ``engine: "parakeet"`` runs the
same model through the live streaming engine.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from wldictate import lexicon_live
from wldictate.emitter import make_emitter
from wldictate.parakeet import (  # noqa: F401 - re-exported for worker/tests
    BATCH_DECODE_BUDGET_S,
    ParakeetTranscriber,
    split_long,
)
from wldictate.textproc import TextFormatter
from wldictate.transcriber import SAMPLE_RATE
from wldictate.vad import make_vad

Emit = Callable[..., None]


class Recognizer(Protocol):
    def recognize(self, audio: np.ndarray) -> str: ...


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
        return (
            self.speech_frames * len(self.frames[0]) / SAMPLE_RATE
            if self.frames
            else 0.0
        )

    def audio(self) -> np.ndarray:
        return np.concatenate(self.frames) if self.frames else np.zeros(0, np.float32)


def _record(
    capture, recording: _Recording, stop_event: threading.Event, emit: Emit
) -> None:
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
        fixes=lexicon_live.fixes,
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
