"""Whole-recording dictation: record until stop, decode once, type once.

Opt-in engine (``engine: "parakeet-batch"``). The full recording is decoded
in one pass by Parakeet TDT, so pauses cannot split sentences; a 30 s
dictation decodes in ~0.15 s on GPU after the stop key.

Trade-off: no text appears until you stop. ``engine: "parakeet"`` runs the
same model through the live streaming engine.

The session flow (recording, speech count, overrun reports, the decode
decision and the event order) runs in Rust (``wldictate-core::batch``);
this module supplies the capture, VAD, model, formatter and typing.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np
from wldictate_native import batch_run_session

from . import lexicon_live
from .emitter import make_emitter
from .parakeet import (  # noqa: F401 - re-exported for worker/tests
    BATCH_DECODE_BUDGET_S,
    ParakeetTranscriber,
    split_long,
)
from .textproc import TextFormatter
from .vad import make_vad

Emit = Callable[..., None]


class Recognizer(Protocol):
    def recognize(self, audio: np.ndarray) -> str: ...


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
    batch_run_session(
        onset=cfg.vad.onset,
        min_speech_s=cfg.vad.min_speech_s,
        make_vad=lambda: make_vad(cfg.vad.backend),
        captures=captures,
        device=device,
        device_name=device_name,
        stop_event=stop_event,
        transcriber=transcriber,
        format=lambda raw: format_transcript(raw, cfg),
        type_text=lambda text: _type_text(cfg, text, emit),
        emit=emit,
        clock=time,
    )
