"""Speech coverage check: did a decode transcribe all the speech it was given?

Parakeet TDT occasionally collapses: for some inputs greedy decoding emits
blanks for the whole window, or for a multi-second stretch of it (measured:
~1.5 % of live-sized windows, independent of padding). The collapse is
input-specific; the same speech at a slightly different length or offset
decodes fine; so the fix is detect-and-retry. Detection compares word
timestamps with where the audio actually has speech-level energy.

Implemented in Rust (``rust/wldictate-core/src/coverage.rs``); energy and
percentile math match numpy bit for bit (``npcompat.rs``).
"""

from __future__ import annotations

import numpy as np
import wldictate_native as _native
from wldictate_native import MAX_UNCOVERED_S

from .transcriber import Word

__all__ = ["MAX_UNCOVERED_S", "lost_speech", "speech_frames", "uncovered_speech_s"]


def _f32(audio: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(audio, dtype=np.float32)


def speech_frames(audio: np.ndarray) -> np.ndarray:
    """Boolean mask over 20 ms frames: True where the audio is speech-loud."""
    return np.asarray(_native.speech_frames(_f32(audio)), dtype=bool)


def uncovered_speech_s(audio: np.ndarray, words: list[Word]) -> float:
    """Seconds of speech-loud audio not within reach of any decoded word."""
    return _native.uncovered_speech_s(_f32(audio), words)


def lost_speech(audio: np.ndarray, words: list[Word]) -> float:
    """Seconds of speech the decode missed; an empty decode of audio with
    any speech-loud frames counts all of it."""
    return _native.lost_speech(_f32(audio), words)
