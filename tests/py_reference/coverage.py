"""REFERENCE ONLY: wldictate/coverage.py before the Rust port (a5acd37).
Parity oracle for the replay and parity tests. Do not import from app code.

Speech coverage check: did a decode transcribe all the speech it was given?

Parakeet TDT occasionally collapses: for some inputs greedy decoding emits
blanks for the whole window, or for a multi-second stretch of it (measured:
~1.5 % of live-sized windows, independent of padding). The collapse is
input-specific; the same speech at a slightly different length or offset
decodes fine; so the fix is detect-and-retry. Detection compares word
timestamps with where the audio actually has speech-level energy.
"""

from __future__ import annotations

import numpy as np

from wldictate.transcriber import SAMPLE_RATE, Word

_FRAME = SAMPLE_RATE // 50  # 20 ms energy frames
#: A frame is speech if it is this far above the window's noise floor...
_SPEECH_OVER_FLOOR_DB = 18.0
#: ...and above this absolute level (quiet room tone never counts).
_SPEECH_MIN_DBFS = -50.0
#: Noise floor = this percentile of the non-silent frames' levels.
_FLOOR_PERCENTILE = 10
#: Speech within this distance of a word counts as covered by it (word
#: timestamps are frame-quantized; onsets/releases spill past them).
_WORD_SLACK_S = 0.35
#: Uncovered speech above this means the decode lost words. Biased toward
#: sensitivity: a false alarm only costs a retry decode (~30 ms on GPU).
MAX_UNCOVERED_S = 0.3


def speech_frames(audio: np.ndarray) -> np.ndarray:
    """Boolean mask over 20 ms frames: True where the audio is speech-loud."""
    n = len(audio) // _FRAME
    if n == 0:
        return np.zeros(0, bool)
    frames = audio[: n * _FRAME].reshape(n, _FRAME).astype(np.float64)
    power = np.mean(frames * frames, axis=1)
    live = power > 0  # digital zeros (padding, context joins) are not audio
    if not live.any():
        return np.zeros(n, bool)
    db = np.full(n, -np.inf)
    db[live] = 10 * np.log10(power[live])
    floor = np.percentile(db[live], _FLOOR_PERCENTILE)
    threshold = max(floor + _SPEECH_OVER_FLOOR_DB, _SPEECH_MIN_DBFS)
    return db > threshold


def uncovered_speech_s(audio: np.ndarray, words: list[Word]) -> float:
    """Seconds of speech-loud audio not within reach of any decoded word."""
    mask = speech_frames(audio)
    if not mask.any():
        return 0.0
    covered = np.zeros(len(mask), bool)
    frame_s = _FRAME / SAMPLE_RATE
    for w in words:
        lo = max(0, int((w.start - _WORD_SLACK_S) / frame_s))
        hi = min(len(mask), int((w.end + _WORD_SLACK_S) / frame_s) + 1)
        covered[lo:hi] = True
    return float(np.count_nonzero(mask & ~covered)) * frame_s


def lost_speech(audio: np.ndarray, words: list[Word]) -> float:
    """Seconds of speech the decode missed; an empty decode of audio with
    any speech-loud frames counts all of it (in short, speech-dense windows
    the noise floor estimate sits inside the speech and undercounts)."""
    if words:
        return uncovered_speech_s(audio, words)
    mask = speech_frames(audio)
    live = np.count_nonzero(mask)
    if live:
        return max(live * _FRAME / SAMPLE_RATE, MAX_UNCOVERED_S + 0.01)
    return 0.0
