"""Verified buffer trims under Parakeet-like leading timestamps.

The fake decoder hears a synthetic word timeline: it recognizes a word only
if >= 60 % of its audio is in the window (a clipped word is lost or
garbled, like a real decoder), and it reports timestamps 0.12 s *before*
the acoustic word — the TDT behaviour that made timestamp-only cuts land
in the pause before the last trimmed word and duplicate it.
"""

from __future__ import annotations

import numpy as np
from test_streaming import Harness, W

from wldictate.streaming import SAMPLE_RATE
from wldictate.transcriber import FakeTranscriber

LEAD_S = 0.12  # reported timestamps run this far ahead of the audio
HEARD = 0.6  # fraction of a word that must be in the window
STREAM_S = 30.0
JOIN_MIN = int(0.25 * SAMPLE_RATE)  # zero run that marks a context join


def _timeline(seed: int) -> list[tuple[float, float]]:
    """Word spans: 0.15-0.4 s words; gaps of 0 (connected), 40 or 150 ms."""
    rng = np.random.default_rng(seed)
    spans, t = [], 0.3
    while t < STREAM_S - 1.0:
        dur = float(rng.uniform(0.15, 0.4))
        spans.append((t, t + dur))
        t += dur + float(rng.choice([0.0, 0.04, 0.15], p=[0.4, 0.3, 0.3]))
    return spans


def _audio(spans) -> np.ndarray:
    n = int(STREAM_S * SAMPLE_RATE)
    rng = np.random.default_rng(99)
    audio = (rng.standard_normal(n) * 1e-4).astype(np.float32)  # unique samples
    t = np.arange(n) / SAMPLE_RATE
    for k, (s, e) in enumerate(spans):
        i, j = int(s * SAMPLE_RATE), int(e * SAMPLE_RATE)
        audio[i:j] += 0.3 * np.sin(2 * np.pi * (180 + 15 * (k % 7)) * t[i:j])
    return audio


class TimelineFake(FakeTranscriber):
    def __init__(self, stream: np.ndarray, spans):
        super().__init__([])
        self._stream = stream
        self._spans = spans

    def _offset(self, audio: np.ndarray) -> int:
        for i in np.flatnonzero(self._stream == audio[0]):
            if np.array_equal(self._stream[i : i + 32], audio[:32]):
                return int(i)
        raise AssertionError("window not found in stream")

    def transcribe(self, audio, *, final=False, prompt=None):
        # Context decodes arrive as prefix + digital-zero join + buffer.
        zero = np.flatnonzero(audio == 0.0)
        if len(zero) >= JOIN_MIN:
            a, b = int(zero[0]), int(zero[-1]) + 1
            ctx = self._hear(audio[:a], 0.0)
            if ctx:
                # TDT can stamp the word that ends the context late, past
                # the middle of the join silence.
                late = (a + 0.7 * (b - a)) / SAMPLE_RATE
                ctx[-1] = W(ctx[-1].text, late, late + 0.08, 0.99)
            return ctx + self._hear(audio[b:], b / SAMPLE_RATE)
        return self._hear(audio, 0.0)

    def _hear(self, audio, shift):
        if len(audio) == 0:
            return []
        lo = self._offset(audio) / SAMPLE_RATE
        hi = lo + len(audio) / SAMPLE_RATE
        words = []
        for k, (s, e) in enumerate(self._spans):
            inside = max(0.0, min(e, hi) - max(s, lo))
            if inside >= HEARD * (e - s):
                rs = max(0.0, s - LEAD_S - lo)
                re_ = max(rs, e - LEAD_S - lo)
                words.append(W(f" w{k}", rs + shift, re_ + shift, 0.99))
        return words


def _run(seed: int, verify: bool, context_s: float = 0.0) -> tuple[list[str], int]:
    spans = _timeline(seed)
    stream = _audio(spans)
    h = Harness([], max_buffer_s=6.0, verify_trims=verify, audio_context_s=context_s)
    h.session._transcriber = TimelineFake(stream, spans)
    step = int(0.1 * SAMPLE_RATE)
    h.session.start_utterance()
    for i in range(0, len(stream) - step + 1, step):
        h.session.feed([stream[i : i + step]])
        h.t += 0.1
        h.session.tick()
        h.settle()
        h.session.tick()
    h.session.finalize()
    return h.text().split(), len(spans)


def _errors(words: list[str], n: int) -> int:
    expected = [f"w{k}" for k in range(n)]
    return sum(a != b for a, b in zip(words, expected)) + abs(len(words) - n)


def test_verified_trims_lose_and_duplicate_nothing():
    for seed in range(4):
        words, n = _run(seed, verify=True)
        assert words == [f"w{k}" for k in range(n)], f"seed {seed}"


def test_verified_trims_with_trim_context():
    """Trimmed audio decoded as context: its words never leak back in."""
    for seed in range(4):
        words, n = _run(seed, verify=True, context_s=4.0)
        assert words == [f"w{k}" for k in range(n)], f"seed {seed}"


def test_unverified_trims_fail_on_this_timeline():
    """Guards the scenario: without verification it must break somewhere."""
    assert sum(_errors(*_run(seed, verify=False)) for seed in range(4)) > 0


def test_context_split_drops_late_echo_but_keeps_genuine_repeat():
    h = Harness([])
    offset = int(2.0 * SAMPLE_RATE)
    words = [
        W(" by", 1.0, 1.1),
        W(" that", 1.9, 1.98),
        W(" that", 2.1, 2.2),
        W(" is", 2.3, 2.4),
    ]
    out = h.session._split_context(words, 1, offset, set_verdict=False, dup="that")
    assert [w.text for w in out] == [" that", " is"]  # the echo went, the repeat stayed
    out = h.session._split_context(words, 1, offset, set_verdict=False, dup=None)
    assert [w.text for w in out] == [" that", " that", " is"]
