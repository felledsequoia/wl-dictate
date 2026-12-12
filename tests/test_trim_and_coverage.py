"""Buffer-trim cut point (gap_cut) and the Parakeet collapse guard."""

from __future__ import annotations

import numpy as np
from test_streaming import Harness, W

from wldictate import parakeet
from wldictate.coverage import MAX_UNCOVERED_S, lost_speech, uncovered_speech_s
from wldictate.parakeet import ParakeetTranscriber
from wldictate.streaming import SAMPLE_RATE
from wldictate.trimcut import gap_cut
from wldictate.transcriber import FakeTranscriber

WORD_S, GAP_S = 0.4, 0.1  # one 0.4 s "word" (tone burst) every 0.5 s
PERIOD = WORD_S + GAP_S
# Parakeet-like timestamps: word ends overshoot one encoder frame into the
# gap (ParakeetTranscriber caps the TDT step skip at one frame).
END_OVERSHOOT_S = 0.08


def _stream(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    in_word = (t % PERIOD) < WORD_S
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    noise = np.random.default_rng(0).standard_normal(len(t)) * 1e-4
    return np.where(in_word, tone, noise).astype(np.float32)


def test_gap_cut_lands_in_the_gap_despite_overshooting_end():
    audio = _stream(3.0)
    word = W(" w2", 2 * PERIOD, 2 * PERIOD + WORD_S + END_OVERSHOOT_S)
    nxt = W(" w3", 3 * PERIOD, 3 * PERIOD + WORD_S)
    cut = gap_cut(audio, word, nxt) / SAMPLE_RATE
    assert 2 * PERIOD + WORD_S <= cut <= 3 * PERIOD  # inside the 0.1 s gap


def test_gap_cut_without_next_word_or_room():
    audio = _stream(2.0)
    word = W(" w0", 0.0, WORD_S)
    assert WORD_S <= gap_cut(audio, word, None) / SAMPLE_RATE <= PERIOD
    tiny = np.zeros(100, np.float32)
    assert 0 <= gap_cut(tiny, W(" x", 0.0, 1.0), None) <= len(tiny)


def test_trim_never_loses_the_word_after_the_cut():
    """Long utterance with overshooting word ends: every word survives.

    The fake decoder, like a real one, cannot recognize a word whose onset
    was cut off: a word appears only if its full span is in the window.
    """
    stream = _stream(16.0)
    h = Harness([], max_buffer_s=6.0)
    fed = [0]  # samples fed so far (the decoder's audio clock)

    class TimelineFake(FakeTranscriber):
        def transcribe(self, audio, *, final=False, prompt=None):
            start = (fed[0] - len(audio)) / SAMPLE_RATE
            end = fed[0] / SAMPLE_RATE
            words, j = [], 0
            while j * PERIOD + WORD_S <= end:
                if j * PERIOD >= start - 1e-6:
                    s = j * PERIOD - start
                    words.append(W(f" w{j}", s, s + WORD_S + END_OVERSHOOT_S))
                j += 1
            return words

    h.session._transcriber = TimelineFake([])
    step = int(0.1 * SAMPLE_RATE)
    h.session.start_utterance()
    for i in range(0, len(stream) - step + 1, step):
        h.session.feed([stream[i : i + step]])
        fed[0] += step
        h.t += 0.1
        h.session.tick()
        h.settle()
        h.session.tick()
    assert h.session._trimmed_raw or len(h.session._buffer) <= 7.5 * SAMPLE_RATE
    h.session.finalize()
    words = h.text().split()
    assert words == [f"w{i}" for i in range(len(words))]
    assert len(words) >= 30


def test_coverage_flags_untranscribed_speech():
    audio = _stream(4.0)
    all_words = [W(f" w{j}", j * PERIOD, j * PERIOD + WORD_S) for j in range(8)]
    assert uncovered_speech_s(audio, all_words) == 0.0
    assert lost_speech(audio, all_words[:3]) > MAX_UNCOVERED_S  # 2.5 s lost
    assert lost_speech(audio, []) > MAX_UNCOVERED_S
    silence = (np.random.default_rng(1).standard_normal(SAMPLE_RATE) * 1e-4).astype(
        np.float32
    )
    assert lost_speech(silence, []) == 0.0
    assert lost_speech(np.zeros(SAMPLE_RATE, np.float32), []) == 0.0


def test_parakeet_retries_a_collapsed_decode(monkeypatch):
    audio = _stream(3.0)
    good = [W(f" w{j}", j * PERIOD, j * PERIOD + WORD_S) for j in range(6)]
    calls: list[int] = []

    def fake_words(self, padded):
        calls.append(len(padded))
        return [] if len(calls) == 1 else good  # first shape collapses

    monkeypatch.setattr(ParakeetTranscriber, "_words", fake_words)
    t = ParakeetTranscriber()
    t._timestamped = object()
    assert [w.text for w in t.transcribe(audio, final=True)] == [w.text for w in good]
    assert len(calls) == 2 and calls[1] > calls[0]  # retried with a longer shape


def test_parakeet_no_retry_when_covered(monkeypatch):
    audio = _stream(3.0)
    good = [W(f" w{j}", j * PERIOD, j * PERIOD + WORD_S) for j in range(6)]
    calls: list[int] = []
    monkeypatch.setattr(
        ParakeetTranscriber, "_words", lambda self, p: calls.append(len(p)) or good
    )
    t = ParakeetTranscriber()
    t._timestamped = object()
    t.transcribe(audio)
    assert len(calls) == 1


def test_parakeet_keeps_best_variant_when_all_lose_speech(monkeypatch):
    audio = _stream(3.0)
    partial = [W(" w0", 0.0, WORD_S)]
    outputs = iter([[], partial, [], []])
    monkeypatch.setattr(ParakeetTranscriber, "_words", lambda self, p: next(outputs))
    t = ParakeetTranscriber()
    t._timestamped = object()
    assert [w.text for w in t.transcribe(audio, final=True)] == [" w0"]
    assert parakeet.MAX_UNCOVERED_S == MAX_UNCOVERED_S
