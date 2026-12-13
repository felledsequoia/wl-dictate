"""Parakeet live-engine adapter: token grouping, padding, interim stops."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wldictate.parakeet import (
    PAD_BUCKET_S,
    ParakeetTranscriber,
    drop_trailing_stop,
    pad_to_bucket,
    tokens_to_words,
)
from wldictate.transcriber import SAMPLE_RATE, Word

# Real onnx-asr output for "I saw at the Hamburg." (2 s LibriSpeech window).
TOKENS = [" I", " sa", "w", " at", " the", " H", "am", "b", "ur", "g", "."]
STARTS = [0.64, 0.96, 1.12, 1.36, 1.44, 1.6, 1.68, 1.84, 1.92, 2.0, 2.16]
ENDS = [0.96, 1.12, 1.28, 1.44, 1.6, 1.68, 1.84, 1.92, 2.0, 2.16, 2.2]
LOGPROBS = [-0.16, -0.01, 0.0, -0.12, -0.01, -0.34, 0.0, 0.0, 0.0, 0.0, -1.4]


def test_tokens_group_into_whisper_style_words():
    words = tokens_to_words(TOKENS, STARTS, ENDS, LOGPROBS)
    assert [w.text for w in words] == [" I", " saw", " at", " the", " Hamburg."]
    hamburg = words[-1]
    # Word end = last spoken token ('g' at 2.0) + one frame: neither the late
    # '.' token nor the TDT step skip ('g' ends 2.16) stretch it.
    assert hamburg.start == 1.6 and hamburg.end == pytest.approx(2.08)
    assert hamburg.prob == pytest.approx(math.exp(sum(LOGPROBS[5:]) / 6))


def test_tokens_without_end_times_or_logprobs():
    words = tokens_to_words([" hi", " there"], [0.1, 0.5], None, None)
    assert [(w.text, w.start, w.prob) for w in words] == [
        (" hi", 0.1, 1.0),
        (" there", 0.5, 1.0),
    ]
    assert [w.end for w in words] == pytest.approx([0.18, 0.58])
    assert tokens_to_words([], [], None, None) == []


def test_pad_to_bucket():
    bucket = int(PAD_BUCKET_S * SAMPLE_RATE)
    audio = np.ones(bucket + 5, np.float32)
    padded = pad_to_bucket(audio)
    assert len(padded) == 2 * bucket and padded.dtype == np.float32
    assert np.all(padded[: len(audio)] == 1) and not padded[len(audio) :].any()
    exact = np.ones(bucket, np.float32)
    assert pad_to_bucket(exact) is exact
    assert len(pad_to_bucket(np.zeros(0, np.float32))) == bucket


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        (" works.", " works"),
        (" wait...", " wait..."),
        (" why?", " why?"),
        (" ok", " ok"),
    ],
)
def test_drop_trailing_stop(last, expected):
    words = [Word(" it", 0.0, 0.2), Word(last, 0.2, 0.5, 0.7)]
    out = drop_trailing_stop(words)
    assert out[0] == words[0] and out[-1].text == expected and out[-1].prob == 0.7


def test_drop_trailing_stop_removes_bare_period_word():
    assert drop_trailing_stop([Word(" a", 0, 1), Word(".", 1, 1)]) == [Word(" a", 0, 1)]
    assert drop_trailing_stop([]) == []


class _Result:
    def __init__(self) -> None:
        self.tokens, self.timestamps = [" it", " works", "."], [0.1, 0.3, 0.6]
        self.end_timestamps, self.logprobs = [0.3, 0.6, 0.7], [0.0, 0.0, 0.0]


class _FakeTimestamped:
    def __init__(self) -> None:
        self.lengths: list[int] = []

    def recognize(self, audio, sample_rate):
        self.lengths.append(len(audio))
        return _Result()


def test_transcribe_pads_and_keeps_stop_only_on_final():
    t = ParakeetTranscriber()
    t._timestamped = fake = _FakeTimestamped()
    audio = np.zeros(SAMPLE_RATE, np.float32)
    assert [w.text for w in t.transcribe(audio)] == [" it", " works"]
    assert [w.text for w in t.transcribe(audio, final=True)] == [" it", " works."]
    assert fake.lengths == [int(PAD_BUCKET_S * SAMPLE_RATE)] * 2


def test_transcribe_requires_load():
    with pytest.raises(RuntimeError):
        ParakeetTranscriber().transcribe(np.zeros(10, np.float32))
