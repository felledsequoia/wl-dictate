"""Parity for the Parakeet transcribe logic (docs/rust-port-harness.md):
Rust wldictate-core::parakeet_words vs tests/py_reference/parakeet.py
(token grouping, interim full stop, retry variants scored by lost speech,
long-recording split points), random inputs from fixed seeds."""

from __future__ import annotations

import random

import numpy as np
import pytest

import wldictate_native as native
from tests.py_reference import parakeet as ref
from wldictate import parakeet as prod
from wldictate.transcriber import SAMPLE_RATE, Word

SEEDS = range(300)
PIECES = [
    " the",
    " a",
    "b",
    "c",
    ",",
    ".",
    "?",
    " ",
    "'s",
    " ok",
    "...",
    " é",
    "1",
    "-",
    " Ω",
]


def _tokens(rng: random.Random, n: int):
    toks = [rng.choice(PIECES) for _ in range(n)]
    starts = sorted(round(rng.uniform(0, 6), 2) for _ in range(n))
    ends = (
        [s + rng.choice([0.0, 0.04, 0.08, 0.32]) for s in starts]
        if rng.random() < 0.7
        else None
    )
    lps = (
        [float(np.float32(-rng.random() * 3)) for _ in range(n)]
        if rng.random() < 0.7
        else None
    )
    return toks, starts, ends, lps


def _t(words) -> list[tuple]:
    return [(w.text, w.start, w.end, w.prob) for w in words]


@pytest.mark.parametrize("seed", SEEDS)
def test_tokens_to_words(seed):
    rng = random.Random(seed)
    args = _tokens(rng, rng.randint(0, 12))
    assert native.parakeet_tokens_to_words(*args) == _t(ref.tokens_to_words(*args))


@pytest.mark.parametrize("seed", SEEDS)
def test_drop_trailing_stop(seed):
    rng = random.Random(seed)
    words = [
        Word(rng.choice(PIECES) + rng.choice(["", ".", "..", ". ", " "]), 0.0, 1.0, 0.5)
        for _ in range(rng.randint(0, 3))
    ]
    assert native.parakeet_drop_trailing_stop(_t(words)) == _t(
        ref.drop_trailing_stop(words)
    )


def _speechy(rng: np.random.Generator, seconds: float) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    gain = np.repeat(rng.choice([0.0, 0.002, 0.3], size=n // 1600 + 1), 1600)[:n]
    return (rng.standard_normal(n) * gain).astype(np.float32)


class _FakeDecoder:
    """Deterministic per input: words spread over a random part of it."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.calls: list[tuple[int, float]] = []

    def __call__(self, audio):
        a = np.asarray(audio, dtype=np.float32)
        self.calls.append((len(a), float(np.sum(a, dtype=np.float64))))
        rng = random.Random(f"{self.seed}/{len(a)}/{len(self.calls)}")
        dur = len(a) / SAMPLE_RATE
        n = rng.randint(0, 10)
        cover = rng.choice([0.2, 0.6, 1.0])
        starts = sorted(round(rng.uniform(0, dur * cover), 2) for _ in range(n))
        toks = [rng.choice(PIECES) for _ in range(n)]
        lps = [float(np.float32(-rng.random())) for _ in range(n)]
        return toks, starts, [s + 0.08 for s in starts], lps


class _Ts:
    def __init__(self, fake):
        self.fake = fake

    def recognize(self, audio, sample_rate=SAMPLE_RATE):
        t, s, e, lp = self.fake(audio)

        class R:
            tokens, timestamps, end_timestamps, logprobs = t, s, e, lp

        return R


@pytest.mark.parametrize("seed", range(150))
def test_transcribe_variants(seed):
    rng = np.random.default_rng(seed)
    audio = _speechy(rng, float(rng.uniform(0, 7)))
    final = bool(seed % 2)
    py_fake, rs_fake = _FakeDecoder(seed), _FakeDecoder(seed)
    t = ref.ParakeetTranscriber()
    t._timestamped = _Ts(py_fake)
    want = _t(t.transcribe(audio, final=final))
    got = native.parakeet_transcribe(
        audio, final, lambda a: prod.tokens_to_words(*rs_fake(a))
    )
    assert rs_fake.calls == py_fake.calls
    assert got == want


@pytest.mark.parametrize("seed", range(40))
def test_split_points(seed):
    rng = np.random.default_rng(seed)
    audio = _speechy(rng, float(rng.uniform(1, 40)))
    max_s, search_s = float(rng.uniform(2, 12)), float(rng.uniform(0.05, 6))
    chunks = ref.split_long(audio, max_s, search_s)
    want = list(np.cumsum([len(c) for c in chunks[:-1]]))
    assert native.parakeet_split_points(audio, max_s, search_s) == want
