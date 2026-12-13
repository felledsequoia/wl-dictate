"""Rust port parity for the audio-side pure logic (coverage, trimcut):
wldictate_native against the Python kept in tests/py_reference/, on many
generated inputs. Real decode windows are covered by tests/test_replay.py."""

import random

import numpy as np
import pytest

native = pytest.importorskip("wldictate_native")

from tests.py_reference import coverage as py_coverage  # noqa: E402
from tests.py_reference import trimcut as py_trimcut  # noqa: E402
from wldictate import coverage, trimcut  # noqa: E402
from wldictate.transcriber import Word  # noqa: E402

SEED = 4242
RATE = 16000


def _audio(rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
    """Segments of digital zeros, room tone, tones and loud noise."""
    parts = []
    for _ in range(rng.randint(0, 6)):
        n = rng.choice([0, 1, 319, 320, 321, rng.randint(1, 3 * RATE)])
        kind = rng.choice(["zero", "tone", "noise", "speech", "denormal"])
        if kind == "zero":
            parts.append(np.zeros(n, np.float32))
        elif kind == "tone":
            parts.append(
                rng.uniform(1e-5, 0.9) * np.sin(np.arange(n) * rng.uniform(0.01, 1.0))
            )
        elif kind == "denormal":
            parts.append(np.full(n, 1e-42))
        else:
            amp = rng.uniform(1e-4, 1e-2) if kind == "noise" else rng.uniform(0.05, 1.0)
            parts.append(nrng.standard_normal(n) * amp)
    if not parts:
        return np.zeros(0, np.float32)
    return np.concatenate(parts).astype(np.float32)


def _words(rng: random.Random, dur: float) -> list[Word]:
    out, t = [], rng.uniform(-0.5, 0.5)
    for _ in range(rng.randint(0, 8)):
        start = t + rng.uniform(-0.2, 1.0)
        end = start + rng.uniform(0.0, 0.8)
        text = rng.choice([" a", " b.", " c?", "d!  ", " e", ".", " f\u3000"])
        out.append(Word(text, start, end, rng.random()))
        t = end
    if rng.random() < 0.1:
        out.append(Word(" late", dur + 2.0, dur + 3.0, 1.0))
    return out


def test_coverage_parity():
    rng, nrng = random.Random(SEED), np.random.default_rng(SEED)
    bad = []
    for _ in range(1500):
        audio = _audio(rng, nrng)
        words = _words(rng, len(audio) / RATE)
        if not np.array_equal(
            coverage.speech_frames(audio), py_coverage.speech_frames(audio)
        ):
            bad.append(("mask", len(audio)))
        for fn in ("uncovered_speech_s", "lost_speech"):
            for ws in (words, []):
                got = getattr(coverage, fn)(audio, ws)
                want = getattr(py_coverage, fn)(audio, ws)
                if got != want:
                    bad.append((fn, len(audio), ws, got, want))
    assert not bad, bad[:5]


def test_gap_cut_parity():
    rng, nrng = random.Random(SEED + 1), np.random.default_rng(SEED + 1)
    bad = []
    for _ in range(2000):
        audio = _audio(rng, nrng)
        words = _words(rng, len(audio) / RATE) or [Word(" x", 0.1, 0.2, 1.0)]
        for i, w in enumerate(words):
            nxt = words[i + 1] if i + 1 < len(words) else None
            got, want = (
                trimcut.gap_cut(audio, w, nxt),
                py_trimcut.gap_cut(audio, w, nxt),
            )
            if got != want:
                bad.append((len(audio), w, nxt, got, want))
    assert not bad, bad[:5]


def test_candidate_indices_parity():
    rng = random.Random(SEED + 2)
    ends = (".", "!", "?")
    for _ in range(3000):
        words = _words(rng, 10.0)
        assert trimcut.candidate_indices(words, ends) == py_trimcut.candidate_indices(
            words, ends
        )


def test_verify_cut_parity():
    rng, nrng = random.Random(SEED + 3), np.random.default_rng(SEED + 3)
    texts = [" left", " right", " Left.", " other"]

    for _ in range(1000):
        audio = _audio(rng, nrng)
        answers = {}

        def decode(chunk, log):
            key = (len(chunk), float(np.sum(chunk, dtype=np.float64)))
            if key not in answers:
                answers[key] = [
                    Word(rng.choice(texts), 0, 0.1, 1.0)
                    for _ in range(rng.randint(0, 2))
                ]
            log.append(key)
            return answers[key]

        cut = rng.randint(0, len(audio) + 10)
        right = rng.choice(["right", "left", None])
        norm = lambda s: s.strip().strip(".").lower()  # noqa: E731
        log_py, log_rs = [], []
        want = py_trimcut.verify_cut(
            lambda a: decode(a, log_py), audio, cut, "left", right, norm
        )
        got = trimcut.verify_cut(
            lambda a: decode(a, log_rs), audio, cut, "left", right, norm
        )
        assert (got, log_rs) == (want, log_py)
