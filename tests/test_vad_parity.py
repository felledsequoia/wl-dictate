"""Parity for the VAD port (docs/rust-port-harness.md).

Real audio: every 32 ms frame of both replay recordings goes through the
native and the reference Silero and energy VADs; probabilities must be
identical (both run the same ONNX Runtime version, single-threaded).
The gate runs on top of each with the production settings, and on
seeded random probability streams under swept settings (including float
and half-frame values that hit Python's half-to-even rounding). Gate
outputs are compared as frame indices, so frame identity is checked too.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from tests import replay_harness as rh
from tests.py_reference import vad as ref
from wldictate import vad

FIXTURES = sorted(p.stem for p in rh.FIXTURES.glob("*.json"))


def _frames(name: str) -> list[np.ndarray]:
    pcm = rh.load(name)[1]
    return [rh.frame_of(pcm, i) for i in range(len(pcm) // rh.FRAME)]


def _synthetic(seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(400):
        amp = (0.0, 1e-4, 4e-3, 0.02, 0.3)[(i // 13) % 5]
        out.append((rng.standard_normal(vad.FRAME_SAMPLES) * amp).astype(np.float32))
    return out


def _run_gate(gate, frames) -> list:
    ids = {id(f): i for i, f in enumerate(frames)}
    out = []
    for f in frames:
        r = gate.process(f)
        out.append(_flat(r, ids))
    out.append(_flat(gate.flush(), ids))
    return out


def _flat(r, ids) -> tuple:
    return (
        [ids[id(f)] for f in r.speech_frames],
        r.utterance_started,
        r.utterance_ended,
        r.forced,
        r.utterance_maybe_ended,
        r.speculation_cancelled,
        r.utterance_restarted,
    )


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("kind", ["silero", "energy"])
def test_probabilities_and_gate_match_reference(name, kind):
    frames = _frames(name) + _synthetic(len(name))
    make = {"silero": "StreamingSileroVAD", "energy": "EnergyVAD"}[kind]
    got_v, want_v = getattr(vad, make)(), getattr(ref, make)()
    got = [got_v.prob(f) for f in frames]
    want = [want_v.prob(f) for f in frames]
    assert got == want
    assert sum(p >= 0.5 for p in got) > 50  # recordings contain speech
    gates = [
        m.VadGate(
            getattr(m, make)(), min_silence_ms=500, pre_roll_ms=320, max_utterance_s=6.0
        )
        for m in (vad, ref)
    ]
    g, w = (_run_gate(x, frames) for x in gates)
    assert g == w
    assert sum(r[1] for r in g) >= 3  # several utterances started


class Scripted:
    def __init__(self, probs):
        self.probs = list(probs)

    def prob(self, frame):
        return self.probs.pop(0)

    def reset(self):
        pass


@pytest.mark.parametrize("seed", range(40))
def test_gate_matches_reference_on_swept_settings(seed):
    rng = random.Random(seed)
    kw = dict(
        onset=rng.choice([0.3, 0.5, 0.7]),
        offset=rng.choice([0.2, 0.35, 0.5]),
        onset_frames=rng.choice([0, 1, 2, 3, 2.5]),
        min_silence_ms=rng.choice([16, 48, 80, 128, 500, 250.0]),
        pre_roll_ms=rng.choice([0, 16, 48, 96, 320, 100.0]),
        max_utterance_s=rng.choice([0.016, 0.32, 1.0, 28.0]),
        speculative_silence_ms=rng.choice([0, 16, 48, 200, 600]),
    )
    n = 600
    probs = [rng.choice([0.0, 0.1, 0.3, 0.35, 0.5, 0.6, 0.9, 1.0]) for _ in range(n)]
    # Runs of speech and silence, not just noise.
    probs = [probs[i // rng.randint(1, 8)] for i in range(n)]
    frames = [np.full(4, i, np.float32) for i in range(n)]
    got = _run_gate(vad.VadGate(Scripted(probs), **kw), frames)
    want = _run_gate(ref.VadGate(Scripted(probs), **kw), frames)
    assert got == want
