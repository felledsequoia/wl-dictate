"""Parity for the audio port (docs/rust-port-harness.md).

Real speech (both replay recordings) is brought to device rates the
capture can open (48/32 kHz: FIR decimation; 44.1/22.05 kHz: linear
fallback), split into callback-sized chunks and pushed through the native
and the reference resamplers: outputs must be identical, sample for
sample. Device enumeration and name resolution must agree with
``sounddevice`` (the reference) on this machine's PortAudio.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests import replay_harness as rh
from tests.py_reference import audio as ref
from wldictate import audio

FIXTURES = sorted(p.stem for p in rh.FIXTURES.glob("*.json"))


def _speech(name: str) -> np.ndarray:
    return rh.load(name)[1].astype(np.float32) / 32768.0


def _at_rate(x: np.ndarray, rate: int) -> np.ndarray:
    """Upsample by linear interpolation (test signal only)."""
    n = int(len(x) * rate / 16000)
    t = np.arange(n) * (16000 / rate)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


def _chunks(x: np.ndarray, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out, i = [], 0
    while i < len(x):
        n = 512 if seed == 0 else int(rng.integers(1, 2000))
        out.append(x[i : i + n])
        i += n
    return out


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("rate", [48000, 32000, 44100, 22050])
@pytest.mark.parametrize("seed", [0, 1])
def test_resampler_matches_reference(name, rate, seed):
    x = _at_rate(_speech(name)[: 16000 * 20], rate)
    got_r, want_r = audio._make_resampler(rate), ref._make_resampler(rate)
    assert type(got_r).__name__ == type(want_r).__name__
    got, want = [], []
    for c in _chunks(x, seed):
        g, w = got_r.process(c), want_r.process(c)
        assert g.dtype == w.dtype == np.float32
        got.append(g)
        want.append(w)
    got, want = np.concatenate(got), np.concatenate(want)
    assert len(got) == len(want) > 16000 * 19
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "numtaps,cutoff", [(127, 0.3), (127, 0.45), (127, 0.9 / 7), (31, 0.5)]
)
def test_taps_match_reference(numtaps, cutoff):
    np.testing.assert_array_equal(
        audio.lowpass_taps(numtaps, cutoff), ref.lowpass_taps(numtaps, cutoff)
    )


def test_queue_sizing_matches_reference():
    for rate in (8000, 16000, 22050, 32000, 44100, 48000, 96000):
        assert audio.AudioCapture._queue_chunks(rate) == ref.AudioCapture._queue_chunks(
            rate
        )


def test_devices_match_sounddevice():
    assert audio.list_input_devices() == ref.list_input_devices()
    names = [n for _, n, _ in ref.list_input_devices()]
    for q in [*names, *(n[:5] for n in names), "no-such-device-xyz", "7", "  3 "]:
        try:
            want = ("ok", ref.resolve_device(q))
        except ValueError as e:
            want = ("err", str(e))
        try:
            got = ("ok", audio.resolve_device(q))
        except ValueError as e:
            got = ("err", str(e))
        assert got == want, q
