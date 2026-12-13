"""The numpy FIR decimator: chunk-boundary safe, low-pass, unit DC gain."""

import numpy as np

from wldictate.audio import _FirDecimator, lowpass_taps


def _one_shot(x: np.ndarray, factor: int) -> np.ndarray:
    taps = lowpass_taps(_FirDecimator.NUMTAPS, 0.9 / factor)
    y = np.convolve(x.astype(np.float64), taps)[: len(x)]  # zero initial state
    return y[::factor].astype(np.float32)


def test_chunked_output_equals_one_shot_filter():
    x = np.random.default_rng(1).standard_normal(48000 * 2).astype(np.float32)
    dec = _FirDecimator(3)
    chunked = np.concatenate([dec.process(c) for c in np.array_split(x, 41)])
    np.testing.assert_allclose(chunked, _one_shot(x, 3), atol=1e-6)


def test_taps_pass_dc_and_block_above_cutoff():
    taps = lowpass_taps(127, 0.3)
    assert abs(taps.sum() - 1.0) < 1e-12
    freqs = np.fft.rfftfreq(4096) * 2  # fraction of Nyquist
    gain = np.abs(np.fft.rfft(taps, 4096))
    assert gain[freqs < 0.25].min() > 0.99
    assert gain[freqs > 0.4].max() < 0.01


def test_empty_chunk_keeps_state():
    dec = _FirDecimator(2)
    assert len(dec.process(np.zeros(0, dtype=np.float32))) == 0
    assert len(dec.process(np.ones(10, dtype=np.float32))) == 5
