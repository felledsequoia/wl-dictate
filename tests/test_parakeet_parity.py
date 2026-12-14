"""Parity for the Parakeet port (docs/rust-port-harness.md): the Rust
engine and the onnx-asr reference decode the same windows of the recorded
replay fixtures to the same text and the same timestamped words.

CPU only, so it runs anywhere the model is cached; skipped otherwise. The
CUDA comparison (194 clips) is in docs/rust-port-log.md."""

from __future__ import annotations

import numpy as np
import pytest

from tests.py_reference import parakeet as ref
from wldictate import parakeet

FIXTURES = "tests/fixtures/replay"
WINDOW_S = 6


def _cached() -> bool:
    try:
        from onnx_asr.model_specs import create_asr_resolver

        r = create_asr_resolver(parakeet.PARAKEET_DEFAULT_MODEL)
        r._download_model(None, local_files_only=True)
    except Exception:
        return False
    return True


pytestmark = pytest.mark.skipif(not _cached(), reason="Parakeet model not cached")


@pytest.fixture(scope="module")
def engines():
    a = parakeet.ParakeetTranscriber(device="cpu")
    a.load()
    b = ref.ParakeetTranscriber(device="cpu")
    b.load()
    assert a.device == b.device == "cpu"
    return a, b


def _windows() -> list[np.ndarray]:
    out = []
    for name in ("commit_rollover", "correcting_trim"):
        pcm = np.load(f"{FIXTURES}/{name}.npz")["pcm"]
        x = pcm.astype(np.float32) / (32768.0 if pcm.dtype == np.int16 else 1.0)
        n = WINDOW_S * parakeet.SAMPLE_RATE
        out += [x[i : i + n] for i in range(0, len(x) - n + 1, 2 * n)]
    return out


def test_words_and_text_match(engines):
    a, b = engines
    windows = _windows()
    assert len(windows) >= 8
    spoken = 0
    for x in windows:
        assert a.recognize(x) == b.recognize(x)
        for final in (False, True):
            wa, wb = a.transcribe(x, final=final), b.transcribe(x, final=final)
            assert [(w.text, w.start, w.end) for w in wa] == [
                (w.text, w.start, w.end) for w in wb
            ]
            # The preprocessor differs on the CPU (ONNX STFT vs NumPy rfft).
            assert [w.prob for w in wa] == pytest.approx([w.prob for w in wb], abs=1e-3)
        spoken += bool(wa)
    assert spoken >= len(windows) // 2


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # reference: 0/0 on empty input
def test_silence_and_tiny_inputs(engines):
    a, b = engines
    for n in (0, 1, 160, 16000):
        x = np.zeros(n, np.float32)
        assert a.recognize(x) == b.recognize(x)
        assert a.transcribe(x, final=True) == b.transcribe(x, final=True)
