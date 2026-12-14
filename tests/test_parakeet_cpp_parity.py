"""Parity for the parakeet.cpp port (docs/rust-port-harness.md).

doc_to_words: Rust vs the ctypes-era Python on generated timestamp
documents. Live decode: Rust vs ctypes on the recorded replay fixtures, when
the Vulkan add-on is installed (skipped otherwise; the 194-clip comparison
is in docs/rust-port-log.md)."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from tests.py_reference import parakeet_cpp as ref
from wldictate import parakeet_cpp

_CHARS = "abc.,?!;: "


def _doc(rng: random.Random) -> dict:
    t = lambda: rng.randint(0, 400) * 0.08  # noqa: E731
    words = []
    for s in sorted(t() for _ in range(rng.randint(0, 8))):
        w = {"w": "".join(rng.choices(_CHARS, k=rng.randint(0, 6))), "start": s}
        w["end"] = s + t()
        if rng.random() < 0.5:
            w["conf"] = rng.random()
        words.append(w)
    tokens = [{"t": x} for x in sorted(t() for _ in range(rng.randint(0, 20)))]
    doc: dict = {"words": words, "tokens": tokens}
    if rng.random() < 0.5:
        doc["frame_sec"] = rng.choice([0.0, 0.04, 0.08])
    return doc


def test_doc_to_words_matches():
    rng = random.Random(1234)
    for _ in range(2000):
        doc = _doc(rng)
        assert parakeet_cpp.doc_to_words(doc) == ref.doc_to_words(doc), doc


def test_doc_to_words_missing_keys_raise():
    with pytest.raises(ValueError):
        parakeet_cpp.doc_to_words({"words": [{"start": 0.0, "end": 1.0}]})


_ADDONS = Path.home() / ".local/share/wl-dictate/addons"
_LIB = next(_ADDONS.glob("vulkan-pk-*/libparakeet.so"), None)
_GGUF = next(_ADDONS.glob("gguf-tdt-0.6b-v2-*/*.gguf"), None)

# ggml's Vulkan teardown crashes at interpreter exit, so the live decode
# runs in a child that leaves with os._exit.
_CHILD = """
import os, sys
import numpy as np
sys.path.insert(0, ".")
from wldictate import parakeet_cpp as N
from tests.py_reference import parakeet_cpp as R
from pathlib import Path
lib, gguf = Path(sys.argv[1]), Path(sys.argv[2])
a = N.ParakeetCppTranscriber(lib, gguf); a.load()
b = R.ParakeetCppTranscriber(lib, gguf); b.load()
bad = 0
for f in ("commit_rollover", "correcting_trim"):
    x = np.load(f"tests/fixtures/replay/{f}.npz")["pcm"].astype(np.float32)
    for i in range(0, len(x) - 96000 + 1, 192000):
        w = x[i : i + 96000]
        bad += a.recognize(w) != b.recognize(w)
        bad += a.transcribe(w, final=True) != b.transcribe(w, final=True)
print("BAD", bad, flush=True)
os._exit(0)
"""


@pytest.mark.skipif(_LIB is None or _GGUF is None, reason="Vulkan add-on not installed")
def test_live_decode_matches():
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(_LIB), str(_GGUF)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert "BAD 0" in out.stdout, out.stdout + out.stderr[-2000:]
