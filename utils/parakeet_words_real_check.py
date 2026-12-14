"""Real-model check of the Rust Parakeet transcribe logic: live-style
windows of LibriSpeech clips decoded through the production transcriber
(Rust retry/word logic) and the pre-port Python logic, same native model.

Usage: uv run python utils/parakeet_words_real_check.py [N_CLIPS]
"""

from __future__ import annotations

import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.py_reference import parakeet as ref  # noqa: E402
from wldictate.parakeet import ParakeetTranscriber  # noqa: E402

CLIPS = Path("/mnt/SSD2/asrbench/data")
WINDOW_STEP_S = 0.5


def load(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return data.astype(np.float32) / 32768.0


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    t = ParakeetTranscriber()
    t.load()
    t.warmup()  # unwarmed shapes would bill whichever side runs first
    old = ref.ParakeetTranscriber()
    old._timestamped = t._timestamped
    clips = sorted(CLIPS.glob("*/*.wav"))[:n]
    windows = same = 0
    t_new = t_old = 0.0
    for clip in clips:
        audio = load(clip)
        step = int(WINDOW_STEP_S * 16000)
        for end in [*range(step, len(audio), step * 4), len(audio)]:
            final = end == len(audio)
            a = audio[:end]
            t0 = time.monotonic()
            want = old.transcribe(a, final=final)
            t1 = time.monotonic()
            got = t.transcribe(a, final=final)
            t_new += time.monotonic() - t1
            t_old += t1 - t0
            windows += 1
            same += got == want
            if got != want:
                print("DIFF", clip.name, end, got, want)
    print(f"device={t.device} clips={len(clips)} windows={windows} identical={same}")
    print(f"total decode s: rust-logic={t_new:.2f} python-logic={t_old:.2f}")
    return 0 if same == windows else 1


if __name__ == "__main__":
    raise SystemExit(main())
