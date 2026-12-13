"""Accuracy/cost check for the hands-free keyword spotter.

Runs the real model (downloaded on first use, like the worker does) over
labelled clips and over long plain speech (false fires).

Clip names: ``<label>__<anything>.wav`` (16 kHz mono 16-bit) where label
starts with ``pos`` (contains the wake phrase), ``stop`` (contains the stop
phrase) or ``neg`` (contains neither).

usage: uv run python utils/kws_eval.py CLIP_DIR [LONG_SPEECH_DIR]
"""

from __future__ import annotations

import os
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wldictate.config import Config  # noqa: E402
from wldictate.handsfree import STOP_KEY, WAKE_KEY, build_spotter  # noqa: E402

FRAME = 512
PAD = np.zeros(8000, np.float32)


def read(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getframerate() != 16000:
            raise SystemExit(f"{path}: need 16 kHz")
        return (
            np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
            / 32768
        )


def spot(spotter, audio: np.ndarray) -> list[str]:
    stream = spotter.new_stream()
    audio = np.concatenate([PAD, audio, PAD, PAD])
    hits = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        hit = stream.feed(audio[i : i + FRAME])
        if hit:
            hits.append(hit)
    return hits


def main() -> None:
    clips = Path(sys.argv[1])
    spotter = build_spotter(Config().hands_free, print)
    tally: dict[str, list[int]] = {}
    for clip in sorted(clips.glob("*.wav")):
        label = clip.stem.split("__")[0]
        want = (
            WAKE_KEY
            if label.startswith("pos")
            else STOP_KEY
            if label.startswith("stop")
            else None
        )
        hits = spot(spotter, read(clip))
        row = tally.setdefault(label, [0, 0, 0])
        row[0] += 1
        row[1] += bool(want and want in hits)
        row[2] += any(h != want for h in hits)
    for label, (n, ok, wrong) in tally.items():
        print(f"{label:22s} n={n:3d} detected={ok:3d} wrong/false={wrong:3d}")
    if len(sys.argv) > 2:
        total, fires, cpu0 = 0.0, 0, time.process_time()
        for f in sorted(Path(sys.argv[2]).glob("*.wav")):
            audio = read(f)
            total += len(audio) / 16000
            fires += len(spot(spotter, audio))
        cpu = time.process_time() - cpu0
        print(
            f"long speech {total / 60:.1f} min: false fires={fires}, "
            f"CPU {100 * cpu / total:.1f}% of one core"
        )


if __name__ == "__main__":
    main()
