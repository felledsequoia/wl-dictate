"""Parakeet engine gate for the Rust port (docs/rust-port-harness.md):
WER + decode latency of the Rust decode vs the onnx-asr reference.

One implementation per fresh process, on an idle GPU:
  CUDA_VISIBLE_DEVICES=1 uv run python utils/bench_parakeet_port.py native|ref OUT.json
parakeet.cpp (Vulkan, installed q8_0 add-on, GPU at $PCI):
  PCI=0000:0a:00.0 uv run python utils/bench_parakeet_port.py cpp-native|cpp-ref OUT.json
Score (WER with the Whisper English normalizer, like /mnt/SSD2/asrbench):
  uv run --with jiwer --with whisper-normalizer python \\
      utils/bench_parakeet_port.py score A.json B.json ...
Clips: /mnt/SSD2/asrbench/data (LibriSpeech, 320 clips + refs.json).
"""

from __future__ import annotations

import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA = Path("/mnt/SSD2/asrbench/data")
LENGTHS_S = (2, 5, 10, 20)
REPS = 30


def load_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return pcm.astype(np.float32) / 32768


def _cpp_engine(impl: str):
    import os

    if impl == "cpp-native":
        from wldictate.parakeet_cpp import ParakeetCppTranscriber
    else:
        from tests.py_reference.parakeet_cpp import ParakeetCppTranscriber
    addons = Path.home() / ".local/share/wl-dictate/addons"
    lib = next(addons.glob("vulkan-pk-*/libparakeet.so"))
    gguf = next(addons.glob("gguf-tdt-0.6b-v2-q8_0-*/*.gguf"))
    return ParakeetCppTranscriber(lib, gguf, pci=os.environ.get("PCI", ""))


def _engine(impl: str):
    if impl.startswith("cpp-"):
        t = _cpp_engine(impl)
        t0 = time.perf_counter()
        t.load()
        return t, time.perf_counter() - t0
    if impl == "native":
        from wldictate.parakeet import ParakeetTranscriber
    else:
        from tests.py_reference.parakeet import ParakeetTranscriber
    t = ParakeetTranscriber(device="cuda")
    t0 = time.perf_counter()
    t.load()
    return t, time.perf_counter() - t0


def _latency(t, clip: np.ndarray) -> dict:
    """Live shape: the same growing buffer re-decoded (bucketed words)."""
    lat = {}
    for sec in LENGTHS_S:
        x = clip[: 16000 * sec]
        t.transcribe(x)
        ts = []
        for _ in range(REPS):
            s = time.perf_counter()
            t.transcribe(x)
            ts.append((time.perf_counter() - s) * 1000)
        ts.sort()
        lat[sec] = {
            "p50": round(ts[len(ts) // 2], 1),
            "p95": round(ts[int(len(ts) * 0.95)], 1),
        }
    return lat


def run(impl: str, out: Path) -> None:
    t, load_s = _engine(impl)
    refs = json.loads((DATA / "refs.json").read_text())
    audio = {k: load_wav(DATA / f"{k}.wav") for k in refs}
    long_clip = next(audio[k] for k in refs if k.startswith("long/"))
    warm_s = t.warmup()
    lat = _latency(t, long_clip)
    hyps, t0 = {}, time.perf_counter()
    for k, x in audio.items():
        s = time.perf_counter()
        hyps[k] = {"hyp": t.recognize(x), "secs": time.perf_counter() - s}
    meta = {
        "impl": impl,
        "device": t.device,
        "load_s": round(load_s, 2),
        "warmup_s": round(warm_s, 2),
        "latency_ms": lat,
        "all_clips_s": round(time.perf_counter() - t0, 1),
    }
    out.write_text(json.dumps({"meta": meta, "clips": hyps}, indent=1))
    print(json.dumps(meta), flush=True)
    if impl.startswith("cpp-"):
        import os

        os._exit(0)  # ggml's Vulkan teardown crashes at exit (parakeet_cpp.py)


def score(paths: list[str]) -> None:
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    norm = EnglishTextNormalizer()
    refs = json.loads((DATA / "refs.json").read_text())
    for p in paths:
        d = json.loads(Path(p).read_text())
        c = d["clips"]
        ks = sorted(c)
        wer = 100 * jiwer.wer(
            [norm(refs[k]) for k in ks], [norm(c[k]["hyp"]) for k in ks]
        )
        print(f"{p}: n={len(ks)} WER {wer:.3f}%", json.dumps(d["meta"]))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2:])
    else:
        run(sys.argv[1], Path(sys.argv[2]))
