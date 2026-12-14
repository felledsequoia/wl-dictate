"""Whisper engine gate for the Rust port (docs/rust-port-harness.md):
WER + decode latency of Rust whisper.cpp vs Python faster-whisper
(CTranslate2) on the 320 LibriSpeech clips.

Run each implementation in a fresh process, on an idle GPU (check
nvidia-smi first); same model size, same GPU:
  CUDA_VISIBLE_DEVICES=1 /path/to/venv/bin/python utils/bench_whisper_port.py py small.en OUT.json
  CUDA_VISIBLE_DEVICES=1 WLD_WHISPER_LIB=.../libwlwhisper.so cargo run --release \\
      -p wldictate-engines --example bench_whisper -- small.en OUT.json   (in rust/)
Score (WER with the Whisper English normalizer, like /mnt/SSD2/asrbench):
  uv run --with jiwer --with whisper-normalizer python \\
      utils/bench_whisper_port.py score A.json B.json ...
Clips: /mnt/SSD2/asrbench/data (refs.json). Clips decode as the live
engine's final pass (beam 5 on CUDA); latency of the interim (greedy) and
final decode is also measured on 2/5/10/20 s prefixes of one long clip.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/mnt/SSD2/asrbench/data")
LENGTHS_S = (2, 5, 10, 20)
REPS = 30


def load_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return pcm.astype(np.float32) / 32768


def _transcriber_class():
    """transcriber.py by path: wldictate/__init__ needs the native module."""
    spec = importlib.util.spec_from_file_location(
        "wld_transcriber", ROOT / "wldictate" / "transcriber.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.FasterWhisperTranscriber


def _pcts(ts: list[float]) -> dict:
    ts = sorted(ts)
    return {
        "p50": round(ts[len(ts) // 2], 1),
        "p95": round(ts[int(len(ts) * 0.95)], 1),
    }


def _latency(t, clip: np.ndarray, final: bool) -> dict:
    lat = {}
    for sec in LENGTHS_S:
        x = clip[: 16000 * sec]
        t.transcribe(x, final=final)
        ts = []
        for _ in range(REPS):
            s = time.perf_counter()
            t.transcribe(x, final=final)
            ts.append((time.perf_counter() - s) * 1000)
        lat[sec] = _pcts(ts)
    return lat


def run(model: str, out: Path) -> None:
    t = _transcriber_class()(model_name=model, device="cuda")
    t0 = time.perf_counter()
    t.load()
    load_s = time.perf_counter() - t0
    refs = json.loads((DATA / "refs.json").read_text())
    audio = {k: load_wav(DATA / f"{k}.wav") for k in refs}
    long_clip = next(audio[k] for k in refs if k.startswith("long/"))
    warm_s = t.warmup()
    lat_i = _latency(t, long_clip, False)
    lat_f = _latency(t, long_clip, True)
    hyps, t0 = {}, time.perf_counter()
    for k, x in audio.items():
        s = time.perf_counter()
        words = t.transcribe(x, final=True)
        hyps[k] = {
            "hyp": "".join(w.text for w in words).strip(),
            "secs": time.perf_counter() - s,
        }
    meta = {
        "impl": "python-ctranslate2",
        "model": model,
        "device": f"{t.device}/{t.compute_type}",
        "load_s": round(load_s, 2),
        "warmup_s": round(warm_s, 2),
        "latency_ms_interim": lat_i,
        "latency_ms_final": lat_f,
        "all_clips_s": round(time.perf_counter() - t0, 1),
    }
    out.write_text(json.dumps({"meta": meta, "clips": hyps}, indent=1))
    print(json.dumps(meta), flush=True)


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
        ms = [c[k]["secs"] * 1000 for k in ks]
        print(f"{p}: n={len(ks)} WER {wer:.3f}% per-clip decode ms {_pcts(ms)}")
        print("   ", json.dumps(d["meta"]))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2:])
    else:
        run(sys.argv[2], Path(sys.argv[3]))
