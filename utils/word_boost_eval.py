"""Evaluate decode-time word boosting vs post-recognition fixes.

Methods per clip set: plain, plain+fixes (exact rules learned from the
mistakes on train sentences / voice 0 only), boosted at several (weight,
start_scale). Metrics: WER, term accuracy, LibriSpeech regression, latency.

    CUDA_VISIBLE_DEVICES=1 HF_HOME=/mnt/SSD2/hf-cache HF_HUB_OFFLINE=1 \\
      .venv/bin/python utils/word_boost_eval.py /mnt/SSD2/wl-boost-clips LIBRI_WAV_DIR out.json
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_gpu_providers import edit_distance
from word_boost import install

from wldictate.wordfix import WordFixer

MODEL = "nemo-parakeet-tdt-0.6b-v2"
SR = 16000
PROVIDERS = (
    ["CPUExecutionProvider"]
    if os.environ.get("WB_CPU")
    else ["CUDAExecutionProvider", "CPUExecutionProvider"]
)
CONFIGS = [(3, 0.0, False), (4, 0.5, False), (6, 1.0, False)]
if os.environ.get("WB_TWO_STAGE"):  # NeMo-style: never override a blank
    CONFIGS = [
        (w, s, True) for w, s in [(2, 0.0), (4, 0.5), (8, 0.5), (8, 1.0), (12, 0.5)]
    ]


def norm(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split()


def load_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def learn_rules(pairs: list[tuple[str, str, list[str]]]) -> dict[str, str]:
    """(ref, hyp, terms) -> {heard words: term}, from exact term-sized
    replacements only; what a user would add after seeing each mistake."""
    rules: dict[str, str] = {}
    for ref, hyp, terms in pairs:
        r, h = norm(ref), norm(hyp)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, r, h, autojunk=False
        ).get_opcodes():
            span = " ".join(r[i1:i2])
            for term in terms:
                if op == "replace" and span == " ".join(norm(term)) and j2 > j1:
                    rules[" ".join(h[j1:j2])] = term
    return rules


def term_hits(ref: str, hyp: str, terms: list[str]) -> tuple[int, int]:
    h = " " + " ".join(norm(hyp)) + " "
    return sum(f" {' '.join(norm(t))} " in h for t in terms), len(terms)


def decode(m, audio: np.ndarray) -> str:
    return m.recognize(audio, sample_rate=SR)


def run_set(m, clips, audios) -> list[str]:
    return [decode(m, audios[c["wav"]]) for c in clips]


def score(clips, hyps, fixer: WordFixer | None = None) -> dict:
    err = words = hit = tot = 0
    for c, hyp in zip(clips, hyps, strict=True):
        text = fixer.apply(" ".join(norm(hyp))) if fixer else hyp
        err += edit_distance(norm(c["ref"]), norm(text))
        words += len(norm(c["ref"]))
        a, b = term_hits(c["ref"], text, c["terms"])
        hit, tot = hit + a, tot + b
    return {
        "wer": round(100 * err / words, 2),
        "term_acc": round(100 * hit / tot, 1) if tot else None,
    }


def latency(m, audios: list[np.ndarray]) -> float:
    ts = m.with_timestamps()
    for a in audios[:3]:
        ts.recognize(a, sample_rate=SR)
    t0 = time.monotonic()
    for _ in range(3):
        for a in audios:
            ts.recognize(a, sample_rate=SR)
    return 1000 * (time.monotonic() - t0) / (3 * len(audios))


def main(clip_dir: Path, libri_dir: Path, out: Path) -> None:
    import onnx_asr

    m = onnx_asr.load_model(MODEL, providers=PROVIDERS)
    clips = json.loads((clip_dir / "manifest.json").read_text())
    terms = sorted({t for c in clips for t in c["terms"]})
    audios = {c["wav"]: load_wav(c["wav"]) for c in clips}
    libri = [
        {"wav": str(w), "ref": w.with_suffix(".txt").read_text().strip(), "terms": []}
        for w in sorted(libri_dir.glob("*.wav"))
    ]
    audios.update({c["wav"]: load_wav(c["wav"]) for c in libri})
    slices = {
        "seen": lambda c: c["split"] == "train" and c["voice"] == 0,
        "new_voice": lambda c: c["split"] == "train" and c["voice"] != 0,
        "new_sentence": lambda c: c["split"] == "heldout" and c["voice"] == 0,
        "new_both": lambda c: c["split"] == "heldout" and c["voice"] != 0,
    }
    install(m, [], 0)
    plain = run_set(m, clips, audios)
    plain_libri = run_set(m, libri, audios)
    seen = [
        (c["ref"], h, c["terms"])
        for c, h in zip(clips, plain, strict=True)
        if slices["seen"](c)
    ]
    rules = learn_rules(seen)
    fixer = WordFixer(rules)
    res: dict = {
        "n_rules": len(rules),
        "rules": rules,
        "jargon": {},
        "libri": {},
        "latency_ms": {},
    }

    def add(name, hyps, libri_hyps, fx=None):
        row = {}
        for sl, pred in {
            **slices,
            "heldout_all": lambda c: not slices["seen"](c),
        }.items():
            idx = [i for i, c in enumerate(clips) if pred(c)]
            row[sl] = score([clips[i] for i in idx], [hyps[i] for i in idx], fx)
        row["all"] = score(clips, hyps, fx)
        res["jargon"][name] = row
        res["libri"][name] = score(libri, libri_hyps, fx)

    add("plain", plain, plain_libri)
    add("plain+fixes", plain, plain_libri, fixer)
    probe = [audios[c["wav"]] for c in clips if c["voice"] == 0][:20]
    res["latency_ms"]["plain"] = round(latency(m, probe), 1)
    for w, s, two in CONFIGS:
        name = f"boost w={w} start={s}{' 2stage' if two else ''}"
        install(m, terms, w, s, two)
        add(name, run_set(m, clips, audios), run_set(m, libri, audios))
        res["latency_ms"][name] = round(latency(m, probe), 1)
        print(name, res["jargon"][name]["heldout_all"], res["libri"][name], flush=True)
    out.write_text(json.dumps(res, indent=1))
    print("plain", res["jargon"]["plain"]["all"], res["libri"]["plain"])
    print("fixes", res["jargon"]["plain+fixes"], res["libri"]["plain+fixes"], rules)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
