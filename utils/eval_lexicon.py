"""Measure the personal lexicon corrector (docs/lexicon.md).

Three steps, so the GPU is only used where needed:

  synth       text -> speech clips (needs kokoro-onnx + soundfile + scipy; run it with a
              scratch venv, or --tts espeak for the robotic espeak-ng voice)
  transcribe  clips -> Parakeet hypotheses JSON (the app's ParakeetTranscriber; run with
              CUDA_VISIBLE_DEVICES=1 HF_HOME=/mnt/SSD2/hf-cache HF_HUB_OFFLINE=1)
  score       hypotheses JSON -> WER / words changed, without and with the lexicon (CPU)

    .venv/bin/python utils/eval_lexicon.py transcribe DIR OUT.json   # DIR has NAME.wav + NAME.txt
    .venv/bin/python utils/eval_lexicon.py score OUT.json --lexicon terms+mined

Prints counts and percentages only; the mined words themselves are never printed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SAMPLE_RATE = 16000
SENTENCES = Path(__file__).with_name("jargon_eval_sentences.txt")
KOKORO_MODEL = Path("/mnt/nasirjones/py/kokoro-v1.0.onnx")
KOKORO_VOICES = Path("/mnt/SSD2/wl-jargon-clips/voices-v1.0.bin")
VOICES = ("af_heart", "am_michael", "bf_emma", "am_adam")
# Neutral jargon: what the spoken eval sentences contain (no personal words).
TERMS = (
    "harvestr wl-dictate vLLM Hyprland Parakeet Kubernetes PyTorch Ollama Qwen Kokoro Tailscale "
    "Proxmox Synology Wayland Quickshell Obsidian Playwright Camoufox Hyperliquid Nautilus Godot "
    "Mixamo Hermes Anthropic ruff"
).split()


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split()


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def write_wav(path: Path, audio, rate: int) -> None:
    import numpy as np

    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        audio = resample_poly(audio, SAMPLE_RATE, rate)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())


def synth(out: Path, tts: str) -> None:
    lines = [s.strip() for s in SENTENCES.read_text().splitlines() if s.strip()]
    out.mkdir(parents=True, exist_ok=True)
    kokoro = None
    if tts == "kokoro":
        from kokoro_onnx import Kokoro

        kokoro = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
    for i, line in enumerate(lines):
        base = out / f"{tts}-{i:03d}"
        if kokoro:
            samples, rate = kokoro.create(
                line, voice=VOICES[i % len(VOICES)], speed=1.0
            )
            write_wav(base.with_suffix(".wav"), samples, rate)
        else:
            subprocess.run(
                ["espeak-ng", "-s", "150", "-w", str(base.with_suffix(".wav")), line],
                check=True,
            )
        base.with_suffix(".txt").write_text(line + "\n")
    print(f"synthesized {len(lines)} clips with {tts} into {out}")


def read_wav16(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as f:
        rate, raw = f.getframerate(), f.readframes(f.getnframes())
        chans = f.getnchannels()
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    audio = audio.reshape(-1, chans).mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = np.interp(
            np.arange(0, len(audio) * SAMPLE_RATE / rate) * rate / SAMPLE_RATE,
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio


def transcribe(data: Path, out: Path, device: str = "auto") -> None:
    from wldictate.parakeet import ParakeetTranscriber

    model = ParakeetTranscriber(device=device)
    model.load()
    model.warmup()
    rows = []
    for wav in sorted(data.glob("*.wav")):
        hyp = " ".join(w.text for w in model.transcribe(read_wav16(wav), final=True))
        ref = wav.with_suffix(".txt").read_text().strip()
        rows.append({"name": wav.stem, "ref": ref, "hyp": hyp})
    out.write_text(json.dumps({"device": model.device, "rows": rows}, indent=1))
    print(f"transcribed {len(rows)} clips on {model.device} -> {out}")


def build_matcher(spec: str):
    from wldictate.lexicon import LexiconMatcher
    from wldictate.lexicon_live import read_mined

    entries: list[str] = []
    if "terms" in spec:
        entries += TERMS
    if "mined" in spec:
        entries += read_mined()
    return LexiconMatcher(entries), len(entries)


def term_hits(ref: str, text: str) -> tuple[int, int]:
    """(terms heard right, terms in the reference); case and hyphens ignored."""
    flat_ref, flat_text = " ".join(words(ref)), " ".join(words(text))
    hit = total = 0
    for term in TERMS:
        want = " ".join(words(term))
        n = len(re.findall(rf"\b{re.escape(want)}\b", flat_ref))
        total += n
        hit += min(n, len(re.findall(rf"\b{re.escape(want)}\b", flat_text)))
    return hit, total


def score(hyps: Path, spec: str) -> dict:
    rows = json.loads(hyps.read_text())["rows"]
    matcher, size = build_matcher(spec)
    ref_words = before = after = changed = 0
    t_total = 0.0
    hits = [0, 0, 0]  # right before, right after, total terms
    for row in rows:
        t0 = time.perf_counter()
        fixed = matcher.apply(row["hyp"])
        t_total += time.perf_counter() - t0
        b, n = term_hits(row["ref"], row["hyp"])
        a, _ = term_hits(row["ref"], fixed)
        hits[0] += b
        hits[1] += a
        hits[2] += n
        ref, hyp = words(row["ref"]), words(row["hyp"])
        ref_words += len(ref)
        before += edit_distance(ref, hyp)
        after += edit_distance(ref, words(fixed))
        changed += edit_distance(hyp, words(fixed))
    return {
        "lexicon": spec,
        "entries": size,
        "clips": len(rows),
        "ref_words": ref_words,
        "words_changed": changed,
        "wer_before_pct": round(100 * before / ref_words, 2),
        "wer_after_pct": round(100 * after / ref_words, 2),
        "terms": hits[2],
        "term_acc_before_pct": round(100 * hits[0] / max(hits[2], 1), 1),
        "term_acc_after_pct": round(100 * hits[1] / max(hits[2], 1), 1),
        "ms_per_clip": round(1000 * t_total / len(rows), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("out", type=Path)
    s.add_argument("--tts", choices=("kokoro", "espeak"), default="kokoro")
    t = sub.add_parser("transcribe")
    t.add_argument("data", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--device", default="auto", help="auto (CUDA) or cpu")
    c = sub.add_parser("score")
    c.add_argument("hyps", type=Path)
    c.add_argument(
        "--lexicon", default="terms+mined", help="terms, mined or terms+mined"
    )
    args = ap.parse_args()
    if args.cmd == "synth":
        synth(args.out, args.tts)
    elif args.cmd == "transcribe":
        transcribe(args.data, args.out, args.device)
    else:
        print(json.dumps(score(args.hyps, args.lexicon)))


if __name__ == "__main__":
    main()
