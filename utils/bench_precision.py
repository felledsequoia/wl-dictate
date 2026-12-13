"""fp32 vs fp16 Parakeet TDT v2: load, warm-up, VRAM, WER, decode latency.

Run once per variant in a fresh process (wl-dictate venv, ORT 1.32 + CUDA EP):
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python utils/bench_precision.py fp32|fp16 OUT.json

fp16 reads the model from $FP16_DIR (utils/parakeet_fp16.py output).
ALGO=EXHAUSTIVE|HEURISTIC|DEFAULT sets cudnn_conv_algo_search.
Clips: /mnt/SSD2/asrbench/data (LibriSpeech, 320 clips + refs.json).
Results: docs/fp16.md.
"""

import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path
import numpy as np
import onnx_asr

DATA = Path("/mnt/SSD2/asrbench/data")
FP16_DIR = Path(os.environ.get("FP16_DIR", "parakeet-fp16"))
LENGTHS_S = (2, 5, 10, 20)
REPS = 30


def gpu_mib():
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    ).stdout
    for line in out.splitlines():
        pid, mem = (x.strip() for x in line.split(","))
        if int(pid) == os.getpid():
            return int(mem)
    return -1


def load_wav(p):
    with wave.open(str(p)) as w:
        assert (
            w.getframerate() == 16000
            and w.getsampwidth() == 2
            and w.getnchannels() == 1
        )
        return (
            np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
            / 32768
        )


def main():
    variant, out = sys.argv[1], Path(sys.argv[2])
    algo = os.environ.get("ALGO")
    kw = dict(
        providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": algo})]
        if algo
        else ["CUDAExecutionProvider"]
    )
    t = time.perf_counter()
    if variant == "fp16":
        m = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v2", FP16_DIR, quantization="fp16", **kw
        )
    else:
        m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", **kw)
    load_s = time.perf_counter() - t
    refs = json.loads((DATA / "refs.json").read_text())
    names = list(refs)
    audio = {k: load_wav(DATA / f"{k}.wav") for k in names}
    long_clip = np.concatenate([audio[k] for k in names if k.startswith("long/")][:1])
    t = time.perf_counter()
    m.recognize(long_clip[: 16000 * 2])
    warm_s = time.perf_counter() - t
    lat = {}
    for sec in LENGTHS_S:  # live shape: re-decode a growing buffer
        x = long_clip[: 16000 * sec]
        m.recognize(x)
        ts = []
        for _ in range(REPS):
            t = time.perf_counter()
            m.recognize(x)
            ts.append((time.perf_counter() - t) * 1000)
        ts.sort()
        lat[sec] = {
            "p50": round(ts[len(ts) // 2], 1),
            "p95": round(ts[int(len(ts) * 0.95)], 1),
        }
    hyps = {}
    t0 = time.perf_counter()
    for k in names:
        t = time.perf_counter()
        hyps[k] = {"hyp": m.recognize(audio[k]), "secs": time.perf_counter() - t}
    meta = {
        "variant": variant,
        "load_s": round(load_s, 2),
        "warmup_s": round(warm_s, 2),
        "gpu_mib": gpu_mib(),
        "latency_ms": lat,
        "all_clips_s": round(time.perf_counter() - t0, 1),
    }
    out.write_text(json.dumps({"meta": meta, "clips": hyps}, indent=1))
    print(json.dumps(meta))


main()
