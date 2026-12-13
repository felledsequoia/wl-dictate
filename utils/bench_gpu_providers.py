"""Benchmark Parakeet on one GPU/CPU backend, live-style.

Answers "CUDA or Vulkan (WebGPU) for Parakeet?" with the numbers that matter
for live dictation: the delay of each re-decode of a growing window, not
just whole-file throughput.

Data: a directory of ``NAME.wav`` (16 kHz mono) + ``NAME.txt`` pairs. Clips
are joined in groups (0.4 s silence between) so windows reach ~20-30 s, like
a long live utterance.

Usage (one provider per process; models are large):
    .venv/bin/python utils/bench_gpu_providers.py DATA_DIR cuda
    .venv/bin/python utils/bench_gpu_providers.py DATA_DIR webgpu --ep-dir DIR
    .venv/bin/python utils/bench_gpu_providers.py DATA_DIR cpu
    .venv/bin/python utils/bench_gpu_providers.py DATA_DIR vulkan-q8_0  # parakeet.cpp

Pin the GPU on a shared box: CUDA_VISIBLE_DEVICES=1 (CUDA) or
GGML_VK_VISIBLE_DEVICES=1 (Vulkan).

``--ep-dir``: folder holding ``onnxruntime_ep_webgpu`` (pip --target dir).
Prints one JSON line with load, warmup, decode-delay percentiles and WER.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wldictate.parakeet import ParakeetTranscriber

SAMPLE_RATE = 16000
GROUP = 4  # clips per joined item
GAP_S = 0.4
STEP_S = 0.5  # live window growth per decode
FIRST_S = 1.0


def load_items(data_dir: Path) -> list[tuple[np.ndarray, str]]:
    wavs = sorted(data_dir.glob("*.wav"))
    clips = []
    for w in wavs:
        with wave.open(str(w), "rb") as f:
            pcm = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        clips.append(
            (
                pcm.astype(np.float32) / 32768.0,
                w.with_suffix(".txt").read_text().strip(),
            )
        )
    gap = np.zeros(int(GAP_S * SAMPLE_RATE), dtype=np.float32)
    items = []
    for i in range(0, len(clips) - GROUP + 1, GROUP):
        group = clips[i : i + GROUP]
        audio = np.concatenate([x for a, _ in group for x in (a, gap)])
        items.append((audio, " ".join(t for _, t in group)))
    return items


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def webgpu_session_options(ep_dir: str):
    """SessionOptions bound to the first WebGPU (Vulkan) device."""
    import onnxruntime as ort

    sys.path.insert(0, ep_dir)
    import onnxruntime_ep_webgpu as webgpu_ep

    ort.register_execution_provider_library("webgpu", webgpu_ep.get_library_path())
    devices = [d for d in ort.get_ep_devices() if d.ep_name == webgpu_ep.get_ep_name()]
    if not devices:
        raise SystemExit("no WebGPU device (Vulkan loader or driver missing?)")
    opts = ort.SessionOptions()
    opts.add_provider_for_devices(devices[:1], {})
    return opts, devices[0]


def make_model(provider: str, ep_dir: str | None) -> tuple[ParakeetTranscriber, str]:
    if provider.startswith("vulkan"):
        # The app's own path: add-ons (downloaded once) + parakeet.cpp.
        from wldictate.addon_setup import ensure_vulkan
        from wldictate.parakeet_cpp import ParakeetCppTranscriber

        precision = provider.partition("-")[2] or "f16"
        lib, gguf = ensure_vulkan("nemo-parakeet-tdt-0.6b-v2", precision, print)
        t = ParakeetCppTranscriber(lib, gguf)
        t.load()
        return t, f"vulkan {gguf.name}"
    t = ParakeetTranscriber(device="cpu" if provider == "cpu" else "auto")
    if provider != "webgpu":
        t.load()
        return t, t.device
    import onnx_asr

    opts, device = webgpu_session_options(ep_dir or "")
    t._model = onnx_asr.load_model(t._model_name, sess_options=opts)
    t._timestamped = t._model.with_timestamps()
    from wldictate.parakeet import _session_providers

    return t, f"{sorted(_session_providers(t._model))} on {device.device.vendor_id:#x}"


def run(data_dir: Path, provider: str, ep_dir: str | None) -> dict:
    items = load_items(data_dir)
    t0 = time.monotonic()
    model, device = make_model(provider, ep_dir)
    load_s = time.monotonic() - t0
    warm_s = model.warmup()
    delays, errors, ref_words, audio_s = [], 0, 0, 0.0
    for audio, ref in items:
        end = FIRST_S
        while end < len(audio) / SAMPLE_RATE:
            t1 = time.monotonic()
            model.transcribe(audio[: int(end * SAMPLE_RATE)])
            delays.append(time.monotonic() - t1)
            end += STEP_S
        hyp = " ".join(w.text for w in model.transcribe(audio, final=True))
        errors += edit_distance(words(ref), words(hyp))
        ref_words += len(words(ref))
        audio_s += len(audio) / SAMPLE_RATE
    ms = np.array(delays) * 1000
    return {
        "provider": provider,
        "device": device,
        "items": len(items),
        "audio_s": round(audio_s, 1),
        "decodes": len(delays),
        "load_s": round(load_s, 2),
        "warmup_s": round(warm_s, 2),
        "decode_ms_p50": round(float(np.percentile(ms, 50)), 1),
        "decode_ms_p95": round(float(np.percentile(ms, 95)), 1),
        "decode_ms_max": round(float(ms.max()), 1),
        "wer_pct": round(100 * errors / max(ref_words, 1), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument(
        "provider",
        choices=("cuda", "webgpu", "cpu", "vulkan", "vulkan-f16", "vulkan-q8_0"),
    )
    ap.add_argument("--ep-dir")
    args = ap.parse_args()
    print(json.dumps(run(args.data_dir, args.provider, args.ep_dir)), flush=True)
    from wldictate.worker import exit_worker

    exit_worker(0)  # parakeet.cpp: skip the Vulkan teardown crash


if __name__ == "__main__":
    main()
