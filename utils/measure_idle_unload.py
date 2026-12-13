"""Measure idle unload: VRAM held by the worker's Parakeet before/after
ManagedTranscriber unload, and the reload latency.

usage: uv run python utils/measure_idle_unload.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wldictate.model_holder import ManagedTranscriber  # noqa: E402
from wldictate.parakeet import ParakeetTranscriber  # noqa: E402


def vram_mib() -> int:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    ).stdout
    for line in out.splitlines():
        pid, mem = (x.strip() for x in line.split(","))
        if int(pid) == os.getpid():
            return int(mem)
    return 0


def load() -> ParakeetTranscriber:
    t = ParakeetTranscriber()
    t.load()
    t.warmup()
    return t


def main() -> None:
    t0 = time.monotonic()
    m = ManagedTranscriber(load, idle_unload_s=1.0, log=print)
    m.adopt(load())
    print(
        f"cold load+warmup {time.monotonic() - t0:.2f}s, device {m.device}, VRAM {vram_mib()} MiB"
    )
    time.sleep(1.1)
    m.maybe_unload()
    time.sleep(1.0)
    print(f"after unload VRAM {vram_mib()} MiB")
    t0 = time.monotonic()
    m.transcribe(np.zeros(16000, np.float32))
    print(
        f"reload+warmup+first decode {time.monotonic() - t0:.2f}s, VRAM {vram_mib()} MiB"
    )


if __name__ == "__main__":
    main()
