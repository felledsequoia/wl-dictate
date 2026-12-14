"""End-to-end hands-free session: "hey dictate", a recorded clip, then
"stop dictation", played as one stream into a PipeWire null sink whose
monitor is the worker's mic. The script acts as the tray: on the worker's
``wake`` event it sends ``start``.

    uv run python utils/handsfree_e2e.py [worker-cmd...]

The phrases are synthesized with espeak-ng. Prints the events, commits and
the reconstructed screen text as JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_session_e2e import FIXTURE, SINK, screen  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
CLIP_S = 10.0


def _speak(text: str, tmp: Path) -> np.ndarray:
    wav = tmp / "say.wav"
    subprocess.run(
        ["espeak-ng", "-v", "en-us", "-s", "140", "-w", str(wav), text], check=True
    )
    with wave.open(str(wav)) as w:
        rate = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
    return np.interp(np.arange(0, len(a), rate / RATE), np.arange(len(a)), a).astype(
        "<i2"
    )


def _stream(tmp: Path) -> bytes:
    def silence(s: float) -> np.ndarray:
        return np.zeros(int(s * RATE), "<i2")

    clip = np.load(FIXTURE)["pcm"][: int(CLIP_S * RATE)].astype("<i2")
    parts = [
        silence(0.5),
        _speak("hey dictate", tmp),
        silence(1.0),
        clip,
        silence(1.5),
        _speak("stop dictation", tmp),
        silence(3.0),
    ]
    return np.concatenate(parts).tobytes()


def run(cmd: list[str]) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="wld-hf-"))
    (tmp / "wl-dictate").mkdir()
    cfg = {
        "typing": {"mode": "correcting"},
        "hands_free": {"wake_word": True},
        "contextual": {"enabled": False},
        "audio": {"persistent_capture": True},
        "input_device_name": "pulse",
    }
    (tmp / "wl-dictate" / "config.json").write_text(json.dumps(cfg))
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp),
        "WL_DICTATE_EMIT": "stdout",
        "WL_DICTATE_NO_AUTOSELECT": "1",
        "HF_HUB_OFFLINE": "1",
        "PULSE_SOURCE": f"{SINK}.monitor",
    }
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert p.stdin and p.stdout and p.stderr
    stdin, stdout, stderr = p.stdin, p.stdout, p.stderr
    events: list[dict] = []
    err: list[str] = []
    threading.Thread(
        target=lambda: err.extend(x.rstrip("\n") for x in stderr), daemon=True
    ).start()
    lock = threading.Lock()

    def send(c: dict) -> None:
        with lock:
            stdin.write(json.dumps(c) + "\n")
            stdin.flush()

    def wait_for(pred, timeout: float) -> None:
        end = time.monotonic() + timeout
        for line in stdout:
            if line.startswith("{"):
                e = json.loads(line)
                events.append(e)
                if e["ev"] == "wake":  # the tray's reaction
                    send({"cmd": "start", "mode": "standard", "device_name": "pulse"})
                if pred(e):
                    return
            if time.monotonic() > end:
                break
        raise RuntimeError(f"timed out; last events {events[-6:]}")

    try:
        wait_for(lambda e: "wake word ready" in e.get("msg", ""), 180)
        audio = _stream(tmp)
        player = threading.Thread(
            target=subprocess.run,
            args=(
                [
                    "pacat",
                    "--playback",
                    f"--device={SINK}",
                    f"--rate={RATE}",
                    "--channels=1",
                    "--format=s16le",
                    "--latency-msec=20",
                ],
            ),
            kwargs={"input": audio, "check": True},
        )
        player.start()
        wait_for(lambda e: e["ev"] == "stopped", 120)
        player.join()
        send({"cmd": "quit"})
        p.wait(30)
    finally:
        if p.poll() is None:
            p.kill()
    time.sleep(0.2)
    return {
        "events": [e["ev"] for e in events if e["ev"] != "log"],
        "commits": [e["text"] for e in events if e["ev"] == "commit"],
        "errors": [e["msg"] for e in events if e["ev"] == "error"],
        "screen": screen(err),
        "exit": p.returncode,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="*")
    a = ap.parse_args()
    cmd = a.cmd or [sys.executable, str(ROOT / "wl_dictate.py"), "--worker"]
    if len(cmd) == 1:
        cmd.append("--worker")
    mod = subprocess.run(
        [
            "pactl",
            "load-module",
            "module-null-sink",
            f"sink_name={SINK}",
            "sink_properties=device.description=wld-e2e",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    try:
        print(json.dumps(run(cmd), indent=1))
    finally:
        subprocess.run(["pactl", "unload-module", mod], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
