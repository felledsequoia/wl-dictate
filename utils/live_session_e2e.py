"""End-to-end live session through a real audio path: a recorded fixture
is played into a PipeWire null sink whose monitor is the worker's mic, and
the worker types into the stdout device (``WL_DICTATE_EMIT=stdout``).

    uv run python utils/live_session_e2e.py [worker-cmd...] [--mode correcting]

``--engine parakeet-batch`` exercises batch sessions. ``--stub PORT`` runs
contextual mode against ``utils/llm_stub.py`` on that port (the stub must
already be running); ``--idle-unload S`` sets ``model_idle_unload_s``.
Default worker: ``python wl_dictate.py --worker``. Prints the commit events
and the reconstructed screen text as JSON. Creates and removes a null sink
named ``wld_e2e_<pid>`` (silent: nothing reaches the speakers).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
# One sink per process: two runs at once (other worktrees) must not mix audio.
SINK = f"wld_e2e_{os.getpid()}"
FIXTURE = ROOT / "tests" / "fixtures" / "replay" / "correcting_trim.npz"
REWRITE = re.compile(r"^\[rewrite\] -(\d+) \+(.*)$")
EMIT = re.compile(r"^\[emit\] (.*)$")


def screen(stderr_lines: list[str]) -> str:
    text = ""
    for line in stderr_lines:
        if m := REWRITE.match(line):
            n = int(m.group(1))
            text = (text[:-n] if n else text) + ast.literal_eval(m.group(2))
        elif m := EMIT.match(line):
            text += ast.literal_eval(m.group(1))
    return text


DUMMY_KEY = "sk-ant-dummy-e2e"  # never a real key
KEY_ENV = "WLD_E2E_DUMMY_KEY"


def contextual_cfg(
    port: int,
    stream: bool = True,
    backend: str = "openai",
    screenshot: str = "off",
) -> dict:
    """Contextual config against the stub. ``anthropic`` points at the stub
    through ``WL_DICTATE_ANTHROPIC_URL`` (set by :func:`run`) with a dummy key."""
    profile = {"backend": backend, "model": "stub"}
    if backend == "anthropic":
        profile["api_key_env"] = KEY_ENV
    else:
        profile["base_url"] = f"http://127.0.0.1:{port}/v1"
    return {
        "contextual": {
            "enabled": True,
            "profile": "stub",
            "auto_select": False,
            "profiles": {"stub": profile},
            "screenshot": screenshot,
            "notify": False,
            "stream": stream,
        }
    }


SPEECH_RMS = 200  # int16 units; below this a 20 ms frame counts as silence


def speech_end_s(pcm: np.ndarray) -> float:
    """Seconds into ``pcm`` where the last 20 ms frame above SPEECH_RMS ends."""
    n = len(pcm) // 320
    fr = pcm[: n * 320].astype(np.float64).reshape(n, 320)
    loud = np.nonzero(np.sqrt((fr**2).mean(axis=1)) >= SPEECH_RMS)[0]
    return float((loud[-1] + 1) * 0.02) if len(loud) else 0.0


def run(
    cmd: list[str],
    mode: str,
    seconds: float | None,
    engine: str,
    extra: dict | None = None,
    start_mode: str = "standard",
    tail_wait: float = 0.0,
    pre_wait: float = 0.0,
    pcm: np.ndarray | None = None,
    env_extra: dict[str, str] | None = None,
) -> dict:
    if pcm is None:
        pcm = np.load(FIXTURE)["pcm"]
    if seconds:
        pcm = pcm[: int(seconds * 16000)]
    home = Path(tempfile.mkdtemp(prefix="wld-e2e-"))
    (home / "wl-dictate").mkdir()
    cfg = {
        "engine": engine,
        "typing": {"mode": mode},
        "hands_free": {"wake_word": False},
        "contextual": {"enabled": False},
        "audio": {"persistent_capture": False},
        # PortAudio's ALSA "pulse" device honours PULSE_SOURCE.
        "input_device_name": "pulse",
    }
    cfg.update(extra or {})
    (home / "wl-dictate" / "config.json").write_text(json.dumps(cfg))
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(home),
        "WL_DICTATE_EMIT": "stdout",
        "WL_DICTATE_NO_AUTOSELECT": "1",
        "HF_HUB_OFFLINE": "1",
        "PULSE_SOURCE": f"{SINK}.monitor",
        "PIPEWIRE_NODE": f"{SINK}.monitor",
        KEY_ENV: DUMMY_KEY,
        **(env_extra or {}),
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

    def pump() -> None:
        for line in stdout:
            if line.startswith("{"):
                e = json.loads(line)
                e["_t"] = time.monotonic()
                events.append(e)

    pumper = threading.Thread(target=pump, daemon=True)
    pumper.start()

    def wait_for(ev: str, timeout: float) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if any(e["ev"] == ev for e in events):
                return
            time.sleep(0.005)
        raise RuntimeError(f"no {ev!r} event; got {events[-5:]}")

    def send(cmd_: dict) -> None:
        stdin.write(json.dumps(cmd_) + "\n")
        stdin.flush()

    try:
        wait_for("ready", 120)
        time.sleep(pre_wait)  # e.g. let the idle unload fire first
        send({"cmd": "start", "mode": start_mode, "device_name": "pulse"})
        wait_for("listening", 30)
        n_before = len(events)
        time.sleep(0.5)
        t_play_start = time.monotonic()
        subprocess.run(
            [
                "pacat",
                "--playback",
                f"--device={SINK}",
                "--rate=16000",
                "--channels=1",
                "--format=s16le",
                "--latency-msec=20",
            ],
            input=pcm.astype("<i2").tobytes(),
            check=True,
        )
        t_play_end = time.monotonic()
        time.sleep(3.0)
        t_stop = time.monotonic()
        send({"cmd": "stop"})
        wait_for("stopped", 60)
        time.sleep(tail_wait)  # e.g. let the idle unload fire
        send({"cmd": "quit"})
        p.wait(120)
        pumper.join(5)  # events after "stopped" (e.g. the idle unload log)
    finally:
        if p.poll() is None:
            p.kill()
    time.sleep(0.2)
    stopped = next(e["_t"] for e in events if e["ev"] == "stopped")
    return {
        "timing": {  # seconds on one monotonic clock, relative to play end
            "speech_end_s": speech_end_s(pcm),
            "play_s": t_play_end - t_play_start,
            "speech_end_at": t_play_start - t_play_end + speech_end_s(pcm),
            "stop_sent": t_stop - t_play_end,
            "stopped": stopped - t_play_end,
            "commits": [
                round(e["_t"] - t_play_end, 3)
                for e in events[n_before:]
                if e["ev"] == "commit"
            ],
        },
        "commits": [e["text"] for e in events if e["ev"] == "commit"],
        "errors": [e["msg"] for e in events if e["ev"] == "error"],
        "screen": screen(err),
        "stderr": err[-15:],
        "exit": p.returncode,
        "log": [e.get("msg", e["ev"]) for e in events],
    }


def say(text: str, tmp: Path, rate: int = 16000) -> np.ndarray:
    """``text`` spoken by espeak-ng, 16 kHz int16 (as utils/handsfree_e2e.py)."""
    import wave

    wav = tmp / "say.wav"
    subprocess.run(
        [
            "espeak-ng",
            "-v",
            "en-us",
            "-s",
            os.environ.get("WLD_ESPEAK_SPEED", "140"),
            "-w",
            str(wav),
            text,
        ],
        check=True,
    )
    with wave.open(str(wav)) as w:
        src = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
    step = src / rate
    return np.interp(np.arange(0, len(a), step), np.arange(len(a)), a).astype("<i2")


def utterances(phrases: list[str], gap_s: float) -> np.ndarray:
    """Phrases spoken one after another, ``gap_s`` of silence between them."""
    tmp = Path(tempfile.mkdtemp(prefix="wld-say-"))
    gap = np.zeros(int(gap_s * 16000), "<i2")
    parts = [np.zeros(8000, "<i2")]
    for p in phrases:
        parts += [say(p, tmp), gap]
    return np.concatenate(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="*")
    ap.add_argument("--mode", default="correcting")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--engine", default="parakeet")
    ap.add_argument("--stub", type=int, default=None)
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--idle-unload", type=float, default=0.0)
    ap.add_argument("--model", default=None, help="Whisper model (config 'model')")
    ap.add_argument("--backend", default="openai", choices=["openai", "anthropic"])
    ap.add_argument("--screenshot", default="off", help="off | local | always")
    ap.add_argument("--say", help="utterances spoken by espeak-ng, separated by '|'")
    ap.add_argument("--gap", type=float, default=2.0, help="silence between --say")
    ap.add_argument("--shims", metavar="LOG", help="hyprctl/wl-paste/grim shims; log")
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
        extra: dict = {"model_idle_unload_s": a.idle_unload}
        if a.model:
            extra["model"] = a.model
        start = "standard"
        env_extra: dict[str, str] = {}
        if a.stub:
            extra.update(
                contextual_cfg(a.stub, not a.no_stream, a.backend, a.screenshot)
            )
            start = "contextual"
            url = f"http://127.0.0.1:{a.stub}/v1/messages"
            env_extra["WL_DICTATE_ANTHROPIC_URL"] = url
        if a.shims:
            from ctx_shims import make_shims

            shim_dir = Path(tempfile.mkdtemp(prefix="wld-shims-"))
            make_shims(shim_dir, Path(a.shims))
            env_extra["PATH"] = f"{shim_dir}:{os.environ['PATH']}"
            env_extra["HYPRLAND_INSTANCE_SIGNATURE"] = ""
        pcm = utterances(a.say.split("|"), a.gap) if a.say else None
        out = run(
            cmd, a.mode, a.seconds, a.engine, extra, start, pcm=pcm, env_extra=env_extra
        )
        print(json.dumps(out, indent=1))
    finally:
        subprocess.run(["pactl", "unload-module", mod], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
