"""Smoke-test a dictation worker over its stdin/stdout protocol.

Starts ``<worker command> --worker``, waits for ``{"ev": "ready"}``, sends
``quit`` and reports the events seen, the exit code and the time to ready.
Never starts a session (no typing, no mic use beyond the persistent
pre-open the worker does on boot).

Usage:
    uv run python utils/worker_smoke.py dist/wl-dictate
    uv run python utils/worker_smoke.py rust/target/release/wl-dictate
    uv run python utils/worker_smoke.py -- uv run --no-sync python wl_dictate.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

READY_TIMEOUT_S = 120.0
EXIT_TIMEOUT_S = 15.0


def _read(proc: subprocess.Popen, events: list, ready: threading.Event) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        try:
            ev = json.loads(line)
        except ValueError:
            events.append({"raw": line.rstrip()})
            continue
        events.append(ev)
        if ev.get("ev") == "ready":
            ready.set()


def main(argv: list[str]) -> int:
    cmd = [a for a in argv if a != "--"] + ["--worker"]
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    events: list = []
    ready = threading.Event()
    reader = threading.Thread(target=_read, args=(proc, events, ready), daemon=True)
    reader.start()
    got_ready = ready.wait(READY_TIMEOUT_S)
    t_ready = time.monotonic() - t0
    time.sleep(2.0)  # let boot finish (mic pre-open, wake word)
    assert proc.stdin is not None
    proc.stdin.write('{"cmd": "quit"}\n')
    proc.stdin.flush()
    try:
        code = proc.wait(EXIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "killed"
    reader.join(2.0)
    for ev in events:
        print(json.dumps(ev))
    print(f"ready={got_ready} t_ready_s={t_ready:.2f} exit={code}")
    return 0 if got_ready and code == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
