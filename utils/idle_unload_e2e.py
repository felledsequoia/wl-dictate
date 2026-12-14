"""Idle model unload through a real worker: ``model_idle_unload_s`` = 3,
wait 5 s after ready (unload), then a live session (reload on start), then
wait 5 s after it (unload again). Prints the model-related log lines with
the reload time masked, for comparing the Python and Rust workers.

    uv run python utils/idle_unload_e2e.py [worker-cmd...]
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

from live_session_e2e import ROOT, SINK, run

IDLE_S = 3.0
MODEL_LINE = re.compile(r"model (unloaded|reloaded)|reloading model|model_idle")


def main() -> int:
    cmd = sys.argv[1:] or [sys.executable, str(ROOT / "wl_dictate.py"), "--worker"]
    if len(cmd) == 1:
        cmd.append("--worker")
    mod = subprocess.run(
        ["pactl", "load-module", "module-null-sink", f"sink_name={SINK}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    try:
        extra = {"model_idle_unload_s": IDLE_S}
        out = run(
            cmd, "correcting", 8.0, "parakeet", extra, pre_wait=5.0, tail_wait=5.0
        )
    finally:
        subprocess.run(["pactl", "unload-module", mod], check=False)
    lines = [m for m in out["log"] if MODEL_LINE.search(m)]
    masked = [re.sub(r"in \d+\.\d+s", "in N.NNs", m) for m in lines]
    print(
        json.dumps(
            {
                "model_log": lines,
                "masked": masked,
                "commits": out["commits"],
                "errors": out["errors"],
                "exit": out["exit"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
