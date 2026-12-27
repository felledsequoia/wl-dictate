"""A real self-update of the tray, in a sandbox: no GPU, mic, icon or toasts.

An installed copy of OLD finds NEW on a local server, installs it by itself
and restarts into it. Takes about 2.5 min (the tray's own start-up waits).

    dbus-run-session -- python3 utils/update_e2e.py OLD NEW NEW_VERSION [bad]

OLD and NEW are non-debug wl-dictate builds of different versions. With `bad`
the server lists a wrong sha256 and the tray must keep running OLD.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEADLINE_S = 200
SETTLE_S = 5
CONFIG = {
    "engine": "cloud",
    "input_device": 9999,
    "audio": {"persistent_capture": False},
    "ui": {"osd": False},
    "hotkeys": {"dictation": "", "contextual": ""},
}


def serve(root: Path, new: Path, version: str, bad: bool) -> str:
    """Publish `new` as release `version`; returns the base URL."""
    shutil.copy(new, root / "wl-dictate")
    digest = hashlib.sha256(new.read_bytes()).hexdigest()
    srv = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(root))
    )
    base = f"http://127.0.0.1:{srv.server_port}"
    asset = {
        "name": "wl-dictate",
        "size": new.stat().st_size,
        "digest": "sha256:" + ("0" * 64 if bad else digest),
        "browser_download_url": f"{base}/wl-dictate",
    }
    reply = {"tag_name": f"v{version}", "assets": [asset]}
    (root / "latest.json").write_text(json.dumps(reply))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return base


def sandbox_env(work: Path, url: str) -> dict[str, str]:
    drop = ("HYPRLAND_INSTANCE_SIGNATURE", "WAYLAND_DISPLAY", "DISPLAY")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    return env | {
        "XDG_CONFIG_HOME": str(work / "config"),
        "XDG_STATE_HOME": str(work / "state"),
        "XDG_DATA_HOME": str(work / "data"),
        "XDG_RUNTIME_DIR": str(work / "run"),
        "WL_DICTATE_EMIT": "null",
        "WL_DICTATE_NO_HYPR_SETUP": "1",
        "WL_DICTATE_UPDATE_URL": url,
    }


def stop(proc: subprocess.Popen) -> int | None:
    proc.send_signal(signal.SIGTERM)
    try:
        return proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()
        return None


def main() -> int:
    old, new, version = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    bad = sys.argv[4:] == ["bad"]
    work = Path(tempfile.mkdtemp(prefix="wldu"))
    for d in ("bin", "www", "run", "config/wl-dictate"):
        (work / d).mkdir(parents=True)
    (work / "run").chmod(0o700)
    exe, out = work / "bin/wl-dictate", work / "tray.out"
    shutil.copy(old, exe)
    (work / "config/wl-dictate/config.json").write_text(json.dumps(CONFIG))
    env = sandbox_env(work, serve(work / "www", new, version, bad))
    with out.open("w") as f:
        proc = subprocess.Popen([exe], env=env, stdout=f, stderr=subprocess.STDOUT)
    want = "sha256 mismatch" if bad else "; restarting"
    end = time.monotonic() + DEADLINE_S
    while want not in out.read_text() and proc.poll() is None:
        if time.monotonic() > end:
            break
        time.sleep(0.5)
    time.sleep(SETTLE_S)
    alive = proc.poll() is None
    running = Path(f"/proc/{proc.pid}/exe").read_bytes() if alive else b""
    code = stop(proc)
    kept = work / "bin/wl-dictate.previous"
    checks = {
        "expected log line": want in out.read_text(),
        "same process still runs": alive,
        "runs the right version": running == (old if bad else new).read_bytes(),
        "stops on SIGTERM": code == 0,
        "no download left": not list((work / "bin").glob(".*")),
        "old program kept": bad
        or (kept.is_file() and kept.read_bytes() == old.read_bytes()),
    }
    print(out.read_text())
    print("bin:", sorted(os.listdir(work / "bin")))
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    shutil.rmtree(work)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
