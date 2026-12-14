"""End-to-end run of the Rust tray against the live session (no typing).

Starts `wl-dictate` (tray) with temp XDG_CONFIG_HOME / XDG_STATE_HOME and
WL_DICTATE_EMIT=stdout (dictated text goes to the worker log, never to a
window), then drives it only through the toggle socket (`wl-dictate
--toggle` ...) and checks: worker start/stop in worker.log, the tray item
on the session bus, the dbusmenu layout, restart after a killed worker,
the pill (grim screenshot), tray RSS and toggle latency.

    uv run python utils/tray_e2e.py /path/to/wl-dictate [--shot out.png]

Refuses to run when another wl-dictate tray is already running.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

READY_TIMEOUT_S = 180.0
STEP_TIMEOUT_S = 20.0


def other_trays() -> list[str]:
    """Running trays: `wl_dictate.py` or `wl-dictate` with no arguments."""
    out = subprocess.run(
        ["pgrep", "-a", "-f", r"wl_dictate\.py$|/wl-dictate$"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return [
        line
        for line in out.splitlines()
        if re.search(r"(wl_dictate\.py|/wl-dictate)$", line)
        and not line.split(maxsplit=1)[1].startswith(("bash", "cargo", "rustc"))
    ]


def hypr_env(env: dict[str, str]) -> None:
    """Fill the Wayland/Hyprland variables a subagent shell may lack."""
    runtime = env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
    env.setdefault("WAYLAND_DISPLAY", "wayland-1")
    env.setdefault("XDG_CURRENT_DESKTOP", "Hyprland")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={runtime}/bus")
    hypr = Path(runtime) / "hypr"
    if "HYPRLAND_INSTANCE_SIGNATURE" not in env and hypr.is_dir():
        sigs = sorted(hypr.iterdir(), key=lambda p: p.stat().st_mtime)
        if sigs:
            env["HYPRLAND_INSTANCE_SIGNATURE"] = sigs[-1].name


def wait_for(pred, what: str, timeout: float = STEP_TIMEOUT_S):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = pred()
        if got:
            return got
        time.sleep(0.02)
    raise SystemExit(f"FAIL: timed out waiting for {what}")


def busctl(*args: str) -> str:
    return subprocess.run(
        ["busctl", "--user", *args], capture_output=True, text=True, check=False
    ).stdout


def labels(node) -> list[str]:
    """Every label in a GetLayout reply (busctl --json=short)."""
    found: list[str] = []

    def walk(x) -> None:
        if isinstance(x, dict):
            if isinstance(x.get("label"), dict):
                found.append(x["label"].get("data", ""))
            elif isinstance(x.get("label"), str):
                found.append(x["label"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(node)
    return found


def rss_kb(pid: int) -> int:
    m = re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())
    return int(m.group(1)) if m else -1


def find_pill(env: dict[str, str]) -> dict | None:
    clients = json.loads(
        subprocess.run(
            ["hyprctl", "-j", "clients"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        ).stdout
        or "[]"
    )
    return next((c for c in clients if c.get("title") == "wl-dictate-osd"), None)


def screenshot(env: dict[str, str], out: str) -> str:
    pill = None
    for _ in range(100):  # the pill maps a moment after "listening"
        pill = find_pill(env)
        if pill:
            time.sleep(0.5)
            pill = find_pill(env)
            break
        time.sleep(0.1)
    if pill is None:
        return "pill window not found in hyprctl clients"
    (x, y), (w, h) = pill["at"], pill["size"]
    subprocess.run(["grim", "-g", f"{x},{y} {w}x{h}", out], env=env, check=False)
    return f"pill at {x},{y} size {w}x{h} -> {out}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--shot", default="/tmp/wl-dictate-pill.png")
    ap.add_argument("--skip-dictation", action="store_true")
    args = ap.parse_args()

    busy = other_trays()
    if busy:
        print("a wl-dictate process is already running; not starting a second:")
        print("\n".join(busy))
        return 3

    work = Path(tempfile.mkdtemp(prefix="wld-e2e-"))
    env = dict(os.environ)
    hypr_env(env)
    env.update(
        XDG_CONFIG_HOME=str(work / "config"),
        XDG_STATE_HOME=str(work / "state"),
        WL_DICTATE_EMIT="stdout",
        WL_DICTATE_NO_HYPR_SETUP="1",
    )
    log = work / "state" / "wl-dictate" / "worker.log"
    metrics: dict[str, object] = {"work_dir": str(work)}
    tray = subprocess.Popen(
        [args.binary],
        env=env,
        stdout=open(work / "tray.out", "w"),
        stderr=subprocess.STDOUT,
    )
    try:
        item = f"org.kde.StatusNotifierItem-{tray.pid}-1"
        wait_for(
            lambda: (
                item
                in busctl(
                    "get-property",
                    "org.kde.StatusNotifierWatcher",
                    "/StatusNotifierWatcher",
                    "org.kde.StatusNotifierWatcher",
                    "RegisteredStatusNotifierItems",
                )
            ),
            "tray item on the StatusNotifierWatcher",
        )
        print(f"OK tray item registered: {item}")
        layout = json.loads(
            busctl(
                "--json=short",
                "call",
                item,
                "/MenuBar",
                "com.canonical.dbusmenu",
                "GetLayout",
                "iias",
                "0",
                "--",
                "-1",
                "0",
            )
        )
        menu = [x for x in labels(layout) if x]
        print("OK menu labels:", menu)
        metrics["menu_labels"] = menu

        def text() -> str:
            return log.read_text(errors="replace") if log.exists() else ""

        wait_for(lambda: '"ev": "ready"' in text(), "worker ready", READY_TIMEOUT_S)
        print("OK worker ready")
        metrics["tray_rss_kb_idle"] = rss_kb(tray.pid)
        if args.skip_dictation:
            return 0

        def toggle(verb: str = "--toggle") -> float:
            t0 = time.perf_counter()
            subprocess.run([args.binary, verb], env=env, check=True)
            return (time.perf_counter() - t0) * 1000

        n_started = text().count("--- dictation started")
        metrics["toggle_cli_ms"] = round(toggle(), 1)
        wait_for(lambda: text().count("--- dictation started") > n_started, "start")
        wait_for(lambda: '"ev": "listening"' in text(), "listening")
        print("OK start -> listening")
        time.sleep(1.0)
        metrics["pill"] = screenshot(env, args.shot)
        print("pill:", metrics["pill"])
        time.sleep(0.5)
        toggle()
        wait_for(lambda: '"ev": "stopped"' in text(), "stopped")
        print("OK stop -> stopped")

        toggle("--hold-start")
        wait_for(
            lambda: text().count("--- dictation started") > n_started + 1, "hold start"
        )
        toggle("--hold-stop")
        wait_for(lambda: text().count('"ev": "stopped"') >= 2, "hold stop")
        print("OK hold-start / hold-stop")

        worker = subprocess.run(
            ["pgrep", "-P", str(tray.pid)], capture_output=True, text=True, check=False
        ).stdout.split()
        os.kill(int(worker[0]), signal.SIGKILL)
        wait_for(lambda: "restarting in 1s" in text(), "restart message")
        wait_for(
            lambda: text().count('"ev": "ready"') >= 2,
            "worker ready again",
            READY_TIMEOUT_S,
        )
        print("OK killed worker restarted")
        metrics["tray_rss_kb_after"] = rss_kb(tray.pid)
    finally:
        tray.send_signal(signal.SIGTERM)
        try:
            tray.wait(timeout=10)
        except subprocess.TimeoutExpired:
            tray.kill()
        metrics["tray_exit_code"] = tray.returncode
    print(json.dumps(metrics, indent=2))
    print("worker.log tail:")
    print("\n".join(log.read_text(errors="replace").splitlines()[-15:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
