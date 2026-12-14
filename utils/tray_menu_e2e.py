"""Click every item of the Rust tray's menu over D-Bus and check the effect.

Safe to run next to the user's own tray service: temp XDG config/state/
runtime dirs (the runtime dir symlinks the session's sockets, so D-Bus,
Wayland, Hyprland and PipeWire are the real ones, but the instance lock and
the toggle socket are private), WL_DICTATE_EMIT=stdout (no typing), and
shim `systemctl` / `xdg-open` / `paplay` first in PATH so "Restart" and
"Open Log" are recorded, not executed. Nothing is typed or pressed; the
helper windows it opens are closed through `hyprctl dispatch closewindow`.

    uv run python utils/tray_menu_e2e.py /path/to/wl-dictate [--json out.json]

Dictation opens the real microphone (nothing is transcribed to a window).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

READY_S = 240.0
STEP_S = 25.0
REAL_RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
REAL_CONFIG = Path.home() / ".config" / "wl-dictate" / "config.json"
# Settings the worker only reads at start (not in settings_schema.LIVE_PATHS).
LIVE = {"ui.osd", "ui.sound_cues", "hands_free.wake_word", "word_fixes"}
RESULTS: list[dict] = []


def record(item: str, ok: bool, detail: str) -> None:
    RESULTS.append({"item": item, "ok": ok, "detail": detail})
    print(("PASS " if ok else "FAIL ") + item + ": " + detail, flush=True)


def wait_for(pred, timeout: float = STEP_S, every: float = 0.1):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = pred()
        if got:
            return got
        time.sleep(every)
    return None


def unwrap(x):
    """busctl --json=short wraps variants as {"type", "data"}."""
    if isinstance(x, dict) and set(x) == {"type", "data"}:
        return unwrap(x["data"])
    if isinstance(x, dict):
        return {k: unwrap(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unwrap(v) for v in x]
    return x


def flatten(node, out: list[dict] | None = None) -> list[dict]:
    """GetLayout node -> [{id, props, depth}] in menu order."""
    out = [] if out is None else out
    ident, props, children = node
    out.append({"id": ident, "props": props})
    for c in children:
        flatten(c, out)
    return out


class Tray:
    def __init__(self, binary: str) -> None:
        self.work = Path(tempfile.mkdtemp(prefix="wld-menu-"))
        self.cfg_dir = self.work / "config"
        self.state = self.work / "state"
        # short path: unix socket paths (hypr/<sig>/.socket.sock) cap at 108 bytes
        self.runtime = Path(tempfile.mkdtemp(prefix="w", dir=REAL_RUNTIME))
        self.shim = self.work / "bin"
        self.shimlog = self.work / "shim.log"
        for d in (self.shim, self.cfg_dir / "wl-dictate"):
            d.mkdir(parents=True)
        for p in REAL_RUNTIME.iterdir():
            if not p.name.startswith("wl-dictate"):
                (self.runtime / p.name).symlink_to(p)
        for tool in ("systemctl", "xdg-open", "paplay"):
            sh = self.shim / tool
            sh.write_text(f'#!/bin/sh\necho "{tool} $@" >> "{self.shimlog}"\n')
            sh.chmod(0o755)
        self.config_path = self.cfg_dir / "wl-dictate" / "config.json"
        self.log = self.state / "wl-dictate" / "worker.log"
        self.write_config()
        env = dict(os.environ)
        sig = sorted((REAL_RUNTIME / "hypr").iterdir(), key=lambda p: p.stat().st_mtime)
        env.update(
            XDG_CONFIG_HOME=str(self.cfg_dir),
            XDG_STATE_HOME=str(self.state),
            XDG_RUNTIME_DIR=str(self.runtime),
            DBUS_SESSION_BUS_ADDRESS=f"unix:path={REAL_RUNTIME}/bus",
            WAYLAND_DISPLAY=str(
                REAL_RUNTIME / os.environ.get("WAYLAND_DISPLAY", "wayland-1")
            ),
            HYPRLAND_INSTANCE_SIGNATURE=os.environ.get(
                "HYPRLAND_INSTANCE_SIGNATURE", sig[-1].name
            ),
            WL_DICTATE_EMIT="stdout",
            WL_DICTATE_NO_HYPR_SETUP="1",
            PATH=f"{self.shim}:{env['PATH']}",
        )
        self.env = env
        self.proc = subprocess.Popen(
            [binary],
            env=env,
            stdout=open(self.work / "tray.out", "w"),
            stderr=subprocess.STDOUT,
        )
        self.dest = ""

    def write_config(self) -> None:
        """Real engine/model choices, but quiet: no wake word, no OSD."""
        real = json.loads(REAL_CONFIG.read_text())
        keep = {
            k: real[k]
            for k in (
                "engine",
                "parakeet_model",
                "model",
                "device",
                "gpu",
                "compute_type",
            )
            if k in real
        }
        keep["vulkan_precision"] = real.get("vulkan_precision", "f16")
        keep["input_device"] = real.get("input_device")
        keep["input_device_name"] = real.get("input_device_name")
        keep.update(
            hands_free={"wake_word": False},
            ui={"osd": False, "sound_cues": True},
            audio={"persistent_capture": False},
            contextual={"enabled": True},
            streaming={"enabled": True},
        )
        self.config_path.write_text(json.dumps(keep, indent=1))

    def config(self) -> dict:
        return json.loads(self.config_path.read_text())

    def text(self) -> str:
        return self.log.read_text(errors="replace") if self.log.exists() else ""

    def workers(self) -> list[int]:
        out = subprocess.run(
            ["pgrep", "-P", str(self.proc.pid), "-f", "--", "--worker"],
            capture_output=True,
            text=True,
        ).stdout.split()
        return [int(p) for p in out]

    def children(self, flag: str) -> list[int]:
        out = subprocess.run(
            ["pgrep", "-P", str(self.proc.pid), "-f", "--", flag],
            capture_output=True,
            text=True,
        ).stdout.split()
        return [int(p) for p in out]

    def busctl(self, *a: str) -> str:
        r = subprocess.run(
            ["busctl", "--user", *a], capture_output=True, text=True, env=self.env
        )
        return r.stdout

    def find_dest(self) -> bool:
        reg = self.busctl(
            "get-property",
            "org.kde.StatusNotifierWatcher",
            "/StatusNotifierWatcher",
            "org.kde.StatusNotifierWatcher",
            "RegisteredStatusNotifierItems",
        )
        for name in re.findall(r"org\.kde\.StatusNotifierItem-[\w-]+", reg):
            pid = self.busctl(
                "call",
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "GetConnectionUnixProcessID",
                "s",
                name.split("/")[0],
            )
            if pid.split() and pid.split()[-1] == str(self.proc.pid):
                self.dest = name
                return True
        return False

    def layout(self) -> list[dict]:
        raw = self.busctl(
            "--json=short",
            "call",
            self.dest,
            "/MenuBar",
            "com.canonical.dbusmenu",
            "GetLayout",
            "iias",
            "0",
            "--",
            "-1",
            "0",
        )
        data = unwrap(json.loads(raw))
        return flatten(data[1])

    def item(self, label: str) -> dict | None:
        return next(
            (i for i in self.layout() if i["props"].get("label") == label), None
        )

    def click(self, label: str) -> bool:
        it = self.item(label)
        if it is None:
            return False
        self.busctl(
            "call",
            self.dest,
            "/MenuBar",
            "com.canonical.dbusmenu",
            "Event",
            "isvu",
            str(it["id"]),
            "clicked",
            "s",
            "",
            "0",
        )
        return True

    def stop(self) -> None:
        kids = subprocess.run(
            ["pgrep", "-P", str(self.proc.pid)], capture_output=True, text=True
        ).stdout.split()
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for pid in [*self.workers(), *map(int, kids)]:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        shutil.rmtree(self.runtime, ignore_errors=True)  # only symlinks + our socket


def clients(env: dict) -> list[dict]:
    out = subprocess.run(
        ["hyprctl", "-j", "clients"], capture_output=True, text=True, env=env
    )
    return json.loads(out.stdout or "[]")


def window_of(t: Tray, pids: list[int]) -> dict | None:
    return next((c for c in clients(t.env) if c.get("pid") in pids), None)


def close_pid(t: Tray, pid: int) -> None:
    """Close a window by pid. Hyprland >= 0.55 (Lua) rejects the classic
    `closewindow pid:N`; try the Lua dispatcher first, then the classic."""
    for cmd in (
        f'hl.dsp.window.close({{ window = "pid:{pid}" }})',
        f"closewindow pid:{pid}",
    ):
        r = subprocess.run(
            ["hyprctl", "dispatch", cmd], env=t.env, capture_output=True, text=True
        )
        if r.stdout.strip() == "ok":
            return


def rss_kb(pid: int) -> int:
    m = re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())
    return int(m.group(1)) if m else -1


def lines_after(t: Tray, mark: int) -> str:
    return t.text()[mark:]


def check_dictation(t: Tray, label_on: str, label_off: str, mode: str) -> None:
    mark = len(t.text())
    ok = t.click(label_on)
    got = wait_for(
        lambda: (
            t.item(label_off) is not None
            and '"ev": "listening"' in lines_after(t, mark)
        )
    )
    new = lines_after(t, mark)
    record(
        label_on,
        bool(ok and got) and f"dictation started ({mode})" in new,
        f"menu flips to '{label_off}', log has started({mode}) + listening",
    )
    mark = len(t.text())
    t.click(label_off)
    got = wait_for(
        lambda: (
            t.item(label_on) is not None and '"ev": "stopped"' in lines_after(t, mark)
        )
    )
    record(
        label_off, bool(got), "worker log 'stopped', menu back to '" + label_on + "'"
    )


def quick_setting(
    t: Tray, sub: str, label: str, path: str, expect, restart: bool
) -> None:
    """Click one Quick Settings option; the config gains exactly `path`."""
    before = t.config()
    n_ready = t.text().count('"ev": "ready"')
    pids = t.workers()
    assert pids, "no worker process found"
    if not t.click(label):
        return record(f"{sub}: {label}", False, "menu item missing")
    flat = flatten_cfg
    ok = wait_for(lambda: flat(t.config()).get(path) == expect)
    diff = {
        k
        for k in set(flat(before)) | set(flat(t.config()))
        if flat(before).get(k) != flat(t.config()).get(k)
    }
    restarted = False
    if restart:
        restarted = bool(wait_for(lambda: t.workers() and t.workers() != pids, 30))
    else:
        time.sleep(1.5)
        restarted = t.workers() != pids
    good = bool(ok) and diff == {path} and restarted == restart
    record(
        f"{sub}: {label}",
        good,
        f"config diff {sorted(diff)} (want [{path}]), worker restarted={restarted} (want {restart})",
    )
    if restart:
        wait_for(lambda: t.text().count('"ev": "ready"') > n_ready, READY_S)


def flatten_cfg(c: dict, pre: str = "") -> dict:
    out: dict = {}
    for k, v in c.items():
        if isinstance(v, dict):
            out.update(flatten_cfg(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def run_helper_window(t: Tray, label: str, flag: str, title: str | None) -> list[int]:
    t.click(label)
    pids = wait_for(lambda: t.children(flag))
    win = wait_for(lambda: window_of(t, pids or [-1]), 30) if pids else None
    ok = bool(pids and win and (title is None or win.get("title") == title))
    record(
        label,
        ok,
        f"child pid {pids}, window title={win and win.get('title')!r} "
        f"class={win and win.get('class')!r} cmdline="
        f"{[Path(f'/proc/{p}/cmdline').read_text().replace(chr(0), ' ') for p in (pids or [])]}",
    )
    return pids or []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--json")
    args = ap.parse_args()
    t = Tray(args.binary)
    try:
        if not wait_for(t.find_dest, 30):
            record("tray registered on StatusNotifierWatcher", False, "not found")
            return 1
        record("tray registered on StatusNotifierWatcher", True, t.dest)
        wait_for(lambda: '"ev": "ready"' in t.text(), READY_S)
        labels = wait_for(
            lambda: (
                [i["props"].get("label") for i in t.layout() if i["props"].get("label")]
                if len(t.layout()) > 5
                else None
            )
        )
        print("labels:", labels)
        record(
            "worker prewarm", '"ev": "ready"' in t.text(), "worker ready in worker.log"
        )
        check_dictation(t, "Start Dictation", "Stop Dictation", "standard")
        check_dictation(t, "Start Contextual", "Stop Contextual", "contextual")
        # wake word toggle: config key, no restart, worker log line
        pids, mark = t.workers(), len(t.text())
        label = next(x for x in labels if x and x.startswith("Wake Word"))
        t.click(label)
        ok = wait_for(lambda: t.config().get("hands_free", {}).get("wake_word") is True)
        time.sleep(2)
        record(
            "Wake Word on",
            bool(ok) and t.workers() == pids,
            f"config true, worker kept; log: {lines_after(t, mark).strip()[-200:]!r}",
        )
        mark = len(t.text())
        t.click(label)
        ok = wait_for(
            lambda: t.config().get("hands_free", {}).get("wake_word") is False
        )
        time.sleep(1)
        record(
            "Wake Word off",
            bool(ok) and t.workers() == pids,
            f"config false, worker kept; log: {lines_after(t, mark).strip()[-200:]!r}",
        )
        # Quick Settings (restart column: Python's needs_worker_restart)
        for lab, path, val in (
            ("Parakeet batch", "engine", "parakeet-batch"),
            ("Parakeet", "engine", "parakeet"),
        ):
            quick_setting(t, "Engine", lab, path, val, "engine" not in LIVE)
        quick_setting(t, "Typing", "Append only", "typing.mode", "commit", True)
        quick_setting(t, "Typing", "Live correcting", "typing.mode", "correcting", True)
        quick_setting(
            t, "Unload", "After 5 minutes", "model_idle_unload_s", 300.0, True
        )
        quick_setting(t, "Unload", "Never", "model_idle_unload_s", 0.0, True)
        for path, lab in (
            ("ui.osd", "Show dictating pill"),
            ("ui.sound_cues", "Start/stop sounds"),
            ("audio.persistent_capture", "Keep microphone open"),
            ("streaming.enabled", "Type while I talk"),
        ):
            cur = flatten_cfg(t.config()).get(path)
            quick_setting(t, "Toggle", lab, path, not cur, path not in LIVE)
            quick_setting(t, "Toggle", lab, path, bool(cur), path not in LIVE)
        device_rows(t)
        helper_windows(t)
        service_items(t)
        for pid in (t.proc.pid, *t.workers()):
            RESULTS.append(
                {"item": f"rss pid {pid}", "ok": True, "detail": f"{rss_kb(pid)} kB"}
            )
            print(f"RSS pid {pid}: {rss_kb(pid)} kB")
        quit_item(t)
    finally:
        t.stop()
        if args.json:
            Path(args.json).write_text(json.dumps(RESULTS, indent=1))
        print("work dir:", t.work)
    return 0 if all(r["ok"] for r in RESULTS) else 1


def device_rows(t: Tray) -> None:
    rows = [i for i in t.layout() if re.match(r"\d+: ", i["props"].get("label", ""))]
    if len(rows) < 2:
        return record("Input Device", False, f"need >=2 device rows, got {len(rows)}")
    cur = t.config().get("input_device")
    pick = next(r for r in rows if not r["props"]["label"].startswith(f"{cur}: "))
    idx = int(pick["props"]["label"].split(":")[0])
    pids = t.workers()
    t.click(pick["props"]["label"])
    ok = wait_for(lambda: t.config().get("input_device") == idx)
    c = t.config()
    record(
        "Input Device: " + pick["props"]["label"],
        bool(ok) and t.workers() == pids and bool(c.get("input_device_name")),
        f"input_device={c.get('input_device')} name={c.get('input_device_name')!r}, worker kept",
    )


def helper_windows(t: Tray) -> None:
    pids = run_helper_window(t, "Settings…", "--settings", "wl-dictate Settings")
    # edit the file while the window is open, then close: the tray reloads it
    before = t.workers()
    n_ready = t.text().count('"ev": "ready"')
    cfg = t.config()
    cfg.setdefault("typing", {})["mode"] = "commit"
    t.config_path.write_text(json.dumps(cfg, indent=1))
    for p in pids:
        close_pid(t, p)
    gone = wait_for(lambda: not t.children("--settings"))
    after = wait_for(lambda: t.workers() and t.workers() != before, 30)
    on = t.item("Append only")
    radio = on and on["props"].get("toggle-state")
    record(
        "Settings closed -> config reloaded",
        bool(gone and after) and radio == 1,
        f"window closed={bool(gone)}, worker restarted={bool(after)}, 'Append only' toggle-state={radio}",
    )
    wait_for(lambda: t.text().count('"ev": "ready"') > n_ready, READY_S)
    pids = run_helper_window(t, "Settings…", "--settings", "wl-dictate Settings")
    for p in pids:
        close_pid(t, p)
    wait_for(lambda: not t.children("--settings"))
    record("Settings reopens after close", bool(pids), "second spawn worked")
    pids = run_helper_window(t, "Add word fix…", "--wordfix-dialog", None)
    for p in pids:
        close_pid(t, p)
    record(
        "Add word fix… closed",
        bool(wait_for(lambda: not t.children("--wordfix-dialog"))),
        "child gone",
    )


def service_items(t: Tray) -> None:
    environ = Path(f"/proc/{t.proc.pid}/environ").read_bytes().split(b"\0")
    path = next(e for e in environ if e.startswith(b"PATH=")).decode()
    assert path.startswith(f"PATH={t.shim}:"), (
        "shim not first in PATH; refusing to click Restart"
    )
    t.click("Open Log")
    t.click("Restart wl-dictate")
    t.click("Reload Devices")
    ok = wait_for(
        lambda: (
            t.shimlog.exists()
            and t.shimlog.read_text().count("systemctl") >= 2
            and "xdg-open" in t.shimlog.read_text()
        )
    )
    log = t.shimlog.read_text() if t.shimlog.exists() else ""
    record(
        "Open Log",
        f"xdg-open {t.log}" in log,
        f"shim log: {[ln for ln in log.splitlines() if 'xdg' in ln]}",
    )
    record(
        "Restart wl-dictate",
        "systemctl --user restart wl-dictate.service" in log,
        "shim saw the command",
    )
    record(
        "Reload Devices",
        log.count("systemctl --user restart wl-dictate.service") >= 2 and bool(ok),
        "same systemctl restart as Python's reload_action",
    )


def quit_item(t: Tray) -> None:
    sock = t.runtime / "wl-dictate.sock"
    wpids = t.workers()
    t.click("Quit")
    try:
        code = t.proc.wait(20)
    except subprocess.TimeoutExpired:
        code = None
    gone = all(not Path(f"/proc/{p}").exists() for p in wpids)
    record(
        "Quit",
        code == 0 and gone and not sock.exists(),
        f"exit {code}, worker gone={gone}, socket removed={not sock.exists()}",
    )


if __name__ == "__main__":
    sys.exit(main())
