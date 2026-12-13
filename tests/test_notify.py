"""wldictate.notify: Rust (wldictate_native) path and notify-send fallback."""

import subprocess
import sys
import time
from pathlib import Path

import pytest

from wldictate import notify as notify_mod

ROOT = Path(__file__).resolve().parent.parent


def test_native_path_gets_message_title_and_timeout(monkeypatch):
    calls = []
    monkeypatch.setattr(
        notify_mod, "_native_notify", lambda m, **k: calls.append((m, k))
    )
    notify_mod.notify("hi", title="T", timeout_ms=-5)
    assert calls == [("hi", {"title": "T", "timeout_ms": 0})]


def test_fallback_runs_notify_send(monkeypatch):
    argv = []
    monkeypatch.setattr(notify_mod, "_native_notify", None)
    monkeypatch.setattr(notify_mod.subprocess, "Popen", lambda a, **k: argv.append(a))
    notify_mod.notify("hi")
    assert argv == [["notify-send", "-t", "3000", "Dictation Tool", "hi"]]


def test_fallback_without_notify_send_is_silent(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("notify-send")

    monkeypatch.setattr(notify_mod, "_native_notify", None)
    monkeypatch.setattr(notify_mod.subprocess, "Popen", missing)
    notify_mod.notify("hi")  # no exception


def test_native_module_without_session_bus_returns_at_once_and_never_raises():
    pytest.importorskip("wldictate_native")
    code = (
        "import time, wldictate_native\n"
        "t = time.perf_counter()\n"
        "wldictate_native.notify('x', title='y', timeout_ms=1)\n"
        "print(time.perf_counter() - t)\n"
        "time.sleep(0.5)\n"  # let the D-Bus thread fail
    )
    env = {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/nonexistent/bus", "PATH": "/usr/bin"}
    t = time.perf_counter()
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert r.returncode == 0, r.stderr
    assert float(r.stdout) < 0.05  # fire and forget
    assert "panicked" not in r.stderr
    assert time.perf_counter() - t < 10


def test_native_toast_from_a_short_lived_process_is_sent_before_exit(tmp_path):
    """A process that notifies and exits at once (``--toggle`` with no tray)
    must still deliver the toast: notify.py flushes at exit."""
    pytest.importorskip("wldictate_native")
    fake_bus = tmp_path / "bus"
    code = (
        "import socket, sys, threading\n"
        f"s = socket.socket(socket.AF_UNIX); s.bind({str(fake_bus)!r}); s.listen(1)\n"
        "got = []\n"
        "threading.Thread(target=lambda: got.append(s.accept()), daemon=True).start()\n"
        "import atexit\n"  # atexit is LIFO: this check runs after notify's flush
        "atexit.register(lambda: print('connected' if got else 'never connected'))\n"
        "from wldictate.notify import notify\n"
        "notify('bye')\n"
    )
    env = {"DBUS_SESSION_BUS_ADDRESS": f"unix:path={fake_bus}", "PATH": "/usr/bin"}
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "connected"
