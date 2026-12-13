"""Hyprland focused-window tracking via the event socket (no subprocesses).

The Electron gate and the contextual-transform context capture both need
the focused window's class/title. Shelling out to ``hyprctl activewindow``
per rewrite (subprocess spawn, up to a 1 s timeout) on the typing hot path
is exactly the kind of per-keystroke cost this pipeline avoids elsewhere.

``FocusTracker`` subscribes ONCE to Hyprland's event socket (socket2) and
keeps the active window cached; reads are a lock-guarded tuple copy. The
initial state (and a refresh after every reconnect) comes from the request
socket (socket1, the same IPC ``hyprctl`` uses); still no subprocess.

Non-Hyprland sessions get ``None`` from :func:`get_focus_tracker`; callers
fall back to their previous behavior (a TTL-cached ``hyprctl`` call, see
``emitter.focused_window``).

Implemented in Rust (``rust/wldictate-io/src/hypr.rs``); the reader thread
is native and never holds the GIL.
"""

from __future__ import annotations

import threading

from wldictate_native import FocusTracker, parse_activewindow_event
from wldictate_native import hypr_instance_dir as _instance_dir

__all__ = [
    "FocusTracker",
    "get_focus_tracker",
    "instance_dir",
    "parse_activewindow_event",
]

_ENV_KEYS = ("HYPRLAND_INSTANCE_SIGNATURE", "XDG_RUNTIME_DIR")


def instance_dir(env: dict[str, str]) -> str | None:
    """Directory holding Hyprland's IPC sockets, or None when not Hyprland."""
    return _instance_dir({k: env[k] for k in _ENV_KEYS if k in env})


# ── Process-wide singleton ───────────────────────────────────────────────────

_lock = threading.Lock()
_tracker: FocusTracker | None = None
_tracker_failed = False


def get_focus_tracker(env: dict[str, str]) -> FocusTracker | None:
    """Shared tracker for this process; None when not running under Hyprland."""
    global _tracker, _tracker_failed
    with _lock:
        if _tracker is not None:
            return _tracker
        if _tracker_failed:
            return None
        d = instance_dir(env)
        if d is None:
            _tracker_failed = True
            return None
        _tracker = FocusTracker(f"{d}/.socket2.sock", f"{d}/.socket.sock")
        return _tracker
