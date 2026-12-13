"""Non-blocking desktop notifications.

The old code called ``subprocess.run(["notify-send", ...], timeout=3)`` on the
Qt main thread, stalling the UI for up to 3 seconds per toast. This helper
fires and forgets.

The work is done in Rust (``rust/wldictate-io``, bound in ``wldictate_native``: D-Bus straight to the
notification server, no process per toast). Source runs without the native
module (``uv sync --no-group native``) fall back to ``notify-send``.
"""

from __future__ import annotations

import atexit
import subprocess

#: Longest a process waits at exit for toasts still being sent.
_FLUSH_AT_EXIT_MS = 1000

try:
    from wldictate_native import flush as _native_flush
    from wldictate_native import notify as _native_notify
except ImportError:  # native module not built: see the module docstring
    _native_notify = None
else:
    # Toasts are sent on Rust threads, which die with the process. Short-lived
    # runs (``--toggle`` with no tray) would lose their only toast without this.
    atexit.register(_native_flush, _FLUSH_AT_EXIT_MS)

_TITLE = "Dictation Tool"


def notify(message: str, *, title: str = _TITLE, timeout_ms: int = 3000) -> None:
    if _native_notify is not None:
        _native_notify(message, title=title, timeout_ms=max(0, timeout_ms))
        return
    try:
        subprocess.Popen(
            ["notify-send", "-t", str(timeout_ms), title, message],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
    except Exception:
        pass  # notifications are best-effort, never fatal
