"""One tray per user session.

The tray holds an exclusive ``flock`` on a file in the runtime dir for its
whole life. A second tray (a manual start next to the systemd service, say)
sees the lock taken and exits instead of stealing the toggle socket. The
kernel drops the lock when the process dies, so a crash never leaves a stale
lock behind.
"""

from __future__ import annotations

import fcntl
import os

from .config import APP_NAME, runtime_dir

_held: int | None = None  # fd kept open for the life of the process


def lock_path() -> str:
    return str(runtime_dir() / f"{APP_NAME}.lock")


def already_running(path: str | None = None) -> bool:
    """Take the instance lock. True if another process already holds it."""
    global _held
    path = path or lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return True
    _held = fd
    return False
