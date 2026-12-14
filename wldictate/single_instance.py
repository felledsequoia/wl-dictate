"""One tray per user session.

The tray holds an exclusive ``flock`` on a file in the runtime dir for its
whole life. A second tray (a manual start next to the systemd service, say)
sees the lock taken and exits instead of stealing the toggle socket. The
kernel drops the lock when the process dies, so a crash never leaves a stale
lock behind.
"""

from __future__ import annotations

from wldictate_native import single_instance_already_running

from .config import APP_NAME, runtime_dir


def lock_path() -> str:
    return str(runtime_dir() / f"{APP_NAME}.lock")


def already_running(path: str | None = None) -> bool:
    """Take the instance lock. True if another process already holds it.
    The lock fd stays open for the life of the process.
    Rust: ``wldictate-io::single_instance``."""
    return single_instance_already_running(path or lock_path())
