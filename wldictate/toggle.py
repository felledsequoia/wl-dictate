"""Toggle client: pokes the tray app over its Unix socket."""

from __future__ import annotations

import os
import shutil
import socket
import sys
from pathlib import Path

from .config import legacy_socket_paths, socket_path
from .notify import notify


#: Native client (rust/wl-dictate-toggle): same flags and socket protocol as
#: ``main``, but starts in ~1 ms instead of ~55 ms (Python) or ~1.4 s
#: (one-file binary, which unpacks itself on every run).
FAST_TOOL = "wl-dictate-toggle"
_CARGO_BUILD = Path("rust") / FAST_TOOL / "target" / "release" / FAST_TOOL


def fast_tool(binary_dir: str | Path, script_dir: str | Path) -> str | None:
    """Path of the native toggle client, or None to use ``wl-dictate --toggle``.

    Looks next to the running binary (release layout), in the source tree's
    cargo build, then on PATH.
    """
    for candidate in (Path(binary_dir) / FAST_TOOL, Path(script_dir) / _CARGO_BUILD):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(FAST_TOOL)


def _candidate_sockets() -> list[Path]:
    return [socket_path(), *legacy_socket_paths()]


def main(verb: str = "toggle") -> int:
    """Send a toggle verb ("toggle" | "toggle-contextual") to the tray."""
    last_error: Exception | None = None
    for path in _candidate_sockets():
        if not os.path.exists(path):
            continue
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(1.0)
            sock.connect(str(path))
            sock.sendall(verb.encode())
            return 0
        except OSError as e:
            last_error = e
        finally:
            sock.close()
    if last_error is not None:
        notify(f"Dictation toggle failed: {last_error}", title="Dictation Error")
    else:
        notify("Tray app is not running", title="Dictation")
    return 1


if __name__ == "__main__":
    sys.exit(main())
