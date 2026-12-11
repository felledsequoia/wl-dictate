"""Hyprland placement for the OSD status pill.

On Wayland a client cannot position its own window, so the pill's place is
remembered in global layout coordinates and applied through Hyprland's IPC
socket (socket1, the one ``hyprctl`` uses) after each map. The user moves
the pill by dragging it (or Super+drag); the tray reads the new position
back when the pill hides and persists it.

All calls fail soft (None / False): outside Hyprland the pill simply keeps
its default placement.
"""

from __future__ import annotations

import json
import os
import socket

from .hypr import instance_dir

#: Per-request IPC timeout. Runs on the Qt main thread: keep it short.
_IPC_TIMEOUT_S = 0.5


def _request(cmd: str) -> bytes | None:
    d = instance_dir(dict(os.environ))
    if d is None:
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(_IPC_TIMEOUT_S)
            s.connect(os.path.join(d, ".socket.sock"))
            s.sendall(cmd.encode())
            chunks = []
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks)
    except OSError:
        return None


def _json(cmd: str) -> list | dict | None:
    raw = _request(f"j/{cmd}")
    if raw is None:
        return None
    try:
        return json.loads(raw or b"null")
    except ValueError:
        return None


def window_position(title: str) -> tuple[int, int] | None:
    """Global top-left of the mapped window with exactly ``title``."""
    clients = _json("clients")
    if not isinstance(clients, list):
        return None
    for c in clients:
        if isinstance(c, dict) and c.get("title") == title and c.get("mapped", True):
            at = c.get("at")
            if isinstance(at, list) and len(at) == 2:
                return int(at[0]), int(at[1])
    return None


def on_some_monitor(x: int, y: int) -> bool:
    """True when (x, y) lies on a connected monitor (layout may change)."""
    monitors = _json("monitors")
    if not isinstance(monitors, list):
        return False
    for m in monitors:
        try:
            scale = float(m.get("scale") or 1.0)
            w = int(m["width"] / scale)
            h = int(m["height"] / scale)
            if m["x"] <= x < m["x"] + w and m["y"] <= y < m["y"] + h:
                return True
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    return False


def move_window(title: str, x: int, y: int) -> bool:
    """Move the window with exactly ``title`` to global (x, y)."""
    selector = f"title:^({title})$"
    # Hyprland >= 0.55 evaluates dispatch arguments as Lua.
    lua = f'hl.dsp.window.move({{ window = "{selector}", x = {x}, y = {y} }})'
    reply = _request(f"dispatch {lua}")
    if reply is not None and reply.strip() == b"ok":
        return True
    # Older (hyprlang) Hyprland: classic dispatcher syntax.
    reply = _request(f"dispatch movewindowpixel exact {x} {y},{selector}")
    return reply is not None and reply.strip() == b"ok"
