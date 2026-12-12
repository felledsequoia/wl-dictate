"""Hyprland placement for the OSD status pill.

On Wayland a client cannot position its own window, so the pill's place is
remembered in global layout coordinates and applied through Hyprland's IPC
socket (socket1, the one ``hyprctl`` uses) after each map. The user moves
the pill by dragging it (or Super+drag); the tray reads the new position
back when the pill hides and persists it. A click on the pill focuses it;
``refocus_previous`` hands focus back so dictation keeps typing into the
app the user was in.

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


def _dispatch(lua: str, classic: str) -> bool:
    """Run a dispatcher: Lua form (Hyprland >= 0.55 evaluates dispatch
    arguments as Lua), else the classic (hyprlang) form."""
    for cmd in (lua, classic):
        reply = _request(f"dispatch {cmd}")
        if reply is not None and reply.strip() == b"ok":
            return True
    return False


def move_window(title: str, x: int, y: int) -> bool:
    """Move the window with exactly ``title`` to global (x, y)."""
    selector = f"title:^({title})$"
    return _dispatch(
        f'hl.dsp.window.move({{ window = "{selector}", x = {x}, y = {y} }})',
        f"movewindowpixel exact {x} {y},{selector}",
    )


def refocus_previous(title: str) -> bool:
    """Give keyboard focus back to the window used before the window with
    exactly ``title`` took it (a click on the pill focuses it, so dictated
    text would land in the pill). The cursor stays where it is: Hyprland
    warps it to the newly focused window otherwise.

    No-op (False) when ``title`` does not hold focus.
    """
    clients = _json("clients")
    if not isinstance(clients, list):
        return False
    ranked = sorted(
        (
            c
            for c in clients
            if isinstance(c, dict) and c.get("focusHistoryID", -1) >= 0
        ),
        key=lambda c: c["focusHistoryID"],
    )
    if len(ranked) < 2 or ranked[0].get("title") != title:
        return False
    address = ranked[1].get("address")
    cursor = _json("cursorpos")
    if not _dispatch(
        f'hl.dsp.focus({{ window = "address:{address}" }})',
        f"focuswindow address:{address}",
    ):
        return False
    if isinstance(cursor, dict) and "x" in cursor and "y" in cursor:
        x, y = int(cursor["x"]), int(cursor["y"])
        _dispatch(f"hl.dsp.cursor.move({{ x = {x}, y = {y} }})", f"movecursor {x} {y}")
    return True
