"""OSD placement over a fake Hyprland IPC socket (no compositor needed)."""

import json
import os
import shutil
import socket
import tempfile
import threading

import pytest

from wldictate import osd

TITLE = "wl-dictate-osd"


class FakeHypr:
    """Serves socket1 requests: records them, answers from a handler."""

    def __init__(self, tmp_path, monkeypatch, handler):
        # AF_UNIX paths are capped at ~107 bytes: pytest's tmp_path can be
        # longer, so the runtime dir is a short private directory.
        self._root = tempfile.mkdtemp(prefix="wld", dir="/tmp")
        sig = "testsig"
        d = os.path.join(self._root, "hypr", sig)
        os.makedirs(d)
        monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", sig)
        monkeypatch.setenv("XDG_RUNTIME_DIR", self._root)
        self.requests = []
        self._handler = handler
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(os.path.join(d, ".socket.sock"))
        self._srv.listen(8)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            with conn:
                req = conn.recv(65536).decode()
                self.requests.append(req)
                conn.sendall(self._handler(req))

    def close(self):
        self._srv.close()
        shutil.rmtree(self._root, ignore_errors=True)


CLIENTS = [
    {"title": "other", "at": [0, 0], "mapped": True},
    {"title": TITLE, "at": [1241, 690], "mapped": True},
]
MONITORS = [
    {"x": 0, "y": 0, "width": 2560, "height": 1440, "scale": 1.0},
    {"x": 2560, "y": 0, "width": 1440, "height": 900, "scale": 1.0},
]


@pytest.fixture
def hypr(tmp_path, monkeypatch):
    def handler(req):
        if req == "j/clients":
            return json.dumps(CLIENTS).encode()
        if req == "j/monitors":
            return json.dumps(MONITORS).encode()
        if req.startswith("dispatch hl."):
            return b"ok"
        return b"error"

    fake = FakeHypr(tmp_path, monkeypatch, handler)
    yield fake
    fake.close()


def test_window_position_finds_osd(hypr):
    assert osd.window_position(TITLE) == (1241, 690)
    assert osd.window_position("missing") is None


def test_on_some_monitor(hypr):
    assert osd.on_some_monitor(400, 1300)
    assert osd.on_some_monitor(3000, 100)
    assert not osd.on_some_monitor(3000, 1000)  # below the smaller monitor
    assert not osd.on_some_monitor(9000, 9000)


def test_move_window_uses_lua_dispatch(hypr):
    assert osd.move_window(TITLE, 400, 1300)
    req = hypr.requests[-1]
    assert req.startswith("dispatch hl.dsp.window.move(")
    assert "x = 400, y = 1300" in req and f"title:^({TITLE})$" in req


def test_move_window_falls_back_to_classic_dispatcher(tmp_path, monkeypatch):
    def handler(req):
        return b"ok" if req.startswith("dispatch movewindowpixel") else b"error"

    fake = FakeHypr(tmp_path, monkeypatch, handler)
    try:
        assert osd.move_window(TITLE, 10, 20)
        assert fake.requests[-1] == f"dispatch movewindowpixel exact 10 20,title:^({TITLE})$"
    finally:
        fake.close()


def test_no_hyprland_fails_soft(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    assert osd.window_position(TITLE) is None
    assert not osd.move_window(TITLE, 1, 2)
    assert not osd.on_some_monitor(1, 2)


def _focus_fake(tmp_path, monkeypatch, clients):
    def handler(req):
        if req == "j/clients":
            return json.dumps(clients).encode()
        if req == "j/cursorpos":
            return b'{"x": 700, "y": 900}'
        if req.startswith("dispatch hl."):
            return b"ok"
        return b"error"

    return FakeHypr(tmp_path, monkeypatch, handler)


def test_refocus_previous_returns_focus_and_keeps_cursor(tmp_path, monkeypatch):
    clients = [
        {"title": "editor", "address": "0xaa", "focusHistoryID": 1},
        {"title": TITLE, "address": "0xbb", "focusHistoryID": 0},
        {"title": "old", "address": "0xcc", "focusHistoryID": 2},
    ]
    fake = _focus_fake(tmp_path, monkeypatch, clients)
    try:
        assert osd.refocus_previous(TITLE)
        dispatches = [r for r in fake.requests if r.startswith("dispatch")]
        assert dispatches == [
            'dispatch hl.dsp.focus({ window = "address:0xaa" })',
            "dispatch hl.dsp.cursor.move({ x = 700, y = 900 })",
        ]
    finally:
        fake.close()


def test_refocus_previous_noop_when_pill_not_focused(tmp_path, monkeypatch):
    clients = [
        {"title": "editor", "address": "0xaa", "focusHistoryID": 0},
        {"title": TITLE, "address": "0xbb", "focusHistoryID": 1},
    ]
    fake = _focus_fake(tmp_path, monkeypatch, clients)
    try:
        assert not osd.refocus_previous(TITLE)
        assert not [r for r in fake.requests if r.startswith("dispatch")]
    finally:
        fake.close()


def test_refocus_previous_fails_soft_without_hyprland(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    assert not osd.refocus_previous(TITLE)
