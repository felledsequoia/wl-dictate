"""Replay parity for the virtual keyboard (docs/rust-port-harness.md).

A fake compositor captures every byte the client writes, plus the text of
every keymap uploaded through SCM_RIGHTS. The device-op streams of both
replay recordings (backspaces + text, as ``CorrectingEmitter`` drove them)
plus exotic-unicode traffic that cycles the LRU slots are typed through
the native keyboard and the pre-port reference. The wire streams must be
byte-identical once the key-event timestamps (wall clock) are masked.
"""

from __future__ import annotations

import array
import socket
import shutil
import struct
import tempfile
import threading

import pytest

from tests import replay_harness as rh
from tests.py_reference import vkbd as ref
from tests.test_render_replay import _drive
from wldictate import vkbd
from wldictate.render import RenderProxy

FIXTURES = sorted(p.stem for p in rh.FIXTURES.glob("*.json"))
GLOBALS = ((1, "wl_seat", 7), (2, "zwp_virtual_keyboard_manager_v1", 1))
#: Exotic traffic: more distinct symbols than LRU slots, then reuse.
EXOTIC = "é😀" + "".join(chr(0x4E00 + i) for i in range(20)) + "éœ\tñ"


def _event(obj: int, opcode: int, payload: bytes) -> bytes:
    return struct.pack("<II", obj, ((8 + len(payload)) << 16) | opcode) + payload


class Compositor(threading.Thread):
    """Answers get_registry and sync; records bytes and keymap uploads."""

    def __init__(self, path: str) -> None:
        super().__init__(daemon=True)
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(path)
        self.srv.listen(1)
        self.data = bytearray()
        self.keymaps: list[str] = []
        self.start()

    def run(self) -> None:
        conn, _ = self.srv.accept()
        pos = 0
        while True:
            msg, anc, _flags, _ = conn.recvmsg(65536, socket.CMSG_SPACE(16))
            for _level, _type, raw in anc:
                for fd in array.array("i", raw[: len(raw) - len(raw) % 4]):
                    with open(fd, "rb", closefd=True) as f:
                        self.keymaps.append(f.read().decode())
            if not msg:
                return
            self.data += msg
            while len(self.data) - pos >= 8:
                obj, so = struct.unpack_from("<II", self.data, pos)
                size, op = so >> 16, so & 0xFFFF
                if len(self.data) - pos < size:
                    break
                if obj == 1:
                    (arg,) = struct.unpack_from("<I", self.data, pos + 8)
                    conn.sendall(self._reply(op, arg))
                pos += size

    @staticmethod
    def _reply(op: int, arg: int) -> bytes:
        if op == 0:  # sync -> wl_callback.done
            return _event(arg, 0, struct.pack("<I", 0))
        out = b""
        for name, iface, ver in GLOBALS:  # get_registry -> globals
            out += _event(
                arg,
                0,
                struct.pack("<I", name)
                + ref._marshal_string(iface)
                + struct.pack("<I", ver),
            )
        return out


def _masked(data: bytes) -> list[bytes]:
    """Split into requests; zero key-event (opcode 1, 20 bytes) timestamps."""
    out, pos = [], 0
    while pos < len(data):
        obj, so = struct.unpack_from("<II", data, pos)
        msg = bytearray(data[pos : pos + (so >> 16)])
        if obj != 1 and so & 0xFFFF == 1 and len(msg) == 20:
            msg[8:12] = b"\0\0\0\0"
        out.append(bytes(msg))
        pos += so >> 16
    return out


@pytest.fixture
def sockdir():
    """Short directory: AF_UNIX paths are limited to 107 bytes."""
    d = tempfile.mkdtemp(prefix="vk", dir="/tmp")
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _type(cls, sockdir, ops) -> tuple[list[bytes], list[str], int]:
    path = f"{sockdir}/wayland-{cls.__module__.count('.')}"
    comp = Compositor(path)
    vk = cls({"WAYLAND_DISPLAY": path}, timeout_s=3.0)
    for op in ops:
        if op[0] == "rewrite":
            vk.type_backspaces(op[1])
            vk.type_text(op[2])
        elif op[0] == "emit":
            vk.type_text(op[1])
        elif op[0] == "press":
            vk.press_named(op[1])
        elif op[0] == "ctrl":
            vk.ctrl_tap(op[1])
    sent = vk.keys_sent
    vk.close()
    comp.join(5)
    return _masked(bytes(comp.data)), comp.keymaps, sent


@pytest.mark.parametrize("name", FIXTURES)
def test_vkbd_wire_bytes_match_reference(name, sockdir):
    ops = _drive(RenderProxy, rh.load(name)[0], settle=True)[0][:-1]
    ops += [
        ("emit", EXOTIC),
        ("press", "Return"),
        ("press", "F13"),
        ("ctrl", "v"),
        ("ctrl", "é"),
    ]
    got = _type(vkbd.WaylandVirtualKeyboard, sockdir, ops)
    want = _type(ref.WaylandVirtualKeyboard, sockdir, ops)
    assert got[2] == want[2] and got[2] > 100
    assert len(got[1]) == len(want[1]) > 2  # initial + LRU re-uploads
    assert got[1] == want[1]
    assert got[0] == want[0]
