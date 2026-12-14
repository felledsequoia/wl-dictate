"""CLI parity: the Rust `wl-dictate` binary vs `wl_dictate.py` for every
flag the Rust program implements (docs/rust-port-harness.md, step 7):
same stdout, stderr and exit code."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUST = ROOT / "rust" / "target" / "release" / "wl-dictate"
TIMEOUT_S = 60

pytestmark = pytest.mark.skipif(
    not RUST.is_file(), reason="cargo build --release -p wl-dictate first"
)


def _run(cmd, env):
    p = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        stdin=subprocess.DEVNULL,
    )
    return p.returncode, p.stdout, p.stderr


def _both(args, env):
    py = _run([sys.executable, str(ROOT / "wl_dictate.py"), *args], env)
    rs = _run([str(RUST), *args], env)
    return py, rs


def _env(tmp_path, cfg=None):
    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")
    # AF_UNIX paths are capped at 108 bytes: pytest's tmp_path is too deep.
    env["XDG_RUNTIME_DIR"] = tempfile.mkdtemp(prefix="wld")
    if cfg is not None:
        d = tmp_path / "xdg" / "wl-dictate"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg))
    return env


_ARGV = [
    ["--help"],
    ["-h"],
    ["--bogus"],
    ["-x", "y"],
    ["--Toggle"],
    ["--check-models", "-h"],
    ["--check-models", "--help"],
    ["--check-models", "--bogus"],
    ["--check-models", "--json", "--pick-model"],
    ["--check-models", "--pick-model", "--json"],
    ["--check-models", "x", "y"],
    ["--check-models", "--js"],
    ["--check-models", "--json"],
    ["--check-models", "--pick"],
    ["--check-models", "--pick-model"],
    ["--check-models", "--"],
    ["--check-models", "--", "--json"],
    ["--check-models", "--json=1"],
    ["--check-models", "--he"],
    ["--check-models", "-j"],
    ["--check-models", "--bogus", "-h"],
    ["--check-models", "--json", "--json"],
]


@pytest.mark.parametrize("args", _ARGV, ids=[" ".join(a) for a in _ARGV])
def test_flags_match(tmp_path, args):
    py, rs = _both(args, _env(tmp_path))
    assert rs == py


_CONFIGS = [
    None,
    {},
    {"device": "vulkan"},
    {"device": "cpu", "gpu": "0000:09:00.0"},
    {"gpu": "0000:FF:00.0"},
    {"gpu": "0000:09:00.0"},
    {"contextual": {"profile": "anthropic"}},
    {
        "contextual": {
            "profile": "big",
            "profiles": {
                "big": {
                    "backend": "openai",
                    "base_url": "http://127.0.0.1:8080/v1",
                    "model": "llama-70b",
                },
                "small": {
                    "backend": "openai",
                    "base_url": "http://localhost:1/v1",
                    "model": "qwen-1.5b",
                },
                "ünïcode-name-long": {
                    "backend": "anthropic",
                    "base_url": "",
                    "model": "claude",
                },
            },
        }
    },
]


@pytest.mark.parametrize("i", range(len(_CONFIGS)))
def test_check_models_report_matches(tmp_path, i):
    py, rs = _both(["--check-models"], _env(tmp_path, _CONFIGS[i]))
    assert rs == py


def test_devices_match(tmp_path):
    py, rs = _both(["--devices"], _env(tmp_path))
    assert rs == py


class _Server:
    def __init__(self, path: Path) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(path))
        self.sock.listen(4)
        self.got: list[bytes] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            data = b""
            while chunk := conn.recv(64):
                data += chunk
            self.got.append(data)
            conn.close()


@pytest.mark.parametrize(
    "flag,verb",
    [
        ("--toggle", b"toggle"),
        ("--toggle-contextual", b"toggle-contextual"),
        ("--hold-start", b"hold-start"),
        ("--hold-start-contextual", b"hold-start-contextual"),
        ("--hold-stop", b"hold-stop"),
    ],
)
def test_toggle_sends_same_verb(tmp_path, flag, verb):
    env = _env(tmp_path)
    server = _Server(Path(env["XDG_RUNTIME_DIR"]) / "wl-dictate.sock")
    py, rs = _both([flag], env)
    server.sock.close()
    assert rs == py == (0, "", "")
    assert server.got == [verb, verb]


def test_toggle_without_tray_fails_alike(tmp_path):
    env = _env(tmp_path)
    env["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"  # no toast
    py, rs = _both(["--toggle"], env)
    assert rs == py == (1, "", "")
