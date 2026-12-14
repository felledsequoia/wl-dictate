"""Parity for the addons port (docs/rust-port-harness.md): native and
reference installers build the same trees (paths, bytes, modes) from the
same downloads, fail the same way, and carry the same pins. Downloads come
from file:// URLs and a local HTTP server (Range support, a dropped body).
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.py_reference import addons as ref
from wldictate import addons


def _tree(root: Path) -> list[tuple[str, int, bytes | None]]:
    out = []
    for p in sorted(root.rglob("*")):
        mode = p.lstat().st_mode & 0o7777
        out.append(
            (str(p.relative_to(root)), mode, p.read_bytes() if p.is_file() else None)
        )
    return out


def _pin(path: Path, url: str | None = None) -> tuple[str, str, int]:
    data = path.read_bytes()
    return (url or path.as_uri(), hashlib.sha256(data).hexdigest(), len(data))


def _run(mod, home: Path, monkeypatch, name, version, pins, members=()):
    monkeypatch.setenv("XDG_DATA_HOME", str(home))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    addon = mod.AddOn(name, version, tuple(mod.Wheel(*p) for p in pins), tuple(members))
    seen: list = []
    try:
        path = mod.install(addon, lambda n, d, t: seen.append((n, d, t)))
        out = ("ok", path.relative_to(home), _tree(path), seen[-1] if seen else None)
    except (mod.AddOnError, OSError) as e:
        out = ("err", type(e).__name__, str(e).split(":")[0])
    leftovers = (
        sorted(p.name for p in mod.root().iterdir()) if mod.root().exists() else []
    )
    return out, leftovers


def _both(tmp_path, monkeypatch, *args):
    a = _run(addons, tmp_path / "native", monkeypatch, *args)
    b = _run(ref, tmp_path / "ref", monkeypatch, *args)
    assert a == b
    return a


def _wheel(tmp_path: Path, members: dict[str, tuple[bytes, int]], name: str) -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for member, (data, mode) in members.items():
            info = zipfile.ZipInfo(member, (2024, 1, 2, 3, 4, 5))
            info.external_attr = mode << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    return path


WHEEL = {
    "pkg/__init__.py": (b"X = 1\n", 0o644),
    "pkg/_ext.so": (b"\x7fELF" + os.urandom(3000), 0o755),
    "pkg/data/": (b"", 0o755),
    "pkg/data/a.txt": (b"a" * 70000, 0),  # no mode: default perms
    "pkg-1.0.dist-info/RECORD": (b"r", 0o600),
}


def test_site_wheels(tmp_path, monkeypatch):
    w1 = _wheel(tmp_path, WHEEL, "pkg-1.0-py3-none-any.whl")
    w2 = _wheel(tmp_path, {"other/m.py": (b"", 0o644)}, "other-2-py3-none-any.whl")
    out = _both(tmp_path, monkeypatch, "site", "1", [_pin(w1), _pin(w2)])
    assert out[0][0] == "ok" and len(out[0][2]) == 11


def test_members_tar_and_plain(tmp_path, monkeypatch):
    lib = os.urandom(5000)
    w = _wheel(
        tmp_path, {"onnxruntime/capi/libx.so": (lib, 0o644), "o.py": (b"", 0)}, "w.whl"
    )
    sha = hashlib.sha256(lib).hexdigest()
    _both(
        tmp_path, monkeypatch, "m", "1", [_pin(w)], [("onnxruntime/capi/libx.so", sha)]
    )
    _both(
        tmp_path,
        monkeypatch,
        "m",
        "2",
        [_pin(w)],
        [("onnxruntime/capi/libx.so", "0" * 64)],
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in [
            ("pk/libparakeet.so", b"old"),
            ("pk/README", b"r"),
            ("pk/libparakeet.so", lib),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    tar = tmp_path / "pk.tar.gz"
    tar.write_bytes(buf.getvalue())
    out = _both(
        tmp_path, monkeypatch, "vk", "1", [_pin(tar)], [("pk/libparakeet.so", sha)]
    )
    assert out[0][0] == "ok"  # last duplicate wins in both
    gguf = tmp_path / "m odd%name.gguf"
    gguf.write_bytes(os.urandom(3 << 20))
    out = _both(tmp_path, monkeypatch, "gguf-m", "1", [_pin(gguf)])
    assert out[0][3] == ("m%20odd%25name.gguf", 3 << 20, 3 << 20)


def test_failures(tmp_path, monkeypatch):
    w = _wheel(tmp_path, {"m/__init__.py": (b"", 0)}, "t.whl")
    url, _, size = _pin(w)
    out = _both(tmp_path, monkeypatch, "t", "1", [(url, "f" * 64, size)])
    assert out == (("err", "AddOnError", "t.whl"), [])
    evil = _wheel(tmp_path, {"ok.py": (b"", 0), "../evil.py": (b"boom", 0)}, "e.whl")
    assert (
        _both(tmp_path, monkeypatch, "e", "1", [_pin(evil)])[0][2]
        == "unsafe path in wheel"
    )
    missing = ((tmp_path / "nope.whl").as_uri(), "0" * 64, 1)
    out = _both(tmp_path, monkeypatch, "r", "1", [missing])
    assert out[0] == ("err", "AddOnError", "download of nope.whl failed")


def test_pins_and_gguf_match():
    def flat(a):
        return (a.name, a.version, [vars(w) for w in a.wheels], a.members)

    for key in ("CUDA", "WHISPER", "VULKAN", "HANDSFREE"):
        assert flat(getattr(addons, key)) == flat(getattr(ref, key))
    for model in ("nemo-parakeet-tdt-0.6b-v2", "nemo-parakeet-tdt-0.6b-v3", "x"):
        for prec in ("f16", "q8_0", "int8"):
            got = want = None
            try:
                got = flat(addons.gguf_model(model, prec))
            except addons.AddOnError as e:
                got = str(e)
            try:
                want = flat(ref.gguf_model(model, prec))
            except ref.AddOnError as e:
                want = str(e)
            assert got == want


@pytest.mark.parametrize("xdg", ["", "/x/data"])
def test_root(monkeypatch, xdg):
    monkeypatch.setenv("XDG_DATA_HOME", xdg)
    assert addons.root() == ref.root()


class _Files(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802
        srv = self.server
        srv.seen.append(
            (self.path, self.headers.get("Range"), self.headers["User-Agent"])
        )
        if self.path not in srv.files:
            self.send_error(404)
            return
        data = srv.files[self.path]
        start = 0
        rng = self.headers.get("Range")
        if rng and srv.ranges:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}"
            )
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        body = data[start:]
        if srv.drops.get(self.path, 0) > 0:  # send half, then hang up
            srv.drops[self.path] -= 1
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.shutdown(2)
            return
        self.wfile.write(body)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Files)
    srv.files, srv.drops, srv.seen, srv.ranges = {}, {}, [], True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("ranges", [True, False])
def test_http_dropped_body(tmp_path, monkeypatch, server, ranges):
    """A connection dropped mid-body: urllib's read() returns the short body
    as if complete, so the reference always ends in a sha256 mismatch. The
    native downloader sees the short read, retries, and resumes from its
    last whole chunk when the server honours Range (else starts over)."""
    big = dict(WHEEL, **{"pkg/blob.bin": (os.urandom(3 << 20), 0o644)})
    w = _wheel(tmp_path, big, "pkg-1.0-py3-none-any.whl")
    data = w.read_bytes()
    server.files["/w/pkg.whl"] = data
    server.ranges = ranges
    pin = _pin(w, server.url + "/w/pkg.whl")
    server.drops["/w/pkg.whl"] = 1
    want = _run(ref, tmp_path / "r", monkeypatch, "h", "1", [pin])
    assert want == (("err", "AddOnError", "pkg.whl"), [])

    server.drops["/w/pkg.whl"] = 1
    server.seen.clear()
    got = _run(addons, tmp_path / "n", monkeypatch, "h", "1", [pin])
    assert got[0][0] == "ok"
    assert got[0][3] == ("pkg.whl", len(data), len(data))
    server.drops["/w/pkg.whl"] = 0
    clean = _run(ref, tmp_path / "r2", monkeypatch, "h", "1", [pin])
    assert got == clean  # same tree as an undisturbed reference install
    assert server.seen[0][1:] == (None, "wl-dictate")
    # Half the body arrived; whole 1 MiB chunks of it were kept.
    resume = (len(data) // 2) // (1 << 20) * (1 << 20)
    assert resume > 0 and server.seen[1][1] == f"bytes={resume}-"


def test_http_404(tmp_path, monkeypatch, server):
    pin = (server.url + "/missing.whl", "0" * 64, 1)
    out = _both(tmp_path, monkeypatch, "x", "1", [pin])
    assert out[0] == ("err", "AddOnError", "download of missing.whl failed")
