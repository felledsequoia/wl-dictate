"""Parity for the cloud + multipart-upload port (docs/rust-port-harness.md).

Native and reference clients hit the same local HTTP server: the request
bodies must be identical once the random boundary is normalized, the
headers the server sees must match, and replies / errors (status, message,
retryable) must match. WAV bytes and word spreading are compared on real
speech and edge-case signals.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from tests import replay_harness as rh
from tests.py_reference import cloud as ref_cloud
from tests.py_reference import httpclient as ref_http
from wldictate import cloud, httpclient


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, dict(self.headers), body))
        route = self.server.routes[self.path]
        status, ctype, payload = route() if callable(route) else route
        if status == "sleep":
            time.sleep(1.5)
            status = 200
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.requests, srv.routes = [], {}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield srv
    srv.shutdown()
    srv.server_close()


def _norm(headers: dict, body: bytes) -> tuple[dict, bytes]:
    keep = {k.lower(): v for k, v in headers.items()}
    b = keep["content-type"].split("boundary=")[1]
    keep = {k: v.replace(b, "B") for k, v in keep.items()}
    for k in ("host", "connection", "accept-encoding", "accept"):
        keep.pop(k, None)
    return keep, body.replace(b.encode(), b"B")


def _outcome(fn):
    try:
        return ("ok", fn())
    except (httpclient.HttpError, ref_http.HttpError) as e:
        return ("err", type(e).__name__, str(e), e.status, e.retryable)


ROUTES = {
    "/ok": (
        200,
        "application/json",
        json.dumps({"text": " hi ", "n": 1.5, "l": [1, None]}).encode(),
    ),
    "/e401": (401, "application/json", b'{"error": {"message": "Invalid API Key"}}'),
    "/e429": (429, "application/json", b'{"error": "slow down"}'),
    "/e500": (500, "text/html", b"  <html>" + b"x" * 400 + b"</html>"),
    "/notobj": (200, "application/json", b"[1, 2]"),
    "/slow": ("sleep", "application/json", b"{}"),
}


@pytest.mark.parametrize("path", sorted(ROUTES))
def test_post_multipart_matches(server, path):
    server.routes.update(ROUTES)
    fields = {"model": "whisper-large-v3-turbo", "language": "en", "prompt": "naïve ✓"}
    files = {"file": ("audio.wav", b"RIFF\x00\x01\xff", "audio/wav")}
    hdrs = {"Authorization": "Bearer SECRET"}
    t = 0.5 if path == "/slow" else 5
    got = _outcome(
        lambda: httpclient.post_multipart(
            server.url + path, fields, files, headers=hdrs, timeout_s=t
        )
    )
    want = _outcome(
        lambda: ref_http.post_multipart(
            server.url + path, fields, files, headers=hdrs, timeout_s=t
        )
    )
    if path == "/slow":
        # urllib's read timeout vs ureq's: both are "timed out ..." HttpErrors.
        assert got[3:] == want[3:] == (None, True)
        assert got[2].startswith("timed out") and want[2].startswith("timed out")
        return
    assert got[0] == want[0] and got[2:] == want[2:]
    assert "SECRET" not in repr(got)
    (_, h1, b1), (_, h2, b2) = server.requests
    assert _norm(h1, b1) == _norm(h2, b2)


def test_unreachable(server):
    got = _outcome(
        lambda: httpclient.post_multipart("http://127.0.0.1:9/x", {}, {}, timeout_s=2)
    )
    want = _outcome(
        lambda: ref_http.post_multipart("http://127.0.0.1:9/x", {}, {}, timeout_s=2)
    )
    # The OS error text differs (ureq vs urllib); the shape must not.
    assert got[3:] == want[3:] == (None, True)
    assert got[2].startswith("cannot reach 127.0.0.1:9: ")
    assert want[2].startswith("cannot reach 127.0.0.1:9: ")


def _signals() -> list[np.ndarray]:
    name = sorted(p.stem for p in rh.FIXTURES.glob("*.json"))[0]
    speech = rh.load(name)[1].astype(np.float32) / 32768.0
    rng = np.random.default_rng(3)
    return [
        speech[: 16000 * 30],
        np.zeros(0, np.float32),
        np.array([1.0, -1.0, 2.0, -3.0, 0.99999, -0.99999, 1e-9, 0.5], np.float32),
        (rng.standard_normal(16000) * 2).astype(np.float32),
        np.linspace(-1, 1, 16000).astype(np.float64),  # float64 input
    ]


def test_wav_and_words_match():
    for x in _signals():
        assert cloud.encode_wav(x) == ref_cloud.encode_wav(x)
    for text in ["Hello, world.", "", "  a \t b\nc ", "Ünïcode\u00a0split\u2003x"]:
        for dur in (0.0, 1.0, 2.37, 300.0):
            assert cloud.text_to_words(text, dur) == ref_cloud.text_to_words(text, dur)


def test_cloud_transcriber_end_to_end(server):
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] % 2:  # first try of each request: transient 503
            return (503, "application/json", b'{"error": {"message": "busy"}}')
        return (200, "application/json", b'{"text": "  Hello, world.  "}')

    server.routes["/v1/audio/transcriptions"] = flaky
    audio = _signals()[0]
    outs = []
    for mod in (cloud, ref_cloud):
        t = mod.CloudTranscriber(server.url + "/v1/", "m", "SECRET", language="en")
        t.load()
        outs.append((t.transcribe(audio, final=True, prompt="ctx"), t.recognize(audio)))
    assert outs[0] == outs[1]
    bodies = [_norm(h, b) for _, h, b in server.requests]
    assert len(bodies) == 8 and bodies[:4] == bodies[4:]
