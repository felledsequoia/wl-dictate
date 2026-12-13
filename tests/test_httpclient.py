"""httpclient against a real local HTTP server: JSON, SSE, multipart, errors."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from wldictate import httpclient
from wldictate.httpclient import HttpError


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep pytest output clean
        pass

    def do_POST(self):  # noqa: N802 (http.server API)
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, self.headers, body))  # case-insensitive
        route = self.server.routes[self.path]
        status, ctype, payload = route() if callable(route) else route
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.requests, srv.routes = [], {}
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield srv
    srv.shutdown()
    srv.server_close()


def _json(status, obj):
    return (status, "application/json", json.dumps(obj).encode())


def test_post_json_sends_body_and_headers(server):
    server.routes["/v1/x"] = _json(200, {"ok": 1})
    reply = httpclient.post_json(
        server.url + "/v1/x", {"a": "b"}, headers={"x-api-key": "K"}, timeout_s=5
    )
    assert reply == {"ok": 1}
    path, headers, body = server.requests[0]
    assert json.loads(body) == {"a": "b"}
    assert headers["x-api-key"] == "K"
    assert headers["Content-Type"] == "application/json"
    assert headers["User-Agent"].startswith("wl-dictate/")


def test_api_error_message_is_extracted_and_key_not_leaked(server):
    server.routes["/e"] = _json(401, {"error": {"message": "invalid x-api-key"}})
    with pytest.raises(HttpError) as info:
        httpclient.post_json(
            server.url + "/e", {}, headers={"x-api-key": "SECRET"}, timeout_s=5
        )
    assert info.value.status == 401 and not info.value.retryable
    assert "invalid x-api-key" in str(info.value) and "SECRET" not in str(info.value)


def test_unreachable_and_bad_json_raise_http_error(server):
    with pytest.raises(HttpError) as info:
        httpclient.post_json("http://127.0.0.1:9/none", {}, timeout_s=2)
    assert info.value.status is None and info.value.retryable
    server.routes["/t"] = (200, "text/plain", b"not json")
    with pytest.raises(HttpError, match="not JSON"):
        httpclient.post_json(server.url + "/t", {}, timeout_s=5)


def test_stream_sse_parses_events_comments_and_done(server):
    sse = (
        b": keep-alive\n\n"
        b'event: content_block_delta\ndata: {"n": 1}\n\n'
        b'data: {"n": 2}\r\n\r\n'
        b"data: not-json\n\n"
        b"data: [DONE]\n\n"
        b'data: {"n": 3}\n\n'
    )
    server.routes["/s"] = (200, "text/event-stream", sse)
    events = list(
        httpclient.stream_sse(server.url + "/s", {"stream": True}, timeout_s=5)
    )
    assert events == [("content_block_delta", {"n": 1}), (None, {"n": 2})]
    assert server.requests[0][1]["Accept"] == "text/event-stream"


def test_stream_sse_http_error(server):
    server.routes["/s"] = _json(
        529, {"error": {"type": "overloaded_error", "message": "Overloaded"}}
    )
    with pytest.raises(HttpError, match="Overloaded"):
        list(httpclient.stream_sse(server.url + "/s", {}, timeout_s=5))


def test_post_multipart_encodes_fields_and_file(server):
    server.routes["/up"] = _json(200, {"text": "hi"})
    reply = httpclient.post_multipart(
        server.url + "/up",
        {"model": "m", "language": "en"},
        {"file": ("audio.wav", b"RIFF\x00\x01", "audio/wav")},
        timeout_s=5,
    )
    assert reply == {"text": "hi"}
    _, headers, body = server.requests[0]
    boundary = headers["Content-Type"].split("boundary=")[1]
    assert body.endswith(f"--{boundary}--\r\n".encode())
    assert b'name="model"\r\n\r\nm\r\n' in body
    assert (
        b'name="file"; filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\nRIFF\x00\x01\r\n'
        in body
    )


def test_with_retries_retries_transient_only():
    sleeps, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 2:
            raise HttpError("HTTP 503: busy", 503)
        return "ok"

    assert httpclient.with_retries(flaky, 1, sleep=sleeps.append) == "ok"
    assert len(calls) == 2 and len(sleeps) == 1
    assert httpclient.RETRY_BASE_S <= sleeps[0] <= httpclient.RETRY_BASE_S * 1.25

    def denied():
        calls.append(1)
        raise HttpError("HTTP 401", 401)

    calls.clear()
    with pytest.raises(HttpError):
        httpclient.with_retries(denied, 3, sleep=sleeps.append)
    assert len(calls) == 1  # 4xx auth errors are not retried


def test_with_retries_gives_up_after_budget():
    calls = []

    def down():
        calls.append(1)
        raise HttpError("timed out")

    with pytest.raises(HttpError):
        httpclient.with_retries(down, 1, sleep=lambda s: None)
    assert len(calls) == 2
