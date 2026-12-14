"""Parity for httpclient post_json / stream_sse (moved to Rust with
transform part 3), against the urllib reference on a real local server:
random replies, SSE framing, errors, per-read timeouts and cancel."""

from __future__ import annotations

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.py_reference import httpclient as ref
from wldictate import httpclient


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        hdrs = {
            k.lower(): v
            for k, v in self.headers.items()
            if k.lower() not in ("host", "accept-encoding", "connection", "user-agent")
            # ureq sends ureq's default "Accept: */*"; urllib sends none.
            and (k.lower(), v) != ("accept", "*/*")
        }
        self.server.requests.append((self.path, hdrs, body))
        status, ctype, chunks, delay = self.server.reply
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(sum(len(c) for c in chunks)))
        self.end_headers()
        try:
            for c in chunks:
                self.wfile.write(c)
                self.wfile.flush()
                time.sleep(delay)
        except OSError:
            self.server.closed_early = True


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.requests, srv.reply, srv.closed_early = [], None, False
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield srv
    srv.shutdown()
    srv.server_close()


_SSE_LINES = [
    b'data: {"a": 1}\n',
    b'data: {"b": [1, 2.5, null, true]}\r\n',
    b'data:   {"c": "\\u00e9"}\n',
    b"event: message_delta\n",
    b"event:  ping \r\n",
    b": keep-alive\n",
    b"\n",
    b"\r\n",
    b"data: not json\n",
    b'data: {"x":\n',
    b"data: 1}\n",
    b"data: [DONE]\n",
    b"data: [1, 2]\n",
    b"data: 7\n",
    b"data: \xff\xfe bad utf8\n",
    b"retry: 10\n",
    b"id: 5\n",
    b'data: "s"\n',
]


def _sse_body(rng: random.Random) -> list[bytes]:
    lines = [rng.choice(_SSE_LINES) for _ in range(rng.randrange(0, 25))]
    if rng.random() < 0.3:
        lines.append(rng.choice([b'data: {"tail": 1}', b"data: [DONE]"]))  # no newline
    blob = b"".join(lines)
    cuts = sorted(rng.sample(range(len(blob) + 1), min(3, len(blob) + 1)))
    return [blob[a:b] for a, b in zip([0, *cuts], [*cuts, len(blob)]) if blob[a:b]]


def _reply(rng: random.Random, stream: bool):
    k = rng.random()
    if k < 0.15:
        status = rng.choice([400, 401, 404, 429, 500, 503])
        body = rng.choice(
            [
                b'{"error": {"message": "bad key"}}',
                b'{"error": "nope"}',
                b'{"error": {"message": ""}}',
                b"<html>oops</html>  ",
                b"",
            ]
        )
        return (status, "application/json", [body], 0.0)
    if stream:
        return (200, "text/event-stream", _sse_body(rng), 0.0)
    body = rng.choice(
        [
            json.dumps({"choices": [{"message": {"content": "hi é"}}]}).encode(),
            b'{"a": 1.0, "b": [1, 2], "c": null}',
            b"[1, 2]",
            b"not json",
            b"",
            b'{"big": 12345678901234567890}',
        ]
    )
    return (200, "application/json", [body], 0.0)


def _call(mod, server, stream, body, headers, timeout_s=5.0):
    try:
        if stream:
            out = list(
                mod.stream_sse(
                    server.url + "/s", body, headers=headers, timeout_s=timeout_s
                )
            )
        else:
            out = mod.post_json(
                server.url + "/j", body, headers=headers, timeout_s=timeout_s
            )
    except mod.HttpError as e:
        msg = str(e)
        if msg.startswith("reply is not JSON: "):
            msg = "reply is not JSON: <parser text>"  # json vs serde_json wording
        out = ("HttpError", msg, e.status)
    return out


def test_json_and_sse_match_reference(server):
    rng = random.Random(11)
    for i in range(400):
        stream = rng.random() < 0.6
        server.reply = _reply(rng, stream)
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "héllo"}],
            "n": i,
        }
        headers = rng.choice([None, {"Authorization": "Bearer k"}, {"x-api-key": "k"}])
        server.requests.clear()
        want = _call(ref, server, stream, body, headers)
        want_req = server.requests[:]
        server.requests.clear()
        got = _call(httpclient, server, stream, body, headers)
        assert got == want, (i, server.reply)
        # Same path, body bytes and headers (names compared case-insensitively).
        assert server.requests == want_req, i


def _slow(delay):
    return (
        200,
        "text/event-stream",
        [b'data: {"n": %d}\n\n' % i for i in range(6)],
        delay,
    )


@pytest.mark.parametrize("mod", [httpclient, ref])
def test_timeout_is_per_read(server, mod):
    server.reply = _slow(0.3)  # 1.8 s total, 0.3 s gaps, 1 s timeout
    out = _call(mod, server, True, {}, None, timeout_s=1.0)
    assert [d["n"] for _, d in out] == list(range(6))
    server.reply = _slow(1.5)
    assert _call(mod, server, True, {}, None, timeout_s=1.0) == (
        "HttpError",
        "timed out reading the stream",
        None,
    )


def test_closing_the_stream_closes_the_connection(server):
    server.reply = (
        200,
        "text/event-stream",
        [b'data: {"n": 1}\n\n'] + [b": pad " + b"x" * 65536 + b"\n"] * 200,
        0.01,
    )
    server.closed_early = False
    gen = httpclient.stream_sse(server.url + "/s", {}, timeout_s=5.0)
    assert next(gen) == (None, {"n": 1})
    gen.close()
    deadline = time.monotonic() + 5
    while not server.closed_early and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.closed_early
