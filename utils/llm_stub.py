"""Deterministic OpenAI-compatible chat-completions stub for contextual-mode
parity runs (no model, no network, no keys).

    uv run python utils/llm_stub.py PORT [--log requests.jsonl] [--delay 0.05]

``POST /v1/messages`` is the Anthropic Messages API (JSON, or the SSE
events ``message_start`` .. ``message_stop`` when ``stream`` is true; the
Python client reads ``event:`` + ``data:`` pairs). A transcript containing
``shorter`` is answered ``@@REVISE@@ <first 3 words of the previous reply>``
when the request carries history, so revise-in-place is exercised.

``POST /v1/chat/completions`` replies with the user transcript upper-cased
(the text after ``TRANSCRIPT:\\n``), as JSON or, when ``stream`` is true, as
SSE chunks of two words each. A transcript containing ``boom`` gets HTTP
500. Prefill requests (``max_tokens`` 1) get ``"x"``. Every request is
appended to the log as one JSON line ``{"path", "headers", "body"}`` (image
bytes elided to their length class) so two workers' requests can be compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MARK = "TRANSCRIPT:\n"
ERROR_WORD = "boom"


def transcript_of(body: dict) -> str:
    content = body["messages"][-1]["content"]
    if isinstance(content, list):  # image first, then the text part(s)
        content = "".join(p["text"] for p in content if p.get("type") == "text")
    return content.split(MARK, 1)[-1]


def previous_reply(body: dict) -> str | None:
    """The last assistant turn of the history, if any."""
    for m in reversed(body["messages"]):
        if m["role"] == "assistant":
            return m["content"]
    return None


def reply_text(transcript: str, body: dict | None = None) -> str:
    prev = previous_reply(body) if body else None
    if "shorter" in transcript and prev:
        return "@@REVISE@@ " + " ".join(prev.replace("@@REVISE@@", "").split()[:3])
    return transcript.strip().upper()


def chunks(text: str, size: int = 2) -> list[str]:
    words = text.split(" ")
    out = [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
    return [c if i == 0 else " " + c for i, c in enumerate(out)]


def _img(p: dict) -> dict:
    """An image part reduced to its shape and a hash of the bytes."""
    if p["type"] == "image_url":
        url = p["image_url"]["url"]
        head, _, data = url.partition(",")
        return {"type": "image_url", "head": head, "sha": sha(data)}
    src = p["source"]
    return {
        "type": "image",
        "source_type": src["type"],
        "media_type": src["media_type"],
        "keys": list(src),
        "sha": sha(src["data"]),
    }


def sha(data: str) -> str:
    return f"{len(data)}:{hashlib.sha256(data.encode()).hexdigest()[:16]}"


def elide(body: dict) -> dict:
    """The request with image bytes reduced to a length + hash."""
    for m in body.get("messages", []):
        if isinstance(m["content"], list):
            m["content"] = [
                _img(p) if p.get("type") in ("image_url", "image") else p
                for p in m["content"]
            ]
    return body


def sse(event: str | None, data: dict) -> bytes:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data)}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    # ``--fault KIND:WORD``: for a transcript containing WORD, KIND is
    # ``stream_error`` (error event after the first chunk) or ``truncate``
    # (stop reason max_tokens / length). WORD ``boom`` is always HTTP 500.
    faults: list[tuple[str, str]] = []
    log_path: str | None = None
    delay = 0.0

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - quiet
        pass

    def _send(self, code: int, payload: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:  # noqa: N802
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        anthropic = self.path.endswith("/messages")
        if self.log_path:
            headers = {
                k.lower(): v for k, v in self.headers.items() if k.lower() != "host"
            }
            line = {
                "path": self.path,
                "headers": headers,
                "raw": sha(raw.decode()),  # the exact bytes sent (order, spacing)
                "body": elide(body),
            }
            with open(self.log_path, "a") as f:
                f.write(json.dumps(line, sort_keys=True) + "\n")
        transcript = transcript_of(body)
        if body.get("max_tokens") in (0, 1):  # prewarm
            text = "x"
        elif ERROR_WORD in transcript or any(
            k == "error500" and w in transcript for k, w in self.faults
        ):
            self._send(
                500, b'{"error": {"message": "stub failure"}}', "application/json"
            )
            return
        else:
            text = reply_text(transcript, body)
        fault = next((k for k, w in self.faults if w in transcript), None)
        if not body.get("stream"):
            self._send(
                200,
                json.dumps(self._reply(anthropic, text)).encode(),
                "application/json",
            )
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for payload in self._events(anthropic, text, fault):
            self.wfile.write(payload)
            self.wfile.flush()
            time.sleep(self.delay)

    @staticmethod
    def _reply(anthropic: bool, text: str) -> dict:
        if anthropic:
            return {
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}

    @staticmethod
    def _events(anthropic: bool, text: str, fault: str | None = None):
        parts = chunks(text)
        stop = "max_tokens" if fault == "truncate" else "end_turn"
        if anthropic:
            msg = {
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "content": [],
            }
            yield sse("message_start", {"type": "message_start", "message": msg})
            block = {"type": "text", "text": ""}
            yield sse(
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": block},
            )
            yield sse("ping", {"type": "ping"})
            for i, part in enumerate(parts):
                if fault == "stream_error" and i == 1:
                    err = {"type": "overloaded_error", "message": "stub overloaded"}
                    yield sse("error", {"type": "error", "error": err})
                    return
                delta = {"type": "text_delta", "text": part}
                yield sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": delta},
                )
            yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
            delta = {"stop_reason": stop, "stop_sequence": None}
            yield sse("message_delta", {"type": "message_delta", "delta": delta})
            yield sse("message_stop", {"type": "message_stop"})
            return
        for i, part in enumerate([*parts, None]):
            if fault == "stream_error" and i == 1:
                yield sse(None, {"error": {"message": "stub overloaded"}})
                return
            delta = {} if part is None else {"content": part}
            last = "length" if fault == "truncate" else "stop"
            choice = {"delta": delta, "finish_reason": last if part is None else None}
            yield sse(None, {"choices": [choice]})
        yield b"data: [DONE]\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--log")
    ap.add_argument("--delay", type=float, default=0.05)
    ap.add_argument("--fault", action="append", default=[])
    a = ap.parse_args()
    Handler.faults = [tuple(f.split(":", 1)) for f in a.fault]
    Handler.log_path, Handler.delay = a.log, a.delay
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
