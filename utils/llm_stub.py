"""Deterministic OpenAI-compatible chat-completions stub for contextual-mode
parity runs (no model, no network, no keys).

    uv run python utils/llm_stub.py PORT [--log requests.jsonl] [--delay 0.05]

``POST /v1/chat/completions`` replies with the user transcript upper-cased
(the text after ``TRANSCRIPT:\\n``), as JSON or, when ``stream`` is true, as
SSE chunks of two words each. A transcript containing ``boom`` gets HTTP
500. Prefill requests (``max_tokens`` 1) get ``"x"``. Every request is
appended to the log as one JSON line (images elided) so two workers'
requests can be compared.
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MARK = "TRANSCRIPT:\n"
ERROR_WORD = "boom"


def transcript_of(body: dict) -> str:
    content = body["messages"][-1]["content"]
    if isinstance(content, list):  # image first, then the text part
        content = next(p["text"] for p in content if p.get("type") == "text")
    return content.split(MARK, 1)[-1]


def reply_text(transcript: str) -> str:
    return transcript.strip().upper()


def chunks(text: str, size: int = 2) -> list[str]:
    words = text.split(" ")
    out = [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
    return [c if i == 0 else " " + c for i, c in enumerate(out)]


def elide(body: dict) -> dict:
    """The request without image bytes."""
    text = json.dumps(body)
    if "data:image" in text:
        for m in body["messages"]:
            if isinstance(m["content"], list):
                m["content"] = [
                    {"type": "image_url"} if p.get("type") == "image_url" else p
                    for p in m["content"]
                ]
    return body


class Handler(BaseHTTPRequestHandler):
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
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(elide(body), sort_keys=True) + "\n")
        transcript = transcript_of(body)
        if body.get("max_tokens") == 1:
            text = "x"
        elif ERROR_WORD in transcript:
            self._send(
                500, b'{"error": {"message": "stub failure"}}', "application/json"
            )
            return
        else:
            text = reply_text(transcript)
        if not body.get("stream"):
            msg = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
            self._send(200, json.dumps(msg).encode(), "application/json")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        parts = chunks(text) + [None]
        for part in parts:
            delta = {} if part is None else {"content": part}
            choice = {"delta": delta, "finish_reason": "stop" if part is None else None}
            self.wfile.write(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())
            self.wfile.flush()
            time.sleep(self.delay)
        self.wfile.write(b"data: [DONE]\n\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--log")
    ap.add_argument("--delay", type=float, default=0.05)
    a = ap.parse_args()
    Handler.log_path, Handler.delay = a.log, a.delay
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
