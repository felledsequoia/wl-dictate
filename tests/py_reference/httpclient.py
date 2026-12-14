"""REFERENCE ONLY: wldictate/httpclient.py before the Rust port (45e5bfe).

Small JSON-over-HTTPS client for the cloud and contextual backends.

Replaces the openai and anthropic SDKs (about 7 MB of the binary with
pydantic, httpx and their other dependencies). Standard library only.

Three calls cover every request the app makes:

- :func:`post_json`: one JSON request, one JSON reply.
- :func:`stream_sse`: one JSON request, a server-sent-events reply
  (chat completions and Anthropic messages with ``stream: true``).
- :func:`post_multipart`: a file upload (``/audio/transcriptions``).

:func:`with_retries` retries transient failures with jittered backoff.
Errors are :class:`HttpError`; the message never contains request headers,
so API keys do not reach logs or notifications.
"""

from __future__ import annotations

import json
import random
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from wldictate import __version__

USER_AGENT = f"wl-dictate/{__version__}"
JSON_TYPE = "application/json"
#: Status codes worth one more try: timeout, conflict, rate limit, server.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
#: Backoff before retry n (0-based) is BASE * 2**n, plus up to JITTER of it.
RETRY_BASE_S = 0.5
RETRY_JITTER = 0.25
RETRY_MAX_S = 8.0
#: Longest error-body excerpt kept in the exception message.
ERROR_SNIPPET_CHARS = 300
SSE_DONE = "[DONE]"

T = TypeVar("T")


class HttpError(Exception):
    """A request failed: network error, timeout, or a non-2xx reply.

    ``status`` is None for network errors and timeouts.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.status is None or self.status in RETRYABLE_STATUS


def _headers(extra: dict[str, str] | None, content_type: str) -> dict[str, str]:
    headers = {"Content-Type": content_type, "User-Agent": USER_AGENT}
    headers.update(extra or {})
    return headers


def _error_message(body: bytes) -> str:
    """The API's own error text when it sends one (OpenAI and Anthropic both
    use ``{"error": {"message": ...}}``), else the start of the body."""
    text = body.decode("utf-8", "replace")
    try:
        err = json.loads(text).get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
    except (ValueError, AttributeError):
        pass
    return text[:ERROR_SNIPPET_CHARS].strip()


def _open(url: str, data: bytes, headers: dict[str, str], timeout_s: float):
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        return urllib.request.urlopen(req, timeout=timeout_s)  # noqa: S310 (https/http only, from config)
    except urllib.error.HTTPError as e:
        detail = _error_message(e.read())
        raise HttpError(f"HTTP {e.code}: {detail}", e.code) from None
    except (TimeoutError, socket.timeout):
        raise HttpError(f"timed out after {timeout_s:g} s") from None
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise HttpError(
            f"cannot reach {urllib.parse.urlsplit(url).netloc}: {reason}"
        ) from None


def _read_json(resp) -> dict[str, Any]:
    try:
        reply = json.loads(resp.read())
    except (TimeoutError, socket.timeout):
        raise HttpError("timed out reading the reply") from None
    except ValueError as e:
        raise HttpError(f"reply is not JSON: {e}") from None
    if not isinstance(reply, dict):
        raise HttpError("reply is not a JSON object")
    return reply


def post_json(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> dict[str, Any]:
    """POST a JSON body and return the decoded JSON reply."""
    data = json.dumps(body).encode()
    with _open(url, data, _headers(headers, JSON_TYPE), timeout_s) as resp:
        return _read_json(resp)


def _sse_events(lines) -> Iterator[tuple[str | None, str]]:
    """(event, data) pairs from server-sent-event lines (bytes)."""
    event: str | None = None
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = None, []
        elif line.startswith(":"):
            continue  # comment / keep-alive
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield event, "\n".join(data)


def stream_sse(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """POST a JSON body and yield ``(event, json_data)`` for each SSE event.

    Ends at the stream's end or an OpenAI-style ``data: [DONE]``. Closing
    the generator early (cancel) closes the connection.
    """
    data = json.dumps(body).encode()
    hdrs = _headers(headers, JSON_TYPE)
    hdrs["Accept"] = "text/event-stream"
    with _open(url, data, hdrs, timeout_s) as resp:
        try:
            for event, payload in _sse_events(resp):
                if payload == SSE_DONE:
                    return
                try:
                    yield event, json.loads(payload)
                except ValueError:
                    continue  # not JSON: skip, like the SDKs
        except (TimeoutError, socket.timeout):
            raise HttpError("timed out reading the stream") from None


def post_multipart(
    url: str,
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> dict[str, Any]:
    """POST ``multipart/form-data`` and return the JSON reply.

    ``files`` maps a field name to ``(filename, content, content_type)``.
    """
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    for name, (filename, content, ctype) in files.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}";'
            f' filename="{filename}"\r\nContent-Type: {ctype}\r\n\r\n'.encode()
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    ctype = f"multipart/form-data; boundary={boundary}"
    with _open(url, b"".join(parts), _headers(headers, ctype), timeout_s) as resp:
        return _read_json(resp)


def with_retries(
    call: Callable[[], T],
    retries: int,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``call``; on a retryable :class:`HttpError` try again up to
    ``retries`` more times with exponential backoff plus jitter."""
    for attempt in range(retries + 1):
        try:
            return call()
        except HttpError as e:
            if attempt >= retries or not e.retryable:
                raise
            delay = min(RETRY_BASE_S * 2**attempt, RETRY_MAX_S)
            sleep(delay * (1 + random.uniform(0, RETRY_JITTER)))  # noqa: S311 (jitter, not crypto)
    raise AssertionError("unreachable")
